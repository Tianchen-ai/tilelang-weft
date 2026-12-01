#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "../analysis/SupplyGeometry.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include "tilelang_weft/levels/storage/supply/abi/SupplyABI.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"
#include <algorithm>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tl = tilelang_weft::tile;
namespace tc = tilelang_weft::cpu;
namespace ts = tilelang_weft::supply;
namespace cab = tilelang_weft::abi::cpu;
namespace sab = tilelang_weft::abi::supply;

namespace {

int64_t dtypeByteSize(StringRef code) {
  if (code == "f64" || code == "i64" || code == "u64")
    return 8;
  if (code == "f32" || code == "i32" || code == "u32")
    return 4;
  if (code == "f16" || code == "bf16" || code == "i16" || code == "u16")
    return 2;
  return 1;
}

// Compute disjoint-scope Arena liveness watermark recursively across regions:
// sibling nested scopes (`ForOp`, `IfOp`, `LevelOp`, `HelperOp`) reuse Arena
// offsets once their region exits, instead of linearly summing dead buffers.
int64_t computeRegionArenaPeakBytes(Region &reg) {
  int64_t regionMax = 0;
  for (Block &blk : reg) {
    int64_t liveInBlock = 0;
    int64_t maxNestedChild = 0;
    for (Operation &op : blk) {
      if (auto alloc = dyn_cast<tl::LocalAllocOp>(op)) {
        int64_t align = std::max<int64_t>(1, alloc.getAlignment());
        liveInBlock = ((liveInBlock + align - 1) / align) * align;
        int64_t bytes = std::max<int64_t>(1, alloc.getElements()) *
                        dtypeByteSize(alloc.getElemDtype());
        alloc->setAttr("supply.arena_offset",
                       IntegerAttr::get(IntegerType::get(op.getContext(), 64),
                                        liveInBlock));
        liveInBlock += bytes;
      }
      for (Region &subReg : op.getRegions()) {
        maxNestedChild =
            std::max(maxNestedChild, computeRegionArenaPeakBytes(subReg));
      }
    }
    regionMax = std::max(regionMax, liveInBlock + maxNestedChild);
  }
  return regionMax;
}

struct FormSupplyPass
    : public PassWrapper<FormSupplyPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormSupplyPass)

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<ts::SupplyDialect>();
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    SmallVector<tc::CohortOp, 1> cohorts;
    mod.walk([&](tc::CohortOp c) { cohorts.push_back(c); });
    for (tc::CohortOp c : cohorts) {
      OpBuilder b(c);
      auto prog = b.create<ts::ProgramOp>(
          c.getLoc(), c.getSymNameAttr(), c.getSourceLocAttr(),
          c.getAbiJsonAttr(), c.getGridJsonAttr(), c.getCpuNumThreadsAttr(),
          c.getArgNamesAttr(), c.getArgAccessAttr(), c.getArgAliasesAttr(),
          c.getShapeSymbolsAttr(), c.getStridedSlotsAttr(), c.getPidCountAttr(),
          c.getWorkGrainAttr(), c.getTuningRowsJsonAttr(),
          b.getStringAttr("unresolved"), b.getI64IntegerAttr(0),
          b.getI64IntegerAttr(-1));
      for (llvm::StringRef attrName :
           {llvm::StringRef("ci.semantics"),
            llvm::StringRef("denormal-fp-math"),
            llvm::StringRef("tl.barrier_split"),
            llvm::StringRef(cab::kWorkPartitionAttr),
            llvm::StringRef(cab::kTileBlockingAttr),
            llvm::StringRef(cab::kContractionEngineAttr),
            llvm::StringRef(cab::kContractionImplAttr)}) {
        if (auto attr = c->getAttr(attrName))
          prog->setAttr(attrName, attr);
      }

      IRMapping mapping;
      c.getBody().cloneInto(&prog.getBody(), mapping);
      Block &blk = prog.getBody().front();
      if (auto endOp = dyn_cast<tc::EndOp>(blk.getTerminator())) {
        OpBuilder tb(endOp);
        tb.create<ts::EndOp>(endOp.getLoc());
        endOp.erase();
      }
      c.erase();
    }
  }
};

struct StageSupplyPass
    : public PassWrapper<StageSupplyPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(StageSupplyPass)

  void runOnOperation() override {
    bool bad = false;
    getOperation().walk([&](ts::ProgramOp prog) {
      OpBuilder b(prog.getContext());
      bool hasAuthorPipeline = false;
      int64_t authorStages = 1;
      prog.walk([&](tl::ForOp loop) {
        int64_t s = loop.getNumStages();
        if (s < 0 || s > 4) {
          loop.emitError("T.Pipelined num_stages must be in [0, 4], got ") << s;
          bad = true;
          return;
        }
        if (loop.getHasPipeline() && s >= 1) {
          hasAuthorPipeline = true;
          authorStages = std::max<int64_t>(authorStages, s);
        }
      });
      // Honor explicit author `T.Pipelined(num_stages=k)` via `action = "preserved"`!
      if (hasAuthorPipeline &&
          !prog->hasAttr(sab::kPendingSoftwarePipelineAttr)) {
        prog->setAttr(sab::kPendingSoftwarePipelineAttr,
                      b.getI64IntegerAttr(authorStages));
      }
    });
    if (bad)
      signalPassFailure();
  }
};

struct AllocateSupplyPass
    : public PassWrapper<AllocateSupplyPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(AllocateSupplyPass)

  explicit AllocateSupplyPass(TargetProfile profile)
      : target(std::move(profile)) {}

  TargetProfile target;

  void runOnOperation() override {
    const auto *cm = target.services.get<tc::CpuMachine>();
    int64_t vecBits = cm ? std::max<int64_t>(128, cm->desc.vectorBits) : 256;
    int64_t vecRegs = cm ? std::max<int64_t>(16, cm->desc.vectorRegisters) : 16;

    getOperation().walk([&](ts::ProgramOp prog) {
      OpBuilder b(prog.getContext());
      // Disjoint-scope Arena liveness watermark (never fails hard at 64 KiB;
      // larger Arenas materialize 64B-aligned heap/TLS storage in host.c!).
      int64_t arenaBytes = computeRegionArenaPeakBytes(prog.getBody());

      StringRef resMode = prog.getResidency();
      if (resMode == "packed-l1-panel" || resMode == "packed-l2-panel" ||
          resMode == "hoist-act-q8") {
        auto geom = ts::analyzeSupplyGeometry(prog);
        int64_t panelExtra = 0;
        if (resMode == "hoist-act-q8") {
          panelExtra = static_cast<int64_t>(std::ceil(1.125 * geom.m * geom.k));
        } else {
          panelExtra = static_cast<int64_t>(std::ceil(
              double(geom.bk) * double(geom.bn) * geom.unpackedWeightBytesPerElem));
        }
        arenaBytes = ((arenaBytes + 63) / 64) * 64 + panelExtra;
      }
      prog.setArenaBytesAttr(b.getI64IntegerAttr(arenaBytes));

      prog.walk([&](tl::ForOp loop) {
        if (loop.getNumStages() <= 1)
          return;
        int64_t peakOpRegs = 0;
        loop.getBody().walk([&](Operation *inner) {
          for (Type rTy : inner->getResultTypes()) {
            auto st = dyn_cast<ShapedType>(rTy);
            if (!st || !st.hasStaticShape())
              continue;
            Type eTy = st.getElementType();
            int64_t eBits =
                eTy.isIntOrFloat() ? eTy.getIntOrFloatBitWidth() : 32;
            int64_t regs =
                (st.getNumElements() * std::max<int64_t>(8, eBits) + vecBits -
                 1) /
                vecBits;
            peakOpRegs = std::max<int64_t>(peakOpRegs, regs);
          }
        });
        if (peakOpRegs * loop.getNumStages() > vecRegs) {
          loop.setNumStagesAttr(b.getI64IntegerAttr(1));
        }
      });
    });
  }
};

LogicalResult verifySupplyBoundary(ModuleOp mod, StringRef phase) {
  if (failed(verify(mod)))
    return failure();
  bool ok = true;
  unsigned progs = 0;
  mod.walk([&](Operation *op) {
    if (isa<tc::CohortOp>(op)) {
      op->emitError("unlowered tl_cpu.cohort in tl_supply at ") << phase;
      ok = false;
    }
    if (auto p = dyn_cast<ts::ProgramOp>(op)) {
      ++progs;
      if ((phase == "staged" || phase == "allocated") &&
          p.getResidency() == "unresolved") {
        p.emitError("unresolved panel residency at supply@") << phase;
        ok = false;
      }
      if (phase == "allocated" &&
          (p.getPipelineStages() < 1 || p.getArenaBytes() < 0 ||
           !p->hasAttr(sab::kVectorScheduleAttr))) {
        p.emitError(
            "unresolved pipeline_stages, vector_schedule, or arena_bytes at supply@allocated");
        ok = false;
      }
    }
  });
  if (progs != 1) {
    mod.emitError("expected exactly one tl_supply.program at supply@") << phase;
    return failure();
  }
  return success(ok);
}

} // namespace

void registerPanelResidencyDecision(Unit &unit);
void registerPanelResidencyCost(Unit &unit);
void registerSoftwarePipelineDecision(Unit &unit);
void registerSoftwarePipelineCost(Unit &unit);
void registerSupplyVectorScheduleDecision(Unit &unit);
void registerSupplyVectorScheduleCost(Unit &unit);

void bind(Unit &unit) {
  unit.dialects = [](DialectRegistry &registry) {
    registry.insert<ts::SupplyDialect>();
  };

  registerPanelResidencyDecision(unit);
  registerPanelResidencyCost(unit);
  registerSoftwarePipelineDecision(unit);
  registerSoftwarePipelineCost(unit);
  registerSupplyVectorScheduleDecision(unit);
  registerSupplyVectorScheduleCost(unit);

  unit.capabilities.push_back(
      {CapabilityDeclaration{
           "tile-ssa-residency", "storage",
           "Cache-aware panel residency, software pipelining, vector-register scheduling, and disjoint-scope arena lifetimes"},
       COMPILERINFRA_SOURCE});

  unit.boundaries.push_back(
      {Boundary{"formed",
                [](OpPassManager &pm, const TargetProfile &) {
                  pm.addPass(std::make_unique<FormSupplyPass>());
                  return llvm::Error::success();
                },
                [](ModuleOp m, const TargetProfile &) {
                  return verifySupplyBoundary(m, "formed");
                }},
       COMPILERINFRA_SOURCE});

  unit.boundaries.push_back(
      {Boundary{"staged",
                [](OpPassManager &pm, const TargetProfile &) {
                  pm.addPass(std::make_unique<StageSupplyPass>());
                  return llvm::Error::success();
                },
                [](ModuleOp m, const TargetProfile &) {
                  return verifySupplyBoundary(m, "staged");
                }},
       COMPILERINFRA_SOURCE});

  unit.boundaries.push_back(
      {Boundary{"allocated",
                [](OpPassManager &pm, const TargetProfile &p) {
                  pm.addPass(std::make_unique<AllocateSupplyPass>(p));
                  return llvm::Error::success();
                },
                [](ModuleOp m, const TargetProfile &) {
                  return verifySupplyBoundary(m, "allocated");
                }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
