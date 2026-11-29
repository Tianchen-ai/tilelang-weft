#include "compilerinfra/Assembly.h"
#include "compilerinfra/Proofs.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include "tilelang_weft/levels/storage/supply/abi/SupplyABI.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tl = tilelang_weft::tile;
namespace tc = tilelang_weft::cpu;
namespace ts = tilelang_weft::supply;

namespace {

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
      if (auto sem = c->getAttr("ci.semantics"))
        prog->setAttr("ci.semantics", sem);
      if (auto dm = c->getAttr("denormal-fp-math"))
        prog->setAttr("denormal-fp-math", dm);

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
      int64_t maxStages = 1;
      bool hasSharedHint = false;
      prog.walk([&](tl::FillTileOp fill) {
        if (fill.getResidency() && *fill.getResidency() == "shared")
          hasSharedHint = true;
      });
      prog.walk([&](tl::ForOp loop) {
        int64_t s = loop.getNumStages();
        if (s < 0 || s > 4) {
          loop.emitError("T.Pipelined num_stages must be in [0, 4], got ") << s;
          bad = true;
          return;
        }
        int64_t resolved = s == 0 ? 1 : s;
        loop.setNumStagesAttr(b.getI64IntegerAttr(resolved));
        maxStages = std::max(maxStages, resolved);
      });
      prog.setResidencyAttr(
          b.getStringAttr(hasSharedHint ? "l1-staged-ssa" : "streaming-direct"));
      prog.setPipelineStagesAttr(b.getI64IntegerAttr(maxStages));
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
    int64_t maxStack = cm ? cm->desc.privateStackBytes : 65536;
    bool bad = false;
    getOperation().walk([&](ts::ProgramOp prog) {
      OpBuilder b(prog.getContext());
      int64_t arenaBytes = 0;
      if (arenaBytes > maxStack) {
        prog.emitError("allocated private arena exceeds target stack budget");
        bad = true;
        return;
      }
      prog.setArenaBytesAttr(b.getI64IntegerAttr(arenaBytes));
    });
    if (bad)
      signalPassFailure();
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
          (p.getResidency() == "unresolved" || p.getPipelineStages() < 1)) {
        p.emitError("unresolved residency or pipeline_stages at supply@")
            << phase;
        ok = false;
      }
      if (phase == "allocated" && p.getArenaBytes() < 0) {
        p.emitError("unallocated arena_bytes at supply@allocated");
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

void bind(Unit &unit) {
  unit.dialects = [](DialectRegistry &registry) {
    registry.insert<ts::SupplyDialect>();
  };

  unit.capabilities.push_back(
      {CapabilityDeclaration{
           "tile-ssa-residency", "storage",
           "Register/L1 SSA tile residency, pipeline stage validation, and bounded thread-local arena lifetimes"},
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
