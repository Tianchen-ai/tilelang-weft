#include "compilerinfra/Assembly.h"
#include "compilerinfra/Contract.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/Support/JSON.h"
#include "tilelang_weft/levels/algorithm/tile/abi/TileABI.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tl = tilelang_weft::tile;
namespace tc = tilelang_weft::cpu;
namespace tab = tilelang_weft::abi::tile;
namespace cab = tilelang_weft::abi::cpu;

namespace {

struct FormCpuCohortPass
    : public PassWrapper<FormCpuCohortPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(FormCpuCohortPass)

  explicit FormCpuCohortPass(TargetProfile profile)
      : target(std::move(profile)) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<tc::CpuDialect, arith::ArithDialect>();
  }

  TargetProfile target;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    bool bad = false;
    SmallVector<tl::ProgramOp, 1> progs;
    mod.walk([&](tl::ProgramOp op) { progs.push_back(op); });
    for (tl::ProgramOp prog : progs) {
      OpBuilder b(prog);
      auto cohort = b.create<tc::CohortOp>(
          prog.getLoc(), prog.getSymNameAttr(), prog.getSourceLocAttr(),
          prog.getAbiJsonAttr(), prog.getGridJsonAttr(),
          prog.getCpuNumThreadsAttr(), prog.getArgNamesAttr(),
          prog.getArgAccessAttr(), prog.getArgAliasesAttr(),
          prog.getShapeSymbolsAttr(), prog.getStridedSlotsAttr(),
          prog.getPidCountAttr(), b.getI64IntegerAttr(0), b.getStringAttr("[]"),
          b.getBoolAttr(false));
      if (auto sem = prog->getAttr("ci.semantics"))
        cohort->setAttr("ci.semantics", sem);
      if (auto dm = prog->getAttr("denormal-fp-math"))
        cohort->setAttr("denormal-fp-math", dm);
      if (auto bs = prog->getAttr(tab::kBarrierSplitAttr))
        cohort->setAttr(tab::kBarrierSplitAttr, bs);

      // Preserve explicit author work-partition ONLY when `cpu_num_threads > 0`
      // is explicitly pinned; if only `tl.author_grain` is given, forward it as a
      // hint so `WorkPartition` still scales threads up to target cores!
      auto authorGrain = prog->getAttrOfType<IntegerAttr>(tab::kAuthorGrainAttr);
      if (authorGrain)
        cohort->setAttr(tab::kAuthorGrainAttr, authorGrain);
      if (prog.getCpuNumThreads() > 0) {
        int64_t t = prog.getCpuNumThreads();
        int64_t g = authorGrain ? std::max<int64_t>(1, authorGrain.getInt()) : 1;
        StringRef axis = prog.getPidCount() >= 2
                             ? "tile_2d"
                             : (prog.getPidCount() == 1 ? "outer_1d" : "segment");
        cohort->setAttr(
            cab::kPendingWorkPartitionAttr,
            b.getDictionaryAttr({
                b.getNamedAttr("threads", b.getI64IntegerAttr(t)),
                b.getNamedAttr("grain", b.getI64IntegerAttr(g)),
                b.getNamedAttr("axis", b.getStringAttr(axis)),
                b.getNamedAttr("row_grains", b.getDenseI64ArrayAttr({g})),
            }));
      }

      // Preserve explicit author tile-blocking (`tl.author_tile_blocking`) if supplied
      if (auto authorTile =
              prog->getAttrOfType<DenseI64ArrayAttr>(tab::kAuthorTileBlockingAttr)) {
        cohort->setAttr(cab::kPendingTileBlockingAttr, authorTile);
      }

      IRMapping mapping;
      prog.getBody().cloneInto(&cohort.getBody(), mapping);
      Block &blk = cohort.getBody().front();
      if (auto endOp = dyn_cast<tl::EndOp>(blk.getTerminator())) {
        OpBuilder tb(endOp);
        tb.create<tc::EndOp>(endOp.getLoc());
        endOp.erase();
      }

      auto checkEngineAttr = [&](Operation *srcOp, StringRef eng) -> bool {
        if (eng == "auto" || eng == "vector" || eng == "matrix")
          return true;
        // Allow explicit concrete engine override -> preserved by DecisionPass!
        if (eng == "simd-f32-fma" || eng == "onednn-brgemm-f32" ||
            eng == "rvv-f16-fma" || eng == "bf16-widen-fma" ||
            eng == "rvv-zvfbfwma" || eng == "rvv-i8-widening" ||
            eng == "rvv-i16-narrow-acc" || eng == "spacemit-ime1-i8" ||
            eng == "spacemit-ime2-i8" || eng == "spacemit-ime2-i4" ||
            eng == "x86-avx-vnni")
          return true;
        srcOp->emitError("unsupported contraction engine: ") << eng;
        bad = true;
        return false;
      };

      SmallVector<tl::GemmOp, 8> gemms;
      cohort.walk([&](tl::GemmOp g) { gemms.push_back(g); });
      for (tl::GemmOp g : gemms) {
        if (!checkEngineAttr(g, g.getEngine()))
          continue;
        OpBuilder gb(g);
        bool ftz = allowsSubnormalFlush(g, target.numerical);
        StringRef rawEng = g.getEngine();
        bool isConcrete =
            (rawEng != "auto" && rawEng != "vector" && rawEng != "matrix");
        auto contract = gb.create<tc::ContractOp>(
            g.getLoc(), g.getType(), g.getLhs(), g.getRhs(), g.getLhsAxesAttr(),
            g.getRhsAxesAttr(), g.getOutAxesAttr(), g.getOverAttr(),
            g.getAccTypeAttr(),
            gb.getStringAttr(isConcrete ? "auto" : rawEng),
            gb.getBoolAttr(ftz));
        if (isConcrete)
          contract->setAttr(cab::kPendingContractionEngineAttr,
                            gb.getStringAttr(rawEng));
        if (auto sem = g->getAttr("ci.semantics"))
          contract->setAttr("ci.semantics", sem);
        propagateNumericalFlags({g}, contract, target.numerical.defaultFastMath);
        g.replaceAllUsesWith(contract.getRes());
        g.erase();
      }

      SmallVector<tl::DotOp, 8> dots;
      cohort.walk([&](tl::DotOp d) { dots.push_back(d); });
      for (tl::DotOp d : dots) {
        if (!checkEngineAttr(d, d.getEngine()))
          continue;
        OpBuilder db(d);
        bool ftz = allowsSubnormalFlush(d, target.numerical);
        StringRef rawEng = d.getEngine();
        bool isConcrete =
            (rawEng != "auto" && rawEng != "vector" && rawEng != "matrix");
        auto dot = db.create<tc::DotOp>(
            d.getLoc(), d.getType(), d.getLhs(), d.getRhs(), d.getLhsAxesAttr(),
            d.getRhsAxesAttr(), d.getOutAxesAttr(), d.getOverAttr(),
            d.getAccTypeAttr(),
            db.getStringAttr(isConcrete ? "auto" : rawEng),
            db.getBoolAttr(ftz));
        if (isConcrete)
          dot->setAttr(cab::kPendingContractionEngineAttr,
                       db.getStringAttr(rawEng));
        if (auto sem = d->getAttr("ci.semantics"))
          dot->setAttr("ci.semantics", sem);
        propagateNumericalFlags({d}, dot, target.numerical.defaultFastMath);
        d.replaceAllUsesWith(dot.getRes());
        d.erase();
      }
      prog.erase();
    }
    if (bad)
      signalPassFailure();
  }
};

struct NoopCpuBoundaryPass
    : public PassWrapper<NoopCpuBoundaryPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(NoopCpuBoundaryPass)
  void runOnOperation() override {}
};

struct TaskCpuCohortPass
    : public PassWrapper<TaskCpuCohortPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(TaskCpuCohortPass)

  void runOnOperation() override {
    getOperation().walk([&](tc::CohortOp cohort) {
      OpBuilder b(cohort.getContext());
      cohort.setTaskedAttr(b.getBoolAttr(true));
    });
  }
};

LogicalResult verifyCpuBoundary(ModuleOp mod, StringRef phase) {
  if (failed(verify(mod)))
    return failure();
  bool ok = true;
  unsigned cohorts = 0;
  mod.walk([&](Operation *op) {
    if (isa<tl::ProgramOp, tl::GemmOp, tl::DotOp>(op)) {
      op->emitError("unlowered tl_tile container/contraction in tl_cpu at ")
          << phase;
      ok = false;
    }
    if (auto c = dyn_cast<tc::CohortOp>(op)) {
      ++cohorts;
      if ((phase == "decided" || phase == "tasked") &&
          (c.getWorkGrain() < 1 || !c->hasAttr(cab::kTileBlockingAttr))) {
        c.emitError("unresolved work_grain or tile_blocking at cpu@") << phase;
        ok = false;
      }
      if (phase == "tasked" && !c.getTasked()) {
        c.emitError("cohort not marked tasked at cpu@tasked");
        ok = false;
      }
    }
    if (phase == "tasked" && isa<tc::ContractOp, tc::DotOp, tl::MacGroupsOp>(op)) {
      if (!op->hasAttrOfType<StringAttr>(cab::kContractionEngineAttr)) {
        op->emitError("unresolved contraction-engine decision at cpu@tasked");
        ok = false;
      }
    }
  });
  if (cohorts != 1) {
    mod.emitError("expected exactly one tl_cpu.cohort at cpu@") << phase;
    return failure();
  }
  return success(ok);
}

} // namespace

void registerWorkPartitionDecision(Unit &unit);
void registerWorkPartitionCost(Unit &unit);
void registerTileBlockingDecision(Unit &unit);
void registerTileBlockingCost(Unit &unit);
void registerContractionEngineDecision(Unit &unit);
void registerContractionEngineCost(Unit &unit);

void bind(Unit &unit) {
  unit.dialects = [](DialectRegistry &registry) {
    registry.insert<tc::CpuDialect>();
  };

  registerWorkPartitionDecision(unit);
  registerWorkPartitionCost(unit);
  registerTileBlockingDecision(unit);
  registerTileBlockingCost(unit);
  registerContractionEngineDecision(unit);
  registerContractionEngineCost(unit);

  unit.capabilities.push_back(
      {CapabilityDeclaration{
           "cohort-task-partition", "parallelism",
           "Homogeneous single-core and OpenMP multi-core cohort task partitioning"},
       COMPILERINFRA_SOURCE});
  unit.capabilities.push_back(
      {CapabilityDeclaration{
           "cache-tile-blocking", "blocking",
           "Two-level register and L1/L2/DRAM cache hierarchy tile blocking"},
       COMPILERINFRA_SOURCE});
  unit.capabilities.push_back(
      {CapabilityDeclaration{
           "dense-tile-contraction", "contraction",
           "Tiled outer-product and hardware matrix contractions with exact tail and narrow-acc bounds"},
       COMPILERINFRA_SOURCE});

  unit.boundaries.push_back(
      {Boundary{"formed",
                [](OpPassManager &pm, const TargetProfile &p) {
                  pm.addPass(std::make_unique<FormCpuCohortPass>(p));
                  return llvm::Error::success();
                },
                [](ModuleOp m, const TargetProfile &) {
                  return verifyCpuBoundary(m, "formed");
                }},
       COMPILERINFRA_SOURCE});

  unit.boundaries.push_back(
      {Boundary{"decided",
                [](OpPassManager &pm, const TargetProfile &) {
                  pm.addPass(std::make_unique<NoopCpuBoundaryPass>());
                  return llvm::Error::success();
                },
                [](ModuleOp m, const TargetProfile &) {
                  return verifyCpuBoundary(m, "decided");
                }},
       COMPILERINFRA_SOURCE});

  unit.boundaries.push_back(
      {Boundary{"tasked",
                [](OpPassManager &pm, const TargetProfile &) {
                  pm.addPass(std::make_unique<TaskCpuCohortPass>());
                  return llvm::Error::success();
                },
                [](ModuleOp m, const TargetProfile &) {
                  return verifyCpuBoundary(m, "tasked");
                }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
