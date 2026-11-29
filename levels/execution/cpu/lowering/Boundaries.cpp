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

      IRMapping mapping;
      prog.getBody().cloneInto(&cohort.getBody(), mapping);
      Block &blk = cohort.getBody().front();
      if (auto endOp = dyn_cast<tl::EndOp>(blk.getTerminator())) {
        OpBuilder tb(endOp);
        tb.create<tc::EndOp>(endOp.getLoc());
        endOp.erase();
      }

      SmallVector<tl::GemmOp, 8> gemms;
      cohort.walk([&](tl::GemmOp g) { gemms.push_back(g); });
      for (tl::GemmOp g : gemms) {
        OpBuilder gb(g);
        bool ftz = allowsSubnormalFlush(g, target.numerical);
        auto contract = gb.create<tc::ContractOp>(
            g.getLoc(), g.getType(), g.getLhs(), g.getRhs(), g.getLhsAxesAttr(),
            g.getRhsAxesAttr(), g.getOutAxesAttr(), g.getOverAttr(),
            g.getAccTypeAttr(), g.getEngineAttr(), gb.getBoolAttr(ftz));
        if (auto sem = g->getAttr("ci.semantics"))
          contract->setAttr("ci.semantics", sem);
        propagateNumericalFlags({g}, contract, target.numerical.defaultFastMath);
        g.replaceAllUsesWith(contract.getRes());
        g.erase();
      }

      SmallVector<tl::DotOp, 8> dots;
      cohort.walk([&](tl::DotOp d) { dots.push_back(d); });
      for (tl::DotOp d : dots) {
        OpBuilder db(d);
        bool ftz = allowsSubnormalFlush(d, target.numerical);
        auto dot = db.create<tc::DotOp>(
            d.getLoc(), d.getType(), d.getLhs(), d.getRhs(), d.getLhsAxesAttr(),
            d.getRhsAxesAttr(), d.getOutAxesAttr(), d.getOverAttr(),
            d.getAccTypeAttr(), d.getEngineAttr(), db.getBoolAttr(ftz));
        if (auto sem = d->getAttr("ci.semantics"))
          dot->setAttr("ci.semantics", sem);
        propagateNumericalFlags({d}, dot, target.numerical.defaultFastMath);
        d.replaceAllUsesWith(dot.getRes());
        d.erase();
      }
      prog.erase();
    }
  }
};

struct DecideCpuCohortPass
    : public PassWrapper<DecideCpuCohortPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(DecideCpuCohortPass)

  explicit DecideCpuCohortPass(TargetProfile profile)
      : target(std::move(profile)) {}

  TargetProfile target;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    const auto *cm = target.services.get<tc::CpuMachine>();
    int64_t workers = cm ? std::max<int64_t>(1, cm->desc.workers) : 1;

    bool failedDecide = false;
    mod.walk([&](tc::CohortOp cohort) {
      OpBuilder b(cohort.getContext());
      cohort.setWorkGrainAttr(b.getI64IntegerAttr(1));
      llvm::json::Array rows;
      rows.push_back(llvm::json::Object{{"id", "grain_1"}, {"grain", 1}});
      if (workers > 1 && cohort.getPidCount() > 0)
        rows.push_back(llvm::json::Object{{"id", "grain_4"}, {"grain", 4}});
      std::string rowsStr;
      llvm::raw_string_ostream os(rowsStr);
      os << llvm::json::Value(std::move(rows));
      cohort.setTuningRowsJsonAttr(b.getStringAttr(rowsStr));

      auto checkEngine = [&](Operation *op, StringRef eng) {
        if (eng != "auto" && eng != "vector" && eng != "matrix") {
          op->emitError("unsupported contraction engine: ") << eng;
          failedDecide = true;
        }
      };
      cohort.walk([&](tc::ContractOp c) { checkEngine(c, c.getEngine()); });
      cohort.walk([&](tc::DotOp d) { checkEngine(d, d.getEngine()); });
    });
    if (failedDecide)
      signalPassFailure();
  }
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
      if ((phase == "decided" || phase == "tasked") && c.getWorkGrain() < 1) {
        c.emitError("unresolved work_grain at cpu@") << phase;
        ok = false;
      }
      if (phase == "tasked" && !c.getTasked()) {
        c.emitError("cohort not marked tasked at cpu@tasked");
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
void registerCohortCost(Unit &unit);

void bind(Unit &unit) {
  unit.dialects = [](DialectRegistry &registry) {
    registry.insert<tc::CpuDialect>();
  };

  registerWorkPartitionDecision(unit);
  registerCohortCost(unit);

  unit.capabilities.push_back(
      {CapabilityDeclaration{
           "cohort-task-partition", "parallelism",
           "Homogeneous single-core and OpenMP multi-core cohort task partitioning"},
       COMPILERINFRA_SOURCE});
  unit.capabilities.push_back(
      {CapabilityDeclaration{
           "dense-tile-contraction", "contraction",
           "Tiled outer-product and hardware matrix contractions with exact tail bounds"},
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
                [](OpPassManager &pm, const TargetProfile &p) {
                  pm.addPass(std::make_unique<DecideCpuCohortPass>(p));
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
