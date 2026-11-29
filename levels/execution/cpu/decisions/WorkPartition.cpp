#include "compilerinfra/Assembly.h"
#include "compilerinfra/Decision.h"
#include "mlir/IR/Builders.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tc = tilelang_weft::cpu;

void registerWorkPartitionDecision(Unit &unit) {
  constexpr llvm::StringLiteral kPendingAttr = "tl_cpu.pending_grain";
  std::string familyId = unit.qualify("work-partition");

  DecisionFamily fam;
  fam.name = "work-partition";
  fam.applies = [](Operation *op) { return isa<tc::CohortOp>(op); };
  fam.read = [kPendingAttr](Operation *op) -> Attribute {
    return op->getAttr(kPendingAttr);
  };
  fam.write = [kPendingAttr](Operation *op, Attribute attr) -> llvm::Error {
    op->setAttr(kPendingAttr, attr);
    return llvm::Error::success();
  };
  fam.verify = [](Operation *, Attribute attr,
                  const TargetProfile &) -> llvm::Error {
    auto ia = dyn_cast_or_null<IntegerAttr>(attr);
    if (!ia || ia.getInt() < 1 || ia.getInt() > 64)
      return llvm::createStringError("work-partition grain must be in [1, 64]");
    return llvm::Error::success();
  };
  fam.verifyCandidate = [](Operation *, const StructuralCandidate &cand,
                           const TargetProfile &) -> llvm::Error {
    auto ia = dyn_cast_or_null<IntegerAttr>(cand.value);
    if (!ia || ia.getInt() < 1 || ia.getInt() > 64)
      return llvm::createStringError("work-partition candidate grain out of bounds");
    return llvm::Error::success();
  };

  unit.families.push_back(
      {FamilyBinding{std::move(fam), "cpu@decided", "cpu@tasked"},
       COMPILERINFRA_SOURCE});

  Strategy strat;
  strat.name = "cohort-grains";
  strat.family = familyId;
  strat.enumerate = [](Operation *op, const TargetProfile &p,
                       AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    auto cohort = dyn_cast<tc::CohortOp>(op);
    if (!cohort)
      return std::vector<StructuralCandidate>{};
    Builder b(op->getContext());
    const auto *cm = p.services.get<tc::CpuMachine>();
    int64_t workers = cm ? std::max<int64_t>(1, cm->desc.workers) : 1;

    std::vector<StructuralCandidate> out;
    out.push_back(StructuralCandidate{"grain_1", "static-cohort",
                                      b.getI64IntegerAttr(1), {}, {}});
    if (workers > 1 && cohort.getPidCount() > 0)
      out.push_back(StructuralCandidate{"grain_4", "static-cohort",
                                        b.getI64IntegerAttr(4), {}, {}});
    return out;
  };
  unit.strategies.push_back({std::move(strat), COMPILERINFRA_SOURCE});

  Realizer real;
  real.name = "apply-work-partition";
  real.family = familyId;
  real.apply = [kPendingAttr](Operation *op, Attribute attr,
                              const TargetProfile &,
                              RewriterBase &) -> llvm::Error {
    auto cohort = dyn_cast<tc::CohortOp>(op);
    auto ia = dyn_cast_or_null<IntegerAttr>(attr);
    if (!cohort || !ia)
      return llvm::createStringError("expected CohortOp and integer grain");
    cohort.setWorkGrainAttr(ia);
    cohort.setTaskedAttr(BoolAttr::get(op->getContext(), true));
    op->removeAttr(kPendingAttr);
    return llvm::Error::success();
  };
  unit.realizers.push_back({std::move(real), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
