#include "compilerinfra/Assembly.h"
#include "compilerinfra/Decision.h"
#include "../analysis/SupplyGeometry.h"
#include "mlir/IR/Builders.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/storage/supply/abi/SupplyABI.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"
#include <algorithm>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tl = tilelang_weft::tile;
namespace ts = tilelang_weft::supply;
namespace sab = tilelang_weft::abi::supply;

void registerSoftwarePipelineDecision(Unit &unit) {
  std::string familyId = unit.qualify("software-pipeline");

  DecisionFamily fam;
  fam.name = "software-pipeline";
  fam.applies = [](Operation *op) { return isa<ts::ProgramOp>(op); };
  fam.read = [](Operation *op) -> Attribute {
    return op->getAttr(sab::kPendingSoftwarePipelineAttr);
  };
  fam.write = [](Operation *op, Attribute attr) -> llvm::Error {
    op->setAttr(sab::kPendingSoftwarePipelineAttr, attr);
    return llvm::Error::success();
  };
  fam.verify = [](Operation *, Attribute attr,
                  const TargetProfile &) -> llvm::Error {
    auto ia = dyn_cast_or_null<IntegerAttr>(attr);
    if (!ia || ia.getInt() < 1 || ia.getInt() > 4)
      return llvm::createStringError(
          "software-pipeline stages must be in [1, 4]");
    return llvm::Error::success();
  };
  fam.verifyCandidate = [](Operation *op, const StructuralCandidate &cand,
                           const TargetProfile &p) -> llvm::Error {
    auto ia = dyn_cast_or_null<IntegerAttr>(cand.value);
    if (!ia)
      return llvm::createStringError("malformed software-pipeline candidate");
    int64_t stages = ia.getInt();
    if (stages == 1)
      return llvm::Error::success();

    auto geom = ts::analyzeSupplyGeometry(op);
    if (stages > geom.kIters)
      return llvm::createStringError(
          "pipeline stages exceed loop trip count kIters");

    int64_t l1Cap = 32768;
    int64_t vecRegs = 16;
    if (const MachineFact *l1 = p.services.facts.find("l1d_bytes"))
      if (auto iv = l1->value.getAsInteger())
        l1Cap = *iv;
    if (const MachineFact *vr = p.services.facts.find("vector_registers"))
      if (auto iv = vr->value.getAsInteger())
        vecRegs = *iv;

    if (double(stages) * geom.stageBytes > 0.75 * double(l1Cap))
      return llvm::createStringError(
          "multi-stage software pipeline exceeds 75% of l1d_bytes");
    if (geom.accGroups + stages * geom.stageGroups > vecRegs)
      return llvm::createStringError(
          "multi-stage software pipeline exceeds architectural vector_registers");
    return llvm::Error::success();
  };

  unit.families.push_back(
      {FamilyBinding{std::move(fam), "supply@staged", "supply@allocated"},
       COMPILERINFRA_SOURCE});

  Strategy strat;
  strat.name = "enumerate-software-pipelines";
  strat.family = familyId;
  strat.enumerate = [](Operation *op, const TargetProfile &, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    Builder b(op->getContext());
    std::vector<StructuralCandidate> out;
    for (int64_t s : {int64_t(1), int64_t(2), int64_t(3), int64_t(4)}) {
      out.push_back(StructuralCandidate{
          "stages_" + std::to_string(s),
          s == 1 ? "unpipelined" : "ring-prefetch-" + std::to_string(s),
          b.getI64IntegerAttr(s),
          {},
          {}});
    }
    return out;
  };
  unit.strategies.push_back({std::move(strat), COMPILERINFRA_SOURCE});

  Realizer real;
  real.name = "apply-software-pipeline";
  real.family = familyId;
  real.apply = [](Operation *op, Attribute attr, const TargetProfile &,
                  RewriterBase &) -> llvm::Error {
    auto prog = dyn_cast<ts::ProgramOp>(op);
    auto ia = dyn_cast_or_null<IntegerAttr>(attr);
    if (!prog || !ia)
      return llvm::createStringError("expected supply::ProgramOp and I64Attr");
    Builder b(op->getContext());
    prog.setPipelineStagesAttr(ia);
    // Propagate chosen stage count onto pipelined/reduction loops that did not
    // carry an explicit author stage override.
    prog.walk([&](tl::ForOp loop) {
      if (!loop.getHasPipeline() && ia.getInt() > 1) {
        loop.setNumStagesAttr(ia);
      }
    });
    op->setAttr(sab::kPipelineStagesAttr, ia);
    op->removeAttr(sab::kPendingSoftwarePipelineAttr);
    return llvm::Error::success();
  };
  unit.realizers.push_back({std::move(real), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
