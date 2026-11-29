#include "compilerinfra/Assembly.h"
#include "compilerinfra/Decision.h"
#include "../analysis/SupplyGeometry.h"
#include "mlir/IR/Builders.h"
#include "tilelang_weft/levels/storage/supply/abi/SupplyABI.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace ts = tilelang_weft::supply;
namespace sab = tilelang_weft::abi::supply;

namespace {
bool isValidResidency(StringRef mode) {
  return mode == "streaming-direct" || mode == "hoist-act-q8" ||
         mode == "packed-l1-panel" || mode == "packed-l2-panel";
}
} // namespace

void registerPanelResidencyDecision(Unit &unit) {
  std::string familyId = unit.qualify("panel-residency");

  DecisionFamily fam;
  fam.name = "panel-residency";
  fam.applies = [](Operation *op) { return isa<ts::ProgramOp>(op); };
  fam.read = [](Operation *op) -> Attribute {
    return op->getAttr(sab::kPendingPanelResidencyAttr);
  };
  fam.write = [](Operation *op, Attribute attr) -> llvm::Error {
    op->setAttr(sab::kPendingPanelResidencyAttr, attr);
    return llvm::Error::success();
  };
  fam.verify = [](Operation *, Attribute attr,
                  const TargetProfile &) -> llvm::Error {
    auto sa = dyn_cast_or_null<StringAttr>(attr);
    if (!sa || !isValidResidency(sa.getValue()))
      return llvm::createStringError("invalid panel-residency attribute");
    return llvm::Error::success();
  };
  fam.verifyCandidate = [](Operation *op, const StructuralCandidate &cand,
                           const TargetProfile &p) -> llvm::Error {
    auto sa = dyn_cast_or_null<StringAttr>(cand.value);
    if (!sa)
      return llvm::createStringError("malformed panel-residency candidate");
    StringRef mode = sa.getValue();
    if (mode == "streaming-direct")
      return llvm::Error::success();

    // Enforce proveValueReplay before hoisting activations or staging panels!
    if (auto err = ts::verifyPanelReplaySafety(op))
      return err;

    auto geom = ts::analyzeSupplyGeometry(op);
    if (mode == "hoist-act-q8" && !geom.isQuantized)
      return llvm::createStringError(
          "hoist-act-q8 applies only to quantized activation schemas");

    double panelBytes = double(geom.bk) * double(geom.bn) *
                        geom.unpackedWeightBytesPerElem;
    int64_t l1Cap = 32768, l2Cap = 524288;
    if (const MachineFact *l1 = p.services.facts.find("l1d_bytes"))
      if (auto iv = l1->value.getAsInteger())
        l1Cap = *iv;
    if (const MachineFact *l2 = p.services.facts.find("l2_bytes"))
      if (auto iv = l2->value.getAsInteger())
        l2Cap = *iv;

    if (mode == "packed-l1-panel") {
      if (!geom.hasContraction)
        return llvm::createStringError(
            "packed-l1-panel requires a matrix/vector contraction");
      if (panelBytes > 0.50 * double(l1Cap))
        return llvm::createStringError(
            "packed-l1-panel micro-panel exceeds 50% of l1d_bytes");
    } else if (mode == "packed-l2-panel") {
      if (!geom.hasContraction)
        return llvm::createStringError(
            "packed-l2-panel requires a matrix/vector contraction");
      if (panelBytes > 0.75 * double(l2Cap))
        return llvm::createStringError(
            "packed-l2-panel exceeds 75% of l2_bytes");
    }
    return llvm::Error::success();
  };

  unit.families.push_back(
      {FamilyBinding{std::move(fam), "supply@formed", "supply@staged"},
       COMPILERINFRA_SOURCE});

  Strategy strat;
  strat.name = "enumerate-panel-residencies";
  strat.family = familyId;
  strat.enumerate = [](Operation *op, const TargetProfile &, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    Builder b(op->getContext());
    auto geom = ts::analyzeSupplyGeometry(op);
    std::vector<StructuralCandidate> out;
    out.push_back(StructuralCandidate{
        "streaming-direct", "in-place-stream",
        b.getStringAttr("streaming-direct"), {}, {}});
    if (geom.isQuantized) {
      out.push_back(StructuralCandidate{
          "hoist-act-q8", "hoisted-activation",
          b.getStringAttr("hoist-act-q8"), {}, {}});
    }
    if (geom.hasContraction) {
      out.push_back(StructuralCandidate{
          "packed-l1-panel", "arena-l1-panel",
          b.getStringAttr("packed-l1-panel"), {}, {}});
      out.push_back(StructuralCandidate{
          "packed-l2-panel", "arena-l2-panel",
          b.getStringAttr("packed-l2-panel"), {}, {}});
    }
    return out;
  };
  unit.strategies.push_back({std::move(strat), COMPILERINFRA_SOURCE});

  Realizer real;
  real.name = "apply-panel-residency";
  real.family = familyId;
  real.apply = [](Operation *op, Attribute attr, const TargetProfile &,
                  RewriterBase &) -> llvm::Error {
    auto prog = dyn_cast<ts::ProgramOp>(op);
    auto sa = dyn_cast_or_null<StringAttr>(attr);
    if (!prog || !sa)
      return llvm::createStringError("expected supply::ProgramOp and StringAttr");
    prog.setResidencyAttr(sa);
    op->setAttr(sab::kResidencyAttr, sa);
    op->removeAttr(sab::kPendingPanelResidencyAttr);
    return llvm::Error::success();
  };
  unit.realizers.push_back({std::move(real), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
