#include "compilerinfra/Assembly.h"
#include "compilerinfra/Decision.h"
#include "../analysis/CohortGeometry.h"
#include "mlir/IR/Builders.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <algorithm>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tc = tilelang_weft::cpu;
namespace cab = tilelang_weft::abi::cpu;

void registerTileBlockingDecision(Unit &unit) {
  std::string familyId = unit.qualify("tile-blocking");

  DecisionFamily fam;
  fam.name = "tile-blocking";
  fam.applies = [](Operation *op) { return isa<tc::CohortOp>(op); };
  fam.read = [](Operation *op) -> Attribute {
    return op->getAttr(cab::kPendingTileBlockingAttr);
  };
  fam.write = [](Operation *op, Attribute attr) -> llvm::Error {
    op->setAttr(cab::kPendingTileBlockingAttr, attr);
    return llvm::Error::success();
  };
  fam.verify = [](Operation *, Attribute attr,
                  const TargetProfile &) -> llvm::Error {
    auto arr = dyn_cast_or_null<DenseI64ArrayAttr>(attr);
    if (!arr || arr.size() != 3)
      return llvm::createStringError(
          "tile-blocking expects DenseI64ArrayAttr [BM, BN, BK]");
    for (int64_t v : arr.asArrayRef())
      if (v < 1 || v > 4096)
        return llvm::createStringError("tile-blocking extent out of [1, 4096]");
    return llvm::Error::success();
  };
  fam.verifyCandidate = [](Operation *op, const StructuralCandidate &cand,
                           const TargetProfile &p) -> llvm::Error {
    auto arr = dyn_cast_or_null<DenseI64ArrayAttr>(cand.value);
    if (!arr || arr.size() != 3)
      return llvm::createStringError("malformed tile-blocking candidate");
    int64_t bm = arr[0], bn = arr[1], bk = arr[2];
    auto geom = tc::analyzeCohortGeometry(op);
    if (geom.isQuantized && geom.groupK > 1 && (bk % geom.groupK != 0))
      return llvm::createStringError(
          "BK must be a multiple of quantized group size");
    int64_t l2Cap = 524288;
    if (const MachineFact *l2 = p.services.facts.find("l2_bytes"))
      if (auto iv = l2->value.getAsInteger())
        l2Cap = *iv;
    double tileBytes =
        bm * bk * geom.bytesA + bk * bn * geom.bytesB + bm * bn * geom.bytesC;
    if (tileBytes > 0.90 * double(l2Cap))
      return llvm::createStringError("tile-blocking exceeds L2 cache capacity");
    return llvm::Error::success();
  };

  unit.families.push_back(
      {FamilyBinding{std::move(fam), "cpu@formed", "cpu@decided"},
       COMPILERINFRA_SOURCE});

  Strategy strat;
  strat.name = "enumerate-tile-blockings";
  strat.family = familyId;
  strat.enumerate = [](Operation *op, const TargetProfile &, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    Builder b(op->getContext());
    auto geom = tc::analyzeCohortGeometry(op);
    std::vector<StructuralCandidate> out;

    auto push = [&](int64_t bm, int64_t bn, int64_t bk, StringRef topo) {
      std::string cid = "tile_" + std::to_string(bm) + "x" +
                        std::to_string(bn) + "x" + std::to_string(bk);
      out.push_back(StructuralCandidate{
          cid, topo.str(), b.getDenseI64ArrayAttr({bm, bn, bk}), {}, {}});
    };

    if (!geom.hasContraction || geom.m <= 1) {
      int64_t bkBase = geom.isQuantized ? std::max<int64_t>(32, geom.groupK) : 64;
      push(1, 32, bkBase, "decode-strip-small");
      push(1, 64, std::max<int64_t>(bkBase, 128), "decode-strip-l1");
      push(1, 128, std::max<int64_t>(bkBase, 256), "decode-strip-wide");
      return out;
    }

    push(16, 32, 64, "l1-compact");
    push(32, 64, 64, "l1-32k-balanced");
    push(32, 64, 128, "l1-64k-balanced");
    push(64, 128, 256, "l2-wide-macro");
    return out;
  };
  unit.strategies.push_back({std::move(strat), COMPILERINFRA_SOURCE});

  Realizer real;
  real.name = "apply-tile-blocking";
  real.family = familyId;
  real.apply = [](Operation *op, Attribute attr, const TargetProfile &,
                  RewriterBase &) -> llvm::Error {
    if (!isa<tc::CohortOp>(op) || !isa<DenseI64ArrayAttr>(attr))
      return llvm::createStringError("expected CohortOp and tile-blocking attr");
    op->setAttr(cab::kTileBlockingAttr, attr);
    op->removeAttr(cab::kPendingTileBlockingAttr);
    return llvm::Error::success();
  };
  unit.realizers.push_back({std::move(real), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
