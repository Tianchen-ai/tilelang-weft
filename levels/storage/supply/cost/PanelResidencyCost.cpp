#include "compilerinfra/Assembly.h"
#include "compilerinfra/Cost.h"
#include "../analysis/SupplyGeometry.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/CostFacts.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"
#include <algorithm>
#include <cmath>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace ts = tilelang_weft::supply;
namespace tab = tilelang_weft::abi::tile;

void registerPanelResidencyCost(Unit &unit) {
  CostModel model;
  model.name = "panel-residency-cost";
  model.family = unit.qualify("panel-residency");
  model.version = "2.0";
  model.estimate = [](Operation *op, const StructuralCandidate &cand,
                      CostContext &ctx) -> llvm::Expected<CostEstimate> {
    auto sa = dyn_cast_or_null<StringAttr>(cand.value);
    if (!sa)
      return llvm::createStringError("invalid panel-residency candidate");
    StringRef mode = sa.getValue();

    auto f32Rate = tab::requireFact(ctx, "f32_fma_ops_per_ns", "ops/ns");
    auto aluRate = tab::requireFact(ctx, "alu_bitextract_ops_per_ns", "ops/ns");
    auto bwReadL1 = tab::requireFact(ctx, "read_1_private_bw", "B/ns");
    auto bwWriteL1 = tab::requireFact(ctx, "write_1_private_bw", "B/ns");
    auto bwReadL2 = tab::requireFact(ctx, "read_1_mid_bw", "B/ns");
    auto bwWriteL2 = tab::requireFact(ctx, "write_1_mid_bw", "B/ns");
    auto bwReadDram = tab::requireFact(ctx, "read_1_shared_bw", "B/ns");
    auto bwPack = tab::requireFact(ctx, "panel_pack_bw", "B/ns");

    for (const auto *chk : {&f32Rate, &aluRate, &bwReadL1, &bwWriteL1,
                            &bwReadL2, &bwWriteL2, &bwReadDram, &bwPack}) {
      if (!*chk)
        return llvm::createStringError("missing calibrated panel-residency fact");
    }

    auto geom = ts::analyzeSupplyGeometry(op);
    const double M = std::max<double>(1.0, geom.m);
    const double N = std::max<double>(1.0, geom.n);
    const double K = std::max<double>(1.0, geom.k);
    const double effBM = std::min(M, std::max<double>(1.0, geom.bm));
    const double effBN = std::min(N, std::max<double>(1.0, geom.bn));

    // Pure arithmetic reuse factors — ZERO shape hardcoding!
    const double rM = std::ceil(M / effBM);
    const double rN = std::ceil(N / effBN);

    const double cAct =
        geom.isQuantized
            ? ((6.0 * M * K) / (*f32Rate) + (4.0 * M * K) / (*bwReadL1) +
               (1.125 * M * K) / (*bwWriteL1))
            : 0.0;
    const double cUnpack =
        (geom.unpackOpsPerElem * N * K) / (*aluRate);
    const double bRaw = N * K * geom.rawWeightBytesPerElem;
    const double bPack = N * K * geom.unpackedWeightBytesPerElem;

    double actNs = 0.0, unpackNs = 0.0, weightReadNs = 0.0, packWriteNs = 0.0;
    if (mode == "streaming-direct") {
      actNs = rN * cAct;
      unpackNs = rM * cUnpack;
      weightReadNs =
          (bRaw / (*bwReadDram)) + (std::max(0.0, rM - 1.0) * bRaw / (*bwReadL2));
    } else if (mode == "hoist-act-q8") {
      actNs = cAct + (std::max(0.0, rN - 1.0) * 1.125 * M * K) / (*bwReadL1);
      unpackNs = rM * cUnpack;
      weightReadNs =
          (bRaw / (*bwReadDram)) + (std::max(0.0, rM - 1.0) * bRaw / (*bwReadL2));
    } else if (mode == "packed-l1-panel") {
      actNs = cAct;
      unpackNs = cUnpack;
      packWriteNs = (bPack / (*bwPack)) + (bPack / (*bwWriteL1));
      weightReadNs =
          (bRaw / (*bwReadDram)) + ((rM * bPack) / (*bwReadL1));
    } else {
      // packed-l2-panel
      actNs = cAct;
      unpackNs = cUnpack;
      packWriteNs = (bPack / (*bwPack)) + (bPack / (*bwWriteL2));
      weightReadNs =
          (bRaw / (*bwReadDram)) + ((rM * bPack) / (*bwReadL2));
    }

    const double totalNs = actNs + unpackNs + packWriteNs + weightReadNs;

    CostEstimate est;
    est.scope = "supply_residency";
    est.timeNs = totalNs;
    est.bottleneck = (packWriteNs > weightReadNs) ? "panel_packing_overhead"
                     : (unpackNs > weightReadNs)  ? "repeated_bit_unpack"
                                                  : "weight_supply_bandwidth";
    est.terms["act_prep_ns"] = {actNs, "ns"};
    est.terms["weight_unpack_ns"] = {unpackNs, "ns"};
    est.terms["panel_pack_ns"] = {packWriteNs, "ns"};
    est.terms["weight_supply_ns"] = {weightReadNs, "ns"};
    est.terms["row_tile_reuses"] = {rM, "1"};
    est.rows["0"] = RowPrediction{est.terms, est.timeNs};
    return est;
  };
  unit.costModels.push_back({std::move(model), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
