#include "compilerinfra/Assembly.h"
#include "compilerinfra/Cost.h"
#include "../analysis/CohortGeometry.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/CostFacts.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <algorithm>
#include <cmath>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tc = tilelang_weft::cpu;
namespace tab = tilelang_weft::abi::tile;

void registerTileBlockingCost(Unit &unit) {
  CostModel model;
  model.name = "tile-blocking-cost";
  model.family = unit.qualify("tile-blocking");
  model.version = "2.0";
  model.estimate = [](Operation *op, const StructuralCandidate &cand,
                      CostContext &ctx) -> llvm::Expected<CostEstimate> {
    auto arr = dyn_cast_or_null<DenseI64ArrayAttr>(cand.value);
    if (!arr || arr.size() != 3)
      return llvm::createStringError("invalid tile-blocking candidate");
    const double BM = std::max<int64_t>(1, arr[0]);
    const double BN = std::max<int64_t>(1, arr[1]);
    const double BK = std::max<int64_t>(1, arr[2]);

    auto vlenBits = tab::requireFact(ctx, "vlen_bits", "1");
    auto vecRegs = tab::requireFact(ctx, "vector_registers", "1");
    auto l1Bytes = tab::requireFact(ctx, "l1d_bytes", "B");
    auto l2Bytes = tab::requireFact(ctx, "l2_bytes", "B");
    auto bwL1 = tab::requireFact(ctx, "read_1_private_bw", "B/ns");
    auto bwL2 = tab::requireFact(ctx, "read_1_mid_bw", "B/ns");
    auto bwDram = tab::requireFact(ctx, "read_1_shared_bw", "B/ns");
    auto bwWriteL1 = tab::requireFact(ctx, "write_1_private_bw", "B/ns");
    auto bwWriteDram = tab::requireFact(ctx, "write_1_shared_bw", "B/ns");
    auto f32Rate = tab::requireFact(ctx, "f32_fma_ops_per_ns", "ops/ns");

    for (const auto *chk : {&vlenBits, &vecRegs, &l1Bytes, &l2Bytes, &bwL1,
                            &bwL2, &bwDram, &bwWriteL1, &bwWriteDram, &f32Rate}) {
      if (!*chk)
        return llvm::createStringError("missing calibrated tile-blocking fact");
    }

    auto geom = tc::analyzeCohortGeometry(op);
    const double M = std::max<double>(1.0, geom.m);
    const double N = std::max<double>(1.0, geom.n);
    const double K = std::max<double>(1.0, geom.k);
    const double effBM = std::min(M, BM);
    const double effBN = std::min(N, BN);
    const double effBK = std::min(K, BK);

    // 1. Register micro-tile (MR, NR) bounded by 0.5 * vector_registers
    const double vl = std::max(1.0, std::floor((*vlenBits / 8.0) / geom.bytesC));
    const double nrVecs = std::min(4.0, std::max(1.0, std::ceil(effBN / vl)));
    const double mr = std::min(
        effBM, std::max(1.0, std::floor((0.5 * (*vecRegs)) / nrVecs)));
    const double nr = std::min(effBN, nrVecs * vl);

    // 2. L1/L2/DRAM inner streaming footprint
    const double fL1 =
        BM * BK * geom.bytesA + BK * BN * geom.bytesB + mr * nr * geom.bytesC;
    const double bwInner =
        (fL1 <= 0.80 * (*l1Bytes))
            ? *bwL1
            : ((fL1 <= 0.80 * (*l2Bytes)) ? *bwL2 : *bwDram);

    const double tilesM = std::ceil(M / effBM);
    const double tilesN = std::ceil(N / effBN);
    const double tilesK = std::ceil(K / effBK);

    const double innerBytes =
        tilesM * tilesN * tilesK *
        (effBM * effBK * geom.bytesA * std::ceil(effBN / nr) +
         effBK * effBN * geom.bytesB * std::ceil(effBM / mr));
    const double tInnerMem = innerBytes / bwInner;

    const double totalBytesAB = M * K * geom.bytesA + K * N * geom.bytesB;
    const double bwCold = (totalBytesAB <= *l2Bytes) ? *bwL2 : *bwDram;
    const double tCold = totalBytesAB / bwCold;

    // Outer macro-panel reuse across M/BM and N/BN
    const double macroReuseBytes =
        std::max(0.0, tilesN - 1.0) * M * K * geom.bytesA +
        std::max(0.0, tilesM - 1.0) * K * N * geom.bytesB;
    const double macroFootprint = effBM * K * geom.bytesA + K * effBN * geom.bytesB;
    const double bwMacro = (macroFootprint <= 0.80 * (*l2Bytes)) ? *bwL2 : *bwDram;
    const double tMacroReuse = macroReuseBytes / bwMacro;

    // K-split partial accumulator spill when accumulator tile exceeds register budget
    double tCSpill = 0.0;
    if (tilesK > 1.0 && (effBM * std::ceil(effBN / vl) > 0.5 * (*vecRegs))) {
      tCSpill = (tilesK - 1.0) * M * N * geom.bytesC *
                (1.0 / (*bwL1) + 1.0 / (*bwWriteL1));
    }
    // Penalize wasted padded lanes when BM/BN/BK vastly exceed M/N/K
    const double padWasteNs =
        ((BM * BN * BK - effBM * effBN * effBK) > 0.0
             ? 0.05 * (BM * BK * geom.bytesA + BK * BN * geom.bytesB) / bwInner
             : 0.0);

    const double tComp = (2.0 * M * N * K) / (*f32Rate);
    const double tEpilogue = (M * N * geom.bytesC) / (*bwWriteDram);
    const double tTotal = std::max(tComp, tInnerMem) +
                          0.35 * std::min(tComp, tInnerMem) + tCold +
                          tMacroReuse + tCSpill + tEpilogue + padWasteNs;

    CostEstimate est;
    est.scope = "cohort_tiles";
    est.timeNs = tTotal;
    est.bottleneck = (fL1 > 0.80 * (*l1Bytes)) ? "l1d_capacity_spill"
                     : (tInnerMem > tComp)     ? "l1_panel_bandwidth"
                                               : "fma_throughput";
    est.terms["compute_ns"] = {tComp, "ns"};
    est.terms["inner_panel_ns"] = {tInnerMem, "ns"};
    est.terms["cold_mem_ns"] = {tCold, "ns"};
    est.terms["macro_reuse_ns"] = {tMacroReuse + tCSpill + padWasteNs, "ns"};
    est.terms["epilogue_write_ns"] = {tEpilogue, "ns"};
    est.terms["l1_footprint_bytes"] = {fL1, "B"};
    est.rows["0"] = RowPrediction{est.terms, est.timeNs};
    return est;
  };
  unit.costModels.push_back({std::move(model), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
