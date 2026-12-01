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

void registerWorkPartitionCost(Unit &unit) {
  CostModel model;
  model.name = "work-partition-cost";
  model.family = unit.qualify("work-partition");
  model.version = "2.0";
  model.estimate = [](Operation *op, const StructuralCandidate &cand,
                      CostContext &ctx) -> llvm::Expected<CostEstimate> {
    auto dict = dyn_cast_or_null<DictionaryAttr>(cand.value);
    if (!dict)
      return llvm::createStringError("invalid work-partition candidate value");
    int64_t P = std::max<int64_t>(1, dict.getAs<IntegerAttr>("threads").getInt());
    int64_t G = std::max<int64_t>(1, dict.getAs<IntegerAttr>("grain").getInt());

    auto pMaxFact = tab::requireFact(ctx, "homogeneous_cores", "1");
    auto l1Bytes = tab::requireFact(ctx, "l1d_bytes", "B");
    auto l2Bytes = tab::requireFact(ctx, "l2_bytes", "B");
    auto bwPriv = tab::requireFact(ctx, "read_1_private_bw", "B/ns");
    auto bwMid = tab::requireFact(ctx, "read_1_mid_bw", "B/ns");
    auto bwSh1 = tab::requireFact(ctx, "read_1_shared_bw", "B/ns");
    auto bwShMt = tab::requireFact(ctx, "read_mt_shared_bw", "B/ns");
    auto f32Rate = tab::requireFact(ctx, "f32_fma_ops_per_ns", "ops/ns");
    auto aluRate = tab::requireFact(ctx, "alu_bitextract_ops_per_ns", "ops/ns");
    auto dispNs = tab::requireFact(ctx, "barrier_dispatch_ns", "ns");
    auto barNs = tab::requireFact(ctx, "omp_barrier_ns", "ns");

    for (const auto *chk :
         {&pMaxFact, &l1Bytes, &l2Bytes, &bwPriv, &bwMid, &bwSh1, &bwShMt,
          &f32Rate, &aluRate, &dispNs, &barNs}) {
      if (!*chk)
        return llvm::createStringError("missing calibrated work-partition fact");
    }

    auto geom = tc::analyzeCohortGeometry(op);
    const int64_t W = std::max<int64_t>(1, geom.totalJobs);
    const double pMax = std::max(1.0, *pMaxFact);

    auto evalGrain = [&](int64_t grainVal) {
      int64_t gEff = std::max<int64_t>(1, grainVal);
      int64_t nTasks = (W + gEff - 1) / gEff;
      int64_t pAct = std::min<int64_t>(P, std::max<int64_t>(1, nTasks));
      int64_t nWaves = (nTasks + P - 1) / P;
      int64_t remAfterPrev = W - (nWaves - 1) * P * gEff;
      int64_t wCrit =
          (nWaves - 1) * gEff +
          std::min<int64_t>(gEff, std::max<int64_t>(1, remAfterPrev));

      double tSync =
          (P <= 1) ? 0.0 : (*dispNs + 0.05 * double(nWaves) * (*barNs));
      double bwShared = *bwSh1;
      if (pAct > 1 && pMax > 1.0) {
        double frac = std::min(1.0, double(pAct - 1) / (pMax - 1.0));
        bwShared = *bwSh1 + frac * (*bwShMt - *bwSh1);
        bwShared = std::max(1e-6, bwShared);
      }

      double privFootprint = double(gEff) * geom.privateBytesPerItem;
      double bwTier = (privFootprint <= 0.8 * (*l1Bytes))
                          ? *bwPriv
                          : ((privFootprint <= 0.8 * (*l2Bytes)) ? *bwMid
                                                                 : *bwSh1);
      double tCore = (double(wCrit) * geom.fmaOpsPerItem) / (*f32Rate) +
                     (double(wCrit) * geom.aluOpsPerItem) / (*aluRate) +
                     (double(wCrit) * geom.privateBytesPerItem) / bwTier;
      double totalSharedBytes = double(W) * geom.sharedBytesPerItem;
      double tDram = (totalSharedBytes > *l2Bytes)
                         ? (totalSharedBytes / bwShared)
                         : (totalSharedBytes / (*bwMid * double(pAct)));
      double tTotal =
          tSync + std::max(tCore, tDram) + 0.5 * std::min(tCore, tDram);

      std::map<std::string, Quantity> terms;
      terms["sync_overhead_ns"] = {tSync, "ns"};
      terms["core_crit_ns"] = {tCore, "ns"};
      terms["shared_mem_ns"] = {tDram, "ns"};
      terms["shared_bw_eff"] = {bwShared, "B/ns"};
      terms["active_workers"] = {double(pAct), "1"};
      terms["waves"] = {double(nWaves), "1"};
      return std::make_tuple(tTotal, tSync, tCore, tDram, std::move(terms));
    };

    auto [tTotal, tSync, tCore, tDram, baseTerms] = evalGrain(G);

    CostEstimate est;
    est.scope = "full_call";
    est.timeNs = tTotal;
    est.terms = baseTerms;
    est.bottleneck = (tSync > std::max(tCore, tDram))
                         ? "omp_barrier_dispatch"
                         : (tDram >= tCore ? "shared_memory_bw" : "core_compute");

    // ProvenInterval (`scope = "full_call"`, `comparison = "work_partition"`):
    // Prunes multi-thread candidates on tiny sub-barrier kernels!
    if (P == 1) {
      double upperSerial = (tCore + tDram) * 1.25 + 10.0;
      est.bounds.upper = TimeBound{
          upperSerial, "full_call", "work_partition",
          "serial 1T execution avoids OpenMP team dispatch barrier"};
      est.bounds.lower = TimeBound{
          std::max(tDram, (double(W) * geom.fmaOpsPerItem) / (*f32Rate)) * 0.5,
          "full_call", "work_partition", "roofline serial compute/memory floor"};
    } else {
      est.bounds.lower = TimeBound{
          *dispNs, "full_call", "work_partition",
          "OpenMP parallel fork-join barrier_dispatch_ns hardware floor"};
    }

    auto rgAttr = dict.getAs<DenseI64ArrayAttr>("row_grains");
    if (!rgAttr || rgAttr.size() <= 1) {
      est.rows["0"] = RowPrediction{est.terms, est.timeNs};
    } else {
      const double dispatchTableNs = 5.0;
      double bestRow = tTotal + dispatchTableNs;
      for (int64_t rg : rgAttr.asArrayRef()) {
        auto [rTime, _s, _c, _d, rTerms] = evalGrain(rg);
        rTerms["row_dispatch_ns"] = {dispatchTableNs, "ns"};
        double adj = rTime + dispatchTableNs;
        bestRow = std::min(bestRow, adj);
        est.rows["g" + std::to_string(rg)] = RowPrediction{rTerms, adj};
      }
      est.terms["row_dispatch_ns"] = {dispatchTableNs, "ns"};
      est.timeNs = bestRow;
    }

    return est;
  };
  unit.costModels.push_back({std::move(model), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
