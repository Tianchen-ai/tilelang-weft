#include "compilerinfra/Assembly.h"
#include "compilerinfra/Cost.h"
#include "../analysis/CohortGeometry.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/CostFacts.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <algorithm>
#include <cmath>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tc = tilelang_weft::cpu;
namespace cab = tilelang_weft::abi::cpu;

void registerContractionEngineCost(Unit &unit) {
  CostModel model;
  model.name = "contraction-engine-cost";
  model.family = unit.qualify("contraction-engine");
  model.version = "2.0";
  model.estimate = [](Operation *op, const StructuralCandidate &,
                      CostContext &ctx) -> llvm::Expected<CostEstimate> {
    // Delegate microkernel tile timing strictly to registered exit local_estimator
    // "exits/weft::ukernel-throughput" (never an ImplementationContract ID!).
    auto tileEst = ctx.local("exits/weft::ukernel-throughput");
    if (!tileEst)
      return tileEst.takeError();
    if (!tileEst->timeNs)
      return llvm::createStringError(
          "exits/weft::ukernel-throughput returned empty timeNs");

    auto geom = tc::analyzeCohortGeometry(op);
    double effBM = std::max<double>(1.0, std::min(geom.m, geom.bm));
    double effBN = std::max<double>(1.0, std::min(geom.n, geom.bn));
    double effBK = std::max<double>(1.0, std::min(geom.k, geom.bk));
    double totalTiles = std::ceil(double(geom.m) / effBM) *
                        std::ceil(double(geom.n) / effBN) *
                        std::ceil(double(geom.k) / effBK);

    int64_t workers = 1;
    Operation *scope = op;
    while (scope->getParentOp() && !isa<tc::CohortOp>(scope))
      scope = scope->getParentOp();
    if (auto wp =
            scope->getAttrOfType<DictionaryAttr>(cab::kWorkPartitionAttr)) {
      if (auto t = wp.getAs<IntegerAttr>("threads"))
        workers = std::max<int64_t>(1, t.getInt());
    }
    double pAct = std::min<double>(double(workers), std::max(1.0, totalTiles));
    double scaledTiles = totalTiles / pAct;
    double totalNs = scaledTiles * (*tileEst->timeNs);

    CostEstimate est;
    est.scope = "contraction_cohort";
    est.timeNs = totalNs;
    est.bottleneck = tileEst->bottleneck;
    est.terms["tile_ukernel_ns"] = {*tileEst->timeNs, "ns"};
    est.terms["tiles_per_worker"] = {scaledTiles, "1"};
    for (const auto &[k, q] : tileEst->terms)
      est.terms[k] = q;
    est.rows["0"] = RowPrediction{est.terms, est.timeNs};
    return est;
  };
  unit.costModels.push_back({std::move(model), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
