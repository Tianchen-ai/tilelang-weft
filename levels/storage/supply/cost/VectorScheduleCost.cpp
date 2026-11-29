#include "compilerinfra/Assembly.h"
#include "compilerinfra/Cost.h"
#include "../analysis/SupplyGeometry.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"
#include <algorithm>
#include <cmath>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace ts = tilelang_weft::supply;

void registerSupplyVectorScheduleCost(Unit &unit) {
  CostModel model;
  model.name = "vector-schedule-cost";
  model.family = unit.qualify("vector-schedule");
  model.version = "2.0";
  model.estimate = [](Operation *op, const StructuralCandidate &,
                      CostContext &ctx) -> llvm::Expected<CostEstimate> {
    // Delegate ISA vector/gather/LUT latency to exit local_estimator
    // "exits/weft::vector-schedule-cost".
    auto loopEst = ctx.local("exits/weft::vector-schedule-cost");
    if (!loopEst)
      return loopEst.takeError();
    if (!loopEst->timeNs)
      return llvm::createStringError(
          "exits/weft::vector-schedule-cost returned empty timeNs");

    auto geom = ts::analyzeSupplyGeometry(op);
    double outerRows = std::max<double>(1.0, double(geom.m) *
                                                 (geom.hasContraction ? double(geom.n) / std::max<int64_t>(1, geom.bn) : 1.0));
    double totalNs = outerRows * (*loopEst->timeNs);

    CostEstimate est;
    est.scope = "vector_schedule_program";
    est.timeNs = totalNs;
    est.bottleneck = loopEst->bottleneck;
    est.terms["inner_loop_ns"] = {*loopEst->timeNs, "ns"};
    est.terms["outer_invocations"] = {outerRows, "1"};
    for (const auto &[k, q] : loopEst->terms)
      est.terms[k] = q;
    est.rows["0"] = RowPrediction{est.terms, est.timeNs};
    return est;
  };
  unit.costModels.push_back({std::move(model), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
