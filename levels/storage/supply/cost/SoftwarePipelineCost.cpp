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

void registerSoftwarePipelineCost(Unit &unit) {
  CostModel model;
  model.name = "software-pipeline-cost";
  model.family = unit.qualify("software-pipeline");
  model.version = "2.0";
  model.estimate = [](Operation *op, const StructuralCandidate &cand,
                      CostContext &ctx) -> llvm::Expected<CostEstimate> {
    auto ia = dyn_cast_or_null<IntegerAttr>(cand.value);
    if (!ia)
      return llvm::createStringError("invalid software-pipeline candidate");
    const int64_t S = std::max<int64_t>(1, ia.getInt());

    auto f32Rate = tab::requireFact(ctx, "f32_fma_ops_per_ns", "ops/ns");
    auto aluRate = tab::requireFact(ctx, "alu_bitextract_ops_per_ns", "ops/ns");
    auto bwL1 = tab::requireFact(ctx, "read_1_private_bw", "B/ns");
    auto bwL2 = tab::requireFact(ctx, "read_1_mid_bw", "B/ns");

    for (const auto *chk : {&f32Rate, &aluRate, &bwL1, &bwL2}) {
      if (!*chk)
        return llvm::createStringError(
            "missing calibrated software-pipeline fact");
    }

    auto geom = ts::analyzeSupplyGeometry(op);
    const double kIters = std::max<double>(1.0, geom.kIters);
    const double effBM = std::min<double>(geom.m, geom.bm);
    const double effBN = std::min<double>(geom.n, geom.bn);
    const double effBK = std::min<double>(geom.k, geom.bk);

    const double compStepNs =
        (2.0 * effBM * effBN * effBK) / (*f32Rate) +
        (geom.unpackOpsPerElem * effBN * effBK) / (*aluRate);
    const double memStepNs = geom.stageBytes / ((*bwL1 + *bwL2) * 0.5);

    double warmupDrainNs = 0.0;
    double steadyLoopNs = 0.0;
    double ctrlNs = 0.0;
    if (S <= 1) {
      steadyLoopNs = kIters * (compStepNs + memStepNs);
    } else {
      const double ctrlPerStep = (4.0 * double(S)) / (*aluRate);
      const double steadyStep = std::max(compStepNs, memStepNs) +
                                (1.0 / double(S)) * std::min(compStepNs, memStepNs) +
                                ctrlPerStep;
      const double drainIters = double(S - 1);
      const double steadyIters = std::max(0.0, kIters - drainIters);
      warmupDrainNs = drainIters * (compStepNs + memStepNs);
      steadyLoopNs = steadyIters * steadyStep;
      ctrlNs = steadyIters * ctrlPerStep;
    }

    const double totalNs = warmupDrainNs + steadyLoopNs;

    CostEstimate est;
    est.scope = "pipeline_loop";
    est.timeNs = totalNs;
    est.bottleneck = (memStepNs > compStepNs) ? "memory_supply_overlap"
                                              : "compute_issue_overlap";
    est.terms["steady_state_ns"] = {steadyLoopNs, "ns"};
    est.terms["prologue_epilogue_ns"] = {warmupDrainNs, "ns"};
    est.terms["ring_rotation_ctrl_ns"] = {ctrlNs, "ns"};
    est.terms["stage_buffer_bytes"] = {double(S) * geom.stageBytes, "B"};
    est.rows["0"] = RowPrediction{est.terms, est.timeNs};
    return est;
  };
  unit.costModels.push_back({std::move(model), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
