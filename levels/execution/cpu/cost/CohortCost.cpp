#include "compilerinfra/Assembly.h"
#include "compilerinfra/Cost.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <algorithm>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tc = tilelang_weft::cpu;

void registerCohortCost(Unit &unit) {
  CostModel model;
  model.name = "cohort-partition-cost";
  model.family = unit.qualify("work-partition");
  model.version = "1.0";
  model.estimate = [](Operation *op, const StructuralCandidate &cand,
                      CostContext &ctx) -> llvm::Expected<CostEstimate> {
    CostEstimate est;
    est.scope = "cohort";
    auto ia = dyn_cast<IntegerAttr>(cand.value);
    int64_t grain = ia ? std::max<int64_t>(1, ia.getInt()) : 1;

    const auto *cm = ctx.target.services.get<tc::CpuMachine>();
    int64_t workers = cm ? std::max<int64_t>(1, cm->desc.workers) : 1;

    double launchNs = 0.0;
    double syncNs = 0.0;
    if (const MachineFact *lf = ctx.fact("launch", "ns"))
      if (auto v = lf->value.getAsNumber())
        launchNs = *v;
    if (workers > 1) {
      if (const MachineFact *sf = ctx.fact("sync", "ns"))
        if (auto v = sf->value.getAsNumber())
          syncNs = *v / static_cast<double>(grain);
    }

    double bodyNs = 100.0;
    tc::ContractOp innerContract;
    op->walk([&](tc::ContractOp c) {
      if (!innerContract)
        innerContract = c;
    });
    if (innerContract) {
      auto uEst = ctx.local("exits/weft::weft-simd-fma");
      if (uEst && uEst->timeNs)
        bodyNs = *uEst->timeNs;
      else if (!uEst)
        llvm::consumeError(uEst.takeError());
    }

    double totalNs = launchNs + syncNs + bodyNs / static_cast<double>(workers);
    est.terms["launch"] = Quantity{launchNs, "ns"};
    est.terms["sync"] = Quantity{syncNs, "ns"};
    est.terms["body"] = Quantity{bodyNs / static_cast<double>(workers), "ns"};
    if (launchNs > 0.0) {
      est.timeNs = totalNs;
      est.bottleneck = syncNs > bodyNs ? "sync" : "compute";
    } else {
      est.bottleneck = "uncalibrated";
    }
    return est;
  };
  unit.costModels.push_back({std::move(model), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
