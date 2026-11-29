#include "../ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <algorithm>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tw = tilelang_weft::weft;
namespace tc = tilelang_weft::cpu;

void registerWeftMicrokernelCost(Unit &unit) {
  CostModel model;
  model.name = "ukernel-throughput";
  model.family = "levels/execution/cpu::work-partition";
  model.version = "1.0";
  model.estimate = [](Operation *op, const StructuralCandidate &,
                      CostContext &ctx) -> llvm::Expected<CostEstimate> {
    CostEstimate est;
    est.scope = "operation";
    double flops = 64.0;
    double bytes = 128.0;
    RankedTensorType lhsTy, outTy;
    if (auto contract = dyn_cast_or_null<tw::TaskContractOp>(op)) {
      lhsTy = dyn_cast<RankedTensorType>(contract.getLhs().getType());
      outTy = dyn_cast<RankedTensorType>(contract.getRes().getType());
    } else if (auto cpuCon = dyn_cast_or_null<tc::ContractOp>(op)) {
      lhsTy = dyn_cast<RankedTensorType>(cpuCon.getLhs().getType());
      outTy = dyn_cast<RankedTensorType>(cpuCon.getRes().getType());
    } else if (op) {
      op->walk([&](tc::ContractOp c) {
        if (!lhsTy) {
          lhsTy = dyn_cast<RankedTensorType>(c.getLhs().getType());
          outTy = dyn_cast<RankedTensorType>(c.getRes().getType());
        }
      });
    }
    if (lhsTy && outTy && lhsTy.getRank() == 2 && outTy.getRank() == 2) {
      double m = std::max<int64_t>(1, outTy.getDimSize(0));
      double n = std::max<int64_t>(1, outTy.getDimSize(1));
      double k = std::max<int64_t>(1, lhsTy.getDimSize(1));
      flops = 2.0 * m * n * k;
      bytes = 4.0 * (m * k + k * n + m * n);
    }
    est.terms["flops"] = Quantity{flops, "FLOP"};
    est.terms["bytes"] = Quantity{bytes, "B"};

    const MachineFact *vecFact = ctx.fact("vector", "FLOP/ns");
    const MachineFact *bwFact = ctx.fact("read_1_private_bw", "B/ns");
    if (vecFact && bwFact && vecFact->value.getAsNumber() &&
        bwFact->value.getAsNumber()) {
      double vecRate = std::max(1e-6, *vecFact->value.getAsNumber());
      double bwRate = std::max(1e-6, *bwFact->value.getAsNumber());
      double compNs = flops / vecRate;
      double memNs = bytes / bwRate;
      est.terms["compute_time"] = Quantity{compNs, "ns"};
      est.terms["memory_time"] = Quantity{memNs, "ns"};
      est.timeNs = std::max(compNs, memNs);
      est.bottleneck = compNs >= memNs ? "compute" : "memory";
    } else {
      est.bottleneck = "uncalibrated";
    }
    return est;
  };
  unit.costModels.push_back({std::move(model), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
