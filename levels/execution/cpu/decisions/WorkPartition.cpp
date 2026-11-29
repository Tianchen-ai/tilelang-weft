#include "compilerinfra/Assembly.h"
#include "compilerinfra/Decision.h"
#include "../analysis/CohortGeometry.h"
#include "mlir/IR/Builders.h"
#include "llvm/Support/JSON.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <algorithm>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tc = tilelang_weft::cpu;
namespace cab = tilelang_weft::abi::cpu;

namespace {

DictionaryAttr makeWorkPartitionAttr(MLIRContext *ctx, int64_t threads,
                                     int64_t grain, StringRef axis,
                                     ArrayRef<int64_t> rowGrains) {
  Builder b(ctx);
  return b.getDictionaryAttr({
      b.getNamedAttr("threads", b.getI64IntegerAttr(threads)),
      b.getNamedAttr("grain", b.getI64IntegerAttr(grain)),
      b.getNamedAttr("axis", b.getStringAttr(axis)),
      b.getNamedAttr("row_grains", b.getDenseI64ArrayAttr(rowGrains)),
  });
}

bool unpackWorkPartitionAttr(Attribute attr, int64_t &threads, int64_t &grain,
                             StringRef &axis,
                             SmallVectorImpl<int64_t> &rowGrains) {
  auto dict = dyn_cast_or_null<DictionaryAttr>(attr);
  if (!dict)
    return false;
  auto t = dict.getAs<IntegerAttr>("threads");
  auto g = dict.getAs<IntegerAttr>("grain");
  auto a = dict.getAs<StringAttr>("axis");
  auto rg = dict.getAs<DenseI64ArrayAttr>("row_grains");
  if (!t || !g || !a)
    return false;
  threads = t.getInt();
  grain = g.getInt();
  axis = a.getValue();
  rowGrains.clear();
  if (rg)
    rowGrains.append(rg.asArrayRef().begin(), rg.asArrayRef().end());
  return true;
}

} // namespace

void registerWorkPartitionDecision(Unit &unit) {
  std::string familyId = unit.qualify("work-partition");

  DecisionFamily fam;
  fam.name = "work-partition";
  fam.applies = [](Operation *op) { return isa<tc::CohortOp>(op); };
  fam.read = [](Operation *op) -> Attribute {
    return op->getAttr(cab::kPendingWorkPartitionAttr);
  };
  fam.write = [](Operation *op, Attribute attr) -> llvm::Error {
    op->setAttr(cab::kPendingWorkPartitionAttr, attr);
    return llvm::Error::success();
  };
  fam.verify = [](Operation *, Attribute attr,
                  const TargetProfile &) -> llvm::Error {
    int64_t threads = 0, grain = 0;
    StringRef axis;
    SmallVector<int64_t, 4> rowGrains;
    if (!unpackWorkPartitionAttr(attr, threads, grain, axis, rowGrains))
      return llvm::createStringError(
          "work-partition requires DictionaryAttr {threads, grain, axis}");
    if (threads < 1 || threads > 256 || grain < 1 || grain > 1048576)
      return llvm::createStringError(
          "work-partition threads or grain out of legal bounds");
    if (axis != "outer_1d" && axis != "tile_2d" && axis != "segment")
      return llvm::createStringError("unsupported work-partition axis: " +
                                     axis.str());
    return llvm::Error::success();
  };
  fam.verifyCandidate = [](Operation *, const StructuralCandidate &cand,
                           const TargetProfile &p) -> llvm::Error {
    int64_t threads = 0, grain = 0;
    StringRef axis;
    SmallVector<int64_t, 4> rowGrains;
    if (!unpackWorkPartitionAttr(cand.value, threads, grain, axis, rowGrains))
      return llvm::createStringError("malformed work-partition candidate");
    const auto *cm = p.services.get<tc::CpuMachine>();
    int64_t maxCores = cm ? std::max<int64_t>(1, cm->desc.workers) : 1;
    if (const MachineFact *hc = p.services.facts.find("homogeneous_cores"))
      if (auto iv = hc->value.getAsInteger())
        maxCores = std::max<int64_t>(maxCores, *iv);
    if (threads < 1 || threads > maxCores)
      return llvm::createStringError(
          "candidate threads exceed target homogeneous_cores");
    return llvm::Error::success();
  };

  unit.families.push_back(
      {FamilyBinding{std::move(fam), "cpu@formed", "cpu@decided"},
       COMPILERINFRA_SOURCE});

  Strategy strat;
  strat.name = "enumerate-work-partitions";
  strat.family = familyId;
  strat.enumerate = [](Operation *op, const TargetProfile &p,
                       AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    auto cohort = dyn_cast<tc::CohortOp>(op);
    if (!cohort)
      return std::vector<StructuralCandidate>{};
    MLIRContext *ctx = op->getContext();
    auto geom = tc::analyzeCohortGeometry(cohort);
    int64_t W = std::max<int64_t>(1, geom.totalJobs);

    int64_t pMax = 1;
    if (const auto *cm = p.services.get<tc::CpuMachine>())
      pMax = std::max<int64_t>(1, cm->desc.workers);
    if (const MachineFact *hc = p.services.facts.find("homogeneous_cores"))
      if (auto iv = hc->value.getAsInteger())
        pMax = std::max<int64_t>(pMax, *iv);

    StringRef axis = cohort.getPidCount() >= 2
                         ? "tile_2d"
                         : (cohort.getPidCount() == 1 ? "outer_1d" : "segment");

    std::vector<StructuralCandidate> out;
    // 1. Single-core serial full-wave baseline (`P=1, G=W`)
    out.push_back(StructuralCandidate{
        "serial_full",
        "serial-1t",
        makeWorkPartitionAttr(ctx, 1, W, axis, {W}),
        {},
        {}});
    if (W > 1) {
      out.push_back(StructuralCandidate{
          "serial_g1",
          "serial-1t",
          makeWorkPartitionAttr(ctx, 1, 1, axis, {1}),
          {},
          {}});
    }

    if (pMax > 1 && W > 1) {
      if (pMax >= 4 && W >= pMax) {
        int64_t pHalf = pMax / 2;
        int64_t gHalf = std::max<int64_t>(1, std::min<int64_t>(4, W / pHalf));
        out.push_back(StructuralCandidate{
            "mt_half_p" + std::to_string(pHalf) + "_g" + std::to_string(gHalf),
            "omp-half-cohort",
            makeWorkPartitionAttr(ctx, pHalf, gHalf, axis, {gHalf}),
            {},
            {}});
      }
      out.push_back(StructuralCandidate{
          "mt_p" + std::to_string(pMax) + "_g1",
          "omp-static-fine",
          makeWorkPartitionAttr(ctx, pMax, 1, axis, {1}),
          {},
          {}});
      for (int64_t g : {int64_t(4), int64_t(8), int64_t(32)}) {
        if (g < W && g * 2 <= W) {
          out.push_back(StructuralCandidate{
              "mt_p" + std::to_string(pMax) + "_g" + std::to_string(g),
              "omp-static-chunked",
              makeWorkPartitionAttr(ctx, pMax, g, axis, {g}),
              {},
              {}});
        }
      }
      if (W >= 8) {
        out.push_back(StructuralCandidate{
            "mt_p" + std::to_string(pMax) + "_runtime_rows",
            "omp-runtime-grain",
            makeWorkPartitionAttr(ctx, pMax, 4, axis, {1, 4}),
            {},
            {}});
      }
    }
    return out;
  };
  unit.strategies.push_back({std::move(strat), COMPILERINFRA_SOURCE});

  Realizer real;
  real.name = "apply-work-partition";
  real.family = familyId;
  real.apply = [](Operation *op, Attribute attr, const TargetProfile &,
                  RewriterBase &) -> llvm::Error {
    auto cohort = dyn_cast<tc::CohortOp>(op);
    int64_t threads = 1, grain = 1;
    StringRef axis;
    SmallVector<int64_t, 4> rowGrains;
    if (!cohort ||
        !unpackWorkPartitionAttr(attr, threads, grain, axis, rowGrains))
      return llvm::createStringError(
          "expected CohortOp and DictionaryAttr work-partition");

    Builder b(op->getContext());
    if (cohort.getCpuNumThreads() <= 0)
      cohort.setCpuNumThreadsAttr(b.getI64IntegerAttr(threads));
    cohort.setWorkGrainAttr(b.getI64IntegerAttr(grain));

    llvm::json::Array rows;
    if (rowGrains.size() <= 1) {
      rows.push_back(llvm::json::Object{
          {"row_id", "0"}, {"grain", grain}, {"threads", threads}});
    } else {
      for (int64_t rg : rowGrains) {
        rows.push_back(llvm::json::Object{{"row_id", "g" + std::to_string(rg)},
                                          {"grain", rg},
                                          {"threads", threads}});
      }
    }
    std::string rowsStr;
    llvm::raw_string_ostream os(rowsStr);
    os << llvm::json::Value(std::move(rows));
    cohort.setTuningRowsJsonAttr(b.getStringAttr(rowsStr));

    op->setAttr(cab::kWorkPartitionAttr, attr);
    op->removeAttr(cab::kPendingWorkPartitionAttr);
    return llvm::Error::success();
  };
  unit.realizers.push_back({std::move(real), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
