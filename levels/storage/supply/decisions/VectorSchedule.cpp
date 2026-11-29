#include "compilerinfra/Assembly.h"
#include "compilerinfra/Decision.h"
#include "../analysis/SupplyGeometry.h"
#include "mlir/IR/Builders.h"
#include "tilelang_weft/levels/storage/supply/abi/SupplyABI.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace ts = tilelang_weft::supply;
namespace sab = tilelang_weft::abi::supply;

namespace {

bool unpackVecSchedule(Attribute attr, int64_t &lmul, int64_t &unroll,
                       StringRef &lutMode, bool &outline) {
  auto dict = dyn_cast_or_null<DictionaryAttr>(attr);
  if (!dict)
    return false;
  auto l = dict.getAs<IntegerAttr>("lmul");
  auto u = dict.getAs<IntegerAttr>("unroll");
  auto m = dict.getAs<StringAttr>("lut_mode");
  auto o = dict.getAs<BoolAttr>("outline");
  if (!l || !u || !m || !o)
    return false;
  lmul = l.getInt();
  unroll = u.getInt();
  lutMode = m.getValue();
  outline = o.getValue();
  return true;
}

} // namespace

void registerSupplyVectorScheduleDecision(Unit &unit) {
  std::string familyId = unit.qualify("vector-schedule");

  DecisionFamily fam;
  fam.name = "vector-schedule";
  fam.applies = [](Operation *op) { return isa<ts::ProgramOp>(op); };
  fam.read = [](Operation *op) -> Attribute {
    return op->getAttr(sab::kPendingVectorScheduleAttr);
  };
  fam.write = [](Operation *op, Attribute attr) -> llvm::Error {
    op->setAttr(sab::kPendingVectorScheduleAttr, attr);
    return llvm::Error::success();
  };
  fam.verify = [](Operation *, Attribute attr,
                  const TargetProfile &) -> llvm::Error {
    int64_t lmul = 0, unroll = 0;
    StringRef lutMode;
    bool outline = false;
    if (!unpackVecSchedule(attr, lmul, unroll, lutMode, outline))
      return llvm::createStringError(
          "vector-schedule requires DictionaryAttr {lmul, unroll, lut_mode, outline}");
    if ((lmul != 1 && lmul != 2 && lmul != 4 && lmul != 8) ||
        (unroll != 1 && unroll != 2 && unroll != 4))
      return llvm::createStringError("invalid vector-schedule lmul or unroll");
    if (lutMode != "none" && lutMode != "vrgather" &&
        lutMode != "vrgather_chunked16" && lutMode != "word_load_packed")
      return llvm::createStringError("invalid vector-schedule lut_mode: " +
                                     lutMode.str());
    return llvm::Error::success();
  };
  fam.verifyCandidate = [](Operation *op, const StructuralCandidate &cand,
                           const TargetProfile &p) -> llvm::Error {
    int64_t lmul = 0, unroll = 0;
    StringRef lutMode;
    bool outline = false;
    if (!unpackVecSchedule(cand.value, lmul, unroll, lutMode, outline))
      return llvm::createStringError("malformed vector-schedule candidate");

    auto geom = ts::analyzeSupplyGeometry(op);
    int64_t vecRegs = 16;
    int64_t vlenBits = 256;
    if (const MachineFact *vr = p.services.facts.find("vector_registers"))
      if (auto iv = vr->value.getAsInteger())
        vecRegs = *iv;
    if (const MachineFact *vb = p.services.facts.find("vlen_bits"))
      if (auto iv = vb->value.getAsInteger())
        vlenBits = *iv;

    // 0. Target register-grouping (`LMUL`) bound (x86 has maxLmulEighths=8 -> LMUL=1)
    int64_t maxLmul8 = 64;
    if (const auto *cm = p.services.get<tilelang_weft::cpu::CpuMachine>())
      maxLmul8 = std::max<int64_t>(8, cm->desc.maxLmulEighths);
    if (lmul * 8 > maxLmul8)
      return llvm::createStringError(
          "candidate lmul (" + std::to_string(lmul) +
          ") exceeds target max_lmul_eighths (" + std::to_string(maxLmul8) + ")");

    // 1. Hard architectural vector-register file bound
    int64_t liveGroups = (geom.baseLiveVecGroups + 2 * (unroll - 1)) * lmul;
    if (liveGroups > vecRegs)
      return llvm::createStringError(
          "live vector groups (" + std::to_string(liveGroups) +
          ") exceed architectural vector_registers (" +
          std::to_string(vecRegs) + ")");

    // 2. Codebook / LUT mode legality against VLEN & LUT table size
    if (geom.lutEntries <= 0) {
      if (lutMode != "none")
        return llvm::createStringError(
            "non-LUT kernel requires lut_mode == 'none'");
    } else {
      if (lutMode == "none")
        return llvm::createStringError(
            "codebook/LUT kernel requires an active lookup realization");
      int64_t vlBytes = (vlenBits / 8) * lmul;
      if (lutMode == "vrgather" && geom.lutEntries > vlBytes) {
        return llvm::createStringError(
            "single-instruction vrgather capacity (" + std::to_string(vlBytes) +
            "B) < codebook entries (" + std::to_string(geom.lutEntries) + ")");
      }
      if (lutMode == "vrgather_chunked16" &&
          ((vlenBits / 8) < 16 || geom.lutEntries > 64)) {
        return llvm::createStringError(
            "vrgather_chunked16 requires VLEN >= 128 and <= 64-entry LUT");
      }
    }
    return llvm::Error::success();
  };

  unit.families.push_back(
      {FamilyBinding{std::move(fam), "supply@staged", "supply@allocated"},
       COMPILERINFRA_SOURCE});

  // Fallback node-level strategy (overridden in default.json by exit-aware
  // `exits/weft::weft-vector-enumerate`).
  Strategy fallback;
  fallback.name = "default-vector-enumerate";
  fallback.family = familyId;
  fallback.enumerate = [](Operation *op, const TargetProfile &,
                          AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    Builder b(op->getContext());
    auto geom = ts::analyzeSupplyGeometry(op);
    StringRef m = geom.lutEntries > 0 ? "word_load_packed" : "none";
    Attribute val = b.getDictionaryAttr({
        b.getNamedAttr("lmul", b.getI64IntegerAttr(1)),
        b.getNamedAttr("unroll", b.getI64IntegerAttr(1)),
        b.getNamedAttr("lut_mode", b.getStringAttr(m)),
        b.getNamedAttr("outline", b.getBoolAttr(false)),
    });
    return std::vector<StructuralCandidate>{
        {"vec_m1_u1_" + m.str(), "m1-scalar-unroll", val, {}, {}}};
  };
  unit.strategies.push_back({std::move(fallback), COMPILERINFRA_SOURCE});

  Realizer real;
  real.name = "apply-vector-schedule";
  real.family = familyId;
  real.apply = [](Operation *op, Attribute attr, const TargetProfile &,
                  RewriterBase &) -> llvm::Error {
    if (!isa<ts::ProgramOp>(op) || !isa<DictionaryAttr>(attr))
      return llvm::createStringError(
          "expected supply::ProgramOp and DictionaryAttr vector-schedule");
    op->setAttr(sab::kVectorScheduleAttr, attr);
    op->removeAttr(sab::kPendingVectorScheduleAttr);
    return llvm::Error::success();
  };
  unit.realizers.push_back({std::move(real), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
