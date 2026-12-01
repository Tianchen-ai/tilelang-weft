#include "compilerinfra/Assembly.h"
#include "compilerinfra/Decision.h"
#include "../analysis/CohortGeometry.h"
#include "mlir/IR/Builders.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <algorithm>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tl = tilelang_weft::tile;
namespace tc = tilelang_weft::cpu;
namespace cab = tilelang_weft::abi::cpu;

namespace {

bool isContractionOp(Operation *op) {
  return isa<tc::ContractOp, tc::DotOp, tl::MacGroupsOp>(op);
}

bool operandHas4BitWeights(Operation *op, const tc::CohortWorkloadGeometry &geom) {
  auto lSt = dyn_cast<ShapedType>(op->getOperand(0).getType());
  auto rSt = dyn_cast<ShapedType>(op->getOperand(1).getType());
  if (lSt && rSt &&
      (lSt.getElementType().isInteger(4) || rSt.getElementType().isInteger(4)))
    return true;
  if (geom.weightBits == 4)
    return true;
  // Also check IntegerRangeContext on rhs for [-8, 7] or [0, 15]
  Operation *scope = op;
  while (scope->getParentOp() &&
         !scope->hasTrait<OpTrait::IsIsolatedFromAbove>())
    scope = scope->getParentOp();
  IntegerRangeContext ranges(scope);
  if (ranges.valid()) {
    if (auto rr = ranges.query(op->getOperand(1))) {
      unsigned bw = rr->smin().getBitWidth();
      if (bw > 0 && bw <= 16) {
        int64_t lo = rr->smin().getSExtValue();
        int64_t hi = rr->smax().getSExtValue();
        if ((lo >= -8 && hi <= 7) || (lo >= 0 && hi <= 15))
          return true;
      }
    }
  }
  return false;
}

// Enforce exact SpacemiT IME1 / IME2 hardware fragment tile & signedness laws
// matching weft's `matchingFragment` + `supportsRISCVFragmentTile`:
// - SpacemiT IME1 (`spacemit-ime1-i8`):
//     activeM in {1, 4} (maxRowAtoms: 1 for M=1, 4 for M=4),
//     nFactor = 4 (maxColumnAtoms = 4), kFactor = 8, maxProductAtoms = 4;
//     signed i8 x signed i8 -> signed i32, K > 0 && K % 8 == 0.
// - SpacemiT IME2 (`spacemit-ime2-i8` / `spacemit-ime2-i4`):
//     activeM in {1, 4, 8} (maxRowAtoms: 1 for M in {1,4}, 4 for M=8),
//     nFactor = 8 (maxColumnAtoms = 4), maxProductAtoms = 4;
//     i8: kFactor = 16, signed i8 x signed i8 -> signed i32;
//     i4: kFactor = 32, {si4,ui4} x {si4,ui4} -> signed i32 (or si8 x {si8,ui8}
//         with proven 4-bit range synthesized into (si4, ui4) x ui4).
llvm::Error verifySpacemitImeContractionLegality(
    Operation *op, StringRef eng, const tc::CohortWorkloadGeometry &geom) {
  if (!isa<tc::ContractOp, tc::DotOp>(op)) {
    return llvm::createStringError(
        eng.str() + " requires 2D ContractOp or DotOp (not MacGroupsOp)");
  }
  auto lSt = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto rSt = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
  auto outSt = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!lSt || !rSt || !outSt || !lSt.hasStaticShape() || !rSt.hasStaticShape() ||
      !outSt.hasStaticShape() || lSt.getRank() != 2 || rSt.getRank() != 2 ||
      outSt.getRank() != 2) {
    return llvm::createStringError(
        eng.str() + " requires static rank-2 operands and accumulator");
  }
  if (!outSt.getElementType().isSignedInteger(32)) {
    return llvm::createStringError(
        eng.str() + " requires signed 32-bit integer accumulator");
  }

  auto lhsAxes = op->getAttrOfType<DenseI64ArrayAttr>("lhs_axes");
  auto rhsAxes = op->getAttrOfType<DenseI64ArrayAttr>("rhs_axes");
  auto outAxes = op->getAttrOfType<DenseI64ArrayAttr>("out_axes");
  auto overAxes = op->getAttrOfType<DenseI64ArrayAttr>("over");
  if (!lhsAxes || !rhsAxes || !outAxes || !overAxes || lhsAxes.size() != 2 ||
      rhsAxes.size() != 2 || outAxes.size() != 2 || overAxes.size() != 1) {
    return llvm::createStringError(
        eng.str() + " requires explicit 2D matrix axes and single K reduction axis");
  }

  int64_t mAxis = outAxes[0];
  int64_t nAxis = outAxes[1];
  int64_t kAxis = overAxes[0];
  if (mAxis == nAxis || kAxis == mAxis || kAxis == nAxis) {
    return llvm::createStringError(eng.str() + " requires distinct M, N, K axes");
  }

  auto findAxisExtent = [](RankedTensorType ty, DenseI64ArrayAttr axes,
                           int64_t targetAxis) -> int64_t {
    if (axes[0] == targetAxis)
      return ty.getDimSize(0);
    if (axes[1] == targetAxis)
      return ty.getDimSize(1);
    return -1;
  };

  int64_t M = findAxisExtent(lSt, lhsAxes, mAxis);
  int64_t KLhs = findAxisExtent(lSt, lhsAxes, kAxis);
  int64_t N = findAxisExtent(rSt, rhsAxes, nAxis);
  int64_t KRhs = findAxisExtent(rSt, rhsAxes, kAxis);
  if (M <= 0 || N <= 0 || KLhs <= 0 || KLhs != KRhs ||
      outSt.getDimSize(0) != M || outSt.getDimSize(1) != N) {
    return llvm::createStringError(
        eng.str() + " operand/result extents do not form a valid MxNxK tile");
  }
  int64_t K = KLhs;
  Type lElem = lSt.getElementType();
  Type rElem = rSt.getElementType();

  if (eng == "spacemit-ime1-i8") {
    if (!lElem.isSignedInteger(8) || !rElem.isSignedInteger(8)) {
      return llvm::createStringError(
          "spacemit-ime1-i8 requires signed i8 x signed i8 operands");
    }
    if (K % 8 != 0) {
      return llvm::createStringError(
          "spacemit-ime1-i8 requires tile K divisible by 8");
    }
    if (N % 4 != 0 || (N / 4) > 4) {
      return llvm::createStringError(
          "spacemit-ime1-i8 requires tile N in {4, 8, 12, 16}");
    }
    int64_t cols = N / 4;
    bool m1Legal = (M == 1) && (1 * cols <= 4);
    bool m4Legal = (M % 4 == 0) && ((M / 4) <= 4) && (((M / 4) * cols) <= 4);
    if (!m1Legal && !m4Legal) {
      return llvm::createStringError(
          "spacemit-ime1-i8 tile (M, N) exceeds 4-atom fragment register budget");
    }
    return llvm::Error::success();
  }

  // SpacemiT IME2 (`spacemit-ime2-i8` and `spacemit-ime2-i4`)
  if (N % 8 != 0 || (N / 8) > 4) {
    return llvm::createStringError(
        eng.str() + " requires tile N in {8, 16, 24, 32}");
  }
  int64_t cols = N / 8;
  bool m1Or4Legal = (M == 1 || M == 4) && (1 * cols <= 4);
  bool m8Legal = (M % 8 == 0) && ((M / 8) <= 4) && (((M / 8) * cols) <= 4);
  if (!m1Or4Legal && !m8Legal) {
    return llvm::createStringError(
        eng.str() + " tile (M, N) exceeds 4-atom IME2 fragment budget");
  }

  if (eng == "spacemit-ime2-i8") {
    if (!lElem.isSignedInteger(8) || !rElem.isSignedInteger(8)) {
      return llvm::createStringError(
          "spacemit-ime2-i8 requires signed i8 x signed i8 operands");
    }
    if (K % 16 != 0) {
      return llvm::createStringError(
          "spacemit-ime2-i8 requires tile K divisible by 16");
    }
    return llvm::Error::success();
  }

  // `spacemit-ime2-i4`
  if (K % 32 != 0) {
    return llvm::createStringError(
        "spacemit-ime2-i4 requires tile K divisible by 32");
  }
  bool native4Bit = lElem.isInteger(4) && rElem.isInteger(4) &&
                    !lElem.isSignlessInteger() && !rElem.isSignlessInteger();
  bool synthFrom8Bit = lElem.isSignedInteger(8) && rElem.isInteger(8) &&
                       !rElem.isSignlessInteger() &&
                       operandHas4BitWeights(op, geom);
  if (!native4Bit && !synthFrom8Bit) {
    return llvm::createStringError(
        "spacemit-ime2-i4 requires 4-bit operands or signed i8 activations with proven 4-bit weights");
  }
  if (!native4Bit && N > 16) {
    return llvm::createStringError(
        "spacemit-ime2-i4 8-bit nibble-split synthesis requires tile N <= 16 to fit RVV register budget");
  }
  return llvm::Error::success();
}

bool isValidEngineName(StringRef eng) {
  return eng == "simd-f32-fma" || eng == "onednn-brgemm-f32" ||
         eng == "rvv-f16-fma" || eng == "bf16-widen-fma" ||
         eng == "rvv-zvfbfwma" || eng == "rvv-i8-widening" ||
         eng == "rvv-i16-narrow-acc" || eng == "spacemit-ime1-i8" ||
         eng == "spacemit-ime2-i8" || eng == "spacemit-ime2-i4" ||
         eng == "x86-avx-vnni";
}

// Synthesize exact i8 -> (si4 high, ui4 low) nibble decomposition + zero-point
// compensation on tc::ContractOp / tc::DotOp when spacemit-ime2-i4 is chosen
// on 8-bit unpacked 4-bit weights. Uses `tl::CastOp` (`"cast"` ->
// `weft_kernel.cast` for integer truncation and `"widen"` ->
// `weft_kernel.widen` for integer sign/zero extension).
llvm::Error synthesizeIme2I4NibbleSplitIfNeeded(Operation *op,
                                                RewriterBase &rewriter) {
  auto lSt = dyn_cast<RankedTensorType>(op->getOperand(0).getType());
  auto rSt = dyn_cast<RankedTensorType>(op->getOperand(1).getType());
  auto outSt = dyn_cast<RankedTensorType>(op->getResult(0).getType());
  if (!lSt || !rSt || !outSt)
    return llvm::Error::success();
  // If operands are already 4-bit (e.g. IME2Weight4AffineRows), keep directly.
  if (lSt.getElementType().isInteger(4) || rSt.getElementType().isInteger(4))
    return llvm::Error::success();
  if (!lSt.getElementType().isSignedInteger(8) || !rSt.getElementType().isInteger(8))
    return llvm::Error::success();
  if (lSt.getRank() != 2 || rSt.getRank() != 2 || outSt.getRank() != 2)
    return llvm::Error::success();

  // Check rhs range (`[-8, 7]` centered vs `[0, 15]` unsigned 4-bit)
  int64_t zp = 0;
  Operation *scope = op;
  while (scope->getParentOp() &&
         !scope->hasTrait<OpTrait::IsIsolatedFromAbove>())
    scope = scope->getParentOp();
  IntegerRangeContext ranges(scope);
  if (ranges.valid()) {
    if (auto rr = ranges.query(op->getOperand(1))) {
      int64_t lo = rr->smin().getSExtValue();
      int64_t hi = rr->smax().getSExtValue();
      if (lo >= 0 && hi <= 15)
        zp = 0;
      else if (lo >= -8 && hi <= 7)
        zp = 8;
      else
        return llvm::Error::success();
    } else {
      return llvm::Error::success();
    }
  } else {
    return llvm::Error::success();
  }

  Location loc = op->getLoc();
  MLIRContext *ctx = op->getContext();
  auto si4Ty = IntegerType::get(ctx, 4, IntegerType::Signed);
  auto ui4Ty = IntegerType::get(ctx, 4, IntegerType::Unsigned);
  auto si8Ty = IntegerType::get(ctx, 8, IntegerType::Signed);
  auto si16Ty = IntegerType::get(ctx, 16, IntegerType::Signed);
  auto si32Ty = IntegerType::get(ctx, 32, IntegerType::Signed);

  auto lhsAxes = op->getAttrOfType<DenseI64ArrayAttr>("lhs_axes");
  auto rhsAxes = op->getAttrOfType<DenseI64ArrayAttr>("rhs_axes");
  auto outAxes = op->getAttrOfType<DenseI64ArrayAttr>("out_axes");
  auto overAxes = op->getAttrOfType<DenseI64ArrayAttr>("over");
  auto emptyAxes = rewriter.getDenseI64ArrayAttr({});

  Value act = op->getOperand(0);
  Value wgt = op->getOperand(1);

  // 1. Decompose `act` (`si8`) -> `high = si4(act >> 4)` and `low = ui4(act & 15)`
  Value four8 = rewriter.create<tl::ConstOp>(loc, si8Ty, rewriter.getStringAttr("4"));
  Value mask15 = rewriter.create<tl::ConstOp>(loc, si8Ty, rewriter.getStringAttr("15"));
  Value actShr = rewriter.create<tl::BinaryOp>(
      loc, lSt, act, four8, rewriter.getStringAttr("shr"), lhsAxes, emptyAxes,
      lhsAxes);
  Value actLow8 = rewriter.create<tl::BinaryOp>(
      loc, lSt, act, mask15, rewriter.getStringAttr("and"), lhsAxes, emptyAxes,
      lhsAxes);
  auto lhsSi4Ty = RankedTensorType::get(lSt.getShape(), si4Ty);
  auto lhsUi4Ty = RankedTensorType::get(lSt.getShape(), ui4Ty);
  Value actHigh = rewriter.create<tl::CastOp>(
      loc, lhsSi4Ty, actShr, rewriter.getStringAttr("cast"), lhsAxes);
  Value actLow = rewriter.create<tl::CastOp>(
      loc, lhsUi4Ty, actLow8, rewriter.getStringAttr("cast"), lhsAxes);

  // 2. Shift weight by +zp if signed [-8, 7] -> ui4 [0, 15]
  Value wShifted = wgt;
  if (zp != 0) {
    auto rhs16Ty = RankedTensorType::get(rSt.getShape(), si16Ty);
    Value w16 = rewriter.create<tl::CastOp>(
        loc, rhs16Ty, wgt, rewriter.getStringAttr("widen"), rhsAxes);
    Value zp16 = rewriter.create<tl::ConstOp>(
        loc, si16Ty, rewriter.getStringAttr(std::to_string(zp)));
    wShifted = rewriter.create<tl::BinaryOp>(
        loc, rhs16Ty, w16, zp16, rewriter.getStringAttr("add"), rhsAxes,
        emptyAxes, rhsAxes);
  }
  auto rhsUi4Ty = RankedTensorType::get(rSt.getShape(), ui4Ty);
  Value wUi4 = rewriter.create<tl::CastOp>(
      loc, rhsUi4Ty, wShifted, rewriter.getStringAttr("cast"), rhsAxes);

  // Node-level contraction synthesis helper
  bool isDot = isa<tc::DotOp>(op);
  StringAttr engStr = rewriter.getStringAttr("spacemit-ime2-i4");
  BoolAttr ftzAttr = rewriter.getBoolAttr(false);

  auto emit4Bit = [&](Value aVal) -> Value {
    Operation *cOp = nullptr;
    if (isDot) {
      cOp = rewriter.create<tc::DotOp>(
          loc, outSt, aVal, wUi4, lhsAxes, rhsAxes, outAxes, overAxes,
          rewriter.getStringAttr("si32"), rewriter.getStringAttr("matrix"),
          ftzAttr);
    } else {
      cOp = rewriter.create<tc::ContractOp>(
          loc, outSt, aVal, wUi4, lhsAxes, rhsAxes, outAxes, overAxes,
          rewriter.getStringAttr("si32"), rewriter.getStringAttr("matrix"),
          ftzAttr);
    }
    cOp->setAttr(cab::kContractionEngineAttr, engStr);
    if (auto sem = op->getAttr("ci.semantics"))
      cOp->setAttr("ci.semantics", sem);
    return cOp->getResult(0);
  };

  Value hiProd = emit4Bit(actHigh);
  Value loProd = emit4Bit(actLow);
  Value c16 = rewriter.create<tl::ConstOp>(loc, si32Ty, rewriter.getStringAttr("16"));
  Value hiScaled = rewriter.create<tl::BinaryOp>(
      loc, outSt, hiProd, c16, rewriter.getStringAttr("mul"), outAxes,
      emptyAxes, outAxes);
  Value combined = rewriter.create<tl::BinaryOp>(
      loc, outSt, hiScaled, loProd, rewriter.getStringAttr("add"), outAxes,
      outAxes, outAxes);

  if (zp != 0) {
    auto act32Ty = RankedTensorType::get(lSt.getShape(), si32Ty);
    Value act32 = rewriter.create<tl::CastOp>(
        loc, act32Ty, act, rewriter.getStringAttr("widen"), lhsAxes);
    int64_t redDim =
        (lhsAxes.size() == 2 && overAxes.size() == 1 && lhsAxes[0] == overAxes[0])
            ? 0
            : 1;
    int64_t mDim = 1 - redDim;
    auto rowSumTy = RankedTensorType::get({lSt.getDimSize(mDim)}, si32Ty);
    DenseI64ArrayAttr rowAxes =
        rewriter.getDenseI64ArrayAttr({lhsAxes.asArrayRef()[mDim]});
    Value rowSum = rewriter.create<tl::ReduceOp>(
        loc, rowSumTy, act32, rewriter.getStringAttr("add"),
        rewriter.getI64IntegerAttr(redDim), lhsAxes, rowAxes);
    Value zp32 = rewriter.create<tl::ConstOp>(
        loc, si32Ty, rewriter.getStringAttr(std::to_string(zp)));
    Value corr = rewriter.create<tl::BinaryOp>(
        loc, rowSumTy, rowSum, zp32, rewriter.getStringAttr("mul"), rowAxes,
        emptyAxes, rowAxes);
    combined = rewriter.create<tl::BinaryOp>(
        loc, outSt, combined, corr, rewriter.getStringAttr("sub"), outAxes,
        rowAxes, outAxes);
  }

  rewriter.replaceOp(op, combined);
  return llvm::Error::success();
}

} // namespace

void registerContractionEngineDecision(Unit &unit) {
  std::string familyId = unit.qualify("contraction-engine");

  DecisionFamily fam;
  fam.name = "contraction-engine";
  fam.applies = isContractionOp;
  fam.read = [](Operation *op) -> Attribute {
    return op->getAttr(cab::kPendingContractionEngineAttr);
  };
  fam.write = [](Operation *op, Attribute attr) -> llvm::Error {
    op->setAttr(cab::kPendingContractionEngineAttr, attr);
    return llvm::Error::success();
  };
  fam.verify = [](Operation *op, Attribute attr,
                  const TargetProfile &) -> llvm::Error {
    if (!isContractionOp(op))
      return llvm::createStringError("unexpected op for contraction-engine");
    auto sa = dyn_cast_or_null<StringAttr>(attr);
    if (!sa || !isValidEngineName(sa.getValue()))
      return llvm::createStringError("invalid contraction-engine attribute");
    return llvm::Error::success();
  };
  fam.verifyCandidate = [](Operation *op, const StructuralCandidate &cand,
                           const TargetProfile &p) -> llvm::Error {
    auto sa = dyn_cast_or_null<StringAttr>(cand.value);
    if (!sa)
      return llvm::createStringError("expected StringAttr contraction-engine");
    StringRef eng = sa.getValue();
    auto geom = tc::analyzeCohortGeometry(op);

    auto lSt = dyn_cast<ShapedType>(op->getOperand(0).getType());
    Type lElem = lSt ? lSt.getElementType() : Type{};

    // Respect explicit author `engine="vector"` constraint on ContractOp / DotOp
    StringRef reqMode = "auto";
    if (auto c = dyn_cast<tc::ContractOp>(op))
      reqMode = c.getEngine();
    else if (auto d = dyn_cast<tc::DotOp>(op))
      reqMode = d.getEngine();
    if (reqMode == "vector" &&
        (eng == "spacemit-ime1-i8" || eng == "spacemit-ime2-i8" ||
         eng == "spacemit-ime2-i4" || eng == "onednn-brgemm-f32")) {
      return llvm::createStringError(
          "author requested engine='vector', pruning matrix engine " +
          eng.str());
    }

    if (eng == "rvv-zvfbfwma") {
      if (!lElem.isBF16() || !p.features.count(std::string(cab::kFeatZvfbfwma)))
        return llvm::createStringError(
            "rvv-zvfbfwma requires bf16 operands and target zvfbfwma");
    } else if (eng == "bf16-widen-fma") {
      if (!lElem.isBF16())
        return llvm::createStringError("bf16-widen-fma requires bf16 operands");
    } else if (eng == "rvv-f16-fma") {
      if (!lElem.isF16())
        return llvm::createStringError("rvv-f16-fma requires f16 operands");
    } else if (eng == "onednn-brgemm-f32") {
      if (!isa<tc::ContractOp>(op) || !lElem.isF32() ||
          !p.features.count(std::string(cab::kFeatBrgemmF32)))
        return llvm::createStringError(
            "onednn-brgemm-f32 requires f32 ContractOp and weft_brgemm_f32");
    } else if (eng == "spacemit-ime1-i8") {
      if (!isa<IntegerType>(lElem) ||
          !p.features.count(std::string(cab::kFeatIme1)))
        return llvm::createStringError(
            "spacemit-ime1-i8 requires integer operands and spacemit-ime1 on cores [0..3]");
      if (auto err = verifySpacemitImeContractionLegality(op, eng, geom))
        return err;
    } else if (eng == "spacemit-ime2-i8") {
      if (!isa<IntegerType>(lElem) ||
          !p.features.count(std::string(cab::kFeatIme2)))
        return llvm::createStringError(
            "spacemit-ime2-i8 requires integer operands and spacemit-ime2");
      if (auto err = verifySpacemitImeContractionLegality(op, eng, geom))
        return err;
    } else if (eng == "spacemit-ime2-i4") {
      if (!isa<IntegerType>(lElem) ||
          !p.features.count(std::string(cab::kFeatIme2)))
        return llvm::createStringError(
            "spacemit-ime2-i4 requires 4-bit weights and spacemit-ime2");
      if (auto err = verifySpacemitImeContractionLegality(op, eng, geom))
        return err;
    } else if (eng == "x86-avx-vnni") {
      if (!isa<IntegerType>(lElem) ||
          !p.features.count(std::string(cab::kFeatAvxVnni)))
        return llvm::createStringError(
            "x86-avx-vnni requires integer operands and avx_vnni");
    } else if (eng == "rvv-i16-narrow-acc") {
      if (!isa<IntegerType>(lElem))
        return llvm::createStringError(
            "rvv-i16-narrow-acc requires integer operands");
      if (!tc::proveNarrowI16SubblockSafe(op, geom.groupK, geom.weightBits))
        return llvm::createStringError(
            "IntegerRangeContext could not prove i16 sub-block non-overflow [-32768, 32767]");
    } else if (eng == "rvv-i8-widening") {
      if (!isa<IntegerType>(lElem))
        return llvm::createStringError(
            "rvv-i8-widening requires integer operands");
    }
    return llvm::Error::success();
  };

  unit.families.push_back(
      {FamilyBinding{std::move(fam), "cpu@decided", "cpu@tasked"},
       COMPILERINFRA_SOURCE});

  Strategy strat;
  strat.name = "enumerate-contraction-engines";
  strat.family = familyId;
  strat.enumerate = [](Operation *op, const TargetProfile &, AnalysisManager &)
      -> llvm::Expected<std::vector<StructuralCandidate>> {
    if (!isContractionOp(op))
      return std::vector<StructuralCandidate>{};
    Builder b(op->getContext());
    auto lSt = dyn_cast<ShapedType>(op->getOperand(0).getType());
    Type lElem = lSt ? lSt.getElementType() : Type{};

    std::vector<StructuralCandidate> out;
    auto push = [&](StringRef id, StringRef topo) {
      out.push_back(
          StructuralCandidate{id.str(), topo.str(), b.getStringAttr(id), {}, {}});
    };

    if (isa<tl::MacGroupsOp>(op)) {
      push("rvv-i8-widening", "vector-widening-i32");
      push("rvv-i16-narrow-acc", "vector-narrow-i16");
      push("x86-avx-vnni", "x86-vnni-mac");
      return out;
    }

    if (lElem.isBF16()) {
      push("bf16-widen-fma", "vector-bf16-widen");
      push("rvv-zvfbfwma", "rvv-zvfbfwma-native");
      push("simd-f32-fma", "vector-f32-fma");
      return out;
    }
    if (lElem.isF16()) {
      push("rvv-f16-fma", "vector-f16-fma");
      push("simd-f32-fma", "vector-f32-fma");
      return out;
    }
    if (isa<FloatType>(lElem)) {
      push("simd-f32-fma", "vector-f32-fma");
      if (isa<tc::ContractOp>(op) && lElem.isF32())
        push("onednn-brgemm-f32", "vendor-brgemm");
      return out;
    }

    // Integer / quantized contractions
    push("rvv-i8-widening", "vector-widening-i32");
    push("rvv-i16-narrow-acc", "vector-narrow-i16");
    push("spacemit-ime1-i8", "matrix-ime1-i8");
    push("spacemit-ime2-i8", "matrix-ime2-i8");
    push("spacemit-ime2-i4", "matrix-ime2-i4");
    push("x86-avx-vnni", "x86-vnni-mac");
    push("simd-f32-fma", "software-dequant-f32");
    return out;
  };
  unit.strategies.push_back({std::move(strat), COMPILERINFRA_SOURCE});

  Realizer real;
  real.name = "apply-contraction-engine";
  real.family = familyId;
  real.apply = [](Operation *op, Attribute attr, const TargetProfile &,
                  RewriterBase &rewriter) -> llvm::Error {
    auto sa = dyn_cast_or_null<StringAttr>(attr);
    if (!sa || !isContractionOp(op))
      return llvm::createStringError("expected contraction op and StringAttr");
    StringRef eng = sa.getValue();
    Builder b(op->getContext());

    op->removeAttr(cab::kPendingContractionEngineAttr);
    if (eng == "spacemit-ime2-i4" && isa<tc::ContractOp, tc::DotOp>(op)) {
      auto lSt = dyn_cast<ShapedType>(op->getOperand(0).getType());
      auto rSt = dyn_cast<ShapedType>(op->getOperand(1).getType());
      if (lSt && rSt && lSt.getElementType().isSignedInteger(8) &&
          rSt.getElementType().isInteger(8)) {
        return synthesizeIme2I4NibbleSplitIfNeeded(op, rewriter);
      }
    }

    op->setAttr(cab::kContractionEngineAttr, sa);

    // Set `engine` attribute for weft_kernel emission ("matrix", "onednn-brgemm-f32", or "vector"/"auto")
    if (auto c = dyn_cast<tc::ContractOp>(op)) {
      if (eng == "onednn-brgemm-f32")
        c.setEngineAttr(b.getStringAttr("onednn-brgemm-f32"));
      else if (eng == "spacemit-ime1-i8" || eng == "spacemit-ime2-i8" ||
               eng == "spacemit-ime2-i4")
        c.setEngineAttr(b.getStringAttr("matrix"));
    } else if (auto d = dyn_cast<tc::DotOp>(op)) {
      if (eng == "spacemit-ime1-i8" || eng == "spacemit-ime2-i8" ||
          eng == "spacemit-ime2-i4")
        d.setEngineAttr(b.getStringAttr("matrix"));
    }
    return llvm::Error::success();
  };
  unit.realizers.push_back({std::move(real), COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
