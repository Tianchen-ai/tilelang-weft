#include "compilerinfra/Assembly.h"
#include "compilerinfra/Contract.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "tilelang_weft/levels/algorithm/tile/abi/TileABI.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tl = tilelang_weft::tile;
namespace tab = tilelang_weft::abi::tile;

namespace {

Type scalarElementOf(Type ty) {
  if (auto st = dyn_cast<ShapedType>(ty))
    return st.getElementType();
  return ty;
}

Type boolLikeType(Type ty) {
  auto i1 = IntegerType::get(ty.getContext(), 1);
  if (auto st = dyn_cast<RankedTensorType>(ty))
    return RankedTensorType::get(st.getShape(), i1);
  return i1;
}

bool hasForbiddenSignlessInt(Type ty) {
  Type elem = scalarElementOf(ty);
  if (auto it = dyn_cast<IntegerType>(elem)) {
    if (it.getWidth() > 1 && it.isSignless())
      return true;
  }
  return false;
}

Value emitFloatScalarConst(OpBuilder &b, Location loc, Type elemTy,
                           llvm::StringRef lit) {
  return b.create<tl::ConstOp>(loc, elemTy, b.getStringAttr(lit)).getRes();
}

struct BindTileSemanticsPass
    : public PassWrapper<BindTileSemanticsPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BindTileSemanticsPass)

  explicit BindTileSemanticsPass(TargetProfile profile, std::string unitId)
      : target(std::move(profile)), ownerUnit(std::move(unitId)) {}

  TargetProfile target;
  std::string ownerUnit;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    bool failedBind = false;
    auto bindRef = [&](Operation *op, llvm::StringRef attr,
                       llvm::StringRef refLocal) {
      std::string qual = ownerUnit + "::" + refLocal.str();
      if (auto err = target.bindSemantic(op, attr, qual)) {
        op->emitError() << llvm::toString(std::move(err));
        failedBind = true;
      }
    };

    mod.walk([&](Operation *op) {
      if (isa<tl::ProgramOp>(op)) {
        bindRef(op, tab::kDenormalSemanticAttr, "fp-denormal-mode");
        bindRef(op, tab::kFpContractSemanticAttr, "fp-contraction");
        bindRef(op, tab::kFastMathSemanticAttr, "fast-math");
        setDenormalMode(op, target.numerical.defaultDenormal);
      } else if (isa<tl::GemmOp, tl::DotOp>(op)) {
        Type lhsElem = scalarElementOf(op->getOperand(0).getType());
        if (isa<FloatType>(lhsElem)) {
          bindRef(op, tab::kFpContractSemanticAttr, "fp-contraction");
          bindRef(op, tab::kFastMathSemanticAttr, "fast-math");
          if (auto fpAttr =
                  op->getAttrOfType<StringAttr>(tab::kFpContractSemanticAttr);
              fpAttr && fpAttr.getValue() == "contract" &&
              !op->hasAttr("fastmath")) {
            setFastMath(op, target.numerical.defaultFastMath |
                                mlir::arith::FastMathFlags::contract);
          }
        } else {
          bindRef(op, tab::kNarrowIntAccSemanticAttr,
                  "narrow-int-accumulation");
          bindRef(op, tab::kImeLaneSemanticAttr, "spacemit-ime-lane-contract");
        }
      } else if (isa<tl::MacGroupsOp>(op)) {
        bindRef(op, tab::kNarrowIntAccSemanticAttr, "narrow-int-accumulation");
        bindRef(op, tab::kGgmlQ8QuantSemanticAttr, "ggml-q8-quantization");
      } else if (isa<tl::NarrowOp, tl::EncodingDeclOp>(op)) {
        bindRef(op, tab::kGgmlQ8QuantSemanticAttr, "ggml-q8-quantization");
      } else if (isa<tl::DeriveDeclOp>(op)) {
        bindRef(op, tab::kImeLaneSemanticAttr, "spacemit-ime-lane-contract");
      }
    });

    if (failedBind)
      signalPassFailure();
  }
};

struct CanonicalizeTilePass
    : public PassWrapper<CanonicalizeTilePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(CanonicalizeTilePass)

  explicit CanonicalizeTilePass(TargetProfile profile)
      : target(std::move(profile)) {}

  TargetProfile target;

  static Value buildSigmoid(OpBuilder &b, Location loc, Value x, Type valTy,
                            Type elemTy, DenseI64ArrayAttr axes,
                            DenseI64ArrayAttr emptyAxes, Operation *srcOp,
                            mlir::arith::FastMathFlags fallback) {
    Value zero = emitFloatScalarConst(b, loc, elemTy, "0.0");
    Value one = emitFloatScalarConst(b, loc, elemTy, "1.0");
    Value absX =
        b.create<tl::UnaryOp>(loc, valTy, x, b.getStringAttr("abs"), axes);
    Value negAbs =
        b.create<tl::UnaryOp>(loc, valTy, absX, b.getStringAttr("neg"), axes);
    Value expNeg =
        b.create<tl::UnaryOp>(loc, valTy, negAbs, b.getStringAttr("exp"), axes);
    Value denom = b.create<tl::BinaryOp>(loc, valTy, expNeg, one,
                                         b.getStringAttr("add"), axes,
                                         emptyAxes, axes);
    Value posBranch = b.create<tl::BinaryOp>(loc, valTy, one, denom,
                                             b.getStringAttr("div"), emptyAxes,
                                             axes, axes);
    Value negBranch = b.create<tl::BinaryOp>(loc, valTy, expNeg, denom,
                                             b.getStringAttr("div"), axes, axes,
                                             axes);
    Type condTy = boolLikeType(valTy);
    Value cond = b.create<tl::CompareOp>(loc, condTy, x, zero,
                                         b.getStringAttr("ge"), axes, emptyAxes,
                                         axes);
    Value sel = b.create<tl::SelectOp>(loc, valTy, cond, posBranch, negBranch,
                                       axes, axes, axes, axes, StringAttr{});
    for (Value v : {absX, negAbs, expNeg, denom, posBranch, negBranch, sel})
      propagateNumericalFlags({srcOp}, v.getDefiningOp(), fallback);
    return sel;
  }

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    auto fallbackFm = target.numerical.defaultFastMath;

    SmallVector<tl::UnaryOp, 16> unaryOps;
    mod.walk([&](tl::UnaryOp op) { unaryOps.push_back(op); });
    for (tl::UnaryOp op : unaryOps) {
      StringRef kind = op.getKind();
      if (tab::isPrimitiveWeftUnary(kind))
        continue;
      OpBuilder b(op);
      Location loc = op.getLoc();
      Value x = op.getInput();
      Type valTy = op.getType();
      Type elemTy = scalarElementOf(valTy);
      DenseI64ArrayAttr axes = op.getAxesAttr();
      DenseI64ArrayAttr emptyAxes = b.getDenseI64ArrayAttr({});
      Value repl;
      if (kind == "ceil") {
        Value negIn =
            b.create<tl::UnaryOp>(loc, valTy, x, b.getStringAttr("neg"), axes);
        Value flr = b.create<tl::UnaryOp>(loc, valTy, negIn,
                                          b.getStringAttr("floor"), axes);
        repl = b.create<tl::UnaryOp>(loc, valTy, flr, b.getStringAttr("neg"),
                                     axes);
        for (Value v : {negIn, flr, repl})
          propagateNumericalFlags({op}, v.getDefiningOp(), fallbackFm);
      } else if (kind == "relu") {
        Value zero = emitFloatScalarConst(b, loc, elemTy, "0.0");
        repl = b.create<tl::BinaryOp>(loc, valTy, x, zero,
                                      b.getStringAttr("max"), axes, emptyAxes,
                                      axes);
        propagateNumericalFlags({op}, repl.getDefiningOp(), fallbackFm);
      } else if (kind == "sigmoid") {
        repl = buildSigmoid(b, loc, x, valTy, elemTy, axes, emptyAxes, op,
                            fallbackFm);
      } else if (kind == "silu") {
        Value sig = buildSigmoid(b, loc, x, valTy, elemTy, axes, emptyAxes, op,
                                 fallbackFm);
        repl = b.create<tl::BinaryOp>(loc, valTy, x, sig,
                                      b.getStringAttr("mul"), axes, axes, axes);
        propagateNumericalFlags({op}, repl.getDefiningOp(), fallbackFm);
      } else if (kind == "softplus") {
        Value zero = emitFloatScalarConst(b, loc, elemTy, "0.0");
        Value one = emitFloatScalarConst(b, loc, elemTy, "1.0");
        Value maxZero = b.create<tl::BinaryOp>(
            loc, valTy, x, zero, b.getStringAttr("max"), axes, emptyAxes, axes);
        Value absX =
            b.create<tl::UnaryOp>(loc, valTy, x, b.getStringAttr("abs"), axes);
        Value negAbs = b.create<tl::UnaryOp>(loc, valTy, absX,
                                             b.getStringAttr("neg"), axes);
        Value expNeg = b.create<tl::UnaryOp>(loc, valTy, negAbs,
                                             b.getStringAttr("exp"), axes);
        Value onePlus = b.create<tl::BinaryOp>(loc, valTy, one, expNeg,
                                               b.getStringAttr("add"),
                                               emptyAxes, axes, axes);
        Value ln = b.create<tl::UnaryOp>(loc, valTy, onePlus,
                                         b.getStringAttr("log"), axes);
        repl = b.create<tl::BinaryOp>(loc, valTy, maxZero, ln,
                                      b.getStringAttr("add"), axes, axes, axes);
        for (Value v : {maxZero, absX, negAbs, expNeg, onePlus, ln, repl})
          propagateNumericalFlags({op}, v.getDefiningOp(), fallbackFm);
      } else if (kind == "tanh") {
        Value zero = emitFloatScalarConst(b, loc, elemTy, "0.0");
        Value one = emitFloatScalarConst(b, loc, elemTy, "1.0");
        Value negTwo = emitFloatScalarConst(b, loc, elemTy, "-2.0");
        Value absX =
            b.create<tl::UnaryOp>(loc, valTy, x, b.getStringAttr("abs"), axes);
        Value scaled = b.create<tl::BinaryOp>(loc, valTy, absX, negTwo,
                                              b.getStringAttr("mul"), axes,
                                              emptyAxes, axes);
        Value expVal = b.create<tl::UnaryOp>(loc, valTy, scaled,
                                             b.getStringAttr("exp"), axes);
        Value num = b.create<tl::BinaryOp>(loc, valTy, one, expVal,
                                           b.getStringAttr("sub"), emptyAxes,
                                           axes, axes);
        Value den = b.create<tl::BinaryOp>(loc, valTy, one, expVal,
                                           b.getStringAttr("add"), emptyAxes,
                                           axes, axes);
        Value mag = b.create<tl::BinaryOp>(loc, valTy, num, den,
                                           b.getStringAttr("div"), axes, axes,
                                           axes);
        Value negMag =
            b.create<tl::UnaryOp>(loc, valTy, mag, b.getStringAttr("neg"), axes);
        Type condTy = boolLikeType(valTy);
        Value cond = b.create<tl::CompareOp>(loc, condTy, x, zero,
                                             b.getStringAttr("ge"), axes,
                                             emptyAxes, axes);
        repl = b.create<tl::SelectOp>(loc, valTy, cond, mag, negMag, axes, axes,
                                      axes, axes, StringAttr{});
        for (Value v : {absX, scaled, expVal, num, den, mag, negMag, repl})
          propagateNumericalFlags({op}, v.getDefiningOp(), fallbackFm);
      } else if (kind == "log2") {
        Value log2e =
            emitFloatScalarConst(b, loc, elemTy, "1.4426950408889634");
        Value ln =
            b.create<tl::UnaryOp>(loc, valTy, x, b.getStringAttr("log"), axes);
        repl = b.create<tl::BinaryOp>(loc, valTy, ln, log2e,
                                      b.getStringAttr("mul"), axes, emptyAxes,
                                      axes);
        propagateNumericalFlags({op}, ln.getDefiningOp(), fallbackFm);
        propagateNumericalFlags({op}, repl.getDefiningOp(), fallbackFm);
      } else {
        op.emitError("unsupported unary kind in canonicalization: ") << kind;
        signalPassFailure();
        return;
      }
      op.replaceAllUsesWith(repl);
      op.erase();
    }

    // Preserve exact IEEE ordered compare+select semantics for floating-point
    // min/max (matching NaN operand position and -0.0/+0.0 signbit) unless
    // both nnan and nsz fastmath flags are active.
    SmallVector<tl::BinaryOp, 16> floatMinMaxOps;
    mod.walk([&](tl::BinaryOp op) {
      StringRef k = op.getKind();
      if ((k == "min" || k == "max") && isa<FloatType>(scalarElementOf(op.getType()))) {
        auto req = mlir::arith::FastMathFlags::nnan | mlir::arith::FastMathFlags::nsz;
        if (!hasFastMath(op, req, target.numerical))
          floatMinMaxOps.push_back(op);
      }
    });
    for (tl::BinaryOp op : floatMinMaxOps) {
      OpBuilder b(op);
      Location loc = op.getLoc();
      StringRef pred = op.getKind() == "min" ? "lt" : "gt";
      Type condTy = boolLikeType(op.getType());
      auto cmp = b.create<tl::CompareOp>(
          loc, condTy, op.getLhs(), op.getRhs(), b.getStringAttr(pred),
          op.getLhsAxesAttr(), op.getRhsAxesAttr(), op.getOutAxesAttr());
      auto sel = b.create<tl::SelectOp>(
          loc, op.getType(), cmp.getRes(), op.getLhs(), op.getRhs(),
          op.getOutAxesAttr(), op.getLhsAxesAttr(), op.getRhsAxesAttr(),
          op.getOutAxesAttr(), StringAttr{});
      propagateNumericalFlags({op}, sel, fallbackFm);
      op.replaceAllUsesWith(sel.getRes());
      op.erase();
    }

    SmallVector<tl::ReduceOp, 8> redOps;
    mod.walk([&](tl::ReduceOp op) { redOps.push_back(op); });
    for (tl::ReduceOp op : redOps) {
      StringRef kind = op.getKind();
      if (kind != "abssum" && kind != "absmax")
        continue;
      OpBuilder b(op);
      Value absIn = b.create<tl::UnaryOp>(
          op.getLoc(), op.getInput().getType(), op.getInput(),
          b.getStringAttr("abs"), op.getInAxesAttr());
      StringRef baseKind = kind == "abssum" ? "add" : "max";
      Value red = b.create<tl::ReduceOp>(
          op.getLoc(), op.getType(), absIn, b.getStringAttr(baseKind),
          op.getAxisAttr(), op.getInAxesAttr(), op.getOutAxesAttr());
      propagateNumericalFlags({op}, absIn.getDefiningOp(), fallbackFm);
      propagateNumericalFlags({op}, red.getDefiningOp(), fallbackFm);
      op.replaceAllUsesWith(red);
      op.erase();
    }

    SmallVector<tl::GemmOp, 8> gemmOps;
    mod.walk([&](tl::GemmOp op) { gemmOps.push_back(op); });
    for (tl::GemmOp op : gemmOps) {
      if (!op.getAcc())
        continue;
      OpBuilder b(op);
      auto pureGemm = b.create<tl::GemmOp>(
          op.getLoc(), op.getType(), op.getLhs(), op.getRhs(), Value{},
          op.getLhsAxesAttr(), op.getRhsAxesAttr(), op.getOutAxesAttr(),
          op.getOverAttr(), op.getAccTypeAttr(), op.getEngineAttr());
      for (llvm::StringRef attrName :
           {llvm::StringRef("ci.semantics"),
            llvm::StringRef(tab::kFpContractSemanticAttr),
            llvm::StringRef(tab::kFastMathSemanticAttr),
            llvm::StringRef(tab::kNarrowIntAccSemanticAttr),
            llvm::StringRef(tab::kImeLaneSemanticAttr)}) {
        if (auto attr = op->getAttr(attrName))
          pureGemm->setAttr(attrName, attr);
      }
      propagateNumericalFlags({op}, pureGemm, fallbackFm);
      auto sum = b.create<tl::BinaryOp>(
          op.getLoc(), op.getType(), op.getAcc(), pureGemm.getRes(),
          b.getStringAttr("add"), op.getOutAxesAttr(), op.getOutAxesAttr(),
          op.getOutAxesAttr());
      propagateNumericalFlags({op}, sum, fallbackFm);
      op.replaceAllUsesWith(sum.getRes());
      op.erase();
    }
  }
};

LogicalResult verifyTileBoundary(ModuleOp mod, bool canonical) {
  if (failed(verify(mod)))
    return failure();
  bool ok = true;
  mod.walk([&](Operation *op) {
    if (!llvm::StringRef(op->getName().getStringRef()).starts_with("tl_tile."))
      return;
    for (Type t : op->getOperandTypes())
      if (hasForbiddenSignlessInt(t)) {
        op->emitError("signless integer operand forbidden in tl_tile");
        ok = false;
      }
    for (Type t : op->getResultTypes())
      if (hasForbiddenSignlessInt(t)) {
        op->emitError("signless integer result forbidden in tl_tile");
        ok = false;
      }
    if (auto prog = dyn_cast<tl::ProgramOp>(op)) {
      if (!prog->getAttrOfType<DictionaryAttr>("ci.semantics")) {
        prog.emitError("missing bound ci.semantics on tl_tile.program");
        ok = false;
      }
    } else if (auto u = dyn_cast<tl::UnaryOp>(op)) {
      if (canonical ? !tab::isPrimitiveWeftUnary(u.getKind())
                    : !tab::isSupportedImportedUnary(u.getKind())) {
        u.emitError("illegal unary kind at tile boundary: ") << u.getKind();
        ok = false;
      }
    } else if (auto r = dyn_cast<tl::ReduceOp>(op)) {
      StringRef k = r.getKind();
      bool valid = k == "add" || k == "max" || k == "min" ||
                   (!canonical && (k == "abssum" || k == "absmax"));
      if (!valid) {
        r.emitError("illegal reduce kind at tile boundary: ") << k;
        ok = false;
      }
    } else if (auto g = dyn_cast<tl::GemmOp>(op)) {
      if (!g->getAttrOfType<DictionaryAttr>("ci.semantics")) {
        g.emitError("missing bound ci.semantics on tl_tile.gemm");
        ok = false;
      }
      if (canonical && g.getAcc()) {
        g.emitError("canonical tl_tile.gemm must split accumulator addition");
        ok = false;
      }
    } else if (auto d = dyn_cast<tl::DotOp>(op)) {
      if (!d->getAttrOfType<DictionaryAttr>("ci.semantics")) {
        d.emitError("missing bound ci.semantics on tl_tile.dot");
        ok = false;
      }
    }
  });
  return success(ok);
}

void registerSemantics(Unit &unit) {
  // 1. Standard Floating-Point Semantics (governed by DenormalMode & FastMathFlags)
  unit.semantics.push_back(
      {SemanticReference{
           "fp-denormal-mode",
           "function",
           "IEEE-754 subnormals / llvm::DenormalMode",
           "ieee",
           "LLVM Language Reference 'denormal-fp-math' attribute; IEEE 754-2019 subnormal arithmetic",
           [](const TargetProfile &p,
              const llvm::json::Object &opts) -> std::optional<SemanticChoice> {
             if (auto explicitMode = opts.getString("denormal_fp_math")) {
               std::string v = explicitMode->str();
               return SemanticChoice{
                   v, "configuration", std::string(tab::kDenormalSemanticAttr),
                   v == "ieee" ? "" : "Explicit user denormal_fp_math override"};
             }
             if (p.numerical.explicitDenormal) {
               std::string v = p.numerical.defaultDenormal.str();
               return SemanticChoice{
                   v, "configuration", std::string(tab::kDenormalSemanticAttr),
                   v == "ieee" ? "" : "Configured compiler denormal_mode"};
             }
             return SemanticChoice{"ieee", "reference",
                                   std::string(tab::kDenormalSemanticAttr), ""};
           },
           {}},
       COMPILERINFRA_SOURCE});

  unit.semantics.push_back(
      {SemanticReference{
           "fp-contraction",
           "floating-point",
           "IEEE-754 / MLIR arith::FastMathFlags::contract",
           "contract",
           "Clang Compiler User's Manual -ffp-contract=fast; MLIR Arith FastMathFlags::contract",
           [](const TargetProfile &p,
              const llvm::json::Object &opts) -> std::optional<SemanticChoice> {
             if (opts.getString("fpmath_mode") == "strict" ||
                 (p.numerical.explicitFastMath &&
                  !mlir::arith::bitEnumContainsAll(
                      p.numerical.defaultFastMath,
                      mlir::arith::FastMathFlags::contract))) {
               return SemanticChoice{
                   "off", "configuration",
                   std::string(tab::kFpContractSemanticAttr),
                   "Strict IEEE separate mul+add rounding requested"};
             }
             return SemanticChoice{"contract", "reference",
                                   std::string(tab::kFpContractSemanticAttr),
                                   ""};
           },
           {}},
       COMPILERINFRA_SOURCE});

  unit.semantics.push_back(
      {SemanticReference{
           "fast-math",
           "floating-point",
           "MLIR arith::FastMathFlags",
           "none",
           "MLIR ArithDialect FastMathFlags (reassoc, nnan, ninf, nsz, arcp, contract, afn)",
           [](const TargetProfile &p,
              const llvm::json::Object &opts) -> std::optional<SemanticChoice> {
             if (opts.getBoolean("fast_math").value_or(false)) {
               return SemanticChoice{"fast", "configuration",
                                     std::string(tab::kFastMathSemanticAttr),
                                     "Explicit fast_math=True kernel option"};
             }
             if (p.numerical.explicitFastMath) {
               std::string v = mlir::arith::stringifyFastMathFlags(
                   p.numerical.defaultFastMath);
               return SemanticChoice{
                   v, "configuration", std::string(tab::kFastMathSemanticAttr),
                   v == "none" ? "" : "Explicit numerical.fastmath configuration"};
             }
             return SemanticChoice{"none", "reference",
                                   std::string(tab::kFastMathSemanticAttr), ""};
           },
           {}},
       COMPILERINFRA_SOURCE});

  // 2. Narrow / Quantized / Matrix Semantics (strictly separate from FP flags)
  unit.semantics.push_back(
      {SemanticReference{
           "ggml-q8-quantization",
           "narrow-quantized",
           "GGML quantize_row_q8_K / quantize_row_q8_0",
           "first-absolute-max-rtne",
           "GGML ggml-quants.c quantize_row_q8_0 / quantize_row_q8_K block extrema & RTNE rounding",
           [](const TargetProfile &,
              const llvm::json::Object &opts) -> std::optional<SemanticChoice> {
             if (auto mode = opts.getString("q8_quant_contract")) {
               std::string v = mode->str();
               return SemanticChoice{
                   v, "configuration",
                   std::string(tab::kGgmlQ8QuantSemanticAttr),
                   v == "first-absolute-max-rtne"
                       ? ""
                       : "Target-configured Q8 block extrema tie-break contract"};
             }
             return SemanticChoice{"first-absolute-max-rtne", "reference",
                                   std::string(tab::kGgmlQ8QuantSemanticAttr),
                                   ""};
           },
           {}},
       COMPILERINFRA_SOURCE});

  unit.semantics.push_back(
      {SemanticReference{
           "narrow-int-accumulation",
           "narrow-quantized",
           "Bounded sub-block integer dot accumulation",
           "proven-i16-else-i32",
           "RISC-V V 1.0 §12 vwmacc / IntegerRangeContext non-overflowing [-32768, 32767] sub-block proof",
           [](const TargetProfile &,
              const llvm::json::Object &opts) -> std::optional<SemanticChoice> {
             if (auto mode = opts.getString("narrow_int_acc")) {
               std::string v = mode->str();
               return SemanticChoice{
                   v, "configuration",
                   std::string(tab::kNarrowIntAccSemanticAttr),
                   v == "proven-i16-else-i32"
                       ? ""
                       : "Explicit integer accumulation width policy"};
             }
             return SemanticChoice{"proven-i16-else-i32", "reference",
                                   std::string(tab::kNarrowIntAccSemanticAttr),
                                   ""};
           },
           {}},
       COMPILERINFRA_SOURCE});

  unit.semantics.push_back(
      {SemanticReference{
           "spacemit-ime-lane-contract",
           "narrow-matrix",
           "SpacemiT IME1/IME2 signed/unsigned lane dot",
           "exact-su-lane-decomposition",
           "SpacemiT X60 IME1 & A100 IME2 ISA Manual: exact s8xs8, u8xs8, and i4 nibble-split + zero-point compensation",
           [](const TargetProfile &,
              const llvm::json::Object &opts) -> std::optional<SemanticChoice> {
             if (auto mode = opts.getString("ime_lane_contract")) {
               std::string v = mode->str();
               return SemanticChoice{
                   v, "configuration", std::string(tab::kImeLaneSemanticAttr),
                   v == "exact-su-lane-decomposition"
                       ? ""
                       : "Explicit matrix lane decomposition override"};
             }
             return SemanticChoice{"exact-su-lane-decomposition", "reference",
                                   std::string(tab::kImeLaneSemanticAttr), ""};
           },
           {}},
       COMPILERINFRA_SOURCE});
}

} // namespace

void bind(Unit &unit) {
  unit.dialects = [](DialectRegistry &registry) {
    registry.insert<tl::TileDialect, arith::ArithDialect, scf::SCFDialect,
                    func::FuncDialect>();
  };

  registerSemantics(unit);

  unit.capabilities.push_back(
      {CapabilityDeclaration{
           "pointwise-activation", "elementwise",
           "Vectorized tile pointwise and canonicalized transcendental activations"},
       COMPILERINFRA_SOURCE});
  unit.capabilities.push_back(
      {CapabilityDeclaration{
           "row-reduction", "reduction",
           "Exact validity-masked tile reductions and multi-pass row normalizations"},
       COMPILERINFRA_SOURCE});

  std::string unitId = unit.id;
  unit.boundaries.push_back(
      {Boundary{
           "imported",
           [unitId](OpPassManager &pm, const TargetProfile &p) {
             pm.addPass(std::make_unique<BindTileSemanticsPass>(p, unitId));
             return llvm::Error::success();
           },
           [](ModuleOp m, const TargetProfile &) {
             return verifyTileBoundary(m, /*canonical=*/false);
           }},
       COMPILERINFRA_SOURCE});

  unit.boundaries.push_back(
      {Boundary{
           "canonical",
           [](OpPassManager &pm, const TargetProfile &p) {
             pm.addPass(std::make_unique<CanonicalizeTilePass>(p));
             return llvm::Error::success();
           },
           [](ModuleOp m, const TargetProfile &) {
             return verifyTileBoundary(m, /*canonical=*/true);
           }},
       COMPILERINFRA_SOURCE});
}
} // namespace CI_UNIT_NAMESPACE
