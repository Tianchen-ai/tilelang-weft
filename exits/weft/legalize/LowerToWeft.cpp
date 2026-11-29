#include "../ir/Dialect.h"
#include "compilerinfra/Contract.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "tilelang_weft/exits/weft/abi/WeftABI.h"
#include "tilelang_weft/levels/algorithm/tile/abi/TileABI.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include "tilelang_weft/levels/storage/supply/abi/SupplyABI.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tl = tilelang_weft::tile;
namespace tc = tilelang_weft::cpu;
namespace ts = tilelang_weft::supply;
namespace tw = tilelang_weft::weft;

namespace {

std::string weftScalarFromDtypeCode(StringRef code) {
  if (code == "u1")
    return "ui1";
  if (code == "u2")
    return "ui2";
  if (code == "i4")
    return "si4";
  if (code == "u4")
    return "ui4";
  if (code == "u6")
    return "ui6";
  if (code == "i8")
    return "si8";
  if (code == "u8")
    return "ui8";
  if (code == "i16")
    return "si16";
  if (code == "u16")
    return "ui16";
  if (code == "i32")
    return "si32";
  if (code == "u32")
    return "ui32";
  if (code == "i64")
    return "si64";
  if (code == "u64")
    return "ui64";
  return code.str();
}

std::string cBaseTypeFromDtypeCode(StringRef code) {
  if (code == "f32")
    return "float";
  if (code == "f64")
    return "double";
  if (code == "f16")
    return "_Float16";
  if (code == "bf16" || code == "u16")
    return "uint16_t";
  if (code == "i16")
    return "int16_t";
  if (code == "i8")
    return "int8_t";
  if (code == "u8" || code == "f8E4M3FN" || code == "f8E5M2")
    return "uint8_t";
  if (code == "i32")
    return "int32_t";
  if (code == "u32")
    return "uint32_t";
  if (code == "i64")
    return "int64_t";
  if (code == "u64")
    return "uint64_t";
  if (code == "i1")
    return "bool";
  return "uint8_t";
}

std::string joinI64List(ArrayRef<int64_t> vals) {
  SmallVector<std::string, 4> parts;
  parts.reserve(vals.size());
  for (int64_t v : vals)
    parts.push_back(std::to_string(v));
  return "[" + llvm::join(parts, ", ") + "]";
}

std::string formatWeftEncoding(StringRef elemDtype, StringRef encKind,
                               StringRef layoutId,
                               ArrayRef<int64_t> params = {}) {
  return ("!weft_kernel.encoding<\"" + elemDtype + "\", \"" + encKind +
          "\", \"" + layoutId + "\", " + joinI64List(params) + ">")
      .str();
}

std::string formatWeftShapedContainer(StringRef mnemonic, StringRef elemDtype,
                                      StringRef encKind, StringRef layoutId,
                                      ArrayRef<int64_t> params,
                                      ArrayRef<int64_t> shape,
                                      ArrayRef<int64_t> axes) {
  return ("!weft_kernel." + mnemonic + "<" +
          formatWeftEncoding(elemDtype, encKind, layoutId, params) + ", " +
          joinI64List(shape) + ", " + joinI64List(axes) + ">")
      .str();
}

std::string resolveMaterializedContractionImpl(Operation *op, bool isDot) {
  namespace cab = tilelang_weft::abi::cpu;
  namespace wab = tilelang_weft::abi::weft;
  StringRef eng = "simd-f32-fma";
  if (auto sa = op->getAttrOfType<StringAttr>(cab::kContractionEngineAttr))
    eng = sa.getValue();

  if (eng == "rvv-zvfbfwma")
    return std::string(isDot ? wab::kImplDotRvvBf16Wma : wab::kImplRvvBf16Wma);
  if (eng == "spacemit-ime1-i8")
    return std::string(isDot ? wab::kImplDotIme1 : wab::kImplIme1Dot);
  if (eng == "spacemit-ime2-i8" || eng == "spacemit-ime2-i4")
    return std::string(isDot ? wab::kImplDotIme2 : wab::kImplIme2Dot);
  if (eng == "x86-avx-vnni")
    return std::string(isDot ? wab::kImplDotAvxVnni : wab::kImplAvxVnni);
  if (eng == "onednn-brgemm-f32" && !isDot)
    return std::string(wab::kImplBrgemmF32);
  return std::string(isDot ? wab::kImplDotSimdFma : wab::kImplSimdFma);
}

Type resolveWeftAccMlirType(OpBuilder &b, StringRef accCode) {
  if (accCode == "f32")
    return b.getF32Type();
  if (accCode == "f64")
    return b.getF64Type();
  if (accCode == "f16")
    return b.getF16Type();
  if (accCode == "bf16")
    return b.getBF16Type();
  if (accCode == "si16" || accCode == "i16")
    return IntegerType::get(b.getContext(), 16, IntegerType::Signed);
  return IntegerType::get(b.getContext(), 32, IntegerType::Signed);
}

LogicalResult lowerBlockToWeft(
    Block &srcBlock, Block &dstBlock, IRMapping &map,
    const llvm::StringMap<Value> &symMap, const TargetProfile &target,
    bool forceHelperOutline = false) {
  OpBuilder b(&dstBlock, dstBlock.end());
  auto fallbackFm = target.numerical.defaultFastMath;

  auto cloneSubRegion = [&](Region &srcReg, Region &dstReg) -> LogicalResult {
    Block *nBlk = new Block();
    dstReg.push_back(nBlk);
    Block &sBlk = srcReg.front();
    IRMapping subMap = map;
    for (BlockArgument arg : sBlk.getArguments()) {
      BlockArgument nArg = nBlk->addArgument(arg.getType(), arg.getLoc());
      subMap.map(arg, nArg);
    }
    return lowerBlockToWeft(sBlk, *nBlk, subMap, symMap, target,
                            forceHelperOutline);
  };

  for (Operation &op : srcBlock.getOperations()) {
    Location loc = op.getLoc();
    if (isa<tl::EncodingDeclOp, tl::DeriveDeclOp>(op))
      continue;
    if (isa<ts::EndOp>(op)) {
      b.create<tw::TaskEndOp>(loc);
      continue;
    }
    if (isa<tl::HelperEndOp>(op)) {
      b.create<tw::TaskHelperEndOp>(loc);
      continue;
    }
    if (auto sym = dyn_cast<tl::SymbolOp>(op)) {
      auto it = symMap.find(sym.getName());
      if (it == symMap.end())
        return sym.emitError("undeclared shape_symbol: ") << sym.getName();
      map.map(sym.getRes(), it->second);
      continue;
    }
    if (auto ls = dyn_cast<tl::LocalShapeOp>(op)) {
      auto nls = b.create<tw::TaskLocalShapeOp>(
          loc, b.getIndexType(), map.lookup(ls.getValue()), ls.getIdAttr());
      map.map(ls.getRes(), nls.getRes());
      continue;
    }
    if (auto cd = dyn_cast<tl::CeilDivUiOp>(op)) {
      auto ncd = b.create<tw::TaskCeilDivUiOp>(
          loc, b.getIndexType(), map.lookup(cd.getLhs()),
          map.lookup(cd.getRhs()));
      map.map(cd.getRes(), ncd.getRes());
      continue;
    }
    if (auto vd = dyn_cast<tl::ViewDeclOp>(op)) {
      map.map(vd.getRes(), map.lookup(vd.getRaw()));
      continue;
    }
    if (auto bv = dyn_cast<tl::BindViewOp>(op)) {
      SmallVector<Value, 6> dsVals;
      for (Value v : bv.getDimsAndStrides())
        dsVals.push_back(map.lookup(v));
      auto nbv = b.create<tw::TaskBindViewOp>(
          loc, b.getIndexType(), map.lookup(bv.getPtr()), dsVals,
          bv.getNumExtentsAttr(), bv.getNumStridesAttr(), bv.getPtrTypeAttr(),
          bv.getViewTypeAttr());
      map.map(bv.getRes(), nbv.getRes());
      continue;
    }
    if (auto pd = dyn_cast<tl::PtrDeclOp>(op)) {
      map.map(pd.getRes(), map.lookup(pd.getRaw()));
      continue;
    }
    if (auto la = dyn_cast<tl::LocalAllocOp>(op)) {
      std::string pTy =
          "!weft_kernel.pointer<" + weftScalarFromDtypeCode(la.getElemDtype()) +
          ">";
      auto nla = b.create<tw::TaskLocalAllocOp>(
          loc, b.getIndexType(), b.getStringAttr(pTy), la.getElementsAttr(),
          la.getAlignmentAttr());
      map.map(la.getRes(), nla.getRes());
      continue;
    }
    if (auto ex = dyn_cast<tl::ExtentOp>(op)) {
      auto nex = b.create<tw::TaskExtentOp>(
          loc, b.getIndexType(), map.lookup(ex.getHandle()),
          ex.getHandleTypeAttr(), ex.getAxisAttr());
      map.map(ex.getRes(), nex.getRes());
      continue;
    }
    if (auto cst = dyn_cast<tl::ConstOp>(op)) {
      if (cst.getType().isIndex()) {
        int64_t idxVal = 0;
        if (!cst.getLit().trim().getAsInteger(10, idxVal)) {
          auto idxOp = b.create<arith::ConstantIndexOp>(loc, idxVal);
          map.map(cst.getRes(), idxOp.getResult());
          continue;
        }
      }
      auto nc = b.create<tw::TaskConstOp>(loc, cst.getType(), cst.getLitAttr());
      map.map(cst.getRes(), nc.getRes());
      continue;
    }
    if (auto fill = dyn_cast<tl::FillTileOp>(op)) {
      auto nw = b.create<tw::TaskNewOp>(
          loc, fill.getType(), map.lookup(fill.getScalar()),
          fill.getAxesAttr(), fill.getElemEncodingAttr());
      map.map(fill.getRes(), nw.getRes());
      continue;
    }
    if (auto emp = dyn_cast<tl::EmptyOp>(op)) {
      SmallVector<Value, 4> exts;
      for (Value v : emp.getExtents())
        exts.push_back(map.lookup(v));
      auto ne = b.create<tw::TaskEmptyOp>(
          loc, emp.getType(), exts, emp.getAxesAttr(),
          emp.getElemEncodingAttr());
      map.map(emp.getRes(), ne.getRes());
      continue;
    }
    if (auto iota = dyn_cast<tl::IotaOp>(op)) {
      auto ni = b.create<tw::TaskIotaOp>(loc, iota.getType(),
                                         iota.getStartAttr(), iota.getEndAttr(),
                                         iota.getAxisAttr());
      map.map(iota.getRes(), ni.getRes());
      continue;
    }
    if (auto sl = dyn_cast<tl::SliceOp>(op)) {
      SmallVector<Value, 4> idxVals;
      for (Value idx : sl.getIndices())
        idxVals.push_back(map.lookup(idx));
      auto ns = b.create<tw::TaskSliceOp>(
          loc, b.getIndexType(), map.lookup(sl.getView()), idxVals,
          sl.getSelectorsAttr(), sl.getIndexTypesAttr(), sl.getViewTypeAttr(),
          sl.getSliceTypeAttr());
      map.map(sl.getRes(), ns.getRes());
      continue;
    }
    if (auto sub = dyn_cast<tl::SubviewOp>(op)) {
      SmallVector<Value, 4> dynVals;
      for (Value off : sub.getDynOperands())
        dynVals.push_back(map.lookup(off));
      auto nsub = b.create<tw::TaskSubviewOp>(
          loc, b.getIndexType(), map.lookup(sub.getSlice()), dynVals,
          sub.getStaticOffsetsAttr(), sub.getStaticExtentsAttr(),
          sub.getInSliceTypeAttr(), sub.getOutSliceTypeAttr());
      map.map(sub.getRes(), nsub.getRes());
      continue;
    }
    if (auto adm = dyn_cast<tl::AdmitOp>(op)) {
      auto nadm = b.create<tw::TaskAdmitOp>(
          loc, adm.getType(), map.lookup(adm.getSlice()),
          adm.getSliceTypeAttr(), adm.getAxesAttr(), adm.getElemEncodingAttr());
      map.map(adm.getRes(), nadm.getRes());
      continue;
    }
    if (auto com = dyn_cast<tl::CommitOp>(op)) {
      b.create<tw::TaskCommitOp>(
          loc, map.lookup(com.getValue()), map.lookup(com.getSlice()),
          com.getValAxesAttr(), com.getSliceTypeAttr(), com.getCacheHintAttr(),
          com.getElemEncodingAttr());
      continue;
    }
    if (auto fld = dyn_cast<tl::FieldOp>(op)) {
      auto nf = b.create<tw::TaskFieldOp>(
          loc, fld.getType(), map.lookup(fld.getOwner()), fld.getNameAttr(),
          fld.getInTypeAttr(), fld.getOutTypeAttr());
      map.map(fld.getRes(), nf.getRes());
      continue;
    }
    if (auto mat = dyn_cast<tl::MaterializeOp>(op)) {
      auto nm = b.create<tw::TaskMaterializeOp>(
          loc, mat.getType(), map.lookup(mat.getInput()), mat.getAxesAttr(),
          mat.getElemEncodingAttr());
      map.map(mat.getRes(), nm.getRes());
      continue;
    }
    if (auto lkp = dyn_cast<tl::LookupOp>(op)) {
      auto nl = b.create<tw::TaskLookupOp>(
          loc, lkp.getType(), map.lookup(lkp.getTable()),
          map.lookup(lkp.getIndices()), lkp.getTableAxesAttr(),
          lkp.getIdxAxesAttr(), lkp.getBoundsAttr());
      map.map(lkp.getRes(), nl.getRes());
      continue;
    }
    if (auto pl = dyn_cast<tl::PtrLoadOp>(op)) {
      std::string pTy =
          "!weft_kernel.pointer<" + weftScalarFromDtypeCode(pl.getElemDtype()) +
          ">";
      auto npl = b.create<tw::TaskPtrLoadOp>(
          loc, pl.getType(), map.lookup(pl.getPtr()),
          map.lookup(pl.getOffsets()), map.lookup(pl.getMask()),
          map.lookup(pl.getOther()), b.getStringAttr(pTy), pl.getAxesAttr());
      map.map(pl.getRes(), npl.getRes());
      continue;
    }
    if (auto ps = dyn_cast<tl::PtrStoreOp>(op)) {
      std::string pTy =
          "!weft_kernel.pointer<" + weftScalarFromDtypeCode(ps.getElemDtype()) +
          ">";
      b.create<tw::TaskPtrStoreOp>(
          loc, map.lookup(ps.getPtr()), map.lookup(ps.getOffsets()),
          map.lookup(ps.getMask()), map.lookup(ps.getValue()),
          b.getStringAttr(pTy), ps.getAxesAttr());
      continue;
    }
    if (auto pa = dyn_cast<tl::PtrAtomicOp>(op)) {
      std::string pTy =
          "!weft_kernel.pointer<" + weftScalarFromDtypeCode(pa.getElemDtype()) +
          ">";
      auto npa = b.create<tw::TaskPtrAtomicOp>(
          loc, pa.getType(), map.lookup(pa.getPtr()),
          map.lookup(pa.getOffsets()), map.lookup(pa.getMask()),
          map.lookup(pa.getValue()), map.lookup(pa.getCompare()),
          b.getStringAttr(pTy), pa.getKindAttr(), pa.getOrderingAttr(),
          pa.getAxesAttr());
      map.map(pa.getRes(), npa.getRes());
      continue;
    }
    if (auto ext = dyn_cast<tl::ExtractOp>(op)) {
      SmallVector<Value, 4> idxVals;
      for (Value v : ext.getIndices())
        idxVals.push_back(map.lookup(v));
      auto next = b.create<tw::TaskExtractOp>(
          loc, ext.getType(), map.lookup(ext.getInput()), idxVals,
          ext.getInAxesAttr(), ext.getSelectorsAttr(), ext.getIndexTypesAttr(),
          ext.getOutAxesAttr(), ext.getElemEncodingAttr());
      map.map(ext.getRes(), next.getRes());
      continue;
    }
    if (auto upd = dyn_cast<tl::UpdateOp>(op)) {
      SmallVector<Value, 4> idxVals;
      for (Value v : upd.getIndices())
        idxVals.push_back(map.lookup(v));
      auto nupd = b.create<tw::TaskUpdateOp>(
          loc, upd.getType(), map.lookup(upd.getOrig()),
          map.lookup(upd.getValue()), idxVals, upd.getOrigAxesAttr(),
          upd.getValAxesAttr(), upd.getIndexTypesAttr(),
          upd.getSelectorsAttr());
      map.map(upd.getRes(), nupd.getRes());
      continue;
    }
    if (auto rsh = dyn_cast<tl::ReshapeOp>(op)) {
      auto nr = b.create<tw::TaskReshapeOp>(
          loc, rsh.getType(), map.lookup(rsh.getInput()), rsh.getInAxesAttr(),
          rsh.getOrderAttr(), rsh.getOutAxesAttr(), rsh.getElemEncodingAttr());
      map.map(rsh.getRes(), nr.getRes());
      continue;
    }
    if (auto un = dyn_cast<tl::UnaryOp>(op)) {
      auto nu = b.create<tw::TaskUnaryOp>(
          loc, un.getType(), map.lookup(un.getInput()), un.getKindAttr(),
          un.getAxesAttr());
      propagateNumericalFlags({un}, nu, fallbackFm);
      map.map(un.getRes(), nu.getRes());
      continue;
    }
    if (auto bin = dyn_cast<tl::BinaryOp>(op)) {
      if (bin.getType().isIndex() && bin.getLhs().getType().isIndex() &&
          bin.getRhs().getType().isIndex()) {
        StringRef k = bin.getKind();
        Value lhs = map.lookup(bin.getLhs());
        Value rhs = map.lookup(bin.getRhs());
        if (k == "add") {
          map.map(bin.getRes(), b.create<arith::AddIOp>(loc, lhs, rhs));
          continue;
        }
        if (k == "sub") {
          map.map(bin.getRes(), b.create<arith::SubIOp>(loc, lhs, rhs));
          continue;
        }
        if (k == "mul") {
          map.map(bin.getRes(), b.create<arith::MulIOp>(loc, lhs, rhs));
          continue;
        }
      }
      auto nb = b.create<tw::TaskBinaryOp>(
          loc, bin.getType(), map.lookup(bin.getLhs()),
          map.lookup(bin.getRhs()), bin.getKindAttr(), bin.getLhsAxesAttr(),
          bin.getRhsAxesAttr(), bin.getOutAxesAttr());
      propagateNumericalFlags({bin}, nb, fallbackFm);
      map.map(bin.getRes(), nb.getRes());
      continue;
    }
    if (auto cmp = dyn_cast<tl::CompareOp>(op)) {
      auto nc = b.create<tw::TaskCompareOp>(
          loc, cmp.getType(), map.lookup(cmp.getLhs()),
          map.lookup(cmp.getRhs()), cmp.getPredicateAttr(),
          cmp.getLhsAxesAttr(), cmp.getRhsAxesAttr(), cmp.getOutAxesAttr());
      map.map(cmp.getRes(), nc.getRes());
      continue;
    }
    if (auto sel = dyn_cast<tl::SelectOp>(op)) {
      auto ns = b.create<tw::TaskSelectOp>(
          loc, sel.getType(), map.lookup(sel.getCond()),
          map.lookup(sel.getTrueVal()), map.lookup(sel.getFalseVal()),
          sel.getCondAxesAttr(), sel.getTrueAxesAttr(), sel.getFalseAxesAttr(),
          sel.getOutAxesAttr(), sel.getElemEncodingAttr());
      propagateNumericalFlags({sel}, ns, fallbackFm);
      map.map(sel.getRes(), ns.getRes());
      continue;
    }
    if (auto cst = dyn_cast<tl::CastOp>(op)) {
      if (cst.getType().isIndex()) {
        std::function<Value(Value, unsigned)> tryIdx = [&](Value v,
                                                           unsigned depth) -> Value {
          if (!v || depth > 16)
            return {};
          if (v.getType().isIndex())
            return map.lookupOrNull(v);
          if (auto c = v.getDefiningOp<tl::ConstOp>()) {
            int64_t iv = 0;
            if (!isa<ShapedType>(c.getType()) &&
                c.getType().isIntOrIndex() &&
                !c.getLit().trim().getAsInteger(10, iv)) {
              return b.create<arith::ConstantIndexOp>(loc, iv);
            }
            return {};
          }
          if (auto ic = v.getDefiningOp<tl::CastOp>()) {
            if (ic.getInput().getType().isIndex() ||
                ic.getInput().getType().isInteger(64))
              return tryIdx(ic.getInput(), depth + 1);
            return {};
          }
          if (auto bn = v.getDefiningOp<tl::BinaryOp>()) {
            if (!isa<ShapedType>(bn.getType()) &&
                bn.getType().isInteger(64)) {
              StringRef k = bn.getKind();
              if (k == "add" || k == "sub" || k == "mul") {
                Value l = tryIdx(bn.getLhs(), depth + 1);
                Value r = tryIdx(bn.getRhs(), depth + 1);
                if (l && r) {
                  if (k == "add")
                    return b.create<arith::AddIOp>(loc, l, r);
                  if (k == "sub")
                    return b.create<arith::SubIOp>(loc, l, r);
                  return b.create<arith::MulIOp>(loc, l, r);
                }
              }
            }
          }
          return {};
        };
        if (Value idxVal = tryIdx(cst.getInput(), 0)) {
          map.map(cst.getRes(), idxVal);
          continue;
        }
      }
      auto nc = b.create<tw::TaskCastOp>(
          loc, cst.getType(), map.lookup(cst.getInput()), cst.getOpKindAttr(),
          cst.getAxesAttr());
      map.map(cst.getRes(), nc.getRes());
      continue;
    }
    if (auto nar = dyn_cast<tl::NarrowOp>(op)) {
      auto nn = b.create<tw::TaskNarrowOp>(
          loc, nar.getType(), map.lookup(nar.getInput()), nar.getRoundingAttr(),
          nar.getSaturateAttr(), nar.getAxesAttr());
      map.map(nar.getRes(), nn.getRes());
      continue;
    }
    if (auto bc = dyn_cast<tl::BitcastOp>(op)) {
      auto nbc = b.create<tw::TaskBitcastOp>(
          loc, bc.getType(), map.lookup(bc.getInput()), bc.getAxesAttr());
      map.map(bc.getRes(), nbc.getRes());
      continue;
    }
    if (auto f2 = dyn_cast<tl::Fold2Op>(op)) {
      auto nf2 = b.create<tw::TaskFold2Op>(
          loc, f2.getType(), map.lookup(f2.getInput()), f2.getAxesAttr());
      map.map(f2.getRes(), nf2.getRes());
      continue;
    }
    if (auto red = dyn_cast<tl::ReduceOp>(op)) {
      auto nr = b.create<tw::TaskReduceOp>(
          loc, red.getType(), map.lookup(red.getInput()), red.getKindAttr(),
          red.getAxisAttr(), red.getInAxesAttr(), red.getOutAxesAttr());
      propagateNumericalFlags({red}, nr, fallbackFm);
      map.map(red.getRes(), nr.getRes());
      continue;
    }
    if (auto mg = dyn_cast<tl::MacGroupsOp>(op)) {
      auto nmg = b.create<tw::TaskMacGroupsOp>(
          loc, mg.getType(), map.lookup(mg.getLhs()), map.lookup(mg.getRhs()),
          mg.getGroupAttr(), mg.getLhsAxesAttr(), mg.getRhsAxesAttr(),
          mg.getOutAxesAttr());
      map.map(mg.getRes(), nmg.getRes());
      continue;
    }
    if (auto con = dyn_cast<tc::ContractOp>(op)) {
      std::string accCode = weftScalarFromDtypeCode(con.getAccType());
      Type accMlirTy = resolveWeftAccMlirType(b, accCode);
      const auto *cm = target.services.get<tc::CpuMachine>();
      bool isRiscv = cm && cm->desc.isRiscv;
      auto widenBf16ForRiscv = [&](Value v, DenseI64ArrayAttr axes) -> Value {
        if (!isRiscv || !accMlirTy.isF32())
          return v;
        if (auto rtt = dyn_cast<RankedTensorType>(v.getType())) {
          if (rtt.getElementType().isBF16()) {
            auto f32Rtt = RankedTensorType::get(rtt.getShape(), b.getF32Type());
            return b.create<tw::TaskCastOp>(loc, f32Rtt, v,
                                            b.getStringAttr("cast"), axes);
          }
        }
        return v;
      };
      std::string implId =
          resolveMaterializedContractionImpl(con, /*isDot=*/false);
      StringRef eng = con.getEngine();
      StringAttr engineAttr =
          implId == tilelang_weft::abi::weft::kImplBrgemmF32
              ? b.getStringAttr("onednn-brgemm-f32")
              : b.getStringAttr(eng);
      Value lhsVal =
          widenBf16ForRiscv(map.lookup(con.getLhs()), con.getLhsAxesAttr());
      Value rhsVal =
          widenBf16ForRiscv(map.lookup(con.getRhs()), con.getRhsAxesAttr());
      auto nc = b.create<tw::TaskContractOp>(
          loc, con.getType(), lhsVal, rhsVal, con.getLhsAxesAttr(),
          con.getRhsAxesAttr(), con.getOutAxesAttr(), con.getOverAttr(),
          b.getStringAttr(accCode), TypeAttr::get(accMlirTy), engineAttr,
          con.getAllowSubnormalFtzAttr());
      nc->setAttr("ci.implementation", b.getStringAttr(implId));
      if (auto sem = con->getAttr("ci.semantics"))
        nc->setAttr("ci.semantics", sem);
      propagateNumericalFlags({con}, nc, fallbackFm);
      map.map(con.getRes(), nc.getRes());
      continue;
    }
    if (auto dot = dyn_cast<tc::DotOp>(op)) {
      std::string accCode = weftScalarFromDtypeCode(dot.getAccType());
      Type accMlirTy = resolveWeftAccMlirType(b, accCode);
      const auto *cm = target.services.get<tc::CpuMachine>();
      bool isRiscv = cm && cm->desc.isRiscv;
      auto widenBf16ForRiscv = [&](Value v, DenseI64ArrayAttr axes) -> Value {
        if (!isRiscv || !accMlirTy.isF32())
          return v;
        if (auto rtt = dyn_cast<RankedTensorType>(v.getType())) {
          if (rtt.getElementType().isBF16()) {
            auto f32Rtt = RankedTensorType::get(rtt.getShape(), b.getF32Type());
            return b.create<tw::TaskCastOp>(loc, f32Rtt, v,
                                            b.getStringAttr("widen"), axes);
          }
        }
        return v;
      };
      std::string implId =
          resolveMaterializedContractionImpl(dot, /*isDot=*/true);
      Value lhsVal =
          widenBf16ForRiscv(map.lookup(dot.getLhs()), dot.getLhsAxesAttr());
      Value rhsVal =
          widenBf16ForRiscv(map.lookup(dot.getRhs()), dot.getRhsAxesAttr());
      auto nd = b.create<tw::TaskDotOp>(
          loc, dot.getType(), lhsVal, rhsVal, dot.getLhsAxesAttr(),
          dot.getRhsAxesAttr(), dot.getOutAxesAttr(), dot.getOverAttr(),
          b.getStringAttr(accCode), TypeAttr::get(accMlirTy), dot.getEngineAttr(),
          dot.getAllowSubnormalFtzAttr());
      nd->setAttr("ci.implementation", b.getStringAttr(implId));
      if (auto sem = dot->getAttr("ci.semantics"))
        nd->setAttr("ci.semantics", sem);
      propagateNumericalFlags({dot}, nd, fallbackFm);
      map.map(dot.getRes(), nd.getRes());
      continue;
    }
    if (auto loop = dyn_cast<tl::ForOp>(op)) {
      SmallVector<Value, 4> initVals;
      for (Value v : loop.getInits())
        initVals.push_back(map.lookup(v));
      auto nfor = b.create<tw::TaskForOp>(
          loc, loop.getResultTypes(), map.lookup(loop.getLb()),
          map.lookup(loop.getUb()), map.lookup(loop.getStep()), initVals,
          loop.getIterAxesAttr(), loop.getIterEncodingsAttr(),
          loop.getNumStagesAttr(), loop.getHasPipelineAttr());
      if (failed(cloneSubRegion(loop.getBody(), nfor.getBody())))
        return failure();
      for (auto [oldR, newR] : llvm::zip(loop.getResults(), nfor.getResults()))
        map.map(oldR, newR);
      continue;
    }
    if (auto ifOp = dyn_cast<tl::IfOp>(op)) {
      auto nif = b.create<tw::TaskIfOp>(
          loc, ifOp.getResultTypes(), map.lookup(ifOp.getCond()),
          ifOp.getResAxesAttr(), ifOp.getResEncodingsAttr());
      if (failed(cloneSubRegion(ifOp.getThenRegion(), nif.getThenRegion())))
        return failure();
      if (!ifOp.getElseRegion().empty()) {
        if (failed(cloneSubRegion(ifOp.getElseRegion(), nif.getElseRegion())))
          return failure();
      }
      for (auto [oldR, newR] : llvm::zip(ifOp.getResults(), nif.getResults()))
        map.map(oldR, newR);
      continue;
    }
    if (auto yld = dyn_cast<tl::YieldOp>(op)) {
      SmallVector<Value, 4> vals;
      for (Value v : yld.getValues())
        vals.push_back(map.lookup(v));
      b.create<tw::TaskYieldOp>(loc, vals, yld.getValAxesAttr(),
                                yld.getValEncodingsAttr());
      continue;
    }
    if (auto dom = dyn_cast<tl::DomainOp>(op)) {
      auto ndom = b.create<tw::TaskDomainOp>(
          loc, b.getIndexType(), map.lookup(dom.getParent()),
          map.lookup(dom.getExtent()), map.lookup(dom.getPart()),
          map.lookup(dom.getMult()), dom.getParentTypeAttr(),
          dom.getDomainTypeAttr());
      map.map(dom.getRes(), ndom.getRes());
      continue;
    }
    if (auto lvl = dyn_cast<tl::LevelOp>(op)) {
      SmallVector<Value, 4> carriedVals;
      for (Value v : lvl.getCarried())
        carriedVals.push_back(map.lookup(v));
      auto nlvl = b.create<tw::TaskLevelOp>(
          loc, lvl.getResultTypes(), map.lookup(lvl.getDomain()), carriedVals,
          lvl.getDomainTypeAttr(), lvl.getPointTypeAttr(),
          lvl.getCarriedAxesAttr(), lvl.getCarriedEncodingsAttr(),
          lvl.getStateAxesAttr(), lvl.getStateEncodingsAttr(),
          lvl.getStagedAxesAttr(), lvl.getStagedEncodingsAttr());
      if (failed(cloneSubRegion(lvl.getStateRegion(), nlvl.getStateRegion())) ||
          failed(cloneSubRegion(lvl.getStagedRegion(), nlvl.getStagedRegion())) ||
          failed(cloneSubRegion(lvl.getBodyRegion(), nlvl.getBodyRegion())))
        return failure();
      for (auto [oldR, newR] : llvm::zip(lvl.getResults(), nlvl.getResults()))
        map.map(oldR, newR);
      continue;
    }
    if (auto by = dyn_cast<tl::BirthsYieldOp>(op)) {
      SmallVector<Value, 4> vals;
      for (Value v : by.getValues())
        vals.push_back(map.lookup(v));
      b.create<tw::TaskBirthsYieldOp>(loc, vals, by.getValAxesAttr(),
                                      by.getValEncodingsAttr());
      continue;
    }
    if (auto ho = dyn_cast<tl::HandoffOp>(op)) {
      SmallVector<Value, 4> vals;
      for (Value v : ho.getValues())
        vals.push_back(map.lookup(v));
      b.create<tw::TaskHandoffOp>(loc, vals, ho.getValAxesAttr(),
                                  ho.getValEncodingsAttr());
      continue;
    }
    if (auto sc = dyn_cast<tl::ScanOp>(op)) {
      SmallVector<Value, 4> inVals;
      for (Value v : sc.getInputs())
        inVals.push_back(map.lookup(v));
      auto nsc = b.create<tw::TaskScanOp>(
          loc, sc.getResultTypes(), inVals, sc.getAxisAttr(),
          sc.getReverseAttr(), sc.getInAxesAttr());
      if (failed(cloneSubRegion(sc.getBody(), nsc.getBody())))
        return failure();
      for (auto [oldR, newR] : llvm::zip(sc.getResults(), nsc.getResults()))
        map.map(oldR, newR);
      continue;
    }
    if (auto sy = dyn_cast<tl::ScanYieldOp>(op)) {
      SmallVector<Value, 4> vals;
      for (Value v : sy.getValues())
        vals.push_back(map.lookup(v));
      b.create<tw::TaskScanYieldOp>(loc, vals);
      continue;
    }
    if (auto rr = dyn_cast<tl::ReduceRegionOp>(op)) {
      SmallVector<Value, 4> inVals;
      for (Value v : rr.getInputs())
        inVals.push_back(map.lookup(v));
      auto nrr = b.create<tw::TaskReduceRegionOp>(
          loc, rr.getResultTypes(), inVals, rr.getAxisAttr(),
          rr.getInAxesAttr(), rr.getOutAxesAttr());
      if (failed(cloneSubRegion(rr.getBody(), nrr.getBody())))
        return failure();
      for (auto [oldR, newR] : llvm::zip(rr.getResults(), nrr.getResults()))
        map.map(oldR, newR);
      continue;
    }
    if (auto ry = dyn_cast<tl::ReduceYieldOp>(op)) {
      SmallVector<Value, 4> vals;
      for (Value v : ry.getValues())
        vals.push_back(map.lookup(v));
      b.create<tw::TaskReduceYieldOp>(loc, vals);
      continue;
    }
    if (auto hlp = dyn_cast<tl::HelperOp>(op)) {
      BoolAttr noinlAttr =
          (forceHelperOutline || hlp.getNoinline()) ? b.getBoolAttr(true)
                                                    : hlp.getNoinlineAttr();
      auto nhlp = b.create<tw::TaskHelperOp>(
          loc, hlp.getResultTypes(), hlp.getNameAttr(), noinlAttr,
          hlp.getResTypesStrAttr());
      if (failed(cloneSubRegion(hlp.getBody(), nhlp.getBody())))
        return failure();
      for (auto [oldR, newR] : llvm::zip(hlp.getResults(), nhlp.getResults()))
        map.map(oldR, newR);
      continue;
    }
    if (auto hr = dyn_cast<tl::HelperReturnOp>(op)) {
      SmallVector<Value, 4> vals;
      for (Value v : hr.getValues())
        vals.push_back(map.lookup(v));
      b.create<tw::TaskHelperReturnOp>(loc, vals, hr.getValTypesStrAttr());
      continue;
    }
    return op.emitError("unhandled operation during LowerToWeft: ")
           << op.getName();
  }
  return success();
}

struct BindSupplyToWeftPass
    : public PassWrapper<BindSupplyToWeftPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(BindSupplyToWeftPass)

  explicit BindSupplyToWeftPass(TargetProfile profile)
      : target(std::move(profile)) {}

  void getDependentDialects(DialectRegistry &registry) const override {
    registry.insert<tw::WeftHostDialect, arith::ArithDialect>();
  }

  TargetProfile target;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    SmallVector<ts::ProgramOp, 1> progs;
    mod.walk([&](ts::ProgramOp p) { progs.push_back(p); });
    for (ts::ProgramOp sp : progs) {
      OpBuilder b(sp);
      Location loc = sp.getLoc();
      std::string kernelSym = ("tilelang_" + sp.getSymName()).str();

      auto parsedAbi = llvm::json::parse(sp.getAbiJson());
      if (!parsedAbi || !parsedAbi->getAsArray()) {
        sp.emitError("invalid abi_json on tl_supply.program");
        signalPassFailure();
        return;
      }
      const llvm::json::Array &abiArr = *parsedAbi->getAsArray();

      llvm::DenseMap<int64_t, tl::ViewDeclOp> viewDecls;
      llvm::DenseMap<int64_t, tl::PtrDeclOp> ptrDecls;
      sp.walk([&](tl::ViewDeclOp vd) { viewDecls[vd.getSlot()] = vd; });
      sp.walk([&](tl::PtrDeclOp pd) { ptrDecls[pd.getSlot()] = pd; });

      SmallVector<Attribute, 8> argNameAttrs, argTypeAttrs, fullAccessAttrs;
      SmallVector<int64_t, 8> fullAliases;
      SmallVector<Attribute, 8> userCTypes, userKinds;
      SmallVector<int64_t, 8> userIndices;
      int64_t bufCounter = 0, scalarCounter = 0, totalStrideVals = 0;

      ArrayRef<Attribute> srcArgNames = sp.getArgNames().getValue();
      ArrayRef<Attribute> accessAttrs = sp.getArgAccess().getValue();
      ArrayRef<int64_t> aliasVals = sp.getArgAliases();
      size_t numUser = abiArr.size();
      for (size_t i = 0; i < numUser; ++i) {
        const auto *obj = abiArr[i].getAsObject();
        StringRef kind = obj->getString("kind").value_or("view");
        if (kind == "shape_param")
          continue;
        StringRef dt = obj->getString("dtype").value_or("f32");
        StringRef accMode = cast<StringAttr>(accessAttrs[i]).getValue();
        bool writable = (accMode == "write" || accMode == "readwrite");
        StringAttr origName =
            i < srcArgNames.size()
                ? cast<StringAttr>(srcArgNames[i])
                : b.getStringAttr("a" + std::to_string(i));
        argNameAttrs.push_back(origName);
        fullAccessAttrs.push_back(b.getStringAttr(accMode));
        fullAliases.push_back(aliasVals[i]);

        if (kind == "view") {
          auto it = viewDecls.find(static_cast<int64_t>(i));
          if (it == viewDecls.end()) {
            sp.emitError("missing tl_tile.view_decl for ABI view slot ") << i;
            signalPassFailure();
            return;
          }
          tl::ViewDeclOp vd = it->second;
          std::string vTy = formatWeftShapedContainer(
              "view", vd.getElemDtype(), vd.getEncodingKind(), vd.getLayoutId(),
              vd.getEncodingParams(), vd.getShape(), vd.getAxes());
          argTypeAttrs.push_back(b.getStringAttr(vTy));
          std::string cBase = cBaseTypeFromDtypeCode(dt);
          userCTypes.push_back(
              b.getStringAttr((writable ? "" : "const ") + cBase + " *"));
          userKinds.push_back(b.getStringAttr("buf"));
          userIndices.push_back(bufCounter++);
          if (llvm::is_contained(sp.getStridedSlots(), static_cast<int64_t>(i)))
            totalStrideVals += static_cast<int64_t>(vd.getShape().size());
        } else if (kind == "pointer") {
          std::string pTy =
              "!weft_kernel.pointer<" + weftScalarFromDtypeCode(dt) + ">";
          argTypeAttrs.push_back(b.getStringAttr(pTy));
          std::string cBase = cBaseTypeFromDtypeCode(dt);
          userCTypes.push_back(
              b.getStringAttr((writable ? "" : "const ") + cBase + " *"));
          userKinds.push_back(b.getStringAttr("buf"));
          userIndices.push_back(bufCounter++);
        } else {
          argTypeAttrs.push_back(b.getStringAttr(weftScalarFromDtypeCode(dt)));
          userCTypes.push_back(b.getStringAttr(cBaseTypeFromDtypeCode(dt)));
          userKinds.push_back(b.getStringAttr("scalar"));
          userIndices.push_back(scalarCounter++);
        }
      }

      int64_t pidCount = sp.getPidCount();
      for (int64_t p = 0; p < pidCount; ++p) {
        argNameAttrs.push_back(
            b.getStringAttr("__triton_pid_" + std::to_string(p)));
        argTypeAttrs.push_back(b.getStringAttr("index"));
        fullAccessAttrs.push_back(b.getStringAttr("none"));
        fullAliases.push_back(-1);
      }

      SmallVector<Attribute, 4> stridedArgNames;
      for (int64_t slot : sp.getStridedSlots()) {
        if (slot >= 0 && static_cast<size_t>(slot) < srcArgNames.size())
          stridedArgNames.push_back(srcArgNames[slot]);
        else
          stridedArgNames.push_back(
              b.getStringAttr("a" + std::to_string(slot)));
      }

      auto wp = b.create<tw::ProgramOp>(
          loc, b.getStringAttr(kernelSym), sp.getAbiJsonAttr(),
          sp.getGridJsonAttr(), sp.getShapeSymbolsAttr(),
          sp.getStridedSlotsAttr(), sp.getPidCountAttr(),
          sp.getCpuNumThreadsAttr(), sp.getWorkGrainAttr(),
          sp.getTuningRowsJsonAttr(), sp.getArenaBytesAttr());
      if (auto dm = sp->getAttr("denormal-fp-math"))
        wp->setAttr("denormal-fp-math", dm);

      // Region 0: task.weftir
      Block *taskRegBlk = new Block();
      wp.getTask().push_back(taskRegBlk);
      OpBuilder tb(taskRegBlk, taskRegBlk->end());
      sp.walk([&](tl::EncodingDeclOp ed) {
        tb.create<tw::EncodingDeclOp>(
            ed.getLoc(), ed.getSymNameAttr(), ed.getBitOrderAttr(),
            ed.getByteOrderAttr(), ed.getAlignmentAttr(), ed.getElementsAttr(),
            ed.getStorageBitsAttr(), ed.getFieldNamesAttr(),
            ed.getFieldTypesAttr(), ed.getFieldShapesAttr(),
            ed.getFieldLayoutsAttr(), ed.getFieldBitOffsetsAttr(),
            ed.getFieldStorageBitsAttr(), ed.getPaddingAttr());
      });
      sp.walk([&](tl::DeriveDeclOp dd) {
        tb.create<tw::DeriveDeclOp>(
            dd.getLoc(), dd.getSymNameAttr(), dd.getSourceFamilyAttr(),
            dd.getResultFamilyAttr(), dd.getLayoutIdentityAttr(),
            dd.getParameterNamesAttr(), dd.getParameterValuesAttr(),
            dd.getShapeAttr(), dd.getAxesAttr(), dd.getRowsAttr(),
            dd.getFieldChunksAttr());
      });

      auto tk = tb.create<tw::TaskKernelOp>(
          loc, tb.getStringAttr(kernelSym), sp.getSourceLocAttr(),
          tb.getArrayAttr(argNameAttrs), tb.getArrayAttr(argTypeAttrs),
          tb.getArrayAttr(fullAccessAttrs),
          tb.getDenseI64ArrayAttr(fullAliases), sp.getShapeSymbolsAttr(),
          tb.getArrayAttr(stridedArgNames));
      if (auto dm = sp->getAttr("denormal-fp-math"))
        tk->setAttr("denormal-fp-math", dm);

      Block *tkBody = new Block();
      tk.getBody().push_back(tkBody);
      Block &srcBody = sp.getBody().front();
      IRMapping map;
      for (BlockArgument arg : srcBody.getArguments()) {
        BlockArgument nArg = tkBody->addArgument(arg.getType(), arg.getLoc());
        map.map(arg, nArg);
      }
      llvm::StringMap<Value> symMap;
      for (Attribute a : sp.getShapeSymbols()) {
        StringRef sName = cast<StringAttr>(a).getValue();
        BlockArgument sArg = tkBody->addArgument(tb.getIndexType(), loc);
        symMap[sName] = sArg;
      }
      BlockArgument rootDomArg = tkBody->addArgument(tb.getIndexType(), loc);
      symMap["__root_domain__"] = rootDomArg;

      bool forceOutline = false;
      if (auto vs = sp->getAttrOfType<DictionaryAttr>(
              tilelang_weft::abi::supply::kVectorScheduleAttr)) {
        wp->setAttr(tilelang_weft::abi::supply::kVectorScheduleAttr, vs);
        if (auto oAttr = vs.getAs<BoolAttr>("outline"))
          forceOutline = oAttr.getValue();
      }
      int64_t pipelineStages = std::max<int64_t>(1, sp.getPipelineStages());
      if (auto ps = sp->getAttrOfType<IntegerAttr>(
              tilelang_weft::abi::supply::kPipelineStagesAttr)) {
        pipelineStages = std::max<int64_t>(1, ps.getInt());
      }
      wp->setAttr(tilelang_weft::abi::supply::kPipelineStagesAttr,
                  b.getI64IntegerAttr(pipelineStages));
      if (!sp.getResidency().empty()) {
        wp->setAttr(tilelang_weft::abi::supply::kResidencyAttr,
                    sp.getResidencyAttr());
      }
      StringAttr chosenCe = sp->getAttrOfType<StringAttr>(
          tilelang_weft::abi::cpu::kContractionEngineAttr);
      if (!chosenCe) {
        sp.walk([&](Operation *inner) {
          if (!chosenCe) {
            chosenCe = inner->getAttrOfType<StringAttr>(
                tilelang_weft::abi::cpu::kContractionEngineAttr);
          }
        });
      }
      if (chosenCe) {
        wp->setAttr(tilelang_weft::abi::cpu::kContractionEngineAttr, chosenCe);
      }
      int64_t barrierSplit = 0;
      if (auto bs = sp->getAttrOfType<IntegerAttr>(
              tilelang_weft::abi::tile::kBarrierSplitAttr)) {
        barrierSplit = std::max<int64_t>(0, bs.getInt());
        wp->setAttr(tilelang_weft::abi::tile::kBarrierSplitAttr,
                    b.getI64IntegerAttr(barrierSplit));
      }

      if (failed(lowerBlockToWeft(srcBody, *tkBody, map, symMap, target,
                                  forceOutline))) {
        signalPassFailure();
        return;
      }
      tb.create<tw::EndOp>(loc);

      const auto *cm = target.services.get<tc::CpuMachine>();
      int64_t stackLim = cm ? std::max<int64_t>(4096, cm->desc.privateStackBytes)
                            : 65536;

      SmallVector<int64_t, 4> rowGrains, rowThreads;
      if (auto parsedRows = llvm::json::parse(sp.getTuningRowsJson());
          parsedRows && parsedRows->getAsArray()) {
        for (const auto &rv : *parsedRows->getAsArray()) {
          if (const auto *ro = rv.getAsObject()) {
            rowGrains.push_back(
                ro->getInteger("grain").value_or(sp.getWorkGrain()));
            rowThreads.push_back(
                ro->getInteger("threads").value_or(sp.getCpuNumThreads()));
          }
        }
      }
      if (rowGrains.empty()) {
        rowGrains.push_back(std::max<int64_t>(1, sp.getWorkGrain()));
        rowThreads.push_back(std::max<int64_t>(1, sp.getCpuNumThreads()));
      }

      // Region 1: host.c
      Block *hostRegBlk = new Block();
      wp.getHost().push_back(hostRegBlk);
      OpBuilder hb(hostRegBlk, hostRegBlk->end());
      auto hEntry = hb.create<tw::HostEntryOp>(
          loc, hb.getStringAttr(kernelSym), sp.getArenaBytesAttr(),
          hb.getI64IntegerAttr(stackLim));
      Block *hBody = new Block();
      hEntry.getBody().push_back(hBody);
      OpBuilder hbb(hBody, hBody->end());
      hbb.create<tw::HostDispatchGridOp>(
          loc, hbb.getStringAttr(kernelSym), hbb.getArrayAttr(userCTypes),
          hbb.getArrayAttr(userKinds), hbb.getDenseI64ArrayAttr(userIndices),
          sp.getPidCountAttr(),
          hbb.getI64IntegerAttr(sp.getShapeSymbols().size()),
          hbb.getI64IntegerAttr(totalStrideVals), sp.getCpuNumThreadsAttr(),
          sp.getWorkGrainAttr(), hbb.getI64IntegerAttr(64),
          hbb.getI64IntegerAttr(barrierSplit),
          hbb.getDenseI64ArrayAttr(rowGrains),
          hbb.getDenseI64ArrayAttr(rowThreads));
      hbb.create<tw::HostEndOp>(loc);
      hb.create<tw::EndOp>(loc);

      sp.erase();
    }
  }
};

struct LegalizeWeftTaskPass
    : public PassWrapper<LegalizeWeftTaskPass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(LegalizeWeftTaskPass)

  void runOnOperation() override {
    bool ok = true;
    getOperation().walk([&](tw::TaskUnaryOp u) {
      if (!tilelang_weft::abi::tile::isPrimitiveWeftUnary(u.getKind())) {
        u.emitError("non-primitive weft_kernel.unary kind: ") << u.getKind();
        ok = false;
      }
    });
    if (!ok)
      signalPassFailure();
  }
};

struct PublishWeftPackagePass
    : public PassWrapper<PublishWeftPackagePass, OperationPass<ModuleOp>> {
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(PublishWeftPackagePass)

  explicit PublishWeftPackagePass(TargetProfile profile)
      : target(std::move(profile)) {}

  TargetProfile target;

  void runOnOperation() override {
    ModuleOp mod = getOperation();
    tw::ProgramOp prog;
    mod.walk([&](tw::ProgramOp p) { prog = p; });
    if (!prog) {
      mod.emitError("missing tl_weft.program at weft@callable");
      signalPassFailure();
      return;
    }

    auto abiVal = llvm::json::parse(prog.getAbiJson());
    auto gridVal = llvm::json::parse(prog.getGridJson());
    auto rowsVal = llvm::json::parse(prog.getTuningRowsJson());
    if (!abiVal || !gridVal || !rowsVal) {
      prog.emitError("corrupt JSON metadata on tl_weft.program");
      signalPassFailure();
      return;
    }

    llvm::json::Array shapeSyms, stridedSlots;
    for (Attribute a : prog.getShapeSymbols())
      shapeSyms.push_back(cast<StringAttr>(a).getValue().str());
    for (int64_t s : prog.getStridedSlots())
      stridedSlots.push_back(s);

    const auto *cm = target.services.get<tc::CpuMachine>();
    bool isRiscv = cm && cm->desc.isRiscv;
    int64_t stackLim =
        cm ? std::max<int64_t>(4096, cm->desc.privateStackBytes) : 65536;

    int64_t lmul = 1;
    int64_t unroll = 1;
    std::string lutMode = "none";
    bool outline = false;
    if (auto vs = prog->getAttrOfType<DictionaryAttr>(
            tilelang_weft::abi::supply::kVectorScheduleAttr)) {
      if (auto lAttr = vs.getAs<IntegerAttr>("lmul"))
        lmul = std::clamp<int64_t>(lAttr.getInt(), 1, 8);
      if (auto uAttr = vs.getAs<IntegerAttr>("unroll"))
        unroll = std::clamp<int64_t>(uAttr.getInt(), 1, 4);
      if (auto mAttr = vs.getAs<StringAttr>("lut_mode"))
        lutMode = mAttr.getValue().str();
      if (auto oAttr = vs.getAs<BoolAttr>("outline"))
        outline = oAttr.getValue();
    }

    int64_t pipelineDepth = 1;
    if (auto ps = prog->getAttrOfType<IntegerAttr>(
            tilelang_weft::abi::supply::kPipelineStagesAttr)) {
      pipelineDepth = std::clamp<int64_t>(ps.getInt(), 1, 4);
    }

    std::string residency = "";
    if (auto resAttr = prog->getAttrOfType<StringAttr>(
            tilelang_weft::abi::supply::kResidencyAttr)) {
      residency = resAttr.getValue().str();
    }

    std::string contractionEngine = "";
    if (auto ceAttr = prog->getAttrOfType<StringAttr>(
            tilelang_weft::abi::cpu::kContractionEngineAttr)) {
      contractionEngine = ceAttr.getValue().str();
    }

    llvm::json::Object metaObj;
    metaObj["lut_mode"] = lutMode;
    metaObj["outline"] = outline;
    metaObj["lmul_eighths"] = lmul * 8;
    metaObj["unroll"] = unroll;
    if (!contractionEngine.empty())
      metaObj["contraction_engine"] = contractionEngine;
    if (!residency.empty())
      metaObj["panel_residency"] = residency;

    bool has2DOuterContract = false;
    bool hasCarriedContractForLoop = false;
    prog.walk([&](Operation *inner) {
      if (isa<tw::TaskContractOp, tw::TaskDotOp>(inner) &&
          inner->getNumResults() > 0) {
        if (auto st = dyn_cast<ShapedType>(inner->getResult(0).getType())) {
          if (st.hasRank() && st.getRank() >= 2 && st.getDimSize(0) > 1 &&
              st.getDimSize(1) > 1) {
            has2DOuterContract = true;
            if (auto parentFor = inner->getParentOfType<tw::TaskForOp>()) {
              if (parentFor.getNumResults() > 0)
                hasCarriedContractForLoop = true;
            }
          }
        }
      }
    });

    int64_t effPipelineDepth =
        (isRiscv && has2DOuterContract &&
         (!hasCarriedContractForLoop || contractionEngine == "rvv-zvfbfwma"))
            ? int64_t(1)
            : pipelineDepth;
    int64_t effUnroll =
        (isRiscv && has2DOuterContract && contractionEngine == "rvv-zvfbfwma")
            ? int64_t(1)
            : unroll;
    metaObj["pipeline_depth"] = pipelineDepth;

    llvm::json::Object weftOpts;
    weftOpts["pipeline_depth"] = effPipelineDepth;
    if (isRiscv) {
      // 2D dense outer contractions manage their own multi-group RVV register
      // blocking inside `weft-riscv-select-dense-contractions` starting from m1.
      weftOpts["lmul_eighths"] = has2DOuterContract ? int64_t(8) : (lmul * 8);
      weftOpts["unroll"] = effUnroll;
      weftOpts["pointwise_issue_copies"] =
          effUnroll > 1 ? std::min<int64_t>(4, effUnroll) : int64_t(1);
      weftOpts["max_widening_combine_groups"] =
          (contractionEngine == "rvv-i16-narrow-acc") ? int64_t(4) : int64_t(2);
      weftOpts["private_stack_bytes"] = stackLim;
    } else if (contractionEngine == "onednn-brgemm-f32") {
      weftOpts["contraction_backend"] = "onednn";
    }
    weftOpts["schedule_meta"] = std::move(metaObj);

    llvm::json::Object pkg;
    pkg["version"] =
        static_cast<int64_t>(tilelang_weft::abi::weft::kWeftPackageSchemaVersion);
    pkg["symbol"] = prog.getSymName().str();
    pkg["host_entry"] = std::string(tilelang_weft::abi::weft::kHostEntrySymbol);
    pkg["host_entry_batch"] = "tilelang_host_entry_batch";
    pkg["dispatch_symbol"] =
        std::string(tilelang_weft::abi::weft::kHostRowDispatchSymbol);
    pkg["host_error"] = std::string(tilelang_weft::abi::weft::kHostErrorSymbol);
    pkg["abi"] = std::move(*abiVal);
    pkg["domain"] = llvm::json::Object{
        {"public_abi", *llvm::json::parse(prog.getAbiJson())},
        {"grid", std::move(*gridVal)},
        {"shape_symbols", llvm::json::Array(shapeSyms)},
        {"strided_slots", llvm::json::Array(stridedSlots)},
        {"pid_count", prog.getPidCount()},
    };
    pkg["shape_parameters"] = std::move(shapeSyms);
    pkg["strided_slots"] = std::move(stridedSlots);
    pkg["pid_count"] = prog.getPidCount();
    pkg["cpu_num_threads"] = prog.getCpuNumThreads();
    pkg["work_grain"] = prog.getWorkGrain();
    pkg["rows"] = std::move(*rowsVal);
    pkg["arena_bytes"] = prog.getArenaBytes();
    pkg["weft_options"] = std::move(weftOpts);

    std::string pkgStr;
    llvm::raw_string_ostream os(pkgStr);
    os << llvm::json::Value(std::move(pkg));
    OpBuilder b(mod.getContext());
    mod->setAttr(tilelang_weft::abi::weft::kPackageAttr,
                 b.getStringAttr(pkgStr));
  }
};

} // namespace

void addWeftBoundaryPasses(OpPassManager &pm, llvm::StringRef phase,
                           const TargetProfile &profile) {
  if (phase == "bound")
    pm.addPass(std::make_unique<BindSupplyToWeftPass>(profile));
  else if (phase == "legal")
    pm.addPass(std::make_unique<LegalizeWeftTaskPass>());
  else if (phase == "realized")
    addProofsAndAddressesPass(pm);
  else if (phase == "callable")
    pm.addPass(std::make_unique<PublishWeftPackagePass>(profile));
}

LogicalResult verifyWeftBoundary(ModuleOp mod, const TargetProfile &,
                                 llvm::StringRef phase) {
  if (failed(verify(mod)))
    return failure();
  bool ok = true;
  unsigned progs = 0;
  mod.walk([&](Operation *op) {
    StringRef name = op->getName().getStringRef();
    if (name.starts_with("tl_tile.") || name.starts_with("tl_cpu.") ||
        name.starts_with("tl_supply.")) {
      op->emitError("unlowered upstream dialect op in exits/weft: ") << name;
      ok = false;
    }
    if (auto p = dyn_cast<tw::ProgramOp>(op))
      ++progs;
    if (isa<tw::TaskContractOp, tw::TaskDotOp>(op)) {
      if (!op->hasAttrOfType<StringAttr>("ci.implementation")) {
        op->emitError("weft contraction/dot op missing ci.implementation");
        ok = false;
      }
    }
    if ((phase == "legal" || phase == "realized" || phase == "callable")) {
      for (Type t : op->getResultTypes()) {
        Type elem = isa<ShapedType>(t) ? cast<ShapedType>(t).getElementType() : t;
        if (auto it = dyn_cast<IntegerType>(elem)) {
          if (it.getWidth() > 1 && it.isSignless()) {
            op->emitError("signless integer forbidden in legalized weft IR");
            ok = false;
          }
        }
      }
    }
    if ((phase == "realized" || phase == "callable") &&
        isa<tw::TaskKernelOp>(op)) {
      if (!op->hasAttr("tl_weft.addr_bits")) {
        op->emitError("missing address proof annotation at weft@") << phase;
        ok = false;
      }
    }
  });
  if (progs != 1) {
    mod.emitError("expected one tl_weft.program at weft@") << phase;
    return failure();
  }
  if (phase == "callable" &&
      !mod->hasAttrOfType<StringAttr>(tilelang_weft::abi::weft::kPackageAttr)) {
    mod.emitError("missing tl_weft.package manifest at weft@callable");
    return failure();
  }
  return success(ok);
}

} // namespace CI_UNIT_NAMESPACE
