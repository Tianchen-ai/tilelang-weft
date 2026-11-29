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
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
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
  return "size_t";
}

std::string joinI64List(ArrayRef<int64_t> vals) {
  SmallVector<std::string, 4> parts;
  parts.reserve(vals.size());
  for (int64_t v : vals)
    parts.push_back(std::to_string(v));
  return "[" + llvm::join(parts, ", ") + "]";
}

std::string formatWeftEncoding(StringRef elemDtype, StringRef encKind,
                               StringRef layoutId) {
  return ("!weft_kernel.encoding<\"" + elemDtype + "\", \"" + encKind +
          "\", \"" + layoutId + "\", []>")
      .str();
}

std::string formatWeftShapedContainer(StringRef mnemonic, StringRef elemDtype,
                                      StringRef encKind, StringRef layoutId,
                                      ArrayRef<int64_t> shape,
                                      ArrayRef<int64_t> axes) {
  return ("!weft_kernel." + mnemonic + "<" +
          formatWeftEncoding(elemDtype, encKind, layoutId) + ", " +
          joinI64List(shape) + ", " + joinI64List(axes) + ">")
      .str();
}

std::string selectContractImplementation(tc::ContractOp op,
                                         const TargetProfile &target) {
  auto lhsSt = dyn_cast<ShapedType>(op.getLhs().getType());
  auto rhsSt = dyn_cast<ShapedType>(op.getRhs().getType());
  Type lElem = lhsSt ? lhsSt.getElementType() : Type{};
  Type rElem = rhsSt ? rhsSt.getElementType() : Type{};
  StringRef acc = op.getAccType();

  if (lElem && rElem && lElem.isBF16() && rElem.isBF16() && acc == "f32" &&
      target.features.count("zvfbfwma")) {
    return std::string(tilelang_weft::abi::weft::kImplRvvBf16Wma);
  }
  if (acc == "si32" && lElem && lElem.isInteger(8)) {
    if (target.features.count("spacemit_ime2") &&
        target.reuse >= Reuse::Vendor)
      return std::string(tilelang_weft::abi::weft::kImplIme2Dot);
    if (target.features.count("spacemit_ime1") &&
        target.reuse >= Reuse::Vendor)
      return std::string(tilelang_weft::abi::weft::kImplIme1Dot);
  }
  if (lElem && rElem && lElem.isF32() && rElem.isF32() && acc == "f32" &&
      target.features.count("weft_brgemm_f32") &&
      target.reuse >= Reuse::Vendor) {
    return std::string(tilelang_weft::abi::weft::kImplBrgemmF32);
  }
  return std::string(tilelang_weft::abi::weft::kImplSimdFma);
}

LogicalResult lowerBlockToWeft(
    Block &srcBlock, Block &dstBlock, IRMapping &map,
    const llvm::StringMap<Value> &symMap, const TargetProfile &target) {
  OpBuilder b(&dstBlock, dstBlock.end());
  auto fallbackFm = target.numerical.defaultFastMath;

  for (Operation &op : srcBlock.getOperations()) {
    Location loc = op.getLoc();
    if (isa<ts::EndOp>(op)) {
      b.create<tw::TaskEndOp>(loc);
      continue;
    }
    if (auto sym = dyn_cast<tl::SymbolOp>(op)) {
      auto it = symMap.find(sym.getName());
      if (it == symMap.end())
        return sym.emitError("undeclared shape_symbol: ") << sym.getName();
      map.map(sym.getRes(), it->second);
      continue;
    }
    if (auto vd = dyn_cast<tl::ViewDeclOp>(op)) {
      map.map(vd.getRes(), map.lookup(vd.getRaw()));
      continue;
    }
    if (auto pd = dyn_cast<tl::PtrDeclOp>(op)) {
      map.map(pd.getRes(), map.lookup(pd.getRaw()));
      continue;
    }
    if (auto cst = dyn_cast<tl::ConstOp>(op)) {
      auto nc = b.create<tw::TaskConstOp>(loc, cst.getType(), cst.getLitAttr());
      map.map(cst.getRes(), nc.getRes());
      continue;
    }
    if (auto fill = dyn_cast<tl::FillTileOp>(op)) {
      auto nw = b.create<tw::TaskNewOp>(loc, fill.getType(),
                                        map.lookup(fill.getScalar()),
                                        fill.getAxesAttr());
      map.map(fill.getRes(), nw.getRes());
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
      std::string vTy = formatWeftShapedContainer(
          "view", sl.getElemDtype(), sl.getEncodingKind(), sl.getLayoutId(),
          sl.getParentShape(), sl.getParentAxes());
      std::string sTy = formatWeftShapedContainer(
          "slice", sl.getElemDtype(), sl.getEncodingKind(), sl.getLayoutId(),
          sl.getShape(), sl.getAxes());
      auto ns = b.create<tw::TaskSliceOp>(
          loc, b.getIndexType(), map.lookup(sl.getView()), idxVals,
          sl.getSelectorsAttr(), b.getStringAttr(vTy), b.getStringAttr(sTy));
      map.map(sl.getRes(), ns.getRes());
      continue;
    }
    if (auto sub = dyn_cast<tl::SubviewOp>(op)) {
      SmallVector<Value, 4> offVals;
      for (Value off : sub.getOffsets())
        offVals.push_back(map.lookup(off));
      std::string inSlTy = formatWeftShapedContainer(
          "slice", sub.getElemDtype(), sub.getEncodingKind(), sub.getLayoutId(),
          sub.getParentShape(), sub.getAxes());
      std::string outSlTy = formatWeftShapedContainer(
          "slice", sub.getElemDtype(), sub.getEncodingKind(), sub.getLayoutId(),
          sub.getExtents(), sub.getAxes());
      auto nsub = b.create<tw::TaskSubviewOp>(
          loc, b.getIndexType(), map.lookup(sub.getSlice()), offVals,
          sub.getExtentsAttr(), b.getStringAttr(inSlTy),
          b.getStringAttr(outSlTy));
      map.map(sub.getRes(), nsub.getRes());
      continue;
    }
    if (auto adm = dyn_cast<tl::AdmitOp>(op)) {
      Value slVal = map.lookup(adm.getSlice());
      StringAttr slTyAttr;
      if (auto *def = slVal.getDefiningOp()) {
        if (auto tsub = dyn_cast<tw::TaskSubviewOp>(def))
          slTyAttr = tsub.getOutSliceTypeAttr();
        else if (auto tsl = dyn_cast<tw::TaskSliceOp>(def))
          slTyAttr = tsl.getSliceTypeAttr();
      }
      if (!slTyAttr)
        return adm.emitError("admit operand must come from slice or subview");
      auto nadm = b.create<tw::TaskAdmitOp>(loc, adm.getType(), slVal, slTyAttr,
                                            adm.getAxesAttr());
      map.map(adm.getRes(), nadm.getRes());
      continue;
    }
    if (auto com = dyn_cast<tl::CommitOp>(op)) {
      Value slVal = map.lookup(com.getSlice());
      StringAttr slTyAttr;
      if (auto *def = slVal.getDefiningOp()) {
        if (auto tsub = dyn_cast<tw::TaskSubviewOp>(def))
          slTyAttr = tsub.getOutSliceTypeAttr();
        else if (auto tsl = dyn_cast<tw::TaskSliceOp>(def))
          slTyAttr = tsl.getSliceTypeAttr();
      }
      if (!slTyAttr)
        return com.emitError("commit slice must come from slice or subview");
      b.create<tw::TaskCommitOp>(loc, map.lookup(com.getValue()), slVal,
                                 com.getValAxesAttr(), slTyAttr);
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
    if (auto ext = dyn_cast<tl::ExtractOp>(op)) {
      SmallVector<Value, 4> idxVals;
      for (Value v : ext.getIndices())
        idxVals.push_back(map.lookup(v));
      auto next = b.create<tw::TaskExtractOp>(
          loc, ext.getType(), map.lookup(ext.getInput()), idxVals,
          ext.getInAxesAttr(), ext.getSelectorsAttr(), ext.getOutAxesAttr());
      map.map(ext.getRes(), next.getRes());
      continue;
    }
    if (auto rsh = dyn_cast<tl::ReshapeOp>(op)) {
      auto nr = b.create<tw::TaskReshapeOp>(
          loc, rsh.getType(), map.lookup(rsh.getInput()), rsh.getInAxesAttr(),
          rsh.getOrderAttr(), rsh.getOutAxesAttr());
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
          sel.getOutAxesAttr());
      propagateNumericalFlags({sel}, ns, fallbackFm);
      map.map(sel.getRes(), ns.getRes());
      continue;
    }
    if (auto cst = dyn_cast<tl::CastOp>(op)) {
      auto nc = b.create<tw::TaskCastOp>(
          loc, cst.getType(), map.lookup(cst.getInput()), cst.getOpKindAttr(),
          cst.getAxesAttr());
      map.map(cst.getRes(), nc.getRes());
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
    if (auto con = dyn_cast<tc::ContractOp>(op)) {
      Type accMlirTy =
          con.getAccType() == "f32"
              ? Type(b.getF32Type())
              : Type(IntegerType::get(b.getContext(), 32, IntegerType::Signed));
      std::string implId = selectContractImplementation(con, target);
      StringRef eng = con.getEngine();
      StringAttr engineAttr =
          implId == tilelang_weft::abi::weft::kImplBrgemmF32
              ? b.getStringAttr("onednn-brgemm-f32")
              : b.getStringAttr(eng);
      auto nc = b.create<tw::TaskContractOp>(
          loc, con.getType(), map.lookup(con.getLhs()),
          map.lookup(con.getRhs()), con.getLhsAxesAttr(), con.getRhsAxesAttr(),
          con.getOutAxesAttr(), con.getOverAttr(), con.getAccTypeAttr(),
          TypeAttr::get(accMlirTy), engineAttr, con.getAllowSubnormalFtzAttr());
      nc->setAttr("ci.implementation", b.getStringAttr(implId));
      if (auto sem = con->getAttr("ci.semantics"))
        nc->setAttr("ci.semantics", sem);
      propagateNumericalFlags({con}, nc, fallbackFm);
      map.map(con.getRes(), nc.getRes());
      continue;
    }
    if (auto loop = dyn_cast<tl::ForOp>(op)) {
      SmallVector<Value, 4> initVals;
      for (Value v : loop.getInits())
        initVals.push_back(map.lookup(v));
      auto nfor = b.create<tw::TaskForOp>(
          loc, loop.getResultTypes(), map.lookup(loop.getLb()),
          map.lookup(loop.getUb()), map.lookup(loop.getStep()), initVals,
          loop.getIterAxesAttr(), loop.getNumStagesAttr());
      Block *bodyBlk = new Block();
      nfor.getBody().push_back(bodyBlk);
      Block &srcBody = loop.getBody().front();
      IRMapping bodyMap = map;
      for (BlockArgument arg : srcBody.getArguments()) {
        BlockArgument nArg = bodyBlk->addArgument(arg.getType(), arg.getLoc());
        bodyMap.map(arg, nArg);
      }
      if (failed(lowerBlockToWeft(srcBody, *bodyBlk, bodyMap, symMap, target)))
        return failure();
      for (auto [oldR, newR] : llvm::zip(loop.getResults(), nfor.getResults()))
        map.map(oldR, newR);
      continue;
    }
    if (auto ifOp = dyn_cast<tl::IfOp>(op)) {
      auto nif = b.create<tw::TaskIfOp>(
          loc, ifOp.getResultTypes(), map.lookup(ifOp.getCond()),
          ifOp.getResAxesAttr());
      Block *thenBlk = new Block();
      nif.getThenRegion().push_back(thenBlk);
      IRMapping thenMap = map;
      if (failed(lowerBlockToWeft(ifOp.getThenRegion().front(), *thenBlk,
                                  thenMap, symMap, target)))
        return failure();
      if (!ifOp.getElseRegion().empty()) {
        Block *elseBlk = new Block();
        nif.getElseRegion().push_back(elseBlk);
        IRMapping elseMap = map;
        if (failed(lowerBlockToWeft(ifOp.getElseRegion().front(), *elseBlk,
                                    elseMap, symMap, target)))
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
      b.create<tw::TaskYieldOp>(loc, vals, yld.getValAxesAttr());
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

      // Collect ViewDeclOp / PtrDeclOp metadata per user slot.
      llvm::DenseMap<int64_t, tl::ViewDeclOp> viewDecls;
      llvm::DenseMap<int64_t, tl::PtrDeclOp> ptrDecls;
      sp.walk([&](tl::ViewDeclOp vd) { viewDecls[vd.getSlot()] = vd; });
      sp.walk([&](tl::PtrDeclOp pd) { ptrDecls[pd.getSlot()] = pd; });

      SmallVector<Attribute, 8> argNameAttrs, argTypeAttrs, fullAccessAttrs;
      SmallVector<int64_t, 8> fullAliases;
      SmallVector<Attribute, 8> userCTypes, userKinds;
      SmallVector<int64_t, 8> userIndices;
      int64_t bufCounter = 0, scalarCounter = 0, totalStrideVals = 0;

      ArrayRef<Attribute> accessAttrs = sp.getArgAccess().getValue();
      ArrayRef<int64_t> aliasVals = sp.getArgAliases();
      size_t numUser = abiArr.size();
      for (size_t i = 0; i < numUser; ++i) {
        const auto *obj = abiArr[i].getAsObject();
        StringRef kind = obj->getString("kind").value_or("view");
        StringRef dt = obj->getString("dtype").value_or("f32");
        StringRef accMode = cast<StringAttr>(accessAttrs[i]).getValue();
        bool writable = (accMode == "write" || accMode == "readwrite");
        argNameAttrs.push_back(b.getStringAttr("a" + std::to_string(i)));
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
              vd.getShape(), vd.getAxes());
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
      for (int64_t slot : sp.getStridedSlots())
        stridedArgNames.push_back(b.getStringAttr("a" + std::to_string(slot)));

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
            ed.getLoc(), ed.getSymNameAttr(), ed.getAlignmentAttr(),
            ed.getElementsAttr(), ed.getStorageBitsAttr(),
            ed.getFieldNamesAttr(), ed.getFieldTypesAttr(),
            ed.getFieldExtentsAttr(), ed.getFieldLayoutsAttr(),
            ed.getFieldBitOffsetsAttr(), ed.getFieldStorageBitsAttr());
      });

      auto tk = tb.create<tw::TaskKernelOp>(
          loc, tb.getStringAttr(kernelSym), sp.getSourceLocAttr(),
          tb.getArrayAttr(argNameAttrs), tb.getArrayAttr(argTypeAttrs),
          tb.getArrayAttr(fullAccessAttrs), tb.getDenseI64ArrayAttr(fullAliases),
          sp.getShapeSymbolsAttr(), tb.getArrayAttr(stridedArgNames));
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
      // Root domain block argument (emitted at BeginBlock in PrintRule::local).
      tkBody->addArgument(tb.getIndexType(), loc);

      if (failed(lowerBlockToWeft(srcBody, *tkBody, map, symMap, target))) {
        signalPassFailure();
        return;
      }
      tb.create<tw::EndOp>(loc);

      // Region 1: host.c
      Block *hostRegBlk = new Block();
      wp.getHost().push_back(hostRegBlk);
      OpBuilder hb(hostRegBlk, hostRegBlk->end());
      auto hEntry = hb.create<tw::HostEntryOp>(loc, hb.getStringAttr(kernelSym),
                                               sp.getArenaBytesAttr());
      Block *hBody = new Block();
      hEntry.getBody().push_back(hBody);
      OpBuilder hbb(hBody, hBody->end());
      hbb.create<tw::HostDispatchGridOp>(
          loc, hbb.getStringAttr(kernelSym), hbb.getArrayAttr(userCTypes),
          hbb.getArrayAttr(userKinds), hbb.getDenseI64ArrayAttr(userIndices),
          sp.getPidCountAttr(),
          hbb.getI64IntegerAttr(sp.getShapeSymbols().size()),
          hbb.getI64IntegerAttr(totalStrideVals), sp.getCpuNumThreadsAttr());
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

    llvm::json::Object pkg;
    pkg["version"] =
        static_cast<int64_t>(tilelang_weft::abi::weft::kWeftPackageSchemaVersion);
    pkg["symbol"] = prog.getSymName().str();
    pkg["host_entry"] = std::string(tilelang_weft::abi::weft::kHostEntrySymbol);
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
    pm.addPass(std::make_unique<PublishWeftPackagePass>());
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
    if (auto c = dyn_cast<tw::TaskContractOp>(op)) {
      if (!c->hasAttrOfType<StringAttr>("ci.implementation")) {
        c.emitError("tl_weft.task_contract missing ci.implementation");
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
