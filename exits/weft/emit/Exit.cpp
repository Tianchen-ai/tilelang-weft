#include "../ir/Dialect.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "tilelang_weft/exits/weft/abi/WeftABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <fstream>
#include <string>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tc = tilelang_weft::cpu;
namespace tw = tilelang_weft::weft;

namespace {

std::string irId(StringRef name) { return ("%" + name).str(); }

std::string formatWeftScalarType(Type t) {
  if (t.isIndex())
    return "index";
  if (t.isInteger(1))
    return "i1";
  if (auto it = dyn_cast<IntegerType>(t)) {
    std::string prefix = it.isUnsigned() ? "ui" : "si";
    return prefix + std::to_string(it.getWidth());
  }
  if (t.isF16())
    return "f16";
  if (t.isBF16())
    return "bf16";
  if (t.isF32())
    return "f32";
  if (t.isF64())
    return "f64";
  if (isa<Float8E4M3FNType>(t))
    return "f8E4M3FN";
  if (isa<Float8E5M2Type>(t))
    return "f8E5M2";
  return "f32";
}

std::string formatI64Array(ArrayRef<int64_t> vals) {
  SmallVector<std::string, 4> parts;
  parts.reserve(vals.size());
  for (int64_t v : vals)
    parts.push_back(std::to_string(v));
  return llvm::join(parts, ", ");
}

std::string formatWeftValueType(Type t, ArrayRef<int64_t> axes) {
  if (auto st = dyn_cast<RankedTensorType>(t)) {
    return "!weft_kernel.value<" + formatWeftScalarType(st.getElementType()) +
           ", [" + formatI64Array(st.getShape()) + "], [" +
           formatI64Array(axes) + "]>";
  }
  return formatWeftScalarType(t);
}

std::string formatWeftValueTypeFromAttr(Type t, Attribute axesAttr) {
  if (auto da = dyn_cast_or_null<DenseI64ArrayAttr>(axesAttr))
    return formatWeftValueType(t, da.asArrayRef());
  return formatWeftValueType(t, {});
}

void emitTupleUnpack(PrintContext &c, const LocalOpView &view, StringRef tup,
                     ArrayAttr axesList) {
  for (unsigned i = 0; i < view.numResults(); ++i) {
    Type rTy = view.resultType(i);
    std::string fullTy = formatWeftValueTypeFromAttr(rTy, axesList[i]);
    std::string rId = irId(view.result(i));
    std::string zId = rId + "_z";
    if (rTy.isIndex()) {
      c.line(zId + " = arith.constant 0 : index");
      c.line(rId + " = \"weft_kernel.binary\"(" + tup.str() + "#" +
             std::to_string(i) + ", " + zId +
             ") <{kind = \"add\"}> : (index, index) -> index");
      continue;
    }
    Type elemTy =
        isa<ShapedType>(rTy) ? cast<ShapedType>(rTy).getElementType() : rTy;
    if (elemTy.isInteger(1)) {
      c.line(zId + " = \"weft_kernel.constant\"() <{value = false}> : () -> i1");
      c.line(rId + " = \"weft_kernel.binary\"(" + tup.str() + "#" +
             std::to_string(i) + ", " + zId + ") <{kind = \"or\"}> : (" +
             fullTy + ", i1) -> " + fullTy);
      continue;
    }
    std::string scTy = formatWeftScalarType(elemTy);
    std::string zLit = isa<FloatType>(elemTy) ? "0.0" : "0";
    c.line(zId + " = \"weft_kernel.constant\"() <{value = " + zLit + " : " +
           scTy + "}> : () -> " + scTy);
    c.line(rId + " = \"weft_kernel.binary\"(" + tup.str() + "#" +
           std::to_string(i) + ", " + zId + ") <{kind = \"add\"}> : (" +
           fullTy + ", " + scTy + ") -> " + fullTy);
  }
}

std::string probeHostWeftCalibration() {
#if defined(__x86_64__) || defined(_M_X64)
  return "x86-1t";
#elif defined(__riscv)
  std::ifstream in("/proc/cpuinfo");
  std::string line, model, mv, ma, isaStr;
  while (std::getline(in, line)) {
    auto pos = line.find(':');
    if (pos == std::string::npos)
      continue;
    auto k = llvm::StringRef(line.data(), pos).trim();
    auto v = llvm::StringRef(line.data() + pos + 1).trim();
    if (k == "model name" && model.empty())
      model = v.str();
    else if (k == "isa" && isaStr.empty())
      isaStr = v.str();
    else if (k == "mvendorid" && mv.empty())
      mv = v.str();
    else if (k == "marchid" && ma.empty())
      ma = v.str();
  }
  bool hasZvfbfmin = llvm::StringRef(isaStr).contains("zvfbfmin");
  if (model == "Spacemit(R) X60")
    return "k1";
  if (model == "Spacemit(R) X100" && !hasZvfbfmin)
    return "k3-x100";
  if (model == "Spacemit(R) A100")
    return "k3-a100";
  std::string id = mv + "/" + ma;
  if (id == "0x5b7/0x80000000090c0d00")
    return "sg2044";
  if (id == "0x710/0x8000000058000002")
    return hasZvfbfmin ? "rvv-v100" : "k3-x100";
  if (id == "0x710/0x8000000058000001")
    return "k1";
  if (id == "0x710/0x8000000041000002")
    return "k3-a100";
  return "";
#else
  return "";
#endif
}

llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &options) {
  TargetProfile p;
  if (options.empty()) {
    p.services.calibrationProfile = probeHostWeftCalibration();
    auto cm = std::make_shared<tc::CpuMachine>();
#if defined(__riscv)
    cm->desc.isRiscv = true;
    cm->desc.vectorBits = p.services.calibrationProfile == "sg2044"    ? 128
                          : p.services.calibrationProfile == "k3-a100" ? 1024
                                                                       : 256;
    cm->desc.hasZvfbfmin = (p.services.calibrationProfile == "rvv-v100");
    cm->desc.hasZvfbfwma = (p.services.calibrationProfile == "rvv-v100");
    cm->desc.hasIme1 = (p.services.calibrationProfile == "k1");
    cm->desc.hasIme2 = (p.services.calibrationProfile == "k3-a100");
#else
    cm->desc.isRiscv = false;
    cm->desc.vectorBits = 256;
#endif
    if (cm->desc.hasZvfbfwma) {
      p.features.insert("zvfbfmin");
      p.features.insert("zvfbfwma");
    }
    if (cm->desc.hasIme1)
      p.features.insert("spacemit_ime1");
    if (cm->desc.hasIme2)
      p.features.insert("spacemit_ime2");
    if (auto err = p.services.provide<tc::CpuMachine>(cm))
      return std::move(err);
    return p;
  }

  auto bits = options.getInteger("vector_bits");
  auto workers = options.getInteger("workers");
  if (!bits || !workers || *workers <= 0 ||
      (*bits != 128 && *bits != 256 && *bits != 512 && *bits != 1024)) {
    return llvm::createStringError(
        "invalid execution group or vector_bits in exits/weft options");
  }

  bool isRvv = options.getString("arch") == "riscv64";
  bool hasZvfbfmin = options.getBoolean("zvfbfmin").value_or(false);
  bool hasZvfbfwma = options.getBoolean("zvfbfwma").value_or(hasZvfbfmin);
  bool hasIme1 = options.getBoolean("spacemit_ime1").value_or(false);
  bool ime1CoresValid = options.getBoolean("ime1_cores_valid").value_or(false);
  bool hasIme2 = options.getBoolean("spacemit_ime2").value_or(false);

  if (hasIme1 && !ime1CoresValid) {
    return llvm::createStringError(
        "SpacemiT K1 spacemit-ime1 is supported strictly on cores [0..3]");
  }

  p.services.calibrationProfile =
      options.getString("calibration").value_or("").str();

  auto cm = std::make_shared<tc::CpuMachine>();
  cm->desc.isRiscv = isRvv;
  cm->desc.vectorBits = *bits;
  cm->desc.vectorRegisters =
      options.getInteger("vector_registers")
          .value_or((isRvv || *bits >= 512) ? 32 : 16);
  cm->desc.maxLmulEighths =
      options.getInteger("max_lmul_eighths").value_or(isRvv ? 64 : 8);
  cm->desc.l1CacheBytes = options.getInteger("l1_cache_bytes").value_or(32768);
  cm->desc.l2CacheBytes = options.getInteger("l2_cache_bytes").value_or(524288);
  cm->desc.privateStackBytes =
      options.getInteger("private_stack_bytes").value_or(65536);
  cm->desc.workers = *workers;
  cm->desc.hasZvfbfmin = hasZvfbfmin;
  cm->desc.hasZvfbfwma = hasZvfbfwma;
  cm->desc.hasIme1 = hasIme1 && ime1CoresValid;
  cm->desc.hasIme2 = hasIme2;
  cm->desc.hasAvx512 = !isRvv && *bits >= 512;
  cm->desc.hasAmx = options.getBoolean("amx_bf16").value_or(false) ||
                    options.getBoolean("amx_int8").value_or(false);

  if (cm->desc.hasZvfbfmin)
    p.features.insert("zvfbfmin");
  if (cm->desc.hasZvfbfwma)
    p.features.insert("zvfbfwma");
  if (cm->desc.hasIme1)
    p.features.insert("spacemit_ime1");
  if (cm->desc.hasIme2)
    p.features.insert("spacemit_ime2");
  if (!isRvv) {
    if (*bits >= 256)
      p.features.insert("avx2");
    if (*bits >= 512)
      p.features.insert("avx512f");
    if (options.getBoolean("weft_brgemm_available").value_or(false) &&
        options.getString("weft_brgemm_runtime").value_or("") == "SEQ" &&
        options.getBoolean("weft_brgemm_f32").value_or(false)) {
      p.features.insert("weft_brgemm_f32");
    }
  }

  if (auto err = p.services.provide<tc::CpuMachine>(cm))
    return std::move(err);
  return p;
}

} // namespace

TerminalPrinter buildWeftTerminalPrinter() {
  TerminalPrinter p;
  auto &rules = p.operations;

  auto enterLocal =
      [&](StringRef name,
          std::function<llvm::Error(const LocalOpView &, PrintContext &)> fn) {
        rules[name.str()] = PrintRule::local(
            [fn = std::move(fn)](const LocalOpView &view, PrintPoint pt,
                                 PrintContext &c) -> llvm::Error {
              if (pt != PrintPoint::Enter)
                return llvm::Error::success();
              return fn(view, c);
            });
      };

  // Declarative container & terminator rules (PrintRule::format -> Declarative)
  rules["builtin.module"] = PrintRule::format("");
  rules["tl_weft.end"] = PrintRule::format("");
  rules["tl_weft.task_end"] =
      PrintRule::format("\"weft_kernel.return\"() : () -> ()");
  rules["tl_weft.host_end"] = PrintRule::format("");

  // Dual-region program switcher (Region 0 -> task.weftir, Region 1 -> host.c)
  rules["tl_weft.program"] = PrintRule::local(
      [](const LocalOpView &, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginRegion) {
          c.file = c.region == 0 ? "task.weftir" : "host.c";
          c.indent = 0;
          if (c.region == 0)
            c.line("module {");
        } else if (at == PrintPoint::EndRegion) {
          if (c.region == 0)
            c.line("}");
        }
        return llvm::Error::success();
      });

  // ---------------- Region 0 ("task.weftir") PrintRule::local ----------------
  enterLocal(
      "tl_weft.encoding_decl",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string name = view.attrOfType<StringAttr>("sym_name").str();
        int64_t align = view.attrOfType<IntegerAttr>("alignment").getInt();
        int64_t elems = view.attrOfType<IntegerAttr>("elements").getInt();
        int64_t sBits = view.attrOfType<IntegerAttr>("storage_bits").getInt();
        auto fNames = view.attrOfType<ArrayAttr>("field_names");
        auto fTypes = view.attrOfType<ArrayAttr>("field_types");
        auto fExts = view.attrOfType<DenseI64ArrayAttr>("field_extents");
        auto fLayouts = view.attrOfType<ArrayAttr>("field_layouts");
        auto fOffsets = view.attrOfType<DenseI64ArrayAttr>("field_bit_offsets");
        auto fBits = view.attrOfType<DenseI64ArrayAttr>("field_storage_bits");

        SmallVector<std::string, 4> names, types, shapes, layouts, offs, bits;
        for (size_t i = 0; i < fNames.size(); ++i) {
          names.push_back("\"" + cast<StringAttr>(fNames[i]).str() + "\"");
          types.push_back(cast<StringAttr>(fTypes[i]).str());
          int64_t ext = fExts[i];
          shapes.push_back(ext == 1 ? "array<i64>"
                                    : "array<i64: " + std::to_string(ext) + ">");
          layouts.push_back(cast<StringAttr>(fLayouts[i]).str());
          offs.push_back(std::to_string(fOffsets[i]));
          bits.push_back(std::to_string(fBits[i]));
        }
        c.line("\"weft_kernel.encoding_decl\"() <{sym_name = \"" + name +
               "\", kind = \"base\", layout_identity = \"" + name +
               "\", bit_order = \"lsb_first\", byte_order = \"little\", "
               "alignment = " +
               std::to_string(align) + " : i64, elements = " +
               std::to_string(elems) + " : i64, storage_bits = " +
               std::to_string(sBits) + " : i64, field_names = [" +
               llvm::join(names, ", ") + "], field_types = [" +
               llvm::join(types, ", ") + "], field_shapes = [" +
               llvm::join(shapes, ", ") + "], field_layouts = [" +
               llvm::join(layouts, ", ") + "], field_bit_offsets = array<i64: " +
               llvm::join(offs, ", ") + ">, field_storage_bits = array<i64: " +
               llvm::join(bits, ", ") + ">, padding = array<i64>}> : () -> ()");
        return llvm::Error::success();
      });

  rules["tl_weft.task_kernel"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::BeginBlock) {
          auto bArgs = view.blockArguments();
          auto aNames = view.attrOfType<ArrayAttr>("arg_names");
          auto aTypes = view.attrOfType<ArrayAttr>("arg_types");
          auto aAccess = view.attrOfType<ArrayAttr>("arg_access");
          auto aAliases = view.attrOfType<DenseI64ArrayAttr>("arg_aliases");
          auto sSyms = view.attrOfType<ArrayAttr>("shape_symbols");
          auto sArgs = view.attrOfType<ArrayAttr>("strided_args");

          SmallVector<std::string, 8> names, access, aliases, params, symLits,
              symRaw, stridedLits;
          size_t nFormal = aNames.size();
          for (size_t i = 0; i < nFormal; ++i) {
            names.push_back("\"" + cast<StringAttr>(aNames[i]).str() + "\"");
            access.push_back("\"" + cast<StringAttr>(aAccess[i]).str() + "\"");
            aliases.push_back(std::to_string(aAliases[i]));
            params.push_back(irId(bArgs[i]) + ": " +
                             cast<StringAttr>(aTypes[i]).str());
          }
          for (Attribute a : sSyms) {
            std::string s = cast<StringAttr>(a).str();
            symRaw.push_back(s);
            symLits.push_back("\"" + s + "\"");
          }
          for (Attribute a : sArgs)
            stridedLits.push_back("\"" + cast<StringAttr>(a).str() + "\"");

          std::string aliasArr = aliases.empty()
                                     ? "array<i64>"
                                     : ("array<i64: " +
                                        llvm::join(aliases, ", ") + ">");

          c.indent = 1;
          c.line("\"weft_kernel.kernel\"() <{sym_name = \"" +
                 view.attrOfType<StringAttr>("sym_name").str() +
                 "\", source = \"" +
                 view.attrOfType<StringAttr>("source_loc").str() +
                 "\", arg_names = [" + llvm::join(names, ", ") +
                 "], arg_access = [" + llvm::join(access, ", ") +
                 "], arg_alias_sets = " + aliasArr + ", shape_symbols = [" +
                 llvm::join(symLits, ", ") + "], strided_args = [" +
                 llvm::join(stridedLits, ", ") + "]}> ({");
          c.line("^bb0(" + llvm::join(params, ", ") + "):");
          c.indent = 2;
          for (size_t k = 0; k < symRaw.size(); ++k) {
            c.line(irId(bArgs[nFormal + k]) +
                   " = \"weft_kernel.symbol\"() <{choices = array<i64>, kind = "
                   "\"shape\", name = \"" +
                   symRaw[k] + "\"}> : () -> index");
          }
          c.line(irId(bArgs[nFormal + symRaw.size()]) +
                 " = \"weft_kernel.root_domain\"() : () -> "
                 "!weft_kernel.domain<\"root\", 0, -1, 0, \"root\", \"exact\">");
        } else if (at == PrintPoint::EndBlock) {
          c.indent = 1;
          c.line("}) : () -> ()");
        }
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_const",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string lit = view.attrOfType<StringAttr>("lit").str();
        Type ty = view.resultType(0);
        std::string tyStr = formatWeftScalarType(ty);
        std::string r0 = irId(view.result(0));
        if (ty.isIndex()) {
          c.line(r0 + " = arith.constant " + lit + " : index");
        } else if (ty.isInteger(1)) {
          std::string bLit =
              (lit == "true" || lit == "1") ? "true" : "false";
          c.line(r0 + " = \"weft_kernel.constant\"() <{value = " + bLit +
                 "}> : () -> i1");
        } else {
          c.line(r0 + " = \"weft_kernel.constant\"() <{value = " + lit + " : " +
                 tyStr + "}> : () -> " + tyStr);
        }
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_new",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string inTy = formatWeftScalarType(view.operandType(0));
        std::string outTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("axes"));
        c.line(irId(view.result(0)) + " = \"weft_kernel.new\"(" +
               irId(view.operand(0)) + ") <{initialized = true}> : (" + inTy +
               ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_iota",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        int64_t start = view.attrOfType<IntegerAttr>("start").getInt();
        int64_t end = view.attrOfType<IntegerAttr>("end").getInt();
        int64_t axis = view.attrOfType<IntegerAttr>("axis").getInt();
        int64_t axesArr[1] = {axis};
        std::string outTy = formatWeftValueType(view.resultType(0), axesArr);
        c.line(irId(view.result(0)) + " = \"weft_kernel.iota\"() <{end = " +
               std::to_string(end) + " : i64, start = " +
               std::to_string(start) + " : i64}> : () -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_slice",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string vTy = view.attrOfType<StringAttr>("view_type").str();
        std::string sTy = view.attrOfType<StringAttr>("slice_type").str();
        SmallVector<std::string, 4> sels, ops, opTys{vTy};
        for (Attribute a : view.attrOfType<ArrayAttr>("selectors"))
          sels.push_back("\"" + cast<StringAttr>(a).str() + "\"");
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          ops.push_back(irId(view.operand(i)));
          if (i > 0)
            opTys.push_back("index");
        }
        c.line(irId(view.result(0)) + " = \"weft_kernel.slice\"(" +
               llvm::join(ops, ", ") + ") <{selectors = [" +
               llvm::join(sels, ", ") + "]}> : (" + llvm::join(opTys, ", ") +
               ") -> " + sTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_subview",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string inTy = view.attrOfType<StringAttr>("in_slice_type").str();
        std::string outTy = view.attrOfType<StringAttr>("out_slice_type").str();
        auto exts = view.attrOfType<DenseI64ArrayAttr>("extents");
        SmallVector<std::string, 4> extStrs, offMarkers, ops{irId(view.operand(0))},
            opTys{inTy};
        for (auto [idx, e] : llvm::enumerate(exts.asArrayRef())) {
          extStrs.push_back(std::to_string(e));
          offMarkers.push_back("-1");
          ops.push_back(irId(view.operand(1 + idx)));
          opTys.push_back("index");
        }
        c.line(irId(view.result(0)) + " = \"weft_kernel.subview\"(" +
               llvm::join(ops, ", ") + ") <{extents = array<i64: " +
               llvm::join(extStrs, ", ") + ">, offsets = array<i64: " +
               llvm::join(offMarkers, ", ") + ">}> : (" +
               llvm::join(opTys, ", ") + ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_admit",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string slTy = view.attrOfType<StringAttr>("slice_type").str();
        std::string valTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("axes"));
        c.line(irId(view.result(0)) + " = \"weft_kernel.admit\"(" +
               irId(view.operand(0)) + ") : (" + slTy + ") -> " + valTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_commit",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string valTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("val_axes"));
        std::string slTy = view.attrOfType<StringAttr>("slice_type").str();
        c.line("\"weft_kernel.commit\"(" + irId(view.operand(0)) + ", " +
               irId(view.operand(1)) + ") : (" + valTy + ", " + slTy +
               ") -> ()");
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_ptr_load",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string pTy = view.attrOfType<StringAttr>("ptr_type").str();
        Attribute ax = view.attr("axes");
        std::string offTy = formatWeftValueTypeFromAttr(view.operandType(1), ax);
        std::string mskTy = formatWeftValueTypeFromAttr(view.operandType(2), ax);
        std::string valTy = formatWeftValueTypeFromAttr(view.resultType(0), ax);
        c.line(irId(view.result(0)) + " = \"weft_kernel.pointer_load\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) + ", " +
               irId(view.operand(2)) + ", " + irId(view.operand(3)) + ") : (" +
               pTy + ", " + offTy + ", " + mskTy + ", " + valTy + ") -> " +
               valTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_ptr_store",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string pTy = view.attrOfType<StringAttr>("ptr_type").str();
        Attribute ax = view.attr("axes");
        std::string offTy = formatWeftValueTypeFromAttr(view.operandType(1), ax);
        std::string mskTy = formatWeftValueTypeFromAttr(view.operandType(2), ax);
        std::string valTy = formatWeftValueTypeFromAttr(view.operandType(3), ax);
        c.line("\"weft_kernel.pointer_store\"(" + irId(view.operand(0)) + ", " +
               irId(view.operand(1)) + ", " + irId(view.operand(2)) + ", " +
               irId(view.operand(3)) + ") : (" + pTy + ", " + offTy + ", " +
               mskTy + ", " + valTy + ") -> ()");
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_extract",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string inTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("in_axes"));
        std::string outTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"));
        SmallVector<std::string, 4> sels, ops{irId(view.operand(0))}, opTys{inTy};
        for (Attribute a : view.attrOfType<ArrayAttr>("selectors"))
          sels.push_back("\"" + cast<StringAttr>(a).str() + "\"");
        for (unsigned i = 1; i < view.numOperands(); ++i) {
          ops.push_back(irId(view.operand(i)));
          opTys.push_back("index");
        }
        c.line(irId(view.result(0)) + " = \"weft_kernel.extract\"(" +
               llvm::join(ops, ", ") + ") <{selectors = [" +
               llvm::join(sels, ", ") + "]}> : (" + llvm::join(opTys, ", ") +
               ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_reshape",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string inTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("in_axes"));
        std::string outTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"));
        auto ord = view.attrOfType<DenseI64ArrayAttr>("order");
        c.line(irId(view.result(0)) + " = \"weft_kernel.reshape\"(" +
               irId(view.operand(0)) + ") <{order = array<i64: " +
               formatI64Array(ord.asArrayRef()) + ">}> : (" + inTy + ") -> " +
               outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_unary",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string vTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("axes"));
        std::string kind = view.attrOfType<StringAttr>("kind").str();
        c.line(irId(view.result(0)) + " = \"weft_kernel.unary\"(" +
               irId(view.operand(0)) + ") <{kind = \"" + kind + "\"}> : (" +
               vTy + ") -> " + vTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_binary",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string lTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("lhs_axes"));
        std::string rTy = formatWeftValueTypeFromAttr(
            view.operandType(1), view.attr("rhs_axes"));
        std::string oTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"));
        std::string kind = view.attrOfType<StringAttr>("kind").str();
        c.line(irId(view.result(0)) + " = \"weft_kernel.binary\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) +
               ") <{kind = \"" + kind + "\"}> : (" + lTy + ", " + rTy +
               ") -> " + oTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_compare",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string lTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("lhs_axes"));
        std::string rTy = formatWeftValueTypeFromAttr(
            view.operandType(1), view.attr("rhs_axes"));
        std::string oTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"));
        std::string pred = view.attrOfType<StringAttr>("predicate").str();
        c.line(irId(view.result(0)) + " = \"weft_kernel.compare\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) +
               ") <{predicate = \"" + pred + "\"}> : (" + lTy + ", " + rTy +
               ") -> " + oTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_select",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string cTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("cond_axes"));
        std::string tTy = formatWeftValueTypeFromAttr(
            view.operandType(1), view.attr("true_axes"));
        std::string fTy = formatWeftValueTypeFromAttr(
            view.operandType(2), view.attr("false_axes"));
        std::string oTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"));
        c.line(irId(view.result(0)) + " = \"weft_kernel.select\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) + ", " +
               irId(view.operand(2)) + ") : (" + cTy + ", " + tTy + ", " + fTy +
               ") -> " + oTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_cast",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        Attribute ax = view.attr("axes");
        std::string inTy = formatWeftValueTypeFromAttr(view.operandType(0), ax);
        std::string outTy = formatWeftValueTypeFromAttr(view.resultType(0), ax);
        std::string opKind = view.attrOfType<StringAttr>("op_kind").str();
        c.line(irId(view.result(0)) + " = \"weft_kernel." + opKind + "\"(" +
               irId(view.operand(0)) + ") : (" + inTy + ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_reduce",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string inTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("in_axes"));
        std::string outTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"));
        int64_t axis = view.attrOfType<IntegerAttr>("axis").getInt();
        std::string kind = view.attrOfType<StringAttr>("kind").str();
        c.line(irId(view.result(0)) + " = \"weft_kernel.reduce\"(" +
               irId(view.operand(0)) + ") <{axis = " + std::to_string(axis) +
               " : i64, kind = \"" + kind + "\"}> : (" + inTy + ") -> " +
               outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_contract",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string lTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("lhs_axes"));
        std::string rTy = formatWeftValueTypeFromAttr(
            view.operandType(1), view.attr("rhs_axes"));
        std::string oTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"));
        auto over = view.attrOfType<DenseI64ArrayAttr>("over");
        std::string acc = view.attrOfType<StringAttr>("acc_type").str();
        std::string eng = view.attrOfType<StringAttr>("engine").str();
        bool ftz = view.attrOfType<BoolAttr>("allow_subnormal_ftz").getValue();
        std::string props = "over = array<i64: " +
                            formatI64Array(over.asArrayRef()) +
                            ">, acc_type = " + acc + ", engine = \"" + eng +
                            "\"";
        if (ftz)
          props += ", allow_subnormal_ftz = true";
        StringRef sym =
            view.symbol().empty() ? "weft_kernel.outer_contract" : view.symbol();
        c.line(irId(view.result(0)) + " = \"" + sym.str() + "\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) +
               ") <{" + props + "}> : (" + lTy + ", " + rTy + ") -> " + oTy);
        return llvm::Error::success();
      });

  rules["tl_weft.task_for"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        auto iterAxes = view.attrOfType<ArrayAttr>("iter_axes");
        if (at == PrintPoint::BeginBlock) {
          auto bArgs = view.blockArguments();
          std::string iv = irId(bArgs[0]);
          std::string lb = irId(view.operand(0));
          std::string ub = irId(view.operand(1));
          std::string st = irId(view.operand(2));
          if (view.numResults() == 0) {
            c.line("scf.for " + iv + " = " + lb + " to " + ub + " step " + st +
                   " {");
          } else {
            SmallVector<std::string, 4> carries, tys;
            for (unsigned i = 0; i < view.numResults(); ++i) {
              carries.push_back(irId(bArgs[1 + i]) + " = " +
                                irId(view.operand(3 + i)));
              tys.push_back(
                  formatWeftValueTypeFromAttr(view.resultType(i), iterAxes[i]));
            }
            if (view.numResults() == 1) {
              c.line(irId(view.result(0)) + " = scf.for " + iv + " = " + lb +
                     " to " + ub + " step " + st + " iter_args(" +
                     llvm::join(carries, ", ") + ") -> (" +
                     llvm::join(tys, ", ") + ") {");
            } else {
              std::string tup = irId(view.result(0)) + "_t";
              c.line(tup + ":" + std::to_string(view.numResults()) +
                     " = scf.for " + iv + " = " + lb + " to " + ub + " step " +
                     st + " iter_args(" + llvm::join(carries, ", ") + ") -> (" +
                     llvm::join(tys, ", ") + ") {");
            }
          }
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          c.line("}");
          if (view.numResults() > 1) {
            std::string tup = irId(view.result(0)) + "_t";
            emitTupleUnpack(c, view, tup, iterAxes);
          }
        }
        return llvm::Error::success();
      });

  rules["tl_weft.task_if"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        auto resAxes = view.attrOfType<ArrayAttr>("res_axes");
        SmallVector<std::string, 4> tys;
        for (unsigned i = 0; i < view.numResults(); ++i)
          tys.push_back(
              formatWeftValueTypeFromAttr(view.resultType(i), resAxes[i]));
        bool hasElse = view.numRegions() > 1 && view.numBlocks(1) > 0;
        if (at == PrintPoint::Enter) {
          if (view.numResults() == 0) {
            c.line("scf.if " + irId(view.operand(0)) + " {");
          } else if (view.numResults() == 1) {
            c.line(irId(view.result(0)) + " = scf.if " +
                   irId(view.operand(0)) + " -> (" + llvm::join(tys, ", ") +
                   ") {");
          } else {
            std::string tup = irId(view.result(0)) + "_t";
            c.line(tup + ":" + std::to_string(view.numResults()) +
                   " = scf.if " + irId(view.operand(0)) + " -> (" +
                   llvm::join(tys, ", ") + ") {");
          }
        } else if (at == PrintPoint::BeginRegion) {
          if (c.region == 0) {
            c.indent++;
          } else if (hasElse) {
            c.line("} else {");
            c.indent++;
          }
        } else if (at == PrintPoint::EndRegion) {
          if (c.region == 0) {
            c.indent--;
            if (!hasElse)
              c.line("}");
          } else if (hasElse) {
            c.indent--;
            c.line("}");
            if (view.numResults() > 1) {
              std::string tup = irId(view.result(0)) + "_t";
              emitTupleUnpack(c, view, tup, resAxes);
            }
          }
        }
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_yield",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        if (view.numOperands() == 0)
          return llvm::Error::success();
        auto valAxes = view.attrOfType<ArrayAttr>("val_axes");
        SmallVector<std::string, 4> vals, tys;
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          vals.push_back(irId(view.operand(i)));
          tys.push_back(
              formatWeftValueTypeFromAttr(view.operandType(i), valAxes[i]));
        }
        c.line("scf.yield " + llvm::join(vals, ", ") + " : " +
               llvm::join(tys, ", "));
        return llvm::Error::success();
      });

  // ---------------- Region 1 ("host.c") PrintRule::local ----------------
  rules["tl_weft.host_entry"] = PrintRule::local(
      [](const LocalOpView &, PrintPoint at, PrintContext &c) -> llvm::Error {
        if (at == PrintPoint::Enter) {
          c.line("#include <stdbool.h>");
          c.line("#include <stddef.h>");
          c.line("#include <stdint.h>");
          c.line("#include <stdlib.h>");
          c.line("#include <string.h>");
          c.line("#if defined(_OPENMP)");
          c.line("#include <omp.h>");
          c.line("#endif");
          c.line("#include \"task_bridge.h\"");
          c.line("");
          c.line("static _Thread_local char g_tilelang_last_error[512];");
          c.line("const char *tilelang_last_error(void) { return g_tilelang_last_error; }");
          c.line("");
          c.line("int32_t tilelang_host_entry(");
          c.line("    void *const *buf_ptrs,");
          c.line("    const int64_t *scalar_i64,");
          c.line("    const int64_t *shape_vals,");
          c.line("    const int64_t *stride_vals,");
          c.line("    int64_t grid0, int64_t grid1, int64_t grid2,");
          c.line("    int64_t grain, int64_t workers) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent = 1;
        } else if (at == PrintPoint::EndBlock) {
          c.indent = 0;
          c.line("}");
        }
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.host_dispatch_grid",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string sym = view.attrOfType<StringAttr>("sym_name").str();
        auto cTypes = view.attrOfType<ArrayAttr>("user_c_types");
        auto kinds = view.attrOfType<ArrayAttr>("user_kinds");
        auto indices = view.attrOfType<DenseI64ArrayAttr>("user_indices");
        int64_t pidCount = view.attrOfType<IntegerAttr>("pid_count").getInt();
        int64_t nSyms = view.attrOfType<IntegerAttr>("num_shape_syms").getInt();
        int64_t nStrides =
            view.attrOfType<IntegerAttr>("num_stride_vals").getInt();
        int64_t defThreads =
            view.attrOfType<IntegerAttr>("default_threads").getInt();

        c.line("(void)buf_ptrs; (void)scalar_i64; (void)shape_vals; (void)stride_vals;");
        c.line("g_tilelang_last_error[0] = 0;");
        c.line("if (grid0 <= 0 || grid1 <= 0 || grid2 <= 0) return 0;");
        c.line("const int64_t total_jobs = grid0 * grid1 * grid2;");
        c.line("const int64_t eff_grain = grain > 0 ? grain : 1;");
        if (defThreads > 0) {
          c.line("const int64_t eff_threads = " + std::to_string(defThreads) +
                 "LL < workers ? " + std::to_string(defThreads) +
                 "LL : (workers > 0 ? workers : 1LL);");
        } else {
          c.line("const int64_t eff_threads = workers > 0 ? workers : 1LL;");
        }

        SmallVector<std::string, 12> callArgs;
        for (size_t i = 0; i < cTypes.size(); ++i) {
          std::string cTy = cast<StringAttr>(cTypes[i]).str();
          std::string k = cast<StringAttr>(kinds[i]).str();
          int64_t slot = indices[i];
          std::string vName = "u_" + std::to_string(i);
          if (k == "buf") {
            c.line(cTy + " " + vName + " = (" + cTy + ")buf_ptrs[" +
                   std::to_string(slot) + "];");
          } else {
            c.line(cTy + " " + vName + "; memcpy(&" + vName +
                   ", &scalar_i64[" + std::to_string(slot) + "], sizeof(" +
                   cTy + "));");
          }
          callArgs.push_back(vName);
        }

        for (int64_t p = 0; p < pidCount; ++p)
          callArgs.push_back("(size_t)pid" + std::to_string(p));
        for (int64_t s = 0; s < nSyms; ++s)
          callArgs.push_back("(size_t)shape_vals[" + std::to_string(s) + "]");
        for (int64_t st = 0; st < nStrides; ++st)
          callArgs.push_back("(size_t)stride_vals[" + std::to_string(st) + "]");

        std::string invoke = sym + "(" + llvm::join(callArgs, ", ") + ");";

        c.line("int32_t host_status = 0;");
        c.line("char host_err[512]; host_err[0] = 0;");
        c.line("if (eff_threads <= 1 || total_jobs <= 1) {");
        c.indent++;
        c.line("(void)weft_kernel_take_status(NULL, 0);");
        c.line("for (int64_t job = 0; job < total_jobs; ++job) {");
        c.indent++;
        c.line("const int64_t pid0 = job % grid0;");
        c.line("const int64_t rem = job / grid0;");
        c.line("const int64_t pid1 = rem % grid1;");
        c.line("const int64_t pid2 = rem / grid1;");
        c.line("(void)pid0; (void)pid1; (void)pid2;");
        c.line(invoke);
        c.line("char task_err[512];");
        c.line("int32_t st = (int32_t)weft_kernel_take_status(task_err, sizeof(task_err));");
        c.line("if (st != 0) { host_status = st; memcpy(host_err, task_err, sizeof(host_err)); break; }");
        c.indent--;
        c.line("}");
        c.line("weft_kernel_release_hw_context();");
        c.indent--;
        c.line("} else {");
        c.indent++;
        c.line("#pragma omp parallel num_threads((int)eff_threads)");
        c.line("{");
        c.indent++;
        c.line("(void)weft_kernel_take_status(NULL, 0);");
        c.line("#pragma omp for schedule(static, eff_grain)");
        c.line("for (int64_t job = 0; job < total_jobs; ++job) {");
        c.indent++;
        c.line("if (__atomic_load_n(&host_status, __ATOMIC_RELAXED) != 0) continue;");
        c.line("const int64_t pid0 = job % grid0;");
        c.line("const int64_t rem = job / grid0;");
        c.line("const int64_t pid1 = rem % grid1;");
        c.line("const int64_t pid2 = rem / grid1;");
        c.line("(void)pid0; (void)pid1; (void)pid2;");
        c.line(invoke);
        c.line("char task_err[512];");
        c.line("int32_t st = (int32_t)weft_kernel_take_status(task_err, sizeof(task_err));");
        c.line("if (st != 0) {");
        c.indent++;
        c.line("int32_t expected = 0;");
        c.line("if (__atomic_compare_exchange_n(&host_status, &expected, st, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {");
        c.indent++;
        c.line("memcpy(host_err, task_err, sizeof(host_err));");
        c.indent--;
        c.line("}");
        c.indent--;
        c.line("}");
        c.indent--;
        c.line("}");
        c.line("weft_kernel_release_hw_context();");
        c.indent--;
        c.line("}");
        c.indent--;
        c.line("}");
        c.line("if (host_status != 0) {");
        c.indent++;
        c.line("memcpy(g_tilelang_last_error, host_err, sizeof(g_tilelang_last_error));");
        c.line("g_tilelang_last_error[sizeof(g_tilelang_last_error) - 1] = 0;");
        c.indent--;
        c.line("}");
        c.line("return host_status;");
        return llvm::Error::success();
      });

  p.package = [](DictionaryAttr attrs,
                 const std::map<std::string, std::string> &files,
                 llvm::raw_pwrite_stream &out) -> llvm::Error {
    auto pkgAttr =
        attrs.getAs<StringAttr>(tilelang_weft::abi::weft::kPackageAttr);
    if (!pkgAttr)
      return llvm::createStringError("missing tl_weft.package attribute");
    auto parsed = llvm::json::parse(pkgAttr.getValue());
    if (!parsed || !parsed->getAsObject())
      return llvm::createStringError("invalid tl_weft.package JSON");
    llvm::json::Object obj = std::move(*parsed->getAsObject());
    auto taskIt = files.find("task.weftir");
    auto hostIt = files.find("host.c");
    if (taskIt == files.end() || hostIt == files.end())
      return llvm::createStringError(
          "terminal printer did not produce both task.weftir and host.c");
    obj["task"] = taskIt->second;
    obj["host"] = hostIt->second;
    out << llvm::json::Value(std::move(obj));
    return llvm::Error::success();
  };

  return p;
}

void bind(Unit &unit) {
  unit.dialects = registerWeftDialect;
  registerWeftMicrokernelCost(unit);
  registerWeftContracts(unit);

  auto addParity = [&](ParityDeclaration d) {
    unit.parity.push_back({std::move(d), COMPILERINFRA_SOURCE});
  };
  addParity({"levels/algorithm/tile::pointwise-activation",
             "*",
             ParityStatus::Implemented,
             {"tile@canonical", "weft@legal"},
             "Canonicalized Weft SIMD/RVV vector pointwise and transcendental activations"});
  addParity({"levels/algorithm/tile::row-reduction",
             "*",
             ParityStatus::Implemented,
             {"tile@canonical", "weft@legal"},
             "Validity-masked Weft horizontal vector reductions and multi-pass row normalizations"});
  addParity({"levels/execution/cpu::cohort-task-partition",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::work-partition", "cpu@tasked", "weft@realized"},
             "C11 OpenMP static-grain cohort dispatch across homogeneous CPU sets"});
  addParity({"levels/execution/cpu::dense-tile-contraction",
             "*",
             ParityStatus::Implemented,
             {"exits/weft::weft-simd-fma", "weft@bound"},
             "Tiled outer_contract across x86 AVX2/AVX-512/BRGeMM and RISC-V RVV/Zvfbfwma/IME"});
  addParity({"levels/storage/supply::tile-ssa-residency",
             "*",
             ParityStatus::Implemented,
             {"supply@allocated", "weft@realized"},
             "Register/L1 SSA tile residency and bounded thread-local stack/arena storage"});

  for (StringRef phase : {"bound", "legal", "realized", "callable"}) {
    unit.boundaries.push_back(
        {Boundary{phase.str(),
                  [phase](OpPassManager &pm, const TargetProfile &p) {
                    addWeftBoundaryPasses(pm, phase, p);
                    return llvm::Error::success();
                  },
                  [phase](ModuleOp m, const TargetProfile &p) {
                    return verifyWeftBoundary(m, p, phase);
                  }},
         COMPILERINFRA_SOURCE});
  }

  ExitImplementation exitImpl;
  exitImpl.capabilities = capabilities;
  exitImpl.terminal = buildWeftTerminalPrinter();
  unit.exit = Located<ExitImplementation>{std::move(exitImpl), COMPILERINFRA_SOURCE};
}

} // namespace CI_UNIT_NAMESPACE
