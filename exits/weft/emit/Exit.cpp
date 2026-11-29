#include "../ir/Dialect.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/Support/JSON.h"
#include "tilelang_weft/exits/weft/abi/WeftABI.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include <fstream>
#if defined(__linux__)
#include <sched.h>
#endif
#include <string>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tc = tilelang_weft::cpu;
namespace tw = tilelang_weft::weft;
namespace cab = tilelang_weft::abi::cpu;

namespace {

std::string irId(StringRef name) { return ("%" + name).str(); }

std::string formatWeftScalarType(Type t) {
  if (t.isIndex())
    return "index";
  if (t.isSignlessInteger(1))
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

std::string formatArrayI64Attr(ArrayRef<int64_t> vals) {
  if (vals.empty())
    return "array<i64>";
  return "array<i64: " + formatI64Array(vals) + ">";
}

std::string formatWeftValueType(Type t, ArrayRef<int64_t> axes,
                                StringRef elemEnc = "") {
  if (auto st = dyn_cast<RankedTensorType>(t)) {
    std::string elem =
        elemEnc.empty() ? formatWeftScalarType(st.getElementType()) : elemEnc.str();
    return "!weft_kernel.value<" + elem + ", [" +
           formatI64Array(st.getShape()) + "], [" + formatI64Array(axes) + "]>";
  }
  return elemEnc.empty() ? formatWeftScalarType(t) : elemEnc.str();
}

std::string formatWeftValueTypeFromAttr(Type t, Attribute axesAttr,
                                        Attribute encAttr = {}) {
  StringRef enc = "";
  if (auto sa = dyn_cast_or_null<StringAttr>(encAttr))
    enc = sa.getValue();
  if (auto da = dyn_cast_or_null<DenseI64ArrayAttr>(axesAttr))
    return formatWeftValueType(t, da.asArrayRef(), enc);
  return formatWeftValueType(t, {}, enc);
}

void emitSingleResultUnpack(PrintContext &c, StringRef tup, unsigned idx,
                            StringRef rId, Type rTy, StringRef fullTy,
                            bool isRecord) {
  std::string elemRef = (tup + "#" + std::to_string(idx)).str();
  std::string zId = (rId + "_u").str();
  if (isRecord) {
    c.line(rId.str() + " = \"weft_kernel.materialize\"(" + elemRef + ") : (" +
           fullTy.str() + ") -> " + fullTy.str());
    return;
  }
  if (fullTy == "index" || (rTy.isIndex() && !fullTy.starts_with("!weft_kernel."))) {
    c.line(zId + " = arith.constant 0 : index");
    c.line(rId.str() + " = \"weft_kernel.binary\"(" + elemRef + ", " + zId +
           ") <{kind = \"add\"}> : (index, index) -> index");
    return;
  }
  c.line(zId + " = \"weft_kernel.constant\"() <{value = true}> : () -> i1");
  c.line(rId.str() + " = \"weft_kernel.select\"(" + zId + ", " + elemRef +
         ", " + elemRef + ") : (i1, " + fullTy.str() + ", " + fullTy.str() +
         ") -> " + fullTy.str());
}

void emitTupleUnpack(PrintContext &c, const LocalOpView &view, StringRef tup,
                     ArrayAttr axesList, ArrayAttr encList = {}) {
  for (unsigned i = 0; i < view.numResults(); ++i) {
    Type rTy = view.resultType(i);
    Attribute encAttr = (encList && i < encList.size()) ? encList[i] : Attribute{};
    bool isRec = false;
    if (auto sa = dyn_cast_or_null<StringAttr>(encAttr))
      isRec = !sa.getValue().empty();
    std::string fullTy = formatWeftValueTypeFromAttr(rTy, axesList[i], encAttr);
    emitSingleResultUnpack(c, tup, i, irId(view.result(i)), rTy, fullTy, isRec);
  }
}

void emitTupleUnpackByTypeStr(PrintContext &c, const LocalOpView &view,
                              StringRef tup, ArrayAttr typeStrs) {
  for (unsigned i = 0; i < view.numResults(); ++i) {
    Type rTy = view.resultType(i);
    std::string fullTy = cast<StringAttr>(typeStrs[i]).str();
    bool isRec =
        StringRef(fullTy).starts_with("!weft_kernel.value<!weft_kernel.encoding<");
    emitSingleResultUnpack(c, tup, i, irId(view.result(i)), rTy, fullTy, isRec);
  }
}

struct CpuinfoStanza {
  int procId = -1;
  std::string model;
  std::string mvendorid;
  std::string marchid;
  std::string isaStr;
};

std::string identifyRiscvCalibrationFromCpuinfo(
    llvm::StringRef cpuinfoText, const llvm::DenseSet<int> &allowedCores) {
  llvm::SmallVector<CpuinfoStanza, 16> stanzas;
  CpuinfoStanza cur;
  bool hasFields = false;
  auto flushStanza = [&]() {
    if (hasFields) {
      stanzas.push_back(std::move(cur));
      cur = CpuinfoStanza{};
      hasFields = false;
    }
  };

  llvm::SmallVector<llvm::StringRef, 64> lines;
  cpuinfoText.split(lines, '\n');
  for (llvm::StringRef rawLine : lines) {
    llvm::StringRef trimmed = rawLine.trim();
    if (trimmed.empty()) {
      flushStanza();
      continue;
    }
    size_t pos = trimmed.find(':');
    if (pos == llvm::StringRef::npos)
      continue;
    llvm::StringRef k = trimmed.substr(0, pos).trim();
    llvm::StringRef v = trimmed.substr(pos + 1).trim();
    if (k == "processor") {
      if (hasFields && cur.procId >= 0)
        flushStanza();
      int pid = -1;
      if (!v.getAsInteger(10, pid))
        cur.procId = pid;
      hasFields = true;
    } else if (k == "model name") {
      cur.model = v.str();
      hasFields = true;
    } else if (k == "mvendorid") {
      cur.mvendorid = v.str();
      hasFields = true;
    } else if (k == "marchid") {
      cur.marchid = v.str();
      hasFields = true;
    } else if (k == "isa") {
      cur.isaStr = v.str();
      hasFields = true;
    }
  }
  flushStanza();

  llvm::SmallVector<const CpuinfoStanza *, 16> active;
  if (!allowedCores.empty()) {
    for (const auto &s : stanzas) {
      if (s.procId >= 0 && allowedCores.contains(s.procId))
        active.push_back(&s);
    }
  }
  if (active.empty()) {
    for (const auto &s : stanzas)
      active.push_back(&s);
  }
  if (active.empty())
    return "";

  std::string model, mv, ma;
  bool hasZvfbfmin = false;
  bool anyIsaSeen = false;
  bool allHaveZvfbfmin = true;
  for (const CpuinfoStanza *s : active) {
    if (model.empty() && !s->model.empty())
      model = s->model;
    if (mv.empty() && !s->mvendorid.empty())
      mv = s->mvendorid;
    if (ma.empty() && !s->marchid.empty())
      ma = s->marchid;
    if (!s->isaStr.empty()) {
      anyIsaSeen = true;
      if (!llvm::StringRef(s->isaStr).contains_insensitive("zvfbfmin"))
        allHaveZvfbfmin = false;
    }
  }
  hasZvfbfmin = anyIsaSeen && allHaveZvfbfmin;

  if (model == "Spacemit(R) X60")
    return "k1";
  if (model == "Spacemit(R) A100")
    return "k3-a100";
  if (model == "Spacemit(R) X100" && !hasZvfbfmin)
    return "k3-x100";
  std::string id = mv + "/" + ma;
  if (id == "0x5b7/0x80000000090c0d00")
    return "sg2044";
  if (id == "0x710/0x8000000058000002")
    return hasZvfbfmin ? "rvv-v100" : "k3-x100";
  if (id == "0x710/0x8000000058000001")
    return "k1";
  if (id == "0x710/0x8000000041000002")
    return "k3-a100";
  return hasZvfbfmin ? "rvv-v100" : "";
}

llvm::DenseSet<int> queryHostAffinitySet() {
  llvm::DenseSet<int> out;
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) == 0) {
    for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
      if (CPU_ISSET(cpu, &set))
        out.insert(cpu);
    }
  }
#endif
  return out;
}

std::string probeHostWeftCalibration() {
#if defined(__x86_64__) || defined(_M_X64)
  return "x86-1t";
#elif defined(__riscv)
  std::ifstream in("/proc/cpuinfo");
  std::string text((std::istreambuf_iterator<char>(in)),
                   std::istreambuf_iterator<char>());
  return identifyRiscvCalibrationFromCpuinfo(text, queryHostAffinitySet());
#else
  return "";
#endif
}

bool isHostAffinityIme1Safe() {
#if defined(__linux__)
  cpu_set_t set;
  CPU_ZERO(&set);
  if (sched_getaffinity(0, sizeof(set), &set) != 0)
    return false;
  int count = 0;
  for (int cpu = 0; cpu < CPU_SETSIZE; ++cpu) {
    if (CPU_ISSET(cpu, &set)) {
      if (cpu < 0 || cpu > 3)
        return false;
      ++count;
    }
  }
  return count > 0;
#else
  return false;
#endif
}

std::string formatProofDiscardableAttrs(const LocalOpView &view) {
  SmallVector<std::string, 2> items;
  if (auto ab = view.attrOfType<IntegerAttr>("tl_weft.addr_bits"))
    items.push_back("tl.addr_bits = " + std::to_string(ab.getInt()) + " : i32");
  if (auto tp = view.attrOfType<StringAttr>("tl_weft.tail_proof"))
    items.push_back("tl.tail = \"" + tp.str() + "\"");
  if (items.empty())
    return "";
  return " {" + llvm::join(items, ", ") + "}";
}

llvm::Expected<TargetProfile> capabilities(const llvm::json::Object &options) {
  TargetProfile p;
  if (options.empty()) {
    p.services.calibrationProfile = probeHostWeftCalibration();
    auto cm = std::make_shared<tc::CpuMachine>();
#if defined(__riscv)
    auto activeSet = queryHostAffinitySet();
    cm->desc.isRiscv = true;
    cm->desc.vectorBits = p.services.calibrationProfile == "sg2044"    ? 128
                          : p.services.calibrationProfile == "k3-a100" ? 1024
                                                                       : 256;
    cm->desc.vectorRegisters = 32;
    cm->desc.hasZvfbfmin = (p.services.calibrationProfile == "rvv-v100");
    cm->desc.hasZvfbfwma = (p.services.calibrationProfile == "rvv-v100");
    cm->desc.hasIme1 =
        (p.services.calibrationProfile == "k1") && isHostAffinityIme1Safe();
    cm->desc.hasIme2 = (p.services.calibrationProfile == "k3-a100");
    cm->desc.workers = !activeSet.empty()
                           ? static_cast<int64_t>(activeSet.size())
                           : (p.services.calibrationProfile == "k1" ? 4 : 8);
#else
    cm->desc.isRiscv = false;
    cm->desc.vectorBits = 256;
    cm->desc.vectorRegisters = 16;
    cm->desc.hasAvxVnni = true;
    cm->desc.workers = 1;
#endif
    if (cm->desc.hasZvfbfmin)
      p.features.insert(std::string(cab::kFeatZvfbfmin));
    if (cm->desc.hasZvfbfwma)
      p.features.insert(std::string(cab::kFeatZvfbfwma));
    if (cm->desc.hasIme1)
      p.features.insert(std::string(cab::kFeatIme1));
    if (cm->desc.hasIme2)
      p.features.insert(std::string(cab::kFeatIme2));
    if (cm->desc.hasAvxVnni)
      p.features.insert(std::string(cab::kFeatAvxVnni));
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
  bool hasIme1 = options.getBoolean("spacemit-ime1")
                     .value_or(options.getBoolean("spacemit_ime1").value_or(false));
  bool ime1CoresValid = options.getBoolean("ime1_cores_valid").value_or(false);
  bool hasIme2 = options.getBoolean("spacemit-ime2")
                     .value_or(options.getBoolean("spacemit_ime2").value_or(false));

  if (hasIme1 && !ime1CoresValid) {
    return llvm::createStringError(
        "SpacemiT K1 spacemit-ime1 is supported strictly on cores [0..3]");
  }

  std::string calStr = options.getString("calibration").value_or("").str();
  if (calStr.empty()) {
    if (auto ciTxt = options.getString("cpuinfo_text")) {
      llvm::DenseSet<int> allowedCores;
      if (const auto *arr = options.getArray("allowed_cores")) {
        for (const auto &v : *arr)
          if (auto iv = v.getAsInteger())
            allowedCores.insert(static_cast<int>(*iv));
      }
      calStr = identifyRiscvCalibrationFromCpuinfo(*ciTxt, allowedCores);
    }
  }
  if (calStr == "x86")
    calStr = "x86-1t";
  p.services.calibrationProfile = calStr;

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
  cm->desc.hasAvxVnni =
      !isRvv && options.getBoolean("avx_vnni").value_or(*bits >= 256);
  cm->desc.hasAmx = options.getBoolean("amx_bf16").value_or(false) ||
                    options.getBoolean("amx_int8").value_or(false);

  if (cm->desc.hasZvfbfmin)
    p.features.insert(std::string(cab::kFeatZvfbfmin));
  if (cm->desc.hasZvfbfwma)
    p.features.insert(std::string(cab::kFeatZvfbfwma));
  if (cm->desc.hasIme1)
    p.features.insert(std::string(cab::kFeatIme1));
  if (cm->desc.hasIme2)
    p.features.insert(std::string(cab::kFeatIme2));
  if (!isRvv) {
    if (*bits >= 256)
      p.features.insert("avx2");
    if (*bits >= 512)
      p.features.insert("avx512f");
    if (cm->desc.hasAvxVnni)
      p.features.insert(std::string(cab::kFeatAvxVnni));
    if (options.getBoolean("weft_brgemm_available").value_or(false) &&
        options.getString("weft_brgemm_runtime").value_or("") == "SEQ" &&
        options.getBoolean("weft_brgemm_f32").value_or(false)) {
      p.features.insert(std::string(cab::kFeatBrgemmF32));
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
  rules["tl_weft.task_helper_end"] = PrintRule::format("");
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
        std::string bitOrd = view.attrOfType<StringAttr>("bit_order").str();
        std::string byteOrd = view.attrOfType<StringAttr>("byte_order").str();
        int64_t align = view.attrOfType<IntegerAttr>("alignment").getInt();
        int64_t elems = view.attrOfType<IntegerAttr>("elements").getInt();
        int64_t sBits = view.attrOfType<IntegerAttr>("storage_bits").getInt();
        auto fNames = view.attrOfType<ArrayAttr>("field_names");
        auto fTypes = view.attrOfType<ArrayAttr>("field_types");
        auto fShapes = view.attrOfType<ArrayAttr>("field_shapes");
        auto fLayouts = view.attrOfType<ArrayAttr>("field_layouts");
        auto fOffsets = view.attrOfType<DenseI64ArrayAttr>("field_bit_offsets");
        auto fBits = view.attrOfType<DenseI64ArrayAttr>("field_storage_bits");
        auto pad = view.attrOfType<DenseI64ArrayAttr>("padding");

        SmallVector<std::string, 8> names, types, shapes, layouts;
        for (size_t i = 0; i < fNames.size(); ++i) {
          names.push_back("\"" + cast<StringAttr>(fNames[i]).str() + "\"");
          types.push_back(cast<StringAttr>(fTypes[i]).str());
          shapes.push_back(cast<StringAttr>(fShapes[i]).str());
          layouts.push_back(cast<StringAttr>(fLayouts[i]).str());
        }
        c.line("\"weft_kernel.encoding_decl\"() <{sym_name = \"" + name +
               "\", kind = \"base\", layout_identity = \"" + name +
               "\", bit_order = \"" + bitOrd + "\", byte_order = \"" + byteOrd +
               "\", alignment = " + std::to_string(align) +
               " : i64, elements = " + std::to_string(elems) +
               " : i64, storage_bits = " + std::to_string(sBits) +
               " : i64, field_names = [" + llvm::join(names, ", ") +
               "], field_types = [" + llvm::join(types, ", ") +
               "], field_shapes = [" + llvm::join(shapes, ", ") +
               "], field_layouts = [" + llvm::join(layouts, ", ") +
               "], field_bit_offsets = " +
               formatArrayI64Attr(fOffsets.asArrayRef()) +
               ", field_storage_bits = " +
               formatArrayI64Attr(fBits.asArrayRef()) + ", padding = " +
               formatArrayI64Attr(pad.asArrayRef()) + "}> : () -> ()");
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.derive_decl",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string symName = view.attrOfType<StringAttr>("sym_name").str();
        std::string srcFam = view.attrOfType<StringAttr>("source_family").str();
        std::string resFam = view.attrOfType<StringAttr>("result_family").str();
        std::string layId =
            view.attrOfType<StringAttr>("layout_identity").str();
        auto pNames = view.attrOfType<ArrayAttr>("parameter_names");
        auto pVals = view.attrOfType<DenseI64ArrayAttr>("parameter_values");
        auto shp = view.attrOfType<DenseI64ArrayAttr>("shape");
        auto axs = view.attrOfType<DenseI64ArrayAttr>("axes");
        int64_t rows = view.attrOfType<IntegerAttr>("rows").getInt();
        auto chunks = view.attrOfType<DenseI64ArrayAttr>("field_chunks");

        SmallVector<std::string, 2> pNameStrs;
        for (Attribute a : pNames)
          pNameStrs.push_back("\"" + cast<StringAttr>(a).str() + "\"");

        std::string baseViewTy =
            "!weft_kernel.view<!weft_kernel.encoding<\"" + srcFam +
            "\", \"base\", \"" + srcFam + "\", []>, [" +
            formatI64Array(shp.asArrayRef()) + "], [" +
            formatI64Array(axs.asArrayRef()) + "]>";
        std::string derViewTy =
            "!weft_kernel.view<!weft_kernel.encoding<\"" + resFam +
            "\", \"derived_instance\", \"" + layId + "\", [" +
            formatI64Array(pVals.asArrayRef()) + "]>, [" +
            formatI64Array(shp.asArrayRef()) + "], [" +
            formatI64Array(axs.asArrayRef()) + "]>";

        c.indent = 1;
        c.line("\"weft_kernel.derive\"() <{layout_identity = \"" + layId +
               "\", parameter_names = [" + llvm::join(pNameStrs, ", ") +
               "], parameter_values = " +
               formatArrayI64Attr(pVals.asArrayRef()) +
               ", result_family = \"" + resFam + "\", source_family = \"" +
               srcFam + "\", sym_name = \"" + symName + "\"}> ({");
        c.line("^bb0(%arg0: " + baseViewTy + "):");
        c.indent = 2;
        c.line("%0 = \"weft_kernel.interleave\"(%arg0) <{field_chunks = " +
               formatArrayI64Attr(chunks.asArrayRef()) +
               ", rows = " + std::to_string(rows) + " : i64}> : (" +
               baseViewTy + ") -> " + derViewTy);
        c.line("\"weft_kernel.derive_yield\"(%0) : (" + derViewTy + ") -> ()");
        c.indent = 1;
        c.line("}) : () -> ()");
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

          SmallVector<std::string, 8> names, access, params, symLits, symRaw,
              stridedLits;
          size_t nFormal = aNames.size();
          for (size_t i = 0; i < nFormal; ++i) {
            names.push_back("\"" + cast<StringAttr>(aNames[i]).str() + "\"");
            access.push_back("\"" + cast<StringAttr>(aAccess[i]).str() + "\"");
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

          c.indent = 1;
          c.line("\"weft_kernel.kernel\"() <{sym_name = \"" +
                 view.attrOfType<StringAttr>("sym_name").str() +
                 "\", source = \"" +
                 view.attrOfType<StringAttr>("source_loc").str() +
                 "\", arg_names = [" + llvm::join(names, ", ") +
                 "], arg_access = [" + llvm::join(access, ", ") +
                 "], arg_alias_sets = " +
                 formatArrayI64Attr(aAliases.asArrayRef()) +
                 ", shape_symbols = [" + llvm::join(symLits, ", ") +
                 "], strided_args = [" + llvm::join(stridedLits, ", ") +
                 "]}> ({");
          if (!params.empty())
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
      "tl_weft.task_local_shape",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        int64_t id = view.attrOfType<IntegerAttr>("id").getInt();
        c.line(irId(view.result(0)) + " = \"weft_kernel.local_shape\"(" +
               irId(view.operand(0)) + ") <{id = " + std::to_string(id) +
               " : i64}> : (index) -> index");
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_ceildivui",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        c.line(irId(view.result(0)) + " = arith.ceildivui " +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) +
               " : index");
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_bind_view",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string pTy = view.attrOfType<StringAttr>("ptr_type").str();
        std::string vTy = view.attrOfType<StringAttr>("view_type").str();
        int64_t nExt = view.attrOfType<IntegerAttr>("num_extents").getInt();
        int64_t nStr = view.attrOfType<IntegerAttr>("num_strides").getInt();
        SmallVector<std::string, 6> ops, tys{pTy};
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          ops.push_back(irId(view.operand(i)));
          if (i > 0)
            tys.push_back("index");
        }
        c.line(irId(view.result(0)) + " = \"weft_kernel.bind_view\"(" +
               llvm::join(ops, ", ") + ") <{operandSegmentSizes = array<i32: 1, " +
               std::to_string(nExt) + ", " + std::to_string(nStr) + ">}> : (" +
               llvm::join(tys, ", ") + ") -> " + vTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_local_alloc",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string pTy = view.attrOfType<StringAttr>("ptr_type").str();
        int64_t elems = view.attrOfType<IntegerAttr>("elements").getInt();
        int64_t align = view.attrOfType<IntegerAttr>("alignment").getInt();
        c.line(irId(view.result(0)) +
               " = \"weft_kernel.local_alloc\"() <{alignment = " +
               std::to_string(align) + " : i64, elements = " +
               std::to_string(elems) + " : i64}> : () -> " + pTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_extent",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string hTy = view.attrOfType<StringAttr>("handle_type").str();
        int64_t axis = view.attrOfType<IntegerAttr>("axis").getInt();
        c.line(irId(view.result(0)) + " = \"weft_kernel.extent\"(" +
               irId(view.operand(0)) + ") <{axis = " + std::to_string(axis) +
               " : i64}> : (" + hTy + ") -> index");
        return llvm::Error::success();
      });

  // Standard MLIR arith index ops lowered for IntegerRangeContext / proveNarrowAddress
  enterLocal(
      "arith.constant",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        auto ia = view.attrOfType<IntegerAttr>("value");
        if (!ia)
          return llvm::createStringError("expected integer arith.constant");
        c.line(irId(view.result(0)) + " = arith.constant " +
               std::to_string(ia.getInt()) + " : index");
        return llvm::Error::success();
      });

  for (auto [arithName, weftKind] :
       {std::pair<StringRef, StringRef>{"arith.addi", "add"},
        std::pair<StringRef, StringRef>{"arith.subi", "sub"},
        std::pair<StringRef, StringRef>{"arith.muli", "mul"}}) {
    enterLocal(
        arithName,
        [kStr = weftKind.str()](const LocalOpView &view,
                                PrintContext &c) -> llvm::Error {
          c.line(irId(view.result(0)) + " = \"weft_kernel.binary\"(" +
                 irId(view.operand(0)) + ", " + irId(view.operand(1)) +
                 ") <{kind = \"" + kStr + "\"}> : (index, index) -> index");
          return llvm::Error::success();
        });
  }

  enterLocal(
      "tl_weft.task_const",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string lit = view.attrOfType<StringAttr>("lit").str();
        Type ty = view.resultType(0);
        std::string tyStr = formatWeftScalarType(ty);
        std::string r0 = irId(view.result(0));
        if (ty.isIndex() || isa<FloatType>(ty)) {
          c.line(r0 + " = arith.constant " + lit + " : " + tyStr);
        } else if (ty.isSignlessInteger(1)) {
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
        std::string inTy = formatWeftValueTypeFromAttr(view.operandType(0), {});
        std::string outTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("axes"), view.attr("elem_encoding"));
        c.line(irId(view.result(0)) + " = \"weft_kernel.new\"(" +
               irId(view.operand(0)) + ") <{initialized = true}> : (" + inTy +
               ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_empty",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        SmallVector<std::string, 4> ops, tys;
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          ops.push_back(irId(view.operand(i)));
          tys.push_back("index");
        }
        std::string outTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("axes"), view.attr("elem_encoding"));
        c.line(irId(view.result(0)) + " = \"weft_kernel.empty\"(" +
               llvm::join(ops, ", ") + ") : (" + llvm::join(tys, ", ") +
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
        auto idxTypes = view.attrOfType<ArrayAttr>("index_types");
        SmallVector<std::string, 4> sels, ops{irId(view.operand(0))}, opTys{vTy};
        for (Attribute a : view.attrOfType<ArrayAttr>("selectors"))
          sels.push_back("\"" + cast<StringAttr>(a).str() + "\"");
        for (unsigned i = 1; i < view.numOperands(); ++i) {
          ops.push_back(irId(view.operand(i)));
          opTys.push_back(cast<StringAttr>(idxTypes[i - 1]).str());
        }
        c.line(irId(view.result(0)) + " = \"weft_kernel.slice\"(" +
               llvm::join(ops, ", ") + ") <{selectors = [" +
               llvm::join(sels, ", ") + "]}>" +
               formatProofDiscardableAttrs(view) + " : (" +
               llvm::join(opTys, ", ") + ") -> " + sTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_subview",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string inTy = view.attrOfType<StringAttr>("in_slice_type").str();
        std::string outTy = view.attrOfType<StringAttr>("out_slice_type").str();
        auto sOffs = view.attrOfType<DenseI64ArrayAttr>("static_offsets");
        auto sExts = view.attrOfType<DenseI64ArrayAttr>("static_extents");
        SmallVector<std::string, 4> ops{irId(view.operand(0))}, opTys{inTy};
        for (unsigned i = 1; i < view.numOperands(); ++i) {
          ops.push_back(irId(view.operand(i)));
          opTys.push_back("index");
        }
        c.line(irId(view.result(0)) + " = \"weft_kernel.subview\"(" +
               llvm::join(ops, ", ") + ") <{extents = " +
               formatArrayI64Attr(sExts.asArrayRef()) + ", offsets = " +
               formatArrayI64Attr(sOffs.asArrayRef()) + "}>" +
               formatProofDiscardableAttrs(view) + " : (" +
               llvm::join(opTys, ", ") + ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_admit",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string slTy = view.attrOfType<StringAttr>("slice_type").str();
        std::string valTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("axes"), view.attr("elem_encoding"));
        c.line(irId(view.result(0)) + " = \"weft_kernel.admit\"(" +
               irId(view.operand(0)) + ") : (" + slTy + ") -> " + valTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_commit",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string valTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("val_axes"),
            view.attr("elem_encoding"));
        std::string slTy = view.attrOfType<StringAttr>("slice_type").str();
        std::string props = "";
        if (auto ch = view.attrOfType<StringAttr>("cache_hint");
            ch && !ch.getValue().empty()) {
          props = " <{cache_hint = \"" + ch.str() + "\"}>";
        }
        c.line("\"weft_kernel.commit\"(" + irId(view.operand(0)) + ", " +
               irId(view.operand(1)) + ")" + props + " : (" + valTy + ", " +
               slTy + ") -> ()");
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_field",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string name = view.attrOfType<StringAttr>("name").str();
        std::string inTy = view.attrOfType<StringAttr>("in_type").str();
        std::string outTy = view.attrOfType<StringAttr>("out_type").str();
        c.line(irId(view.result(0)) + " = \"weft_kernel.field\"(" +
               irId(view.operand(0)) + ") <{name = \"" + name + "\"}> : (" +
               inTy + ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_materialize",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string vTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("axes"), view.attr("elem_encoding"));
        c.line(irId(view.result(0)) + " = \"weft_kernel.materialize\"(" +
               irId(view.operand(0)) + ") : (" + vTy + ") -> " + vTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_lookup",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string tTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("table_axes"));
        std::string iTy = formatWeftValueTypeFromAttr(
            view.operandType(1), view.attr("idx_axes"));
        std::string oTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("idx_axes"));
        std::string bnds = view.attrOfType<StringAttr>("bounds").str();
        c.line(irId(view.result(0)) + " = \"weft_kernel.lookup\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) +
               ") <{bounds = \"" + bnds + "\"}> : (" + tTy + ", " + iTy +
               ") -> " + oTy);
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
               irId(view.operand(2)) + ", " + irId(view.operand(3)) + ")" +
               formatProofDiscardableAttrs(view) + " : (" +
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
               irId(view.operand(3)) + ")" +
               formatProofDiscardableAttrs(view) + " : (" + pTy + ", " + offTy +
               ", " + mskTy + ", " + valTy + ") -> ()");
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_ptr_atomic",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string pTy = view.attrOfType<StringAttr>("ptr_type").str();
        std::string kind = view.attrOfType<StringAttr>("kind").str();
        std::string ord = view.attrOfType<StringAttr>("ordering").str();
        Attribute ax = view.attr("axes");
        std::string offTy = formatWeftValueTypeFromAttr(view.operandType(1), ax);
        std::string mskTy = formatWeftValueTypeFromAttr(view.operandType(2), ax);
        std::string valTy = formatWeftValueTypeFromAttr(view.operandType(3), ax);
        std::string cmpTy = formatWeftValueTypeFromAttr(view.operandType(4), ax);
        std::string outTy = formatWeftValueTypeFromAttr(view.resultType(0), ax);
        c.line(irId(view.result(0)) + " = \"weft_kernel.pointer_atomic\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) + ", " +
               irId(view.operand(2)) + ", " + irId(view.operand(3)) + ", " +
               irId(view.operand(4)) + ") <{kind = \"" + kind +
               "\", ordering = \"" + ord + "\", scope = \"sys\"}> : (" + pTy +
               ", " + offTy + ", " + mskTy + ", " + valTy + ", " + cmpTy +
               ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_extract",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        Attribute enc = view.attr("elem_encoding");
        std::string inTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("in_axes"), enc);
        std::string outTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"), enc);
        auto idxTypes = view.attrOfType<ArrayAttr>("index_types");
        SmallVector<std::string, 4> sels, ops{irId(view.operand(0))}, opTys{inTy};
        for (Attribute a : view.attrOfType<ArrayAttr>("selectors"))
          sels.push_back("\"" + cast<StringAttr>(a).str() + "\"");
        for (unsigned i = 1; i < view.numOperands(); ++i) {
          ops.push_back(irId(view.operand(i)));
          opTys.push_back(cast<StringAttr>(idxTypes[i - 1]).str());
        }
        c.line(irId(view.result(0)) + " = \"weft_kernel.extract\"(" +
               llvm::join(ops, ", ") + ") <{selectors = [" +
               llvm::join(sels, ", ") + "]}> : (" + llvm::join(opTys, ", ") +
               ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_update",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string origTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("orig_axes"));
        std::string valTy = formatWeftValueTypeFromAttr(
            view.operandType(1), view.attr("val_axes"));
        auto idxTypes = view.attrOfType<ArrayAttr>("index_types");
        SmallVector<std::string, 4> sels,
            ops{irId(view.operand(0)), irId(view.operand(1))},
            opTys{origTy, valTy};
        for (Attribute a : view.attrOfType<ArrayAttr>("selectors"))
          sels.push_back("\"" + cast<StringAttr>(a).str() + "\"");
        for (unsigned i = 2; i < view.numOperands(); ++i) {
          ops.push_back(irId(view.operand(i)));
          opTys.push_back(cast<StringAttr>(idxTypes[i - 2]).str());
        }
        c.line(irId(view.result(0)) + " = \"weft_kernel.update\"(" +
               llvm::join(ops, ", ") + ") <{selectors = [" +
               llvm::join(sels, ", ") + "]}> : (" + llvm::join(opTys, ", ") +
               ") -> " + origTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_reshape",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        Attribute enc = view.attr("elem_encoding");
        std::string inTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("in_axes"), enc);
        std::string outTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"), enc);
        auto ord = view.attrOfType<DenseI64ArrayAttr>("order");
        c.line(irId(view.result(0)) + " = \"weft_kernel.reshape\"(" +
               irId(view.operand(0)) + ") <{order = " +
               formatArrayI64Attr(ord.asArrayRef()) + "}> : (" + inTy +
               ") -> " + outTy);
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
        Attribute enc = view.attr("elem_encoding");
        std::string cTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("cond_axes"));
        std::string tTy = formatWeftValueTypeFromAttr(
            view.operandType(1), view.attr("true_axes"), enc);
        std::string fTy = formatWeftValueTypeFromAttr(
            view.operandType(2), view.attr("false_axes"), enc);
        std::string oTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"), enc);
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
      "tl_weft.task_narrow",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        Attribute ax = view.attr("axes");
        std::string inTy = formatWeftValueTypeFromAttr(view.operandType(0), ax);
        std::string outTy = formatWeftValueTypeFromAttr(view.resultType(0), ax);
        std::string rnd = view.attrOfType<StringAttr>("rounding").str();
        bool sat = view.attrOfType<BoolAttr>("saturate").getValue();
        c.line(irId(view.result(0)) + " = \"weft_kernel.narrow\"(" +
               irId(view.operand(0)) + ") <{rounding = \"" + rnd +
               "\", saturate = " + (sat ? "true" : "false") + "}> : (" + inTy +
               ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_bitcast",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        Attribute ax = view.attr("axes");
        std::string inTy = formatWeftValueTypeFromAttr(view.operandType(0), ax);
        std::string outTy = formatWeftValueTypeFromAttr(view.resultType(0), ax);
        c.line(irId(view.result(0)) + " = \"weft_kernel.bitcast\"(" +
               irId(view.operand(0)) + ") : (" + inTy + ") -> " + outTy);
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_fold2",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        Attribute ax = view.attr("axes");
        std::string inTy = formatWeftValueTypeFromAttr(view.operandType(0), ax);
        std::string outTy = formatWeftValueTypeFromAttr(view.resultType(0), ax);
        c.line(irId(view.result(0)) + " = \"weft_kernel.fold2\"(" +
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
      "tl_weft.task_mac_groups",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string lTy = formatWeftValueTypeFromAttr(
            view.operandType(0), view.attr("lhs_axes"));
        std::string rTy = formatWeftValueTypeFromAttr(
            view.operandType(1), view.attr("rhs_axes"));
        std::string oTy = formatWeftValueTypeFromAttr(
            view.resultType(0), view.attr("out_axes"));
        int64_t grp = view.attrOfType<IntegerAttr>("group").getInt();
        c.line(irId(view.result(0)) + " = \"weft_kernel.mac_groups\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) +
               ") <{group = " + std::to_string(grp) +
               " : i64, overflow = \"wrap\"}> : (" + lTy + ", " + rTy +
               ") -> " + oTy);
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
        std::string props = "over = " + formatArrayI64Attr(over.asArrayRef()) +
                            ", acc_type = " + acc + ", engine = \"" + eng +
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

  enterLocal(
      "tl_weft.task_dot",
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
        std::string props = "over = " + formatArrayI64Attr(over.asArrayRef()) +
                            ", acc_type = " + acc + ", engine = \"" + eng +
                            "\"";
        if (ftz)
          props += ", allow_subnormal_ftz = true";
        auto lAx = view.attrOfType<DenseI64ArrayAttr>("lhs_axes");
        auto rAx = view.attrOfType<DenseI64ArrayAttr>("rhs_axes");
        llvm::SmallDenseSet<int64_t, 4> overSet(over.asArrayRef().begin(),
                                                over.asArrayRef().end());
        llvm::SmallDenseSet<int64_t, 4> lFree, rFree;
        for (int64_t a : lAx.asArrayRef())
          if (!overSet.contains(a))
            lFree.insert(a);
        bool disjoint = true;
        for (int64_t a : rAx.asArrayRef()) {
          if (!overSet.contains(a)) {
            rFree.insert(a);
            if (lFree.contains(a))
              disjoint = false;
          }
        }
        std::string opName = (!lFree.empty() && !rFree.empty() && disjoint)
                                 ? "weft_kernel.outer_contract"
                                 : "weft_kernel.contract";
        c.line(irId(view.result(0)) + " = \"" + opName + "\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) +
               ") <{" + props + "}> : (" + lTy + ", " + rTy + ") -> " + oTy);
        return llvm::Error::success();
      });

  rules["tl_weft.task_for"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        auto iterAxes = view.attrOfType<ArrayAttr>("iter_axes");
        auto iterEncs = view.attrOfType<ArrayAttr>("iter_encodings");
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
              Attribute enc =
                  (iterEncs && i < iterEncs.size()) ? iterEncs[i] : Attribute{};
              tys.push_back(formatWeftValueTypeFromAttr(view.resultType(i),
                                                        iterAxes[i], enc));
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
          bool hasPipe = view.attrOfType<BoolAttr>("has_pipeline").getValue();
          if (hasPipe) {
            int64_t depth = view.attrOfType<IntegerAttr>("num_stages").getInt();
            c.line("} {weft.pipeline.depth = " + std::to_string(depth) +
                   " : i64}");
          } else {
            c.line("}");
          }
          if (view.numResults() > 1) {
            std::string tup = irId(view.result(0)) + "_t";
            emitTupleUnpack(c, view, tup, iterAxes, iterEncs);
          }
        }
        return llvm::Error::success();
      });

  rules["tl_weft.task_if"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        auto resAxes = view.attrOfType<ArrayAttr>("res_axes");
        auto resEncs = view.attrOfType<ArrayAttr>("res_encodings");
        SmallVector<std::string, 4> tys;
        for (unsigned i = 0; i < view.numResults(); ++i) {
          Attribute enc =
              (resEncs && i < resEncs.size()) ? resEncs[i] : Attribute{};
          tys.push_back(
              formatWeftValueTypeFromAttr(view.resultType(i), resAxes[i], enc));
        }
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
              emitTupleUnpack(c, view, tup, resAxes, resEncs);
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
        auto valEncs = view.attrOfType<ArrayAttr>("val_encodings");
        SmallVector<std::string, 4> vals, tys;
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          vals.push_back(irId(view.operand(i)));
          Attribute enc =
              (valEncs && i < valEncs.size()) ? valEncs[i] : Attribute{};
          tys.push_back(formatWeftValueTypeFromAttr(view.operandType(i),
                                                    valAxes[i], enc));
        }
        c.line("scf.yield " + llvm::join(vals, ", ") + " : " +
               llvm::join(tys, ", "));
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_domain",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        std::string pTy = view.attrOfType<StringAttr>("parent_type").str();
        std::string dTy = view.attrOfType<StringAttr>("domain_type").str();
        c.line(irId(view.result(0)) + " = \"weft_kernel.domain\"(" +
               irId(view.operand(0)) + ", " + irId(view.operand(1)) + ", " +
               irId(view.operand(2)) + ", " + irId(view.operand(3)) + ") : (" +
               pTy + ", index, index, index) -> " + dTy);
        return llvm::Error::success();
      });

  rules["tl_weft.task_level"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        std::string domTy = view.attrOfType<StringAttr>("domain_type").str();
        std::string ptTy = view.attrOfType<StringAttr>("point_type").str();
        auto cAxes = view.attrOfType<ArrayAttr>("carried_axes");
        auto cEncs = view.attrOfType<ArrayAttr>("carried_encodings");
        auto sAxes = view.attrOfType<ArrayAttr>("state_axes");
        auto sEncs = view.attrOfType<ArrayAttr>("state_encodings");
        auto gAxes = view.attrOfType<ArrayAttr>("staged_axes");
        auto gEncs = view.attrOfType<ArrayAttr>("staged_encodings");

        if (at == PrintPoint::Enter) {
          SmallVector<std::string, 4> ops;
          for (unsigned i = 0; i < view.numOperands(); ++i)
            ops.push_back(irId(view.operand(i)));
          std::string prefix = "";
          if (view.numResults() == 1)
            prefix = irId(view.result(0)) + " = ";
          else if (view.numResults() > 1)
            prefix = irId(view.result(0)) + "_t:" +
                     std::to_string(view.numResults()) + " = ";
          c.line(prefix + "\"weft_kernel.level\"(" + llvm::join(ops, ", ") +
                 ") ({");
        } else if (at == PrintPoint::BeginBlock) {
          auto bArgs = view.blockArguments();
          auto bArgTys = view.blockArgumentTypes();
          SmallVector<std::string, 8> sigs;
          sigs.push_back(irId(bArgs[0]) + ": " + ptTy);
          if (c.region == 2) {
            size_t nCarried = cAxes.size();
            size_t nState = sAxes.size();
            size_t nStaged = gAxes.size();
            for (size_t i = 0; i < nCarried; ++i) {
              Attribute enc = i < cEncs.size() ? cEncs[i] : Attribute{};
              sigs.push_back(irId(bArgs[1 + i]) + ": " +
                             formatWeftValueTypeFromAttr(bArgTys[1 + i],
                                                         cAxes[i], enc));
            }
            for (size_t i = 0; i < nState; ++i) {
              Attribute enc = i < sEncs.size() ? sEncs[i] : Attribute{};
              sigs.push_back(
                  irId(bArgs[1 + nCarried + i]) + ": " +
                  formatWeftValueTypeFromAttr(bArgTys[1 + nCarried + i],
                                              sAxes[i], enc));
            }
            for (size_t i = 0; i < nStaged; ++i) {
              Attribute enc = i < gEncs.size() ? gEncs[i] : Attribute{};
              sigs.push_back(irId(bArgs[1 + nCarried + nState + i]) + ": " +
                             formatWeftValueTypeFromAttr(
                                 bArgTys[1 + nCarried + nState + i], gAxes[i],
                                 enc));
            }
          }
          c.line("^bb0(" + llvm::join(sigs, ", ") + "):");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          if (c.region < 2) {
            c.line("}, {");
          } else {
            SmallVector<std::string, 4> inTys{domTy}, outTys;
            for (unsigned i = 0; i < view.numResults(); ++i) {
              Attribute enc =
                  (cEncs && i < cEncs.size()) ? cEncs[i] : Attribute{};
              std::string ty = formatWeftValueTypeFromAttr(view.resultType(i),
                                                           cAxes[i], enc);
              inTys.push_back(ty);
              outTys.push_back(ty);
            }
            std::string outSig =
                outTys.size() == 1 ? outTys[0] : ("(" + llvm::join(outTys, ", ") + ")");
            c.line("}) : (" + llvm::join(inTys, ", ") + ") -> " + outSig);
            if (view.numResults() > 1) {
              std::string tup = irId(view.result(0)) + "_t";
              emitTupleUnpack(c, view, tup, cAxes, cEncs);
            }
          }
        }
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_births_yield",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        auto valAxes = view.attrOfType<ArrayAttr>("val_axes");
        auto valEncs = view.attrOfType<ArrayAttr>("val_encodings");
        SmallVector<std::string, 4> vals, tys;
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          vals.push_back(irId(view.operand(i)));
          Attribute enc =
              (valEncs && i < valEncs.size()) ? valEncs[i] : Attribute{};
          tys.push_back(formatWeftValueTypeFromAttr(view.operandType(i),
                                                    valAxes[i], enc));
        }
        c.line("\"weft_kernel.births_yield\"(" + llvm::join(vals, ", ") +
               ") : (" + llvm::join(tys, ", ") + ") -> ()");
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_handoff",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        auto valAxes = view.attrOfType<ArrayAttr>("val_axes");
        auto valEncs = view.attrOfType<ArrayAttr>("val_encodings");
        SmallVector<std::string, 4> vals, tys;
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          vals.push_back(irId(view.operand(i)));
          Attribute enc =
              (valEncs && i < valEncs.size()) ? valEncs[i] : Attribute{};
          tys.push_back(formatWeftValueTypeFromAttr(view.operandType(i),
                                                    valAxes[i], enc));
        }
        c.line("\"weft_kernel.handoff\"(" + llvm::join(vals, ", ") + ") : (" +
               llvm::join(tys, ", ") + ") -> ()");
        return llvm::Error::success();
      });

  rules["tl_weft.task_scan"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        auto inAxes = view.attrOfType<ArrayAttr>("in_axes");
        int64_t axis = view.attrOfType<IntegerAttr>("axis").getInt();
        bool rev = view.attrOfType<BoolAttr>("reverse").getValue();
        if (at == PrintPoint::BeginBlock) {
          SmallVector<std::string, 4> ops;
          for (unsigned i = 0; i < view.numOperands(); ++i)
            ops.push_back(irId(view.operand(i)));
          std::string prefix =
              view.numResults() == 1
                  ? (irId(view.result(0)) + " = ")
                  : (irId(view.result(0)) + "_t:" +
                     std::to_string(view.numResults()) + " = ");
          c.line(prefix + "\"weft_kernel.scan\"(" + llvm::join(ops, ", ") +
                 ") <{axis = " + std::to_string(axis) + " : i64, reverse = " +
                 (rev ? "true" : "false") + "}> ({");
          auto bArgs = view.blockArguments();
          auto bTys = view.blockArgumentTypes();
          SmallVector<std::string, 4> sigs;
          for (size_t i = 0; i < bArgs.size(); ++i)
            sigs.push_back(irId(bArgs[i]) + ": " +
                           formatWeftScalarType(bTys[i]));
          c.line("^bb0(" + llvm::join(sigs, ", ") + "):");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          SmallVector<std::string, 4> inTys, outTys;
          for (unsigned i = 0; i < view.numOperands(); ++i) {
            std::string ty =
                formatWeftValueTypeFromAttr(view.operandType(i), inAxes[i]);
            inTys.push_back(ty);
            outTys.push_back(ty);
          }
          std::string outSig =
              outTys.size() == 1 ? outTys[0] : ("(" + llvm::join(outTys, ", ") + ")");
          c.line("}) : (" + llvm::join(inTys, ", ") + ") -> " + outSig);
          if (view.numResults() > 1) {
            std::string tup = irId(view.result(0)) + "_t";
            emitTupleUnpack(c, view, tup, inAxes);
          }
        }
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_scan_yield",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        SmallVector<std::string, 4> vals, tys;
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          vals.push_back(irId(view.operand(i)));
          tys.push_back(formatWeftScalarType(view.operandType(i)));
        }
        c.line("\"weft_kernel.scan_yield\"(" + llvm::join(vals, ", ") +
               ") : (" + llvm::join(tys, ", ") + ") -> ()");
        return llvm::Error::success();
      });

  rules["tl_weft.task_reduce_region"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        auto inAxes = view.attrOfType<ArrayAttr>("in_axes");
        auto outAxes = view.attrOfType<ArrayAttr>("out_axes");
        int64_t axis = view.attrOfType<IntegerAttr>("axis").getInt();
        if (at == PrintPoint::BeginBlock) {
          SmallVector<std::string, 4> ops;
          for (unsigned i = 0; i < view.numOperands(); ++i)
            ops.push_back(irId(view.operand(i)));
          std::string prefix =
              view.numResults() == 1
                  ? (irId(view.result(0)) + " = ")
                  : (irId(view.result(0)) + "_t:" +
                     std::to_string(view.numResults()) + " = ");
          c.line(prefix + "\"weft_kernel.reduce_region\"(" +
                 llvm::join(ops, ", ") + ") <{axis = " + std::to_string(axis) +
                 " : i64}> ({");
          auto bArgs = view.blockArguments();
          auto bTys = view.blockArgumentTypes();
          SmallVector<std::string, 4> sigs;
          for (size_t i = 0; i < bArgs.size(); ++i)
            sigs.push_back(irId(bArgs[i]) + ": " +
                           formatWeftScalarType(bTys[i]));
          c.line("^bb0(" + llvm::join(sigs, ", ") + "):");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          SmallVector<std::string, 4> inTys, outTys;
          for (unsigned i = 0; i < view.numOperands(); ++i)
            inTys.push_back(
                formatWeftValueTypeFromAttr(view.operandType(i), inAxes[i]));
          for (unsigned i = 0; i < view.numResults(); ++i)
            outTys.push_back(
                formatWeftValueTypeFromAttr(view.resultType(i), outAxes[i]));
          std::string outSig =
              outTys.size() == 1 ? outTys[0] : ("(" + llvm::join(outTys, ", ") + ")");
          c.line("}) : (" + llvm::join(inTys, ", ") + ") -> " + outSig);
          if (view.numResults() > 1) {
            std::string tup = irId(view.result(0)) + "_t";
            emitTupleUnpack(c, view, tup, outAxes);
          }
        }
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_reduce_yield",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        SmallVector<std::string, 4> vals, tys;
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          vals.push_back(irId(view.operand(i)));
          tys.push_back(formatWeftScalarType(view.operandType(i)));
        }
        c.line("\"weft_kernel.reduce_yield\"(" + llvm::join(vals, ", ") +
               ") : (" + llvm::join(tys, ", ") + ") -> ()");
        return llvm::Error::success();
      });

  rules["tl_weft.task_helper"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        std::string name = view.attrOfType<StringAttr>("name").str();
        bool noinl = view.attrOfType<BoolAttr>("noinline").getValue();
        auto resStrs = view.attrOfType<ArrayAttr>("res_types_str");
        if (at == PrintPoint::BeginBlock) {
          std::string prefix = "";
          if (view.numResults() == 1)
            prefix = irId(view.result(0)) + " = ";
          else if (view.numResults() > 1)
            prefix = irId(view.result(0)) + "_t:" +
                     std::to_string(view.numResults()) + " = ";
          c.line(prefix + "\"weft_kernel.helper\"() <{name = \"" + name +
                 "\", noinline = " + (noinl ? "true" : "false") + "}> ({");
          c.indent++;
        } else if (at == PrintPoint::EndBlock) {
          c.indent--;
          SmallVector<std::string, 4> outTys;
          for (Attribute a : resStrs)
            outTys.push_back(cast<StringAttr>(a).str());
          std::string outSig =
              outTys.size() == 1 ? outTys[0] : ("(" + llvm::join(outTys, ", ") + ")");
          c.line("}) : () -> " + outSig);
          if (view.numResults() > 1) {
            std::string tup = irId(view.result(0)) + "_t";
            emitTupleUnpackByTypeStr(c, view, tup, resStrs);
          }
        }
        return llvm::Error::success();
      });

  enterLocal(
      "tl_weft.task_helper_return",
      [](const LocalOpView &view, PrintContext &c) -> llvm::Error {
        auto valStrs = view.attrOfType<ArrayAttr>("val_types_str");
        SmallVector<std::string, 4> vals, tys;
        for (unsigned i = 0; i < view.numOperands(); ++i) {
          vals.push_back(irId(view.operand(i)));
          tys.push_back(cast<StringAttr>(valStrs[i]).str());
        }
        c.line("\"weft_kernel.helper_return\"(" + llvm::join(vals, ", ") +
               ") : (" + llvm::join(tys, ", ") + ") -> ()");
        return llvm::Error::success();
      });

  // ---------------- Region 1 ("host.c") PrintRule::local ----------------
  rules["tl_weft.host_entry"] = PrintRule::local(
      [](const LocalOpView &view, PrintPoint at,
         PrintContext &c) -> llvm::Error {
        int64_t arenaBytes =
            view.attrOfType<IntegerAttr>("arena_bytes").getInt();
        int64_t stackLim =
            view.attrOfType<IntegerAttr>("private_stack_limit").getInt();
        if (at == PrintPoint::Enter) {
          c.line("#define _POSIX_C_SOURCE 200809L");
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
          c.line("static _Thread_local void *g_tilelang_arena_ptr = NULL;");
          c.line("const char *tilelang_last_error(void) { return g_tilelang_last_error; }");
          c.line("");
          c.line("int32_t tilelang_host_entry_batch(");
          c.line("    void *const *buf_ptrs,");
          c.line("    const int64_t *scalar_i64,");
          c.line("    const int64_t *shape_vals,");
          c.line("    const int64_t *stride_vals,");
          c.line("    int64_t grid0, int64_t grid1, int64_t grid2,");
          c.line("    int64_t grain, int64_t workers, int64_t repeat_count) {");
        } else if (at == PrintPoint::BeginBlock) {
          c.indent = 1;
          c.line("void *tl_heap_arena = NULL;");
          c.line("const size_t tl_arena_req = (size_t)" +
                 std::to_string(std::max<int64_t>(0, arenaBytes)) + "ULL;");
          c.line("(void)g_tilelang_arena_ptr; (void)tl_arena_req;");
          if (arenaBytes > 0 && arenaBytes <= stackLim) {
            c.line("_Alignas(64) uint8_t tl_stack_arena[" +
                   std::to_string(arenaBytes) + "];");
            c.line("g_tilelang_arena_ptr = (void *)tl_stack_arena;");
          } else if (arenaBytes > stackLim) {
            c.line("if (posix_memalign(&tl_heap_arena, 64, (size_t)" +
                   std::to_string(arenaBytes) + ") != 0) return -2;");
            c.line("g_tilelang_arena_ptr = tl_heap_arena;");
          }
        } else if (at == PrintPoint::EndBlock) {
          c.indent = 0;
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
        int64_t defGrain =
            view.attrOfType<IntegerAttr>("default_grain").getInt();
        int64_t addrBits = view.attrOfType<IntegerAttr>("addr_bits").getInt();
        int64_t barrierSplit =
            view.attrOfType<IntegerAttr>("barrier_split").getInt();
        auto rowGrains = view.attrOfType<DenseI64ArrayAttr>("row_grains");
        auto rowThreads = view.attrOfType<DenseI64ArrayAttr>("row_threads");

        bool useNarrowIdx = (addrBits == 32);
        std::string idxCTy = useNarrowIdx ? "int32_t" : "int64_t";

        c.line("(void)buf_ptrs; (void)scalar_i64; (void)shape_vals; (void)stride_vals;");
        c.line("g_tilelang_last_error[0] = 0;");
        c.line("if (grid0 <= 0 || grid1 <= 0 || grid2 <= 0 || repeat_count <= 0) { free(tl_heap_arena); return 0; }");
        c.line("const int64_t total_jobs = grid0 * grid1 * grid2;");
        c.line("const int64_t eff_grain = grain > 0 ? grain : " +
               std::to_string(std::max<int64_t>(1, defGrain)) + "LL;");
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
                   std::to_string(slot) + "]; (void)" + vName + ";");
            callArgs.push_back("buf_ptrs[" + std::to_string(slot) + "]");
          } else {
            c.line(cTy + " " + vName + "; memcpy(&" + vName +
                   ", &scalar_i64[" + std::to_string(slot) + "], sizeof(" +
                   cTy + "));");
            callArgs.push_back(vName);
          }
        }

        for (int64_t p = 0; p < pidCount; ++p)
          callArgs.push_back("(size_t)pid" + std::to_string(p));
        for (int64_t s = 0; s < nSyms; ++s)
          callArgs.push_back("(size_t)shape_vals[" + std::to_string(s) + "]");
        for (int64_t st = 0; st < nStrides; ++st)
          callArgs.push_back("(size_t)stride_vals[" + std::to_string(st) + "]");

        std::string invoke = sym + "(" + llvm::join(callArgs, ", ") + ");";

        c.line("/* addr_bits=" + std::to_string(addrBits) + " (" + idxCTy + ") */");
        c.line("int32_t host_status = 0;");
        c.line("char host_err[512]; host_err[0] = 0;");
        c.line("if (eff_threads <= 1 || total_jobs <= 1) {");
        c.indent++;
        c.line("(void)weft_kernel_take_status(NULL, 0);");
        if (useNarrowIdx) {
          c.line("const int32_t g0_n = (int32_t)grid0, g1_n = (int32_t)grid1, tj_n = (int32_t)total_jobs;");
          c.line("for (int64_t tl_rep = 0; tl_rep < repeat_count; ++tl_rep) {");
          c.indent++;
          c.line("for (int32_t job = 0; job < tj_n; ++job) {");
          c.indent++;
          c.line("const int32_t pid0 = job % g0_n;");
          c.line("const int32_t rem = job / g0_n;");
          c.line("const int32_t pid1 = rem % g1_n;");
          c.line("const int32_t pid2 = rem / g1_n;");
        } else {
          c.line("for (int64_t tl_rep = 0; tl_rep < repeat_count; ++tl_rep) {");
          c.indent++;
          c.line("for (int64_t job = 0; job < total_jobs; ++job) {");
          c.indent++;
          c.line("const int64_t pid0 = job % grid0;");
          c.line("const int64_t rem = job / grid0;");
          c.line("const int64_t pid1 = rem % grid1;");
          c.line("const int64_t pid2 = rem / grid1;");
        }
        c.line("(void)pid0; (void)pid1; (void)pid2;");
        c.line(invoke);
        c.indent--;
        c.line("}");
        c.line("#if defined(__clang__) || defined(__GNUC__)");
        c.line("__asm__ volatile(\"\" ::: \"memory\");");
        c.line("#endif");
        c.indent--;
        c.line("}");
        c.line("char task_err[512];");
        c.line("int32_t st = (int32_t)weft_kernel_take_status(task_err, sizeof(task_err));");
        c.line("if (st != 0) { host_status = st; memcpy(host_err, task_err, sizeof(host_err)); }");
        c.line("weft_kernel_release_hw_context();");
        c.indent--;
        c.line("} else {");
        c.indent++;
        c.line("#pragma omp parallel num_threads((int)eff_threads)");
        c.line("{");
        c.indent++;
        c.line("void *tl_omp_heap = NULL;");
        c.line("if (tl_arena_req > 0 && g_tilelang_arena_ptr == NULL) {");
        c.indent++;
        c.line("if (posix_memalign(&tl_omp_heap, 64, tl_arena_req) == 0) { g_tilelang_arena_ptr = tl_omp_heap; }");
        c.line("else { __atomic_store_n(&host_status, -2, __ATOMIC_RELAXED); }");
        c.indent--;
        c.line("}");
        c.line("(void)weft_kernel_take_status(NULL, 0);");
        auto emitOmpJobLoop = [&](const std::string &startExpr,
                                  const std::string &endExpr,
                                  const std::string &schedGrain) {
          c.line("#pragma omp for schedule(static, " + schedGrain + ")");
          if (useNarrowIdx) {
            c.line("for (int32_t job = " + startExpr + "; job < " + endExpr +
                   "; ++job) {");
            c.indent++;
            c.line("if (__atomic_load_n(&host_status, __ATOMIC_RELAXED) != 0) continue;");
            c.line("const int32_t pid0 = job % g0_n;");
            c.line("const int32_t rem = job / g0_n;");
            c.line("const int32_t pid1 = rem % g1_n;");
            c.line("const int32_t pid2 = rem / g1_n;");
          } else {
            c.line("for (int64_t job = " + startExpr + "; job < " + endExpr +
                   "; ++job) {");
            c.indent++;
            c.line("if (__atomic_load_n(&host_status, __ATOMIC_RELAXED) != 0) continue;");
            c.line("const int64_t pid0 = job % grid0;");
            c.line("const int64_t rem = job / grid0;");
            c.line("const int64_t pid1 = rem % grid1;");
            c.line("const int64_t pid2 = rem / grid1;");
          }
          c.line("(void)pid0; (void)pid1; (void)pid2;");
          c.line(invoke);
          c.indent--;
          c.line("}");
        };
        if (useNarrowIdx) {
          c.line("const int32_t g0_n = (int32_t)grid0, g1_n = (int32_t)grid1, tj_n = (int32_t)total_jobs;");
        }
        c.line("for (int64_t tl_rep = 0; tl_rep < repeat_count; ++tl_rep) {");
        c.indent++;
        if (barrierSplit > 0) {
          std::string spStr = useNarrowIdx
                                  ? ("(int32_t)" + std::to_string(barrierSplit))
                                  : (std::to_string(barrierSplit) + "LL");
          std::string tjStr = useNarrowIdx ? "tj_n" : "total_jobs";
          c.line("if (" + spStr + " < " + tjStr + ") {");
          c.indent++;
          emitOmpJobLoop("0", spStr, "1");
          emitOmpJobLoop(spStr, tjStr, "eff_grain");
          c.indent--;
          c.line("} else {");
          c.indent++;
          emitOmpJobLoop("0", tjStr, "eff_grain");
          c.indent--;
          c.line("}");
        } else {
          emitOmpJobLoop("0", useNarrowIdx ? "tj_n" : "total_jobs", "eff_grain");
        }
        c.line("#if defined(__clang__) || defined(__GNUC__)");
        c.line("__asm__ volatile(\"\" ::: \"memory\");");
        c.line("#endif");
        c.indent--;
        c.line("}");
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
        c.line("weft_kernel_release_hw_context();");
        c.line("if (tl_omp_heap != NULL) { g_tilelang_arena_ptr = NULL; free(tl_omp_heap); }");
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
        c.line("if (tl_heap_arena != NULL) { g_tilelang_arena_ptr = NULL; free(tl_heap_arena); }");
        c.line("return host_status;");
        c.indent = 0;
        c.line("}");
        c.line("");
        c.line("int32_t tilelang_host_entry(");
        c.line("    void *const *buf_ptrs,");
        c.line("    const int64_t *scalar_i64,");
        c.line("    const int64_t *shape_vals,");
        c.line("    const int64_t *stride_vals,");
        c.line("    int64_t grid0, int64_t grid1, int64_t grid2,");
        c.line("    int64_t grain, int64_t workers) {");
        c.indent = 1;
        c.line("return tilelang_host_entry_batch(buf_ptrs, scalar_i64, shape_vals, stride_vals, grid0, grid1, grid2, grain, workers, 1LL);");
        c.indent = 0;
        c.line("}");
        c.line("");

        // Emit row_dispatch entry point for multi-row CIMEAS1 measurement:
        // int64_t row_grains_tbl[] = {...};
        SmallVector<std::string, 4> rgStrs, rtStrs;
        for (int64_t g : rowGrains.asArrayRef())
          rgStrs.push_back(std::to_string(std::max<int64_t>(1, g)) + "LL");
        for (int64_t t : rowThreads.asArrayRef())
          rtStrs.push_back(std::to_string(std::max<int64_t>(0, t)) + "LL");
        if (rgStrs.empty()) {
          rgStrs.push_back("1LL");
          rtStrs.push_back("0LL");
        }
        c.line("int64_t tilelang_row_grain(int64_t row_idx) {");
        c.indent = 1;
        c.line("static const int64_t kRowGrains[] = {" +
               llvm::join(rgStrs, ", ") + "};");
        c.line("const int64_t n = (int64_t)(sizeof(kRowGrains) / sizeof(kRowGrains[0]));");
        c.line("return (row_idx >= 0 && row_idx < n) ? kRowGrains[row_idx] : kRowGrains[0];");
        c.indent = 0;
        c.line("}");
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
    obj["task.weftir"] = taskIt->second;
    obj["host"] = hostIt->second;
    if (obj.getInteger("pid_count").value_or(0) > 0)
      obj["host.c"] = hostIt->second;
    out << llvm::json::Value(std::move(obj));
    return llvm::Error::success();
  };

  return p;
}

void bind(Unit &unit) {
  unit.dialects = registerWeftDialect;
  registerWeftMicrokernelCost(unit);
  registerWeftVectorScheduleCost(unit);
  registerWeftVectorSchedule(unit);
  registerWeftContracts(unit);

  auto addParity = [&](ParityDeclaration d) {
    unit.parity.push_back({std::move(d), COMPILERINFRA_SOURCE});
  };
  addParity({"levels/algorithm/tile::pointwise-activation",
             "*",
             ParityStatus::Implemented,
             {"levels/storage/supply::vector-schedule",
              "exits/weft::weft-vector-enumerate", "tile@canonical",
              "weft@legal"},
             "Canonicalized Weft SIMD/RVV vector pointwise and transcendental activations"});
  addParity({"levels/algorithm/tile::row-reduction",
             "*",
             ParityStatus::Implemented,
             {"levels/storage/supply::vector-schedule",
              "exits/weft::weft-vector-enumerate", "tile@canonical",
              "weft@legal"},
             "Validity-masked Weft horizontal vector reductions and multi-pass row normalizations"});
  addParity({"levels/execution/cpu::cohort-task-partition",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::work-partition",
              "levels/execution/cpu::apply-work-partition", "cpu@tasked",
              "weft@realized"},
             "C11 OpenMP static-grain cohort dispatch across homogeneous CPU sets"});
  addParity({"levels/execution/cpu::cache-tile-blocking",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::tile-blocking",
              "levels/execution/cpu::apply-tile-blocking", "cpu@decided",
              "weft@bound"},
             "Two-level register and L1/L2/DRAM cache hierarchy macro-tile blocking"});
  addParity({"levels/execution/cpu::dense-tile-contraction",
             "*",
             ParityStatus::Implemented,
             {"levels/execution/cpu::contraction-engine",
              "exits/weft::weft-contraction-enumerate",
              "exits/weft::weft-simd-fma", "weft@bound"},
             "Tiled outer_contract and dot across x86 AVX2/VNNI/BRGeMM and RISC-V RVV/Zvfbfwma/IME1/IME2"});
  addParity({"levels/storage/supply::tile-ssa-residency",
             "*",
             ParityStatus::Implemented,
             {"levels/storage/supply::panel-residency",
              "levels/storage/supply::software-pipeline",
              "levels/storage/supply::vector-schedule", "supply@allocated",
              "weft@realized"},
             "Cache-aware panel residency, software pipelining, vector scheduling, and disjoint-scope arena storage"});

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
