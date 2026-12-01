#include "../ir/Dialect.h"
#include "mlir/IR/Builders.h"
#include "tilelang_weft/exits/weft/abi/WeftABI.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"
#include <algorithm>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tl = tilelang_weft::tile;
namespace tc = tilelang_weft::cpu;
namespace ts = tilelang_weft::supply;
namespace wab = tilelang_weft::abi::weft;

namespace {

std::string weftImplForContraction(Operation *op, StringRef engine) {
  if (isa<tl::MacGroupsOp>(op))
    return "";
  bool isDot = isa<tc::DotOp>(op);
  if (engine == "rvv-zvfbfwma")
    return std::string(isDot ? wab::kImplDotRvvBf16Wma : wab::kImplRvvBf16Wma);
  if (engine == "spacemit-ime1-i8")
    return std::string(isDot ? wab::kImplDotIme1 : wab::kImplIme1Dot);
  if (engine == "spacemit-ime2-i8" || engine == "spacemit-ime2-i4")
    return std::string(isDot ? wab::kImplDotIme2 : wab::kImplIme2Dot);
  if (engine == "x86-avx-vnni")
    return std::string(isDot ? wab::kImplDotAvxVnni : wab::kImplAvxVnni);
  if (engine == "onednn-brgemm-f32" && !isDot)
    return std::string(wab::kImplBrgemmF32);
  return std::string(isDot ? wab::kImplDotSimdFma : wab::kImplSimdFma);
}

} // namespace

void registerWeftVectorSchedule(Unit &unit) {
  // 1. Exit-aware contraction strategy binding Weft TypedContract implementation IDs
  {
    Strategy cStrat;
    cStrat.name = "weft-contraction-enumerate";
    cStrat.family = "levels/execution/cpu::contraction-engine";
    cStrat.enumerate = [](Operation *op, const TargetProfile &,
                          AnalysisManager &)
        -> llvm::Expected<std::vector<StructuralCandidate>> {
      if (!isa<tc::ContractOp, tc::DotOp, tl::MacGroupsOp>(op))
        return std::vector<StructuralCandidate>{};
      Builder b(op->getContext());
      auto lSt = dyn_cast<ShapedType>(op->getOperand(0).getType());
      Type lElem = lSt ? lSt.getElementType() : Type{};

      std::vector<StructuralCandidate> out;
      auto push = [&](StringRef id, StringRef topo) {
        std::vector<std::string> impls;
        std::string imp = weftImplForContraction(op, id);
        if (!imp.empty())
          impls.push_back(imp);
        out.push_back(StructuralCandidate{
            id.str(), topo.str(), b.getStringAttr(id), {}, std::move(impls)});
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

      push("rvv-i8-widening", "vector-widening-i32");
      push("rvv-i16-narrow-acc", "vector-narrow-i16");
      push("spacemit-ime1-i8", "matrix-ime1-i8");
      push("spacemit-ime2-i8", "matrix-ime2-i8");
      push("spacemit-ime2-i4", "matrix-ime2-i4");
      push("x86-avx-vnni", "x86-vnni-mac");
      push("simd-f32-fma", "software-dequant-f32");
      return out;
    };
    unit.strategies.push_back({std::move(cStrat), COMPILERINFRA_SOURCE});
  }

  // 2. Exit-aware vector/register/LUT schedule enumeration strategy
  {
    Strategy vStrat;
    vStrat.name = "weft-vector-enumerate";
    vStrat.family = "levels/storage/supply::vector-schedule";
    vStrat.enumerate = [](Operation *op, const TargetProfile &,
                          AnalysisManager &)
        -> llvm::Expected<std::vector<StructuralCandidate>> {
      if (!isa<ts::ProgramOp>(op))
        return std::vector<StructuralCandidate>{};
      Builder b(op->getContext());

      int64_t lutEntries = 0;
      int64_t baseGroups = 4;
      op->walk([&](tl::LookupOp lkp) {
        if (auto st = dyn_cast<ShapedType>(lkp.getTable().getType()))
          if (st.hasStaticShape())
            lutEntries = std::max<int64_t>(lutEntries, st.getNumElements());
      });
      op->walk([&](tl::ExtractOp ext) {
        auto st = dyn_cast<ShapedType>(ext.getInput().getType());
        if (st && st.hasStaticShape() && st.getRank() == 1 &&
            !ext.getIndices().empty() &&
            isa<ShapedType>(ext.getIndices()[0].getType())) {
          lutEntries = std::max<int64_t>(lutEntries, st.getNumElements());
        }
      });
      op->walk([&](tl::EncodingDeclOp ed) {
        if (!(ed.getElements() >= 2 && ed.getElements() <= 8 &&
              ed.getStorageBits() == ed.getElements() * 8)) {
          baseGroups = std::max<int64_t>(baseGroups, lutEntries > 0 ? 8 : 6);
        }
      });

      SmallVector<StringRef, 3> lutModes;
      if (lutEntries <= 0) {
        lutModes.push_back("none");
      } else {
        lutModes.push_back("vrgather");
        lutModes.push_back("vrgather_chunked16");
        lutModes.push_back("word_load_packed");
      }

      std::vector<StructuralCandidate> out;
      auto push = [&](int64_t lmul, int64_t unroll, StringRef lutMode) {
        int64_t liveGroups = (baseGroups + 2 * (unroll - 1)) * lmul;
        bool outline = liveGroups >= 24;
        std::string cid = "vec_m" + std::to_string(lmul) + "_u" +
                          std::to_string(unroll) + "_" + lutMode.str();
        std::string topo =
            "lmul" + std::to_string(lmul) + "-" + lutMode.str() +
            (outline ? "-outlined" : "");
        Attribute attr = b.getDictionaryAttr({
            b.getNamedAttr("lmul", b.getI64IntegerAttr(lmul)),
            b.getNamedAttr("unroll", b.getI64IntegerAttr(unroll)),
            b.getNamedAttr("lut_mode", b.getStringAttr(lutMode)),
            b.getNamedAttr("outline", b.getBoolAttr(outline)),
        });
        out.push_back(StructuralCandidate{cid, topo, attr, {}, {}});
      };

      for (StringRef lm : lutModes) {
        push(1, 1, lm);
        push(1, 4, lm);
        push(2, 2, lm);
        push(2, 4, lm);
        push(4, 1, lm);
        push(4, 2, lm);
        push(8, 1, lm);
      }
      return out;
    };
    unit.strategies.push_back({std::move(vStrat), COMPILERINFRA_SOURCE});
  }
}

} // namespace CI_UNIT_NAMESPACE
