#include "../ir/Dialect.h"
#include "tilelang_weft/levels/algorithm/tile/analysis/CostFacts.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"
#include <algorithm>
#include <cmath>

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tl = tilelang_weft::tile;
namespace tc = tilelang_weft::cpu;
namespace ts = tilelang_weft::supply;
namespace tw = tilelang_weft::weft;
namespace tab = tilelang_weft::abi::tile;
namespace cab = tilelang_weft::abi::cpu;

namespace {

struct MicrokernelTileGeometry {
  int64_t bm = 16;
  int64_t bn = 32;
  int64_t bk = 64;
  int64_t groupK = 32;
  int64_t weightBits = 0;
  StringRef engine = "simd-f32-fma";
};

MicrokernelTileGeometry extractContractionGeometry(Operation *op,
                                                   Attribute candVal) {
  MicrokernelTileGeometry g;
  if (auto sa = dyn_cast_or_null<StringAttr>(candVal))
    g.engine = sa.getValue();

  if (!op)
    return g;

  Operation *scope = op;
  while (scope->getParentOp() &&
         !isa<tc::CohortOp, ts::ProgramOp, tw::ProgramOp, ModuleOp>(scope))
    scope = scope->getParentOp();

  if (auto tb =
          scope->getAttrOfType<DenseI64ArrayAttr>(cab::kTileBlockingAttr)) {
    if (tb.size() == 3) {
      g.bm = std::max<int64_t>(1, tb[0]);
      g.bn = std::max<int64_t>(1, tb[1]);
      g.bk = std::max<int64_t>(1, tb[2]);
    }
  }

  int64_t encElems = 0, encBits = 0, maxFieldBits = 0;
  scope->walk([&](tl::EncodingDeclOp ed) {
    int64_t e = ed.getElements();
    int64_t sb = ed.getStorageBits();
    if (e >= 2 && e <= 8 && sb == e * 8)
      return;
    bool q8Partner =
        (e == 32 && (sb == 272 || sb == 288)) || (e == 256 && sb == 2336);
    if (encElems == 0 || !q8Partner) {
      encElems = e;
      encBits = sb;
      maxFieldBits = 0;
      for (Attribute ftAttr : ed.getFieldTypes()) {
        StringRef ft = cast<StringAttr>(ftAttr).getValue();
        if (ft == "u2" || ft == "ui2")
          maxFieldBits = std::max<int64_t>(maxFieldBits, 2);
        else if (ft == "u4" || ft == "ui4" || ft == "i4" || ft == "si4")
          maxFieldBits = std::max<int64_t>(maxFieldBits, 4);
        else if (ft == "u6" || ft == "ui6")
          maxFieldBits = std::max<int64_t>(maxFieldBits, 6);
        else if (ft == "i8" || ft == "si8" || ft == "u8" || ft == "ui8")
          maxFieldBits = std::max<int64_t>(maxFieldBits, 8);
      }
    }
  });
  auto schema = tab::classifyRecordSchema(encElems, encBits, maxFieldBits, 0, 1);
  if (schema.isQuantized) {
    g.groupK = schema.groupK;
    g.weightBits = schema.weightBits;
  }

  if (op->getNumOperands() >= 2) {
    auto lSt = dyn_cast<ShapedType>(op->getOperand(0).getType());
    auto rSt = dyn_cast<ShapedType>(op->getOperand(1).getType());
    auto oSt = op->getNumResults() > 0
                   ? dyn_cast<ShapedType>(op->getResult(0).getType())
                   : ShapedType{};
    if (oSt && oSt.hasRank() && oSt.getRank() >= 2) {
      g.bm = std::max<int64_t>(1, oSt.getDimSize(0));
      g.bn = std::max<int64_t>(1, oSt.getDimSize(1));
    } else if (oSt && oSt.hasRank() && oSt.getRank() == 1) {
      g.bm = 1;
      g.bn = std::max<int64_t>(1, oSt.getDimSize(0));
    }
    if (lSt && lSt.hasRank() && lSt.getRank() >= 1)
      g.bk = std::max<int64_t>(1, lSt.getShape().back());
    if (rSt && rSt.getElementType().isInteger(4))
      g.weightBits = 4;
    else if (g.weightBits == 0 && rSt && rSt.getElementType().isInteger(8))
      g.weightBits = 8;
  }
  if (auto mg = dyn_cast<tl::MacGroupsOp>(op))
    g.groupK = std::max<int64_t>(1, mg.getGroup());

  return g;
}

} // namespace

void registerWeftMicrokernelCost(Unit &unit) {
  // 1. Exit local_estimator: exits/weft::ukernel-throughput
  //    Family: levels/execution/cpu::contraction-engine
  //    Scope: "microkernel_tile" (NEVER "full_call"!)
  unit.costModels.push_back(
      {CostModel{
           "ukernel-throughput",
           "levels/execution/cpu::contraction-engine",
           "2.0",
           [](Operation *op, const StructuralCandidate &cand,
              CostContext &ctx) -> llvm::Expected<CostEstimate> {
             auto geom = extractContractionGeometry(op, cand.value);
             auto f32Rate = tab::requireFact(ctx, "f32_fma_ops_per_ns", "ops/ns");
             auto aluRate =
                 tab::requireFact(ctx, "alu_bitextract_ops_per_ns", "ops/ns");
             auto l1ReadBw = tab::requireFact(ctx, "read_1_private_bw", "B/ns");
             if (!f32Rate || !aluRate || !l1ReadBw)
               return llvm::createStringError("missing base microkernel fact");

             const double ops = 2.0 * geom.bm * geom.bn * geom.bk;
             const double subblocks = std::ceil(
                 double(geom.bk) / double(std::max<int64_t>(1, geom.groupK)));
             const bool subByte = geom.weightBits > 0 && geom.weightBits < 8;

             // Query ISA-extension facts ONLY inside their feature-gated arms!
             std::optional<double> macRate = *f32Rate;
             double unpackOps = 0.0, scaleOps = 0.0, extraL1Bytes = 0.0;
             StringRef engine = geom.engine;

             if (engine == "simd-f32-fma") {
               macRate = *f32Rate;
               if (geom.weightBits > 0 && geom.weightBits <= 8) {
                 unpackOps = 3.0 * geom.bn * geom.bk;
                 scaleOps = 2.0 * geom.bn * geom.bk;
               }
             } else if (engine == "onednn-brgemm-f32") {
               macRate = (*f32Rate) * 1.15;
             } else if (engine == "rvv-f16-fma") {
               macRate = tab::requireFact(ctx, "f16_fma_ops_per_ns", "ops/ns");
             } else if (engine == "bf16-widen-fma") {
               macRate = tab::requireFact(ctx, "bf16_dot_ops_per_ns", "ops/ns");
               unpackOps = 2.0 * (geom.bm * geom.bk + geom.bk * geom.bn);
             } else if (engine == "rvv-zvfbfwma") {
               macRate =
                   tab::requireFact(ctx, "zvfbfwma_bf16_ops_per_ns", "ops/ns");
             } else if (engine == "rvv-i8-widening") {
               macRate =
                   tab::requireFact(ctx, "i8_widening_mac_ops_per_ns", "ops/ns");
               unpackOps =
                   (ops / 8.0) + (subByte ? 3.0 * geom.bn * geom.bk : 0.0);
               scaleOps = 4.0 * geom.bm * geom.bn * subblocks;
               extraL1Bytes = subByte ? 0.5 * geom.bn * geom.bk : 0.0;
             } else if (engine == "rvv-i16-narrow-acc") {
               macRate =
                   tab::requireFact(ctx, "i8_widening_mac_ops_per_ns", "ops/ns");
               unpackOps =
                   (ops / double(std::max<int64_t>(16, geom.groupK))) +
                   (subByte ? 3.0 * geom.bn * geom.bk : 0.0);
               scaleOps = 4.0 * geom.bm * geom.bn * subblocks;
               extraL1Bytes = subByte ? 0.5 * geom.bn * geom.bk : 0.0;
             } else if (engine == "spacemit-ime1-i8") {
               macRate = tab::requireFact(ctx, "ime1_i8_ops_per_ns", "ops/ns");
               unpackOps = subByte ? 3.0 * geom.bn * geom.bk : 0.0;
               scaleOps = 4.0 * geom.bm * geom.bn * subblocks;
               extraL1Bytes = subByte ? 0.5 * geom.bn * geom.bk : 0.0;
             } else if (engine == "spacemit-ime2-i8") {
               macRate = tab::requireFact(ctx, "ime2_i8_ops_per_ns", "ops/ns");
               unpackOps = subByte ? 3.0 * geom.bn * geom.bk : 0.0;
               scaleOps = 4.0 * geom.bm * geom.bn * subblocks;
               extraL1Bytes = subByte ? 0.5 * geom.bn * geom.bk : 0.0;
             } else if (engine == "spacemit-ime2-i4") {
               macRate = tab::requireFact(ctx, "ime2_i4_ops_per_ns", "ops/ns");
               scaleOps = 4.0 * geom.bm * geom.bn * subblocks;
             } else if (engine == "x86-avx-vnni") {
               macRate =
                   tab::requireFact(ctx, "avx_vnni_i8_ops_per_ns", "ops/ns");
               unpackOps = subByte ? 3.0 * geom.bn * geom.bk : 0.0;
               scaleOps = 4.0 * geom.bm * geom.bn * subblocks;
               extraL1Bytes = subByte ? 0.5 * geom.bn * geom.bk : 0.0;
             }
             if (!macRate)
               return llvm::createStringError(
                   "missing engine throughput fact for " + engine.str());

             const double macNs = ops / std::max(1e-6, *macRate);
             const double unpackNs = unpackOps / std::max(1e-6, *aluRate);
             const double scaleNs = scaleOps / std::max(1e-6, *f32Rate);
             const double extraMemNs = extraL1Bytes / std::max(1e-6, *l1ReadBw);
             const double totalNs = macNs + unpackNs + scaleNs + extraMemNs;

             CostEstimate e;
             e.scope = "microkernel_tile";
             e.timeNs = totalNs;
             e.bottleneck = (unpackNs > macNs) ? "sub_byte_unpack_alu"
                                               : "matrix_vector_mac_issue";
             e.terms["mac_time_ns"] = {macNs, "ns"};
             e.terms["unpack_alu_ns"] = {unpackNs, "ns"};
             e.terms["scale_epilogue_ns"] = {scaleNs, "ns"};
             e.terms["extra_l1_unpack_ns"] = {extraMemNs, "ns"};
             e.terms["effective_throughput"] = {
                 ops / std::max(1e-6, totalNs), "ops/ns"};
             return e;
           }},
       COMPILERINFRA_SOURCE});
}

void registerWeftVectorScheduleCost(Unit &unit) {
  // 2. Exit local_estimator: exits/weft::vector-schedule-cost
  //    Family: levels/storage/supply::vector-schedule
  //    Scope: "vector_loop_tile" (NEVER "full_call"!)
  unit.costModels.push_back(
      {CostModel{
           "vector-schedule-cost",
           "levels/storage/supply::vector-schedule",
           "2.0",
           [](Operation *op, const StructuralCandidate &cand,
              CostContext &ctx) -> llvm::Expected<CostEstimate> {
             auto dict = dyn_cast_or_null<DictionaryAttr>(cand.value);
             if (!dict)
               return llvm::createStringError(
                   "invalid vector-schedule candidate");
             int64_t L = std::max<int64_t>(
                 1, dict.getAs<IntegerAttr>("lmul").getInt());
             int64_t U = std::max<int64_t>(
                 1, dict.getAs<IntegerAttr>("unroll").getInt());
             StringRef M = dict.getAs<StringAttr>("lut_mode").getValue();
             bool outline = dict.getAs<BoolAttr>("outline").getValue();

             auto vlenBits = tab::requireFact(ctx, "vlen_bits", "1");
             auto f32Rate = tab::requireFact(ctx, "f32_fma_ops_per_ns", "ops/ns");
             auto aluRate =
                 tab::requireFact(ctx, "alu_bitextract_ops_per_ns", "ops/ns");
             auto idxLoadNs = tab::requireFact(ctx, "l1_indexed_load_ns", "ns");
             if (!vlenBits || !f32Rate || !aluRate || !idxLoadNs)
               return llvm::createStringError(
                   "missing vector-schedule calibrated fact");

             int64_t nElems = 256;
             int64_t elemBytes = 4;
             int64_t lutEntries = 0;
             int64_t lutPacked = 4;
             if (op) {
               op->walk([&](tl::LookupOp lkp) {
                 if (auto st = dyn_cast<ShapedType>(lkp.getTable().getType()))
                   if (st.hasStaticShape())
                     lutEntries = std::max<int64_t>(lutEntries, st.getNumElements());
                 elemBytes = 1;
               });
               op->walk([&](tl::ExtractOp ext) {
                 auto st = dyn_cast<ShapedType>(ext.getInput().getType());
                 if (st && st.hasStaticShape() && st.getRank() == 1 &&
                     !ext.getIndices().empty() &&
                     isa<ShapedType>(ext.getIndices()[0].getType())) {
                   lutEntries = std::max<int64_t>(lutEntries, st.getNumElements());
                   elemBytes = 1;
                 }
               });
               op->walk([&](tl::EncodingDeclOp ed) {
                 if (ed.getElements() >= 2 && ed.getElements() <= 8 &&
                     ed.getStorageBits() == ed.getElements() * 8) {
                   lutPacked = std::max<int64_t>(lutPacked, ed.getElements());
                 } else {
                   nElems = std::max<int64_t>(nElems, ed.getElements());
                   elemBytes = 1;
                 }
               });
               op->walk([&](tl::ViewDeclOp vd) {
                 if (!vd.getShape().empty() && vd.getShape().back() > 0)
                   nElems = std::max<int64_t>(nElems, vd.getShape().back());
               });
             }
             if (lutEntries >= 256 && lutPacked < 8)
               lutPacked = 8;

             const double vlBytes = (*vlenBits / 8.0) * double(L);
             const double vlElems =
                 std::max(1.0, std::floor(vlBytes / double(elemBytes)));
             const double vlM1Elems = std::max(
                 1.0, std::floor((*vlenBits / 8.0) / double(elemBytes)));
             const double nIters =
                 std::ceil(double(nElems) / (vlElems * double(U)));

             const double tVsetvli =
                 nIters * ((2.0 * (*vlenBits / 32.0)) / (*aluRate));
             const double tFma = ((2.0 * double(nElems)) / (*f32Rate)) *
                                 (1.0 + 0.35 / double(L * U));

             double tLut = 0.0;
             if (M == "vrgather") {
               StringRef gatherKey = L == 1   ? "vrgather_lmul1_ns"
                                     : L == 2 ? "vrgather_lmul2_ns"
                                     : L == 4 ? "vrgather_lmul4_ns"
                                              : "vrgather_lmul8_ns";
               auto gNs = tab::requireFact(ctx, gatherKey, "ns");
               if (!gNs)
                 return llvm::createStringError("missing vrgather fact");
               tLut = std::ceil(double(nElems) / vlElems) * (*gNs);
             } else if (M == "vrgather_chunked16") {
               auto g1Ns = tab::requireFact(ctx, "vrgather_lmul1_ns", "ns");
               if (!g1Ns)
                 return llvm::createStringError("missing vrgather_lmul1_ns");
               double chunks = std::max(1.0, std::ceil(double(lutEntries) / 16.0));
               double maskMergeNs =
                   (chunks > 1.0)
                       ? ((2.0 * double(nElems) * (chunks - 1.0)) / (*aluRate))
                       : 0.0;
               tLut = std::ceil(double(nElems) / vlM1Elems) * chunks * (*g1Ns) +
                      maskMergeNs;
             } else if (M == "word_load_packed") {
               tLut = std::ceil(double(nElems) /
                                double(std::max<int64_t>(2, lutPacked))) *
                      (*idxLoadNs);
             }

             const double tOutline = outline ? (8.0 / (*aluRate)) : 0.0;
             const double totalNs = tVsetvli + tFma + tLut + tOutline;

             CostEstimate e;
             e.scope = "vector_loop_tile";
             e.timeNs = totalNs;
             e.bottleneck = (tLut > tFma) ? "codebook_lut_lookup"
                                          : "vector_fma_pipeline";
             e.terms["vsetvli_branch_ns"] = {tVsetvli, "ns"};
             e.terms["fma_pipeline_ns"] = {tFma, "ns"};
             e.terms["lut_lookup_ns"] = {tLut, "ns"};
             e.terms["outline_call_ns"] = {tOutline, "ns"};
             return e;
           }},
       COMPILERINFRA_SOURCE});
}

} // namespace CI_UNIT_NAMESPACE
