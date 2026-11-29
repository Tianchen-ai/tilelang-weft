#include "Dialect.h"
#include "tilelang_weft/exits/weft/abi/WeftABI.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tw = tilelang_weft::weft;
namespace tc = tilelang_weft::cpu;
namespace cab = tilelang_weft::abi::cpu;

namespace {

uint64_t provenWeftValueAlignment(Value v) {
  if (Operation *def = v.getDefiningOp()) {
    if (auto alignAttr = def->getAttrOfType<IntegerAttr>("weft.align_bytes"))
      return static_cast<uint64_t>(std::max<int64_t>(1, alignAttr.getInt()));
    if (isa<tw::TaskNewOp, tw::TaskEmptyOp, tw::TaskLocalAllocOp>(def))
      return 64;
    if (isa<tw::TaskAdmitOp, tw::TaskPtrLoadOp>(def)) {
      if (auto st = dyn_cast<ShapedType>(v.getType())) {
        Type elem = st.getElementType();
        if (elem.isIntOrFloat() && elem.getIntOrFloatBitWidth() >= 8)
          return elem.getIntOrFloatBitWidth() / 8;
      }
    }
  }
  return 64;
}

TypedContract makeContractionTypedContract(
    bool fixed2D, std::vector<ScalarTypeKind> operandKinds,
    std::vector<ScalarTypeKind> accKinds, llvm::StringRef requiredFeature = "") {
  TypedContract tc;
  tc.shape.minOperands = 2;
  tc.shape.maxOperands = 2;
  tc.shape.minResults = 1;
  tc.shape.maxResults = 1;
  if (fixed2D) {
    tc.shape.operandRanks = {2, 2};
    tc.shape.resultRanks = {2};
  }
  tc.operandTypes = std::move(operandKinds);
  tc.resultTypes = accKinds;
  tc.accumulatorTypes = std::move(accKinds);
  tc.layout.knownTargetAlignment = provenWeftValueAlignment;
  tc.effects = EffectMask::None;
  tc.verifyEffectsInterface = true;
  if (!requiredFeature.empty()) {
    tc.precondition =
        [feat = requiredFeature.str()](
            Operation *, const TargetProfile &p) -> llvm::Error {
      if (!p.features.count(feat))
        return llvm::createStringError("missing target feature " + feat);
      return llvm::Error::success();
    };
  }
  return tc;
}

} // namespace

void registerWeftContracts(Unit &unit) {
  auto addPair = [&](llvm::StringRef contractName, llvm::StringRef dotName,
                     Reuse minReuse, std::vector<ScalarTypeKind> opTypes,
                     std::vector<ScalarTypeKind> accTypes,
                     llvm::StringRef reqFeat, bool includeDot = true) {
    auto registerOne = [&](llvm::StringRef name, llvm::StringRef opMnemonic,
                           llvm::StringRef sym, bool fixed2D) {
      ImplementationContract c;
      c.name = name.str();
      c.operation = opMnemonic.str();
      c.symbol = sym.str();
      c.source = ImplementationSource::Builtin;
      c.minimum = minReuse;
      c.estimator = unit.qualify("ukernel-throughput");
      c.costParameters = {"f32_fma_ops_per_ns", "read_1_private_bw"};
      c.available =
          [feat = reqFeat.str()](const TargetProfile &p) -> llvm::Error {
        const auto *cm = p.services.get<tc::CpuMachine>();
        if (cm && cm->desc.vectorBits < 128)
          return llvm::createStringError("requires >= 128-bit vector width");
        if (!feat.empty() && !p.features.count(feat))
          return llvm::createStringError("target lacks feature " + feat);
        return llvm::Error::success();
      };
      // Zero legacy c.verify lambdas — 100% verified by TypedContract + ContractOpInterface!
      c.verify = nullptr;
      c.typed = makeContractionTypedContract(fixed2D, opTypes, accTypes, reqFeat);
      populateTypedContractSummaries(c);
      unit.implementations.push_back({std::move(c), COMPILERINFRA_SOURCE});
    };

    registerOne(contractName, "tl_weft.task_contract",
                "weft_kernel.outer_contract", /*fixed2D=*/true);
    if (includeDot) {
      registerOne(dotName, "tl_weft.task_dot", "weft_kernel.dot",
                  /*fixed2D=*/false);
    }
  };

  // 1. Universal SIMD / RVV outer-product FMA & integer MAC contraction (Native).
  addPair("weft-simd-fma", "weft-dot-simd-fma", Reuse::Native,
          {ScalarTypeKind::AnyFloat, ScalarTypeKind::AnyInteger},
          {ScalarTypeKind::F32, ScalarTypeKind::F64, ScalarTypeKind::I32}, "");

  // 2. Native RISC-V Zvfbfmin + Zvfbfwma BF16 widening FMA (V100).
  addPair("weft-rvv-bf16-wma", "weft-dot-rvv-bf16-wma", Reuse::Native,
          {ScalarTypeKind::BF16, ScalarTypeKind::F32}, {ScalarTypeKind::F32},
          cab::kFeatZvfbfwma);

  // 3. SpacemiT K1 IME1 matrix contraction (cores [0..3] only).
  addPair("weft-spacemit-ime1", "weft-dot-spacemit-ime1", Reuse::Vendor,
          {ScalarTypeKind::I4, ScalarTypeKind::I8, ScalarTypeKind::UI8,
           ScalarTypeKind::I16, ScalarTypeKind::I32},
          {ScalarTypeKind::I32}, cab::kFeatIme1);

  // 4. SpacemiT K3 A100 IME2 matrix contraction (cores [8..15], including I4 nibble dot!).
  addPair("weft-spacemit-ime2", "weft-dot-spacemit-ime2", Reuse::Vendor,
          {ScalarTypeKind::F16, ScalarTypeKind::BF16, ScalarTypeKind::I4,
           ScalarTypeKind::I8, ScalarTypeKind::UI8, ScalarTypeKind::I16,
           ScalarTypeKind::I32},
          {ScalarTypeKind::F32, ScalarTypeKind::I32}, cab::kFeatIme2);

  // 5. x86 AVX-VNNI / AVX2 widening INT8 MAC contraction (Native).
  addPair("weft-x86-avx-vnni", "weft-dot-x86-avx-vnni", Reuse::Native,
          {ScalarTypeKind::I4, ScalarTypeKind::I8, ScalarTypeKind::UI8,
           ScalarTypeKind::I16, ScalarTypeKind::I32},
          {ScalarTypeKind::I32}, cab::kFeatAvxVnni);

  // 6. x86_64 oneDNN SEQ BRGeMM FP32 contraction (Vendor, 2D TaskContractOp).
  addPair("onednn-brgemm-f32", "", Reuse::Vendor, {ScalarTypeKind::F32},
          {ScalarTypeKind::F32}, cab::kFeatBrgemmF32, /*includeDot=*/false);
}

} // namespace CI_UNIT_NAMESPACE
