#include "Dialect.h"
#include "tilelang_weft/exits/weft/abi/WeftABI.h"
#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;
using namespace mlir;
namespace tw = tilelang_weft::weft;
namespace tc = tilelang_weft::cpu;

namespace {

uint64_t provenWeftValueAlignment(Value v) {
  if (Operation *def = v.getDefiningOp()) {
    if (isa<tw::TaskNewOp, tw::TaskEmptyOp>(def))
      return 64;
    if (isa<tw::TaskAdmitOp, tw::TaskPtrLoadOp>(def)) {
      if (auto st = dyn_cast<ShapedType>(v.getType())) {
        Type elem = st.getElementType();
        if (elem.isIntOrFloat() && elem.getIntOrFloatBitWidth() >= 8)
          return elem.getIntOrFloatBitWidth() / 8;
      }
    }
  }
  return 1;
}

TypedContract makeContractionTypedContract(
    std::vector<ScalarTypeKind> operandKinds,
    std::vector<ScalarTypeKind> accKinds,
    std::function<llvm::Error(Operation *, const TargetProfile &)> precond =
        nullptr) {
  TypedContract tc;
  tc.shape.minOperands = 2;
  tc.shape.maxOperands = 2;
  tc.shape.minResults = 1;
  tc.shape.maxResults = 1;
  tc.shape.operandRanks = {2, 2};
  tc.shape.resultRanks = {2};
  tc.operandTypes = std::move(operandKinds);
  tc.resultTypes = accKinds;
  tc.accumulatorTypes = std::move(accKinds);
  tc.layout.knownTargetAlignment = provenWeftValueAlignment;
  tc.effects = EffectMask::None;
  tc.verifyEffectsInterface = true;
  tc.precondition = std::move(precond);
  return tc;
}

} // namespace

void registerWeftContracts(Unit &unit) {
  auto add = [&](ImplementationContract c) {
    populateTypedContractSummaries(c);
    unit.implementations.push_back({std::move(c), COMPILERINFRA_SOURCE});
  };

  // 1. Universal SIMD / RVV outer-product FMA & integer MAC contraction (Native tier).
  {
    ImplementationContract c;
    c.name = "weft-simd-fma";
    c.operation = "tl_weft.task_contract";
    c.symbol = "weft_kernel.outer_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.operands = "2D dense/widened float or integer tiles";
    c.layout = "arbitrary strided or contiguous 2D views with exact subview tails";
    c.accumulator = "f32, f64, or si32 Weft SIMD/RVV tile registers";
    c.effects = "pure";
    c.numerical = "IEEE-754 f32/f64 FMA preserving subnormals unless FTZ permitted; exact si32 MAC";
    c.estimator = unit.qualify("ukernel-throughput");
    c.costParameters = {"vector", "read_1_private_bw"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      const auto *cm = p.services.get<tc::CpuMachine>();
      if (cm && cm->desc.vectorBits < 128)
        return llvm::createStringError(
            "weft-simd-fma requires >= 128-bit vector width");
      return llvm::Error::success();
    };
    c.verify = [](Operation *op) -> LogicalResult {
      auto contract = dyn_cast<tw::TaskContractOp>(op);
      if (!contract)
        return failure();
      StringRef acc = contract.getAccType();
      return success(acc == "f32" || acc == "f64" || acc == "si32");
    };
    c.typed = makeContractionTypedContract(
        {ScalarTypeKind::AnyFloat, ScalarTypeKind::AnyInteger},
        {ScalarTypeKind::F32, ScalarTypeKind::F64, ScalarTypeKind::I32});
    add(std::move(c));
  }

  // 2. Native RISC-V Zvfbfmin + Zvfbfwma BF16 widening FMA (V100).
  {
    ImplementationContract c;
    c.name = "weft-rvv-bf16-wma";
    c.operation = "tl_weft.task_contract";
    c.symbol = "weft_kernel.outer_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Native;
    c.operands = "bf16 x bf16 -> f32 RVV Zvfbfwma tiles";
    c.layout = "2D BF16 views admitted via Zvfbfmin";
    c.accumulator = "f32 RVV widening accumulator (vfwmaccbf16.vv)";
    c.effects = "pure";
    c.numerical = "IEEE-754 f32 widening FMA from BF16 operands";
    c.estimator = unit.qualify("ukernel-throughput");
    c.costParameters = {"vector", "read_1_private_bw"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("zvfbfwma"))
        return llvm::createStringError(
            "weft-rvv-bf16-wma requires RISC-V zvfbfmin + zvfbfwma");
      return llvm::Error::success();
    };
    c.verify = [](Operation *op) -> LogicalResult {
      auto contract = dyn_cast<tw::TaskContractOp>(op);
      return success(contract && contract.getAccType() == "f32");
    };
    c.typed = makeContractionTypedContract({ScalarTypeKind::BF16},
                                           {ScalarTypeKind::F32});
    add(std::move(c));
  }

  // 3. SpacemiT K1 IME1 matrix contraction (cores [0..3] only).
  {
    ImplementationContract c;
    c.name = "weft-spacemit-ime1";
    c.operation = "tl_weft.task_contract";
    c.symbol = "weft_kernel.outer_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Vendor;
    c.operands = "integer tiles -> si32 SpacemiT IME1 tiles";
    c.layout = "2D integer tiles on SpacemiT X60 cores [0..3]";
    c.accumulator = "si32 SpacemiT IME1 matrix accumulator";
    c.effects = "pure";
    c.numerical = "exact si32 integer matrix-multiply accumulate";
    c.estimator = unit.qualify("ukernel-throughput");
    c.costParameters = {"vector", "read_1_private_bw"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("spacemit_ime1"))
        return llvm::createStringError(
            "weft-spacemit-ime1 requires SpacemiT K1 cores [0..3]");
      return llvm::Error::success();
    };
    c.verify = [](Operation *op) -> LogicalResult {
      auto contract = dyn_cast<tw::TaskContractOp>(op);
      return success(contract && contract.getAccType() == "si32");
    };
    c.typed = makeContractionTypedContract({ScalarTypeKind::AnyInteger},
                                           {ScalarTypeKind::I32});
    add(std::move(c));
  }

  // 4. SpacemiT K3 A100 IME2 matrix contraction (cores [8..15]).
  {
    ImplementationContract c;
    c.name = "weft-spacemit-ime2";
    c.operation = "tl_weft.task_contract";
    c.symbol = "weft_kernel.outer_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Vendor;
    c.operands = "f16|bf16|integer -> f32|si32 SpacemiT IME2 tiles";
    c.layout = "2D tiles on SpacemiT A100 AI cores [8..15]";
    c.accumulator = "f32 or si32 SpacemiT IME2 matrix accumulator";
    c.effects = "pure";
    c.numerical = "SpacemiT A100 IME2 matrix-multiply accumulate";
    c.estimator = unit.qualify("ukernel-throughput");
    c.costParameters = {"vector", "read_1_private_bw"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("spacemit_ime2"))
        return llvm::createStringError(
            "weft-spacemit-ime2 requires SpacemiT K3 A100 AI cores [8..15]");
      return llvm::Error::success();
    };
    c.verify = [](Operation *op) -> LogicalResult {
      auto contract = dyn_cast<tw::TaskContractOp>(op);
      if (!contract)
        return failure();
      StringRef acc = contract.getAccType();
      return success(acc == "f32" || acc == "si32");
    };
    c.typed = makeContractionTypedContract(
        {ScalarTypeKind::F16, ScalarTypeKind::BF16, ScalarTypeKind::AnyInteger},
        {ScalarTypeKind::F32, ScalarTypeKind::I32});
    add(std::move(c));
  }

  // 5. x86_64 oneDNN SEQ BRGeMM FP32 contraction (Vendor tier).
  {
    ImplementationContract c;
    c.name = "onednn-brgemm-f32";
    c.operation = "tl_weft.task_contract";
    c.symbol = "weft_kernel.outer_contract";
    c.source = ImplementationSource::Builtin;
    c.minimum = Reuse::Vendor;
    c.operands = "f32 x f32 -> f32 x86_64 BRGeMM tiles";
    c.layout = "2D FP32 tiles lowered through weft-core oneDNN SEQ BRGeMM";
    c.accumulator = "f32 AVX2/AVX-512 BRGeMM accumulator";
    c.effects = "pure";
    c.numerical = "IEEE-754 f32 FMA preserving subnormals, Inf, and qNaN";
    c.estimator = unit.qualify("ukernel-throughput");
    c.costParameters = {"vector", "read_1_private_bw"};
    c.available = [](const TargetProfile &p) -> llvm::Error {
      if (!p.features.count("weft_brgemm_f32"))
        return llvm::createStringError(
            "onednn-brgemm-f32 requires probed x86_64 oneDNN SEQ BRGeMM support");
      return llvm::Error::success();
    };
    c.verify = [](Operation *op) -> LogicalResult {
      auto contract = dyn_cast<tw::TaskContractOp>(op);
      return success(contract && contract.getAccType() == "f32");
    };
    c.typed = makeContractionTypedContract({ScalarTypeKind::F32},
                                           {ScalarTypeKind::F32});
    add(std::move(c));
  }
}

} // namespace CI_UNIT_NAMESPACE
