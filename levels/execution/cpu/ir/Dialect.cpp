#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "tilelang_weft/levels/execution/cpu/Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "tilelang_weft/levels/execution/cpu/Ops.cpp.inc"

namespace tilelang_weft::cpu {
namespace {
using namespace compilerinfra;
using namespace mlir;

Type resolveAccMlirType(MLIRContext *ctx, StringRef code) {
  if (code == "f32")
    return Float32Type::get(ctx);
  if (code == "f64")
    return Float64Type::get(ctx);
  if (code == "f16")
    return Float16Type::get(ctx);
  if (code == "bf16")
    return BFloat16Type::get(ctx);
  if (code == "i16" || code == "si16")
    return IntegerType::get(ctx, 16, IntegerType::Signed);
  return IntegerType::get(ctx, 32, IntegerType::Signed);
}

template <typename ConcreteOp>
struct CpuContractionContractModel
    : public ContractOpInterface::ExternalModel<
          CpuContractionContractModel<ConcreteOp>, ConcreteOp> {
  Type getAccumulatorType(Operation *op) const {
    auto c = cast<ConcreteOp>(op);
    return resolveAccMlirType(op->getContext(), c.getAccType());
  }
};
} // namespace

void CpuDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tilelang_weft/levels/execution/cpu/Ops.cpp.inc"
      >();
  ContractOp::attachInterface<CpuContractionContractModel<ContractOp>>(
      *getContext());
  DotOp::attachInterface<CpuContractionContractModel<DotOp>>(*getContext());
}
} // namespace tilelang_weft::cpu
