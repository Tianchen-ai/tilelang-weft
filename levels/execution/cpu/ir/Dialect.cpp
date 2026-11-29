#include "tilelang_weft/levels/execution/cpu/ir/Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "tilelang_weft/levels/execution/cpu/Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "tilelang_weft/levels/execution/cpu/Ops.cpp.inc"

namespace tilelang_weft::cpu {
void CpuDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tilelang_weft/levels/execution/cpu/Ops.cpp.inc"
      >();
}
} // namespace tilelang_weft::cpu
