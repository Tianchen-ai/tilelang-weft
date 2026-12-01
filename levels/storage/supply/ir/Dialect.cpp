#include "tilelang_weft/levels/storage/supply/ir/Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "tilelang_weft/levels/storage/supply/Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "tilelang_weft/levels/storage/supply/Ops.cpp.inc"

namespace tilelang_weft::supply {
void SupplyDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "tilelang_weft/levels/storage/supply/Ops.cpp.inc"
      >();
}
} // namespace tilelang_weft::supply
