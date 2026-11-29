#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "tilelang_weft/levels/algorithm/tile/Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "tilelang_weft/levels/algorithm/tile/Ops.cpp.inc"

namespace tilelang_weft::tile {
void TileDialect::initialize() {
  getContext()->getOrLoadDialect<mlir::arith::ArithDialect>();
  addOperations<
#define GET_OP_LIST
#include "tilelang_weft/levels/algorithm/tile/Ops.cpp.inc"
      >();
}
} // namespace tilelang_weft::tile
