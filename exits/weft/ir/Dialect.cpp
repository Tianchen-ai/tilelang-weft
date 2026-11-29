#include "Dialect.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"

#include "Dialect.cpp.inc"
#define GET_OP_CLASSES
#include "Ops.cpp.inc"

namespace tilelang_weft::weft {
void WeftHostDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "Ops.cpp.inc"
      >();
}
} // namespace tilelang_weft::weft

namespace CI_UNIT_NAMESPACE {
void registerWeftDialect(mlir::DialectRegistry &registry) {
  registry.insert<tilelang_weft::weft::WeftHostDialect>();
}
} // namespace CI_UNIT_NAMESPACE
