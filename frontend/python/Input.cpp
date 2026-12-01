#include "compilerinfra/Assembly.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Verifier.h"
#include "tilelang_weft/levels/algorithm/tile/abi/TileABI.h"
#include "tilelang_weft/levels/algorithm/tile/ir/Dialect.h"

namespace CI_UNIT_NAMESPACE {
using namespace compilerinfra;

void bind(Unit &unit) {
  unit.dialects = [](mlir::DialectRegistry &registry) {
    registry.insert<tilelang_weft::tile::TileDialect, mlir::arith::ArithDialect,
                    mlir::scf::SCFDialect, mlir::func::FuncDialect>();
  };
  unit.input = [](mlir::ModuleOp module) -> mlir::LogicalResult {
    if (mlir::failed(mlir::verify(module)))
      return mlir::failure();
    unsigned programs = 0;
    for (mlir::Operation &op : module.getBody()->getOperations()) {
      if (llvm::isa<tilelang_weft::tile::ProgramOp>(op))
        ++programs;
    }
    if (programs != 1)
      return module.emitError("expected exactly one tl_tile.program in root IR");
    return mlir::success();
  };
}
} // namespace CI_UNIT_NAMESPACE
