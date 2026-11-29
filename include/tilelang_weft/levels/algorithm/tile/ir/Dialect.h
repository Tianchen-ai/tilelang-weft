#pragma once

#include "compilerinfra/Contract.h"
#include "compilerinfra/Proofs.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "tilelang_weft/levels/algorithm/tile/Dialect.h.inc"
#define GET_OP_CLASSES
#include "tilelang_weft/levels/algorithm/tile/Ops.h.inc"
