#pragma once

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "tilelang_weft/levels/storage/supply/abi/SupplyABI.h"

#include "tilelang_weft/levels/storage/supply/Dialect.h.inc"
#define GET_OP_CLASSES
#include "tilelang_weft/levels/storage/supply/Ops.h.inc"
