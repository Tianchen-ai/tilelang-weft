#pragma once

#include "compilerinfra/Contract.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "tilelang_weft/levels/execution/cpu/abi/CpuABI.h"

namespace tilelang_weft::cpu {
struct CpuMachine {
  tilelang_weft::abi::cpu::CpuCohortDescriptor desc;
};
} // namespace tilelang_weft::cpu

#include "tilelang_weft/levels/execution/cpu/Dialect.h.inc"
#define GET_OP_CLASSES
#include "tilelang_weft/levels/execution/cpu/Ops.h.inc"
