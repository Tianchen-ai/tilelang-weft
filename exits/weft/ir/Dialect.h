#pragma once

#include "compilerinfra/Assembly.h"
#include "compilerinfra/Contract.h"
#include "compilerinfra/Proofs.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/InferIntRangeInterface.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "Dialect.h.inc"
#define GET_OP_CLASSES
#include "Ops.h.inc"

namespace CI_UNIT_NAMESPACE {
void registerWeftDialect(mlir::DialectRegistry &registry);
void registerWeftContracts(compilerinfra::Unit &unit);
void registerWeftMicrokernelCost(compilerinfra::Unit &unit);
void registerWeftVectorSchedule(compilerinfra::Unit &unit);
void registerWeftVectorScheduleCost(compilerinfra::Unit &unit);
void addProofsAndAddressesPass(mlir::OpPassManager &pm);
void addWeftBoundaryPasses(mlir::OpPassManager &pm, llvm::StringRef phase,
                           const compilerinfra::TargetProfile &profile);
mlir::LogicalResult verifyWeftBoundary(mlir::ModuleOp mod,
                                       const compilerinfra::TargetProfile &profile,
                                       llvm::StringRef phase);
compilerinfra::TerminalPrinter buildWeftTerminalPrinter();
} // namespace CI_UNIT_NAMESPACE
