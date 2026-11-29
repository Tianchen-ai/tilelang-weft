compilerinfra_target(supply levels/storage/supply)
compilerinfra_target(cpu levels/execution/cpu)
compilerinfra_target(tile levels/algorithm/tile)
compilerinfra_unit(SOURCES
  ir/Dialect.cpp
  ir/Contracts.cpp
  decisions/VectorSchedule.cpp
  cost/MicrokernelCost.cpp
  transforms/ProofsAndAddresses.cpp
  legalize/LowerToWeft.cpp
  emit/Exit.cpp
  LINK_LIBRARIES ${supply} ${cpu} ${tile} MLIRMemRefDialect MLIRAnalysis
  TABLEGEN
  "ir/WeftHost.td Dialect.h.inc -gen-dialect-decls -dialect=tl_weft"
  "ir/WeftHost.td Dialect.cpp.inc -gen-dialect-defs -dialect=tl_weft"
  "ir/WeftHost.td Ops.h.inc -gen-op-decls"
  "ir/WeftHost.td Ops.cpp.inc -gen-op-defs")
