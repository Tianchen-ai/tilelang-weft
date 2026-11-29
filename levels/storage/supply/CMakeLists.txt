compilerinfra_target(cpu levels/execution/cpu)
compilerinfra_target(tile levels/algorithm/tile)
compilerinfra_unit(SOURCES
  ir/Dialect.cpp
  lowering/Boundaries.cpp
  decisions/PanelResidency.cpp
  decisions/SoftwarePipeline.cpp
  decisions/VectorSchedule.cpp
  cost/PanelResidencyCost.cpp
  cost/SoftwarePipelineCost.cpp
  cost/VectorScheduleCost.cpp
  LINK_LIBRARIES ${cpu} ${tile} MLIRAnalysis
  TABLEGEN
  "ir/Supply.td Dialect.h.inc -gen-dialect-decls -dialect=tl_supply"
  "ir/Supply.td Dialect.cpp.inc -gen-dialect-defs -dialect=tl_supply"
  "ir/Supply.td Ops.h.inc -gen-op-decls"
  "ir/Supply.td Ops.cpp.inc -gen-op-defs")
