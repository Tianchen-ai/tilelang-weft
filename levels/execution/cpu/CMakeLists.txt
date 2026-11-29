compilerinfra_target(tile levels/algorithm/tile)
compilerinfra_unit(SOURCES
  ir/Dialect.cpp
  lowering/Boundaries.cpp
  decisions/WorkPartition.cpp
  cost/CohortCost.cpp
  LINK_LIBRARIES ${tile}
  TABLEGEN
  "ir/Cpu.td Dialect.h.inc -gen-dialect-decls -dialect=tl_cpu"
  "ir/Cpu.td Dialect.cpp.inc -gen-dialect-defs -dialect=tl_cpu"
  "ir/Cpu.td Ops.h.inc -gen-op-decls"
  "ir/Cpu.td Ops.cpp.inc -gen-op-defs")
