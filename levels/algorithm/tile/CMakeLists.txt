compilerinfra_unit(SOURCES
  ir/Dialect.cpp
  lowering/Boundaries.cpp
  LINK_LIBRARIES MLIRArithDialect MLIRSCFDialect MLIRFuncDialect
  TABLEGEN
  "ir/Tile.td Dialect.h.inc -gen-dialect-decls -dialect=tl_tile"
  "ir/Tile.td Dialect.cpp.inc -gen-dialect-defs -dialect=tl_tile"
  "ir/Tile.td Ops.h.inc -gen-op-decls"
  "ir/Tile.td Ops.cpp.inc -gen-op-defs")
