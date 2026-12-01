include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Supply_Dialect : Dialect {
  let name = "tl_supply";
  let cppNamespace = "::tilelang_weft::supply";
}

def ProgramOp : Op<Supply_Dialect, "program", [IsolatedFromAbove, RecursiveMemoryEffects]> {
  let arguments = (ins StrAttr:$sym_name,
                       StrAttr:$source_loc,
                       StrAttr:$abi_json,
                       StrAttr:$grid_json,
                       I64Attr:$cpu_num_threads,
                       ArrayAttr:$arg_names,
                       ArrayAttr:$arg_access,
                       DenseI64ArrayAttr:$arg_aliases,
                       ArrayAttr:$shape_symbols,
                       DenseI64ArrayAttr:$strided_slots,
                       I64Attr:$pid_count,
                       I64Attr:$work_grain,
                       StrAttr:$tuning_rows_json,
                       StrAttr:$residency,
                       I64Attr:$pipeline_stages,
                       I64Attr:$arena_bytes);
  let regions = (region SizedRegion<1>:$body);
}

def EndOp : Op<Supply_Dialect, "end", [Pure, ReturnLike, Terminator]> {}
