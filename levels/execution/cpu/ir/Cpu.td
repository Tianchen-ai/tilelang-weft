include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Cpu_Dialect : Dialect {
  let name = "tl_cpu";
  let cppNamespace = "::tilelang_weft::cpu";
}

def CohortOp : Op<Cpu_Dialect, "cohort", [IsolatedFromAbove, RecursiveMemoryEffects]> {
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
                       BoolAttr:$tasked);
  let regions = (region SizedRegion<1>:$body);
}

def ContractOp : Op<Cpu_Dialect, "contract", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs,
                       AnyRankedTensor:$rhs,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes,
                       DenseI64ArrayAttr:$over,
                       StrAttr:$acc_type,
                       StrAttr:$engine,
                       BoolAttr:$allow_subnormal_ftz);
  let results = (outs AnyRankedTensor:$res);
}

def DotOp : Op<Cpu_Dialect, "dot", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs,
                       AnyRankedTensor:$rhs,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes,
                       DenseI64ArrayAttr:$over,
                       StrAttr:$acc_type,
                       StrAttr:$engine,
                       BoolAttr:$allow_subnormal_ftz);
  let results = (outs AnyType:$res);
}

def EndOp : Op<Cpu_Dialect, "end", [Pure, ReturnLike, Terminator]> {}
