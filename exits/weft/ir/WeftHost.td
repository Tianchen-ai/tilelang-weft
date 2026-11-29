include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def WeftHost_Dialect : Dialect {
  let name = "tl_weft";
  let cppNamespace = "::tilelang_weft::weft";
}

// ---------------- Dual-Region Terminal Program Container ----------------

def ProgramOp : Op<WeftHost_Dialect, "program", [IsolatedFromAbove]> {
  let arguments = (ins StrAttr:$sym_name,
                       StrAttr:$abi_json,
                       StrAttr:$grid_json,
                       ArrayAttr:$shape_symbols,
                       DenseI64ArrayAttr:$strided_slots,
                       I64Attr:$pid_count,
                       I64Attr:$cpu_num_threads,
                       I64Attr:$work_grain,
                       StrAttr:$tuning_rows_json,
                       I64Attr:$arena_bytes);
  let regions = (region SizedRegion<1>:$task, SizedRegion<1>:$host);
}

def EndOp : Op<WeftHost_Dialect, "end", [Pure, ReturnLike, Terminator]> {}

// ---------------- Region 0 ("task.weftir") Terminal Ops ----------------

def EncodingDeclOp : Op<WeftHost_Dialect, "encoding_decl", [Pure]> {
  let arguments = (ins StrAttr:$sym_name,
                       I64Attr:$alignment,
                       I64Attr:$elements,
                       I64Attr:$storage_bits,
                       ArrayAttr:$field_names,
                       ArrayAttr:$field_types,
                       DenseI64ArrayAttr:$field_extents,
                       ArrayAttr:$field_layouts,
                       DenseI64ArrayAttr:$field_bit_offsets,
                       DenseI64ArrayAttr:$field_storage_bits);
}

def TaskKernelOp : Op<WeftHost_Dialect, "task_kernel", [IsolatedFromAbove]> {
  let arguments = (ins StrAttr:$sym_name,
                       StrAttr:$source_loc,
                       ArrayAttr:$arg_names,
                       ArrayAttr:$arg_types,
                       ArrayAttr:$arg_access,
                       DenseI64ArrayAttr:$arg_aliases,
                       ArrayAttr:$shape_symbols,
                       ArrayAttr:$strided_args);
  let regions = (region SizedRegion<1>:$body);
}

def TaskConstOp : Op<WeftHost_Dialect, "task_const", [Pure]> {
  let arguments = (ins StrAttr:$lit);
  let results = (outs AnyType:$res);
}

def TaskNewOp : Op<WeftHost_Dialect, "task_new", [Pure]> {
  let arguments = (ins AnyType:$scalar,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyRankedTensor:$res);
}

def TaskIotaOp : Op<WeftHost_Dialect, "task_iota", [Pure]> {
  let arguments = (ins I64Attr:$start,
                       I64Attr:$end,
                       I64Attr:$axis);
  let results = (outs AnyRankedTensor:$res);
}

def TaskSliceOp : Op<WeftHost_Dialect, "task_slice", [Pure]> {
  let arguments = (ins Index:$view,
                       Variadic<Index>:$indices,
                       ArrayAttr:$selectors,
                       StrAttr:$view_type,
                       StrAttr:$slice_type);
  let results = (outs Index:$res);
}

def TaskSubviewOp : Op<WeftHost_Dialect, "task_subview", [Pure]> {
  let arguments = (ins Index:$slice,
                       Variadic<Index>:$offsets,
                       DenseI64ArrayAttr:$extents,
                       StrAttr:$in_slice_type,
                       StrAttr:$out_slice_type);
  let results = (outs Index:$res);
}

def TaskAdmitOp : Op<WeftHost_Dialect, "task_admit", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins Index:$slice,
                       StrAttr:$slice_type,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyRankedTensor:$res);
}

def TaskCommitOp : Op<WeftHost_Dialect, "task_commit", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins AnyRankedTensor:$value,
                       Index:$slice,
                       DenseI64ArrayAttr:$val_axes,
                       StrAttr:$slice_type);
}

def TaskPtrLoadOp : Op<WeftHost_Dialect, "task_ptr_load", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins Index:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$other,
                       StrAttr:$ptr_type,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def TaskPtrStoreOp : Op<WeftHost_Dialect, "task_ptr_store", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins Index:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$value,
                       StrAttr:$ptr_type,
                       DenseI64ArrayAttr:$axes);
}

def TaskExtractOp : Op<WeftHost_Dialect, "task_extract", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       Variadic<Index>:$indices,
                       DenseI64ArrayAttr:$in_axes,
                       ArrayAttr:$selectors,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def TaskReshapeOp : Op<WeftHost_Dialect, "task_reshape", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       DenseI64ArrayAttr:$in_axes,
                       DenseI64ArrayAttr:$order,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyRankedTensor:$res);
}

def TaskUnaryOp : Op<WeftHost_Dialect, "task_unary", [Pure]> {
  let arguments = (ins AnyType:$input,
                       StrAttr:$kind,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def TaskBinaryOp : Op<WeftHost_Dialect, "task_binary", [Pure]> {
  let arguments = (ins AnyType:$lhs,
                       AnyType:$rhs,
                       StrAttr:$kind,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def TaskCompareOp : Op<WeftHost_Dialect, "task_compare", [Pure]> {
  let arguments = (ins AnyType:$lhs,
                       AnyType:$rhs,
                       StrAttr:$predicate,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def TaskSelectOp : Op<WeftHost_Dialect, "task_select", [Pure]> {
  let arguments = (ins AnyType:$cond,
                       AnyType:$true_val,
                       AnyType:$false_val,
                       DenseI64ArrayAttr:$cond_axes,
                       DenseI64ArrayAttr:$true_axes,
                       DenseI64ArrayAttr:$false_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def TaskCastOp : Op<WeftHost_Dialect, "task_cast", [Pure]> {
  let arguments = (ins AnyType:$input,
                       StrAttr:$op_kind,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def TaskReduceOp : Op<WeftHost_Dialect, "task_reduce", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       StrAttr:$kind,
                       I64Attr:$axis,
                       DenseI64ArrayAttr:$in_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def TaskContractOp : Op<WeftHost_Dialect, "task_contract", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs,
                       AnyRankedTensor:$rhs,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes,
                       DenseI64ArrayAttr:$over,
                       StrAttr:$acc_type,
                       TypeAttr:$accumulator_type,
                       StrAttr:$engine,
                       BoolAttr:$allow_subnormal_ftz);
  let results = (outs AnyRankedTensor:$res);
}

def TaskForOp : Op<WeftHost_Dialect, "task_for"> {
  let arguments = (ins Index:$lb,
                       Index:$ub,
                       Index:$step,
                       Variadic<AnyType>:$inits,
                       ArrayAttr:$iter_axes,
                       I64Attr:$num_stages);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def TaskIfOp : Op<WeftHost_Dialect, "task_if"> {
  let arguments = (ins I1:$cond,
                       ArrayAttr:$res_axes);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$thenRegion, AnyRegion:$elseRegion);
}

def TaskYieldOp : Op<WeftHost_Dialect, "task_yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_axes);
}

def TaskEndOp : Op<WeftHost_Dialect, "task_end", [Pure, ReturnLike, Terminator]> {}

// ---------------- Region 1 ("host.c") Terminal Ops ----------------

def HostEntryOp : Op<WeftHost_Dialect, "host_entry", [IsolatedFromAbove]> {
  let arguments = (ins StrAttr:$sym_name,
                       I64Attr:$arena_bytes);
  let regions = (region SizedRegion<1>:$body);
}

def HostDispatchGridOp : Op<WeftHost_Dialect, "host_dispatch_grid"> {
  let arguments = (ins StrAttr:$sym_name,
                       ArrayAttr:$user_c_types,
                       ArrayAttr:$user_kinds,
                       DenseI64ArrayAttr:$user_indices,
                       I64Attr:$pid_count,
                       I64Attr:$num_shape_syms,
                       I64Attr:$num_stride_vals,
                       I64Attr:$default_threads);
}

def HostEndOp : Op<WeftHost_Dialect, "host_end", [Pure, ReturnLike, Terminator]> {}
