include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferIntRangeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def WeftHost_Dialect : Dialect {
  let name = "tl_weft";
  let cppNamespace = "::tilelang_weft::weft";
}

// ---------------- Dual-Region Terminal Program Container ----------------

def ProgramOp : Op<WeftHost_Dialect, "program", [IsolatedFromAbove, RecursiveMemoryEffects]> {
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
                       StrAttr:$bit_order,
                       StrAttr:$byte_order,
                       I64Attr:$alignment,
                       I64Attr:$elements,
                       I64Attr:$storage_bits,
                       ArrayAttr:$field_names,
                       ArrayAttr:$field_types,
                       ArrayAttr:$field_shapes,
                       ArrayAttr:$field_layouts,
                       DenseI64ArrayAttr:$field_bit_offsets,
                       DenseI64ArrayAttr:$field_storage_bits,
                       DenseI64ArrayAttr:$padding);
}

def DeriveDeclOp : Op<WeftHost_Dialect, "derive_decl", [Pure]> {
  let arguments = (ins StrAttr:$sym_name,
                       StrAttr:$source_family,
                       StrAttr:$result_family,
                       StrAttr:$layout_identity,
                       ArrayAttr:$parameter_names,
                       DenseI64ArrayAttr:$parameter_values,
                       DenseI64ArrayAttr:$shape,
                       DenseI64ArrayAttr:$axes,
                       I64Attr:$rows,
                       DenseI64ArrayAttr:$field_chunks);
}

def TaskKernelOp : Op<WeftHost_Dialect, "task_kernel", [RecursiveMemoryEffects, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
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

def TaskLocalShapeOp : Op<WeftHost_Dialect, "task_local_shape",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins Index:$value,
                       I64Attr:$id);
  let results = (outs Index:$res);
}

def TaskCeilDivUiOp : Op<WeftHost_Dialect, "task_ceildivui",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins Index:$lhs,
                       Index:$rhs);
  let results = (outs Index:$res);
}

def TaskBindViewOp : Op<WeftHost_Dialect, "task_bind_view", [Pure]> {
  let arguments = (ins Index:$ptr,
                       Variadic<Index>:$dims_and_strides,
                       I64Attr:$num_extents,
                       I64Attr:$num_strides,
                       StrAttr:$ptr_type,
                       StrAttr:$view_type);
  let results = (outs Index:$res);
}

def TaskLocalAllocOp : Op<WeftHost_Dialect, "task_local_alloc"> {
  let arguments = (ins StrAttr:$ptr_type,
                       I64Attr:$elements,
                       I64Attr:$alignment);
  let results = (outs Res<Index, "", [MemAlloc]>:$res);
}

def TaskExtentOp : Op<WeftHost_Dialect, "task_extent",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins Index:$handle,
                       StrAttr:$handle_type,
                       I64Attr:$axis);
  let results = (outs Index:$res);
}

def TaskConstOp : Op<WeftHost_Dialect, "task_const",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins StrAttr:$lit);
  let results = (outs AnyType:$res);
}

def TaskNewOp : Op<WeftHost_Dialect, "task_new", [Pure]> {
  let arguments = (ins AnyType:$scalar,
                       DenseI64ArrayAttr:$axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyType:$res);
}

def TaskEmptyOp : Op<WeftHost_Dialect, "task_empty", [Pure]> {
  let arguments = (ins Variadic<Index>:$extents,
                       DenseI64ArrayAttr:$axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyRankedTensor:$res);
}

def TaskIotaOp : Op<WeftHost_Dialect, "task_iota",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins I64Attr:$start,
                       I64Attr:$end,
                       I64Attr:$axis);
  let results = (outs AnyRankedTensor:$res);
}

def TaskSliceOp : Op<WeftHost_Dialect, "task_slice", [Pure]> {
  let arguments = (ins Index:$view,
                       Variadic<Index>:$indices,
                       ArrayAttr:$selectors,
                       ArrayAttr:$index_types,
                       StrAttr:$view_type,
                       StrAttr:$slice_type);
  let results = (outs Index:$res);
}

def TaskSubviewOp : Op<WeftHost_Dialect, "task_subview", [Pure]> {
  let arguments = (ins Index:$slice,
                       Variadic<Index>:$dyn_operands,
                       DenseI64ArrayAttr:$static_offsets,
                       DenseI64ArrayAttr:$static_extents,
                       StrAttr:$in_slice_type,
                       StrAttr:$out_slice_type);
  let results = (outs Index:$res);
}

def TaskAdmitOp : Op<WeftHost_Dialect, "task_admit"> {
  let arguments = (ins Arg<Index, "", [MemRead]>:$slice,
                       StrAttr:$slice_type,
                       DenseI64ArrayAttr:$axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyType:$res);
}

def TaskCommitOp : Op<WeftHost_Dialect, "task_commit"> {
  let arguments = (ins AnyType:$value,
                       Arg<Index, "", [MemWrite]>:$slice,
                       DenseI64ArrayAttr:$val_axes,
                       StrAttr:$slice_type,
                       OptionalAttr<StrAttr>:$cache_hint,
                       OptionalAttr<StrAttr>:$elem_encoding);
}

def TaskFieldOp : Op<WeftHost_Dialect, "task_field", [Pure]> {
  let arguments = (ins AnyType:$owner,
                       StrAttr:$name,
                       StrAttr:$in_type,
                       StrAttr:$out_type);
  let results = (outs AnyType:$res);
}

def TaskMaterializeOp : Op<WeftHost_Dialect, "task_materialize", [Pure]> {
  let arguments = (ins AnyType:$input,
                       DenseI64ArrayAttr:$axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyType:$res);
}

def TaskLookupOp : Op<WeftHost_Dialect, "task_lookup", [Pure]> {
  let arguments = (ins AnyRankedTensor:$table,
                       AnyType:$indices,
                       DenseI64ArrayAttr:$table_axes,
                       DenseI64ArrayAttr:$idx_axes,
                       StrAttr:$bounds);
  let results = (outs AnyType:$res);
}

def TaskPtrLoadOp : Op<WeftHost_Dialect, "task_ptr_load"> {
  let arguments = (ins Arg<Index, "", [MemRead]>:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$other,
                       StrAttr:$ptr_type,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def TaskPtrStoreOp : Op<WeftHost_Dialect, "task_ptr_store"> {
  let arguments = (ins Arg<Index, "", [MemWrite]>:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$value,
                       StrAttr:$ptr_type,
                       DenseI64ArrayAttr:$axes);
}

def TaskPtrAtomicOp : Op<WeftHost_Dialect, "task_ptr_atomic"> {
  let arguments = (ins Arg<Index, "", [MemRead, MemWrite]>:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$value,
                       AnyType:$compare,
                       StrAttr:$ptr_type,
                       StrAttr:$kind,
                       StrAttr:$ordering,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def TaskExtractOp : Op<WeftHost_Dialect, "task_extract", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       Variadic<AnyType>:$indices,
                       DenseI64ArrayAttr:$in_axes,
                       ArrayAttr:$selectors,
                       ArrayAttr:$index_types,
                       DenseI64ArrayAttr:$out_axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyType:$res);
}

def TaskUpdateOp : Op<WeftHost_Dialect, "task_update", [Pure]> {
  let arguments = (ins AnyRankedTensor:$orig,
                       AnyType:$value,
                       Variadic<AnyType>:$indices,
                       DenseI64ArrayAttr:$orig_axes,
                       DenseI64ArrayAttr:$val_axes,
                       ArrayAttr:$index_types,
                       ArrayAttr:$selectors);
  let results = (outs AnyRankedTensor:$res);
}

def TaskReshapeOp : Op<WeftHost_Dialect, "task_reshape", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       DenseI64ArrayAttr:$in_axes,
                       DenseI64ArrayAttr:$order,
                       DenseI64ArrayAttr:$out_axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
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
                       DenseI64ArrayAttr:$out_axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyType:$res);
}

def TaskCastOp : Op<WeftHost_Dialect, "task_cast", [Pure]> {
  let arguments = (ins AnyType:$input,
                       StrAttr:$op_kind,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def TaskNarrowOp : Op<WeftHost_Dialect, "task_narrow", [Pure]> {
  let arguments = (ins AnyType:$input,
                       StrAttr:$rounding,
                       BoolAttr:$saturate,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def TaskBitcastOp : Op<WeftHost_Dialect, "task_bitcast", [Pure]> {
  let arguments = (ins AnyType:$input,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def TaskFold2Op : Op<WeftHost_Dialect, "task_fold2", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyRankedTensor:$res);
}

def TaskReduceOp : Op<WeftHost_Dialect, "task_reduce", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       StrAttr:$kind,
                       I64Attr:$axis,
                       DenseI64ArrayAttr:$in_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def TaskMacGroupsOp : Op<WeftHost_Dialect, "task_mac_groups", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs,
                       AnyRankedTensor:$rhs,
                       I64Attr:$group,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyRankedTensor:$res);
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

def TaskDotOp : Op<WeftHost_Dialect, "task_dot", [Pure]> {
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
  let results = (outs AnyType:$res);
}

def TaskForOp : Op<WeftHost_Dialect, "task_for", [RecursiveMemoryEffects, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins Index:$lb,
                       Index:$ub,
                       Index:$step,
                       Variadic<AnyType>:$inits,
                       ArrayAttr:$iter_axes,
                       ArrayAttr:$iter_encodings,
                       I64Attr:$num_stages,
                       BoolAttr:$has_pipeline);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def TaskIfOp : Op<WeftHost_Dialect, "task_if", [RecursiveMemoryEffects]> {
  let arguments = (ins I1:$cond,
                       ArrayAttr:$res_axes,
                       ArrayAttr:$res_encodings);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$thenRegion, AnyRegion:$elseRegion);
}

def TaskYieldOp : Op<WeftHost_Dialect, "task_yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_axes,
                       ArrayAttr:$val_encodings);
}

def TaskDomainOp : Op<WeftHost_Dialect, "task_domain", [Pure]> {
  let arguments = (ins Index:$parent,
                       Index:$extent,
                       Index:$part,
                       Index:$mult,
                       StrAttr:$parent_type,
                       StrAttr:$domain_type);
  let results = (outs Index:$res);
}

def TaskLevelOp : Op<WeftHost_Dialect, "task_level", [RecursiveMemoryEffects, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins Index:$domain,
                       Variadic<AnyType>:$carried,
                       StrAttr:$domain_type,
                       StrAttr:$point_type,
                       ArrayAttr:$carried_axes,
                       ArrayAttr:$carried_encodings,
                       ArrayAttr:$state_axes,
                       ArrayAttr:$state_encodings,
                       ArrayAttr:$staged_axes,
                       ArrayAttr:$staged_encodings);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$stateRegion,
                        SizedRegion<1>:$stagedRegion,
                        SizedRegion<1>:$bodyRegion);
}

def TaskBirthsYieldOp : Op<WeftHost_Dialect, "task_births_yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_axes,
                       ArrayAttr:$val_encodings);
}

def TaskHandoffOp : Op<WeftHost_Dialect, "task_handoff", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_axes,
                       ArrayAttr:$val_encodings);
}

def TaskScanOp : Op<WeftHost_Dialect, "task_scan", [Pure, RecursiveMemoryEffects]> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs,
                       I64Attr:$axis,
                       BoolAttr:$reverse,
                       ArrayAttr:$in_axes);
  let results = (outs Variadic<AnyRankedTensor>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def TaskScanYieldOp : Op<WeftHost_Dialect, "task_scan_yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
}

def TaskReduceRegionOp : Op<WeftHost_Dialect, "task_reduce_region", [Pure, RecursiveMemoryEffects]> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs,
                       I64Attr:$axis,
                       ArrayAttr:$in_axes,
                       ArrayAttr:$out_axes);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def TaskReduceYieldOp : Op<WeftHost_Dialect, "task_reduce_yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
}

def TaskHelperOp : Op<WeftHost_Dialect, "task_helper", [RecursiveMemoryEffects]> {
  let arguments = (ins StrAttr:$name,
                       BoolAttr:$noinline,
                       ArrayAttr:$res_types_str);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def TaskHelperReturnOp : Op<WeftHost_Dialect, "task_helper_return"> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_types_str);
}

def TaskHelperEndOp : Op<WeftHost_Dialect, "task_helper_end", [Pure, ReturnLike, Terminator]> {}

def TaskEndOp : Op<WeftHost_Dialect, "task_end", [Pure, ReturnLike, Terminator]> {}

// ---------------- Region 1 ("host.c") Terminal Ops ----------------

def HostEntryOp : Op<WeftHost_Dialect, "host_entry", [IsolatedFromAbove, RecursiveMemoryEffects]> {
  let arguments = (ins StrAttr:$sym_name,
                       I64Attr:$arena_bytes,
                       I64Attr:$private_stack_limit);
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
                       I64Attr:$default_threads,
                       I64Attr:$default_grain,
                       I64Attr:$addr_bits,
                       I64Attr:$barrier_split,
                       DenseI64ArrayAttr:$row_grains,
                       DenseI64ArrayAttr:$row_threads);
}

def HostEndOp : Op<WeftHost_Dialect, "host_end", [Pure, ReturnLike, Terminator]> {}
