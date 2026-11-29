include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/InferIntRangeInterface.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Tile_Dialect : Dialect {
  let name = "tl_tile";
  let cppNamespace = "::tilelang_weft::tile";
}

def ProgramOp : Op<Tile_Dialect, "program", [IsolatedFromAbove, RecursiveMemoryEffects]> {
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
                       I64Attr:$pid_count);
  let regions = (region SizedRegion<1>:$body);
}

def EncodingDeclOp : Op<Tile_Dialect, "encoding_decl", [Pure]> {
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

def DeriveDeclOp : Op<Tile_Dialect, "derive_decl", [Pure]> {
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

def SymbolOp : Op<Tile_Dialect, "symbol", [Pure]> {
  let arguments = (ins StrAttr:$name);
  let results = (outs Index:$res);
}

def LocalShapeOp : Op<Tile_Dialect, "local_shape",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins Index:$value,
                       I64Attr:$id);
  let results = (outs Index:$res);
}

def CeilDivUiOp : Op<Tile_Dialect, "ceildivui",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins Index:$lhs,
                       Index:$rhs);
  let results = (outs Index:$res);
}

def ViewDeclOp : Op<Tile_Dialect, "view_decl", [Pure]> {
  let arguments = (ins Index:$raw,
                       I64Attr:$slot,
                       StrAttr:$elem_dtype,
                       StrAttr:$encoding_kind,
                       StrAttr:$layout_id,
                       DenseI64ArrayAttr:$encoding_params,
                       DenseI64ArrayAttr:$shape,
                       DenseI64ArrayAttr:$axes);
  let results = (outs Index:$res);
}

def BindViewOp : Op<Tile_Dialect, "bind_view", [Pure]> {
  let arguments = (ins Index:$ptr,
                       Variadic<Index>:$dims_and_strides,
                       I64Attr:$num_extents,
                       I64Attr:$num_strides,
                       StrAttr:$ptr_type,
                       StrAttr:$view_type);
  let results = (outs Index:$res);
}

def PtrDeclOp : Op<Tile_Dialect, "ptr_decl", [Pure]> {
  let arguments = (ins Index:$raw,
                       I64Attr:$slot,
                       StrAttr:$elem_dtype);
  let results = (outs Index:$res);
}

def LocalAllocOp : Op<Tile_Dialect, "local_alloc"> {
  let arguments = (ins StrAttr:$elem_dtype,
                       I64Attr:$elements,
                       I64Attr:$alignment);
  let results = (outs Res<Index, "", [MemAlloc]>:$res);
}

def ExtentOp : Op<Tile_Dialect, "extent",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins Index:$handle,
                       StrAttr:$handle_type,
                       I64Attr:$axis);
  let results = (outs Index:$res);
}

def ConstOp : Op<Tile_Dialect, "const",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins StrAttr:$lit);
  let results = (outs AnyType:$res);
}

def FillTileOp : Op<Tile_Dialect, "fill_tile",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins AnyType:$scalar,
                       DenseI64ArrayAttr:$axes,
                       OptionalAttr<StrAttr>:$residency,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyType:$res);
}

def EmptyOp : Op<Tile_Dialect, "empty", [Pure]> {
  let arguments = (ins Variadic<Index>:$extents,
                       DenseI64ArrayAttr:$axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyRankedTensor:$res);
}

def IotaOp : Op<Tile_Dialect, "iota",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins I64Attr:$start,
                       I64Attr:$end,
                       I64Attr:$axis);
  let results = (outs AnyRankedTensor:$res);
}

def SliceOp : Op<Tile_Dialect, "slice", [Pure]> {
  let arguments = (ins Index:$view,
                       Variadic<Index>:$indices,
                       ArrayAttr:$selectors,
                       ArrayAttr:$index_types,
                       StrAttr:$view_type,
                       StrAttr:$slice_type);
  let results = (outs Index:$res);
}

def SubviewOp : Op<Tile_Dialect, "subview", [Pure]> {
  let arguments = (ins Index:$slice,
                       Variadic<Index>:$dyn_operands,
                       DenseI64ArrayAttr:$static_offsets,
                       DenseI64ArrayAttr:$static_extents,
                       StrAttr:$in_slice_type,
                       StrAttr:$out_slice_type);
  let results = (outs Index:$res);
}

def AdmitOp : Op<Tile_Dialect, "admit",
    [DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins Arg<Index, "", [MemRead]>:$slice,
                       StrAttr:$slice_type,
                       DenseI64ArrayAttr:$axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyType:$res);
}

def CommitOp : Op<Tile_Dialect, "commit"> {
  let arguments = (ins AnyType:$value,
                       Arg<Index, "", [MemWrite]>:$slice,
                       DenseI64ArrayAttr:$val_axes,
                       StrAttr:$slice_type,
                       OptionalAttr<StrAttr>:$cache_hint,
                       OptionalAttr<StrAttr>:$elem_encoding);
}

def FieldOp : Op<Tile_Dialect, "field",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins AnyType:$owner,
                       StrAttr:$name,
                       StrAttr:$in_type,
                       StrAttr:$out_type);
  let results = (outs AnyType:$res);
}

def MaterializeOp : Op<Tile_Dialect, "materialize",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins AnyType:$input,
                       DenseI64ArrayAttr:$axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyType:$res);
}

def LookupOp : Op<Tile_Dialect, "lookup", [Pure]> {
  let arguments = (ins AnyRankedTensor:$table,
                       AnyType:$indices,
                       DenseI64ArrayAttr:$table_axes,
                       DenseI64ArrayAttr:$idx_axes,
                       StrAttr:$bounds);
  let results = (outs AnyType:$res);
}

def PtrLoadOp : Op<Tile_Dialect, "ptr_load"> {
  let arguments = (ins Arg<Index, "", [MemRead]>:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$other,
                       StrAttr:$elem_dtype,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def PtrStoreOp : Op<Tile_Dialect, "ptr_store"> {
  let arguments = (ins Arg<Index, "", [MemWrite]>:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$value,
                       StrAttr:$elem_dtype,
                       DenseI64ArrayAttr:$axes);
}

def PtrAtomicOp : Op<Tile_Dialect, "ptr_atomic"> {
  let arguments = (ins Arg<Index, "", [MemRead, MemWrite]>:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$value,
                       AnyType:$compare,
                       StrAttr:$elem_dtype,
                       StrAttr:$kind,
                       StrAttr:$ordering,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def ExtractOp : Op<Tile_Dialect, "extract", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       Variadic<AnyType>:$indices,
                       DenseI64ArrayAttr:$in_axes,
                       ArrayAttr:$selectors,
                       ArrayAttr:$index_types,
                       DenseI64ArrayAttr:$out_axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyType:$res);
}

def UpdateOp : Op<Tile_Dialect, "update", [Pure]> {
  let arguments = (ins AnyRankedTensor:$orig,
                       AnyType:$value,
                       Variadic<AnyType>:$indices,
                       DenseI64ArrayAttr:$orig_axes,
                       DenseI64ArrayAttr:$val_axes,
                       ArrayAttr:$index_types,
                       ArrayAttr:$selectors);
  let results = (outs AnyRankedTensor:$res);
}

def ReshapeOp : Op<Tile_Dialect, "reshape",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins AnyRankedTensor:$input,
                       DenseI64ArrayAttr:$in_axes,
                       DenseI64ArrayAttr:$order,
                       DenseI64ArrayAttr:$out_axes,
                       OptionalAttr<StrAttr>:$elem_encoding);
  let results = (outs AnyRankedTensor:$res);
}

def UnaryOp : Op<Tile_Dialect, "unary", [Pure]> {
  let arguments = (ins AnyType:$input,
                       StrAttr:$kind,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def BinaryOp : Op<Tile_Dialect, "binary",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins AnyType:$lhs,
                       AnyType:$rhs,
                       StrAttr:$kind,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def CompareOp : Op<Tile_Dialect, "compare", [Pure]> {
  let arguments = (ins AnyType:$lhs,
                       AnyType:$rhs,
                       StrAttr:$predicate,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def SelectOp : Op<Tile_Dialect, "select", [Pure]> {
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

def CastOp : Op<Tile_Dialect, "cast",
    [Pure, DeclareOpInterfaceMethods<InferIntRangeInterface, ["inferResultRanges"]>]> {
  let arguments = (ins AnyType:$input,
                       StrAttr:$op_kind,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def NarrowOp : Op<Tile_Dialect, "narrow", [Pure]> {
  let arguments = (ins AnyType:$input,
                       StrAttr:$rounding,
                       BoolAttr:$saturate,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def BitcastOp : Op<Tile_Dialect, "bitcast", [Pure]> {
  let arguments = (ins AnyType:$input,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def Fold2Op : Op<Tile_Dialect, "fold2", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyRankedTensor:$res);
}

def ReduceOp : Op<Tile_Dialect, "reduce", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       StrAttr:$kind,
                       I64Attr:$axis,
                       DenseI64ArrayAttr:$in_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def MacGroupsOp : Op<Tile_Dialect, "mac_groups", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs,
                       AnyRankedTensor:$rhs,
                       I64Attr:$group,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyRankedTensor:$res);
}

def GemmOp : Op<Tile_Dialect, "gemm", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs,
                       AnyRankedTensor:$rhs,
                       Optional<AnyRankedTensor>:$acc,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes,
                       DenseI64ArrayAttr:$over,
                       StrAttr:$acc_type,
                       StrAttr:$engine);
  let results = (outs AnyRankedTensor:$res);
}

def DotOp : Op<Tile_Dialect, "dot", [Pure]> {
  let arguments = (ins AnyRankedTensor:$lhs,
                       AnyRankedTensor:$rhs,
                       DenseI64ArrayAttr:$lhs_axes,
                       DenseI64ArrayAttr:$rhs_axes,
                       DenseI64ArrayAttr:$out_axes,
                       DenseI64ArrayAttr:$over,
                       StrAttr:$acc_type,
                       StrAttr:$engine);
  let results = (outs AnyType:$res);
}

def ForOp : Op<Tile_Dialect, "for", [RecursiveMemoryEffects]> {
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

def IfOp : Op<Tile_Dialect, "if", [RecursiveMemoryEffects]> {
  let arguments = (ins I1:$cond,
                       ArrayAttr:$res_axes,
                       ArrayAttr:$res_encodings);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$thenRegion, AnyRegion:$elseRegion);
}

def YieldOp : Op<Tile_Dialect, "yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_axes,
                       ArrayAttr:$val_encodings);
}

def DomainOp : Op<Tile_Dialect, "domain", [Pure]> {
  let arguments = (ins Index:$parent,
                       Index:$extent,
                       Index:$part,
                       Index:$mult,
                       StrAttr:$parent_type,
                       StrAttr:$domain_type);
  let results = (outs Index:$res);
}

def LevelOp : Op<Tile_Dialect, "level", [RecursiveMemoryEffects]> {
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

def BirthsYieldOp : Op<Tile_Dialect, "births_yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_axes,
                       ArrayAttr:$val_encodings);
}

def HandoffOp : Op<Tile_Dialect, "handoff", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_axes,
                       ArrayAttr:$val_encodings);
}

def ScanOp : Op<Tile_Dialect, "scan", [Pure, RecursiveMemoryEffects]> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs,
                       I64Attr:$axis,
                       BoolAttr:$reverse,
                       ArrayAttr:$in_axes);
  let results = (outs Variadic<AnyRankedTensor>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def ScanYieldOp : Op<Tile_Dialect, "scan_yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
}

def ReduceRegionOp : Op<Tile_Dialect, "reduce_region", [Pure, RecursiveMemoryEffects]> {
  let arguments = (ins Variadic<AnyRankedTensor>:$inputs,
                       I64Attr:$axis,
                       ArrayAttr:$in_axes,
                       ArrayAttr:$out_axes);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def ReduceYieldOp : Op<Tile_Dialect, "reduce_yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values);
}

def HelperOp : Op<Tile_Dialect, "helper", [RecursiveMemoryEffects]> {
  let arguments = (ins StrAttr:$name,
                       BoolAttr:$noinline,
                       ArrayAttr:$res_types_str);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def HelperReturnOp : Op<Tile_Dialect, "helper_return"> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_types_str);
}

def HelperEndOp : Op<Tile_Dialect, "helper_end", [Pure, ReturnLike, Terminator]> {}

def EndOp : Op<Tile_Dialect, "end", [Pure, ReturnLike, Terminator]> {}
