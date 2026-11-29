include "mlir/IR/OpBase.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

def Tile_Dialect : Dialect {
  let name = "tl_tile";
  let cppNamespace = "::tilelang_weft::tile";
}

def ProgramOp : Op<Tile_Dialect, "program", [IsolatedFromAbove]> {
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

def SymbolOp : Op<Tile_Dialect, "symbol", [Pure]> {
  let arguments = (ins StrAttr:$name);
  let results = (outs Index:$res);
}

def ViewDeclOp : Op<Tile_Dialect, "view_decl", [Pure]> {
  let arguments = (ins Index:$raw,
                       I64Attr:$slot,
                       StrAttr:$elem_dtype,
                       StrAttr:$encoding_kind,
                       StrAttr:$layout_id,
                       DenseI64ArrayAttr:$shape,
                       DenseI64ArrayAttr:$axes);
  let results = (outs Index:$res);
}

def PtrDeclOp : Op<Tile_Dialect, "ptr_decl", [Pure]> {
  let arguments = (ins Index:$raw,
                       I64Attr:$slot,
                       StrAttr:$elem_dtype);
  let results = (outs Index:$res);
}

def ConstOp : Op<Tile_Dialect, "const", [Pure]> {
  let arguments = (ins StrAttr:$lit);
  let results = (outs AnyType:$res);
}

def FillTileOp : Op<Tile_Dialect, "fill_tile", [Pure]> {
  let arguments = (ins AnyType:$scalar,
                       DenseI64ArrayAttr:$axes,
                       OptionalAttr<StrAttr>:$residency);
  let results = (outs AnyRankedTensor:$res);
}

def IotaOp : Op<Tile_Dialect, "iota", [Pure]> {
  let arguments = (ins I64Attr:$start,
                       I64Attr:$end,
                       I64Attr:$axis);
  let results = (outs AnyRankedTensor:$res);
}

def SliceOp : Op<Tile_Dialect, "slice", [Pure]> {
  let arguments = (ins Index:$view,
                       Variadic<Index>:$indices,
                       ArrayAttr:$selectors,
                       StrAttr:$elem_dtype,
                       StrAttr:$encoding_kind,
                       StrAttr:$layout_id,
                       DenseI64ArrayAttr:$parent_shape,
                       DenseI64ArrayAttr:$parent_axes,
                       DenseI64ArrayAttr:$shape,
                       DenseI64ArrayAttr:$axes);
  let results = (outs Index:$res);
}

def SubviewOp : Op<Tile_Dialect, "subview", [Pure]> {
  let arguments = (ins Index:$slice,
                       Variadic<Index>:$offsets,
                       StrAttr:$elem_dtype,
                       StrAttr:$encoding_kind,
                       StrAttr:$layout_id,
                       DenseI64ArrayAttr:$parent_shape,
                       DenseI64ArrayAttr:$extents,
                       DenseI64ArrayAttr:$axes);
  let results = (outs Index:$res);
}

def AdmitOp : Op<Tile_Dialect, "admit", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins Index:$slice,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyRankedTensor:$res);
}

def CommitOp : Op<Tile_Dialect, "commit", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins AnyRankedTensor:$value,
                       Index:$slice,
                       DenseI64ArrayAttr:$val_axes);
}

def PtrLoadOp : Op<Tile_Dialect, "ptr_load", [MemoryEffects<[MemRead]>]> {
  let arguments = (ins Index:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$other,
                       StrAttr:$elem_dtype,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def PtrStoreOp : Op<Tile_Dialect, "ptr_store", [MemoryEffects<[MemWrite]>]> {
  let arguments = (ins Index:$ptr,
                       AnyType:$offsets,
                       AnyType:$mask,
                       AnyType:$value,
                       StrAttr:$elem_dtype,
                       DenseI64ArrayAttr:$axes);
}

def ExtractOp : Op<Tile_Dialect, "extract", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       Variadic<Index>:$indices,
                       DenseI64ArrayAttr:$in_axes,
                       ArrayAttr:$selectors,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def ReshapeOp : Op<Tile_Dialect, "reshape", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       DenseI64ArrayAttr:$in_axes,
                       DenseI64ArrayAttr:$order,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyRankedTensor:$res);
}

def UnaryOp : Op<Tile_Dialect, "unary", [Pure]> {
  let arguments = (ins AnyType:$input,
                       StrAttr:$kind,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def BinaryOp : Op<Tile_Dialect, "binary", [Pure]> {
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
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
}

def CastOp : Op<Tile_Dialect, "cast", [Pure]> {
  let arguments = (ins AnyType:$input,
                       StrAttr:$op_kind,
                       DenseI64ArrayAttr:$axes);
  let results = (outs AnyType:$res);
}

def ReduceOp : Op<Tile_Dialect, "reduce", [Pure]> {
  let arguments = (ins AnyRankedTensor:$input,
                       StrAttr:$kind,
                       I64Attr:$axis,
                       DenseI64ArrayAttr:$in_axes,
                       DenseI64ArrayAttr:$out_axes);
  let results = (outs AnyType:$res);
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

def ForOp : Op<Tile_Dialect, "for"> {
  let arguments = (ins Index:$lb,
                       Index:$ub,
                       Index:$step,
                       Variadic<AnyType>:$inits,
                       ArrayAttr:$iter_axes,
                       I64Attr:$num_stages);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$body);
}

def IfOp : Op<Tile_Dialect, "if"> {
  let arguments = (ins I1:$cond,
                       ArrayAttr:$res_axes);
  let results = (outs Variadic<AnyType>:$results);
  let regions = (region SizedRegion<1>:$thenRegion, AnyRegion:$elseRegion);
}

def YieldOp : Op<Tile_Dialect, "yield", [Pure, ReturnLike, Terminator]> {
  let arguments = (ins Variadic<AnyType>:$values,
                       ArrayAttr:$val_axes);
}

def EndOp : Op<Tile_Dialect, "end", [Pure, ReturnLike, Terminator]> {}
