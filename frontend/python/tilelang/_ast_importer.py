"""AST-to-`tl_tile` Root MLIR importer for TileLang-Weft 2.0.

Translates `@T.prim_func` AST + closure metadata into `tl_tile` Root MLIR
without any TVM or TIRx dependency. Supports all 28 GGML storage schemas,
derived interleaved layouts, semantic `T.level.*` domains/births/handoffs,
structured `weft_kernel.helper` macros, tuple reductions/scans, and atomics.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import hashlib
import json
import math
from typing import Any

from ._schema import Encoding, emit_scalar_type, integer_array as _w_i64_arr

_MISSING = object()

_CANON_DTYPE: dict[str, str] = {
    "float16": "f16",
    "fp16": "f16",
    "f16": "f16",
    "half": "f16",
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float32": "f32",
    "fp32": "f32",
    "f32": "f32",
    "float": "f32",
    "float64": "f64",
    "fp64": "f64",
    "f64": "f64",
    "double": "f64",
    "uint1": "u1",
    "u1": "u1",
    "ui1": "u1",
    "uint2": "u2",
    "u2": "u2",
    "ui2": "u2",
    "int4": "i4",
    "i4": "i4",
    "si4": "i4",
    "uint4": "u4",
    "u4": "u4",
    "ui4": "u4",
    "uint6": "u6",
    "u6": "u6",
    "ui6": "u6",
    "int8": "i8",
    "i8": "i8",
    "si8": "i8",
    "uint8": "u8",
    "u8": "u8",
    "ui8": "u8",
    "int16": "i16",
    "i16": "i16",
    "si16": "i16",
    "uint16": "u16",
    "u16": "u16",
    "ui16": "u16",
    "int32": "i32",
    "i32": "i32",
    "si32": "i32",
    "int": "i32",
    "uint32": "u32",
    "u32": "u32",
    "ui32": "u32",
    "int64": "i64",
    "i64": "i64",
    "si64": "i64",
    "uint64": "u64",
    "u64": "u64",
    "ui64": "u64",
    "bool": "i1",
    "bool_": "i1",
    "i1": "i1",
    "index": "index",
}

_MLIR_SCALAR_TYPE: dict[str, str] = {
    "f16": "f16",
    "bf16": "bf16",
    "f32": "f32",
    "f64": "f64",
    "u1": "ui1",
    "u2": "ui2",
    "i4": "si4",
    "u4": "ui4",
    "u6": "ui6",
    "i8": "si8",
    "u8": "ui8",
    "i16": "si16",
    "u16": "ui16",
    "i32": "si32",
    "u32": "ui32",
    "i64": "si64",
    "u64": "ui64",
    "i1": "i1",
    "index": "index",
}

_INT_BITS: dict[str, tuple[int, str]] = {
    "u1": (1, "unsigned"),
    "u2": (2, "unsigned"),
    "i4": (4, "signed"),
    "u4": (4, "unsigned"),
    "u6": (6, "unsigned"),
    "i8": (8, "signed"),
    "u8": (8, "unsigned"),
    "i16": (16, "signed"),
    "u16": (16, "unsigned"),
    "i32": (32, "signed"),
    "u32": (32, "unsigned"),
    "i64": (64, "signed"),
    "u64": (64, "unsigned"),
}

_DSL_MODULE_NAMES = frozenset({"T", "W"})

_ATOMIC_CALLS = frozenset(
    {
        "atomic_add",
        "atomic_max",
        "atomic_min",
        "atomic_load",
        "atomic_store",
        "atomic_cas",
        "atomic_xchg",
        "atomic_and",
        "atomic_or",
        "atomic_xor",
    }
)


def canon_dtype(name: Any) -> str:
    if isinstance(name, dict) and name.get("__tl_kind__") == "scalar_dtype":
        return name["canonical"]
    if hasattr(name, "canonical"):
        return str(name.canonical)
    s = str(name).strip()
    if s not in _CANON_DTYPE:
        raise ValueError(f"unsupported TileLang dtype: {name!r}")
    return _CANON_DTYPE[s]


def mlir_scalar_type(dt: str) -> str:
    return _MLIR_SCALAR_TYPE[dt]


def mlir_tensor_type(shape: tuple[int, ...], dt: str) -> str:
    if not shape:
        return mlir_scalar_type(dt)
    dims = "x".join(str(d) for d in shape)
    return f"tensor<{dims}x{mlir_scalar_type(dt)}>"


def format_i64_array(vals: tuple[int, ...] | list[int]) -> str:
    if not vals:
        return "array<i64>"
    return "array<i64: " + ", ".join(str(int(v)) for v in vals) + ">"


def format_str_array(vals: list[str] | tuple[str, ...]) -> str:
    return "[" + ", ".join(json.dumps(str(v)) for v in vals) + "]"


def format_axes_list_attr(axes_list: list[tuple[int, ...]]) -> str:
    return "[" + ", ".join(format_i64_array(ax) for ax in axes_list) + "]"


def is_float_dt(dt: str) -> bool:
    return dt in ("f16", "bf16", "f32", "f64")


def is_int_dt(dt: str) -> bool:
    return dt in _INT_BITS


def format_weft_encoding_str(
    family: str, kind: str, layout_id: str, params: tuple[int, ...] = ()
) -> str:
    plist = "[" + ", ".join(str(int(p)) for p in params) + "]"
    return f'!weft_kernel.encoding<{json.dumps(family)}, {json.dumps(kind)}, {json.dumps(layout_id)}, {plist}>'


def format_weft_container_str(
    mnemonic: str,
    family: str,
    kind: str,
    layout_id: str,
    params: tuple[int, ...],
    shape: tuple[int, ...],
    axes: tuple[int, ...],
) -> str:
    enc = format_weft_encoding_str(family, kind, layout_id, params)
    sh = "[" + ", ".join(str(int(d)) for d in shape) + "]"
    ax = "[" + ", ".join(str(int(a)) for a in axes) + "]"
    return f"!weft_kernel.{mnemonic}<{enc}, {sh}, {ax}>"


def format_weft_value_str(
    dt: str, shape: tuple[int, ...], axes: tuple[int, ...], elem_encoding: str = ""
) -> str:
    elem = elem_encoding if elem_encoding else mlir_scalar_type(dt)
    if not shape:
        return elem
    sh = "[" + ", ".join(str(int(d)) for d in shape) + "]"
    ax = "[" + ", ".join(str(int(a)) for a in axes) + "]"
    return f"!weft_kernel.value<{elem}, {sh}, {ax}>"


@dataclass(frozen=True)
class SSAVal:
    name: str
    dtype: str
    shape: tuple[int, ...] = ()
    axes: tuple[int, ...] = ()
    elem_encoding: str = ""

    @property
    def mlir_type(self) -> str:
        return mlir_tensor_type(self.shape, self.dtype)

    @property
    def weft_type_str(self) -> str:
        return format_weft_value_str(self.dtype, self.shape, self.axes, self.elem_encoding)


@dataclass
class DomainInfo:
    ssa_name: str
    axis_name: str
    domain_id: int
    parent_domain_id: int
    axis_id: int
    relation: str
    tail: str
    partition: int

    @property
    def domain_type_str(self) -> str:
        return (
            f"!weft_kernel.domain<{json.dumps(self.axis_name)}, {self.domain_id}, "
            f"{self.parent_domain_id}, {self.axis_id}, {json.dumps(self.relation)}, {json.dumps(self.tail)}>"
        )

    @property
    def point_type_str(self) -> str:
        return f"!weft_kernel.point<{self.domain_type_str}>"


@dataclass(frozen=True)
class DomainPointVal:
    ssa_name: str
    domain: DomainInfo


@dataclass
class ViewRef:
    ssa_name: str
    param_name: str
    slot: int
    elem_dtype: str
    encoding_kind: str
    layout_id: str
    encoding_params: tuple[int, ...]
    shape: tuple[int, ...]
    decl_dims: tuple[Any, ...]
    axes: tuple[int, ...]
    schema: Encoding | None = None
    is_slice: bool = False
    field_record_elements: int | None = None
    origin_slots: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not self.origin_slots and self.slot >= 0:
            self.origin_slots = (self.slot,)

    @property
    def weft_type_str(self) -> str:
        mnem = "slice" if self.is_slice else "view"
        return format_weft_container_str(
            mnem,
            self.elem_dtype,
            self.encoding_kind,
            self.layout_id,
            self.encoding_params,
            self.shape,
            self.axes,
        )


@dataclass
class SliceSpec:
    view: ViewRef
    selectors: list[str]
    index_operands: list[SSAVal]
    index_types: list[str]
    slice_shape: tuple[int, ...]
    slice_axes: tuple[int, ...]
    subview_offsets: list[SSAVal | int] | None = None
    subview_extents: tuple[int, ...] | None = None
    materialized_handle: str | None = None


@dataclass
class RecordVar:
    name: str
    val: SSAVal
    schema: Encoding
    encoding_kind: str
    layout_id: str
    encoding_params: tuple[int, ...]
    immutable: bool = False


@dataclass
class PtrRef:
    ssa_name: str
    param_name: str
    slot: int
    elem_dtype: str
    decl_dims: tuple[Any, ...]
    is_local_alloc: bool = False


@dataclass
class LocalVar:
    name: str
    dtype: str
    shape: tuple[int, ...]
    residency: str
    val: SSAVal | None = None
    pinned_axes: tuple[int, ...] | None = None
    validity_mask: SSAVal | None = None
    immutable: bool = False
    field_record_elements: int | None = None
    is_state: bool = False

    def clone(self) -> LocalVar:
        return LocalVar(
            self.name,
            self.dtype,
            self.shape,
            self.residency,
            self.val,
            self.pinned_axes,
            self.validity_mask,
            self.immutable,
            self.field_record_elements,
            self.is_state,
        )


def _t_call_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    if isinstance(fn, ast.Attribute):
        if isinstance(fn.value, ast.Name) and fn.value.id in _DSL_MODULE_NAMES:
            return fn.attr
        if (
            isinstance(fn.value, ast.Attribute)
            and isinstance(fn.value.value, ast.Name)
            and fn.value.value.id in _DSL_MODULE_NAMES
            and fn.value.attr == "level"
        ):
            return f"level.{fn.attr}"
        if isinstance(fn.value, ast.Name):
            return f"{fn.value.id}.{fn.attr}"
    if isinstance(fn, ast.Name):
        return fn.id
    return None


def _extract_dim_symbols(dim_spec: Any, out: list[str]) -> None:
    if isinstance(dim_spec, str):
        if dim_spec not in out:
            out.append(dim_spec)
    elif isinstance(dim_spec, dict):
        _extract_dim_symbols(dim_spec.get("lhs"), out)
        _extract_dim_symbols(dim_spec.get("rhs"), out)


class _AccessPreScanner(ast.NodeVisitor):
    """Pre-scan AST to classify buffer access modes, `abi=True` Views, and atomic-addressed locals."""

    def __init__(
        self,
        tensor_params: set[str],
        macros: dict[str, dict[str, Any]],
        try_eval_static: Callable[[ast.AST], Any] | None = None,
    ) -> None:
        self.tensor_params = tensor_params
        self.macros = macros
        self._try_eval_static = try_eval_static
        self.reads: set[str] = set()
        self.writes: set[str] = set()
        self.abi_view_calls: dict[str, ast.Call] = {}
        self.view_aliases: dict[str, str] = {}
        self.atomic_locals: set[str] = set()

    def visit_If(self, node: ast.If) -> None:
        if self._try_eval_static is not None:
            st = self._try_eval_static(node.test)
            if isinstance(st, (bool, int, str, tuple)):
                for s in (node.body if bool(st) else node.orelse):
                    self.visit(s)
                return
        self.generic_visit(node)

    def _resolve_param(self, name: str) -> str | None:
        cur = name
        visited: set[str] = set()
        while cur in self.view_aliases and cur not in visited:
            visited.add(cur)
            cur = self.view_aliases[cur]
        return cur if cur in self.tensor_params else None

    def _base_name(self, expr: ast.AST) -> str | None:
        cur = expr
        while isinstance(cur, (ast.Subscript, ast.Attribute)):
            cur = cur.value
        return cur.id if isinstance(cur, ast.Name) else None

    def visit_Assign(self, node: ast.Assign) -> None:
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _t_call_name(node.value) == "view"
            and isinstance(node.value, ast.Call)
            and node.value.args
            and isinstance(node.value.args[0], ast.Name)
        ):
            src = node.value.args[0].id
            resolved = self._resolve_param(src)
            if resolved is not None:
                is_abi = any(
                    kw.arg == "abi" and isinstance(kw.value, ast.Constant) and bool(kw.value.value)
                    for kw in node.value.keywords
                )
                if is_abi:
                    if resolved in self.abi_view_calls:
                        raise ValueError(f"each ABI View must declare one unique entry buffer ({resolved})")
                    self.abi_view_calls[resolved] = node.value
                self.view_aliases[node.targets[0].id] = resolved
                return

        if len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            bname = self._base_name(node.value)
            if bname:
                rp = self._resolve_param(bname)
                if rp and isinstance(node.value, (ast.Subscript, ast.Attribute, ast.Name)):
                    self.view_aliases[node.targets[0].id] = rp
        elif (
            len(node.targets) == 1
            and isinstance(node.targets[0], (ast.Tuple, ast.List))
            and isinstance(node.value, (ast.Tuple, ast.List))
            and len(node.targets[0].elts) == len(node.value.elts)
        ):
            for te, ve in zip(node.targets[0].elts, node.value.elts):
                if isinstance(te, ast.Name):
                    bname = self._base_name(ve)
                    if bname:
                        rp = self._resolve_param(bname)
                        if rp and isinstance(ve, (ast.Subscript, ast.Attribute, ast.Name)):
                            self.view_aliases[te.id] = rp

        for tgt in node.targets:
            if isinstance(tgt, ast.Subscript):
                b = self._base_name(tgt.value)
                if b:
                    p = self._resolve_param(b)
                    if p is not None:
                        self.writes.add(p)
        self.visit(node.value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Subscript):
            b = self._base_name(node.target.value)
            if b:
                p = self._resolve_param(b)
                if p is not None:
                    self.reads.add(p)
                    self.writes.add(p)
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        cname = _t_call_name(node)
        if cname in _ATOMIC_CALLS and node.args:
            b = self._base_name(node.args[0])
            if b:
                p = self._resolve_param(b)
                if p is not None:
                    if cname == "atomic_load":
                        self.reads.add(p)
                    elif cname == "atomic_store":
                        self.writes.add(p)
                    else:
                        self.reads.add(p)
                        self.writes.add(p)
                else:
                    self.atomic_locals.add(b)
            for a in node.args[1:]:
                self.visit(a)
            if isinstance(node.args[0], ast.Subscript):
                self.visit(node.args[0].slice)
            return

        if cname == "copy" and len(node.args) >= 2:
            b0 = self._base_name(node.args[0])
            b1 = self._base_name(node.args[1])
            if b0 and self._resolve_param(b0):
                self.reads.add(self._resolve_param(b0))  # type: ignore[arg-type]
            if b1 and self._resolve_param(b1):
                self.writes.add(self._resolve_param(b1))  # type: ignore[arg-type]
            for a in node.args:
                if isinstance(a, ast.Subscript):
                    self.visit(a.slice)
                elif isinstance(a, ast.Call):
                    self.visit(a)
            return

        if cname == "load" and node.args:
            b0 = self._base_name(node.args[0])
            if b0 and self._resolve_param(b0):
                self.reads.add(self._resolve_param(b0))  # type: ignore[arg-type]
            for a in node.args[1:]:
                self.visit(a)
            for kw in node.keywords:
                self.visit(kw.value)
            if isinstance(node.args[0], ast.Subscript):
                self.visit(node.args[0].slice)
            return

        if cname in self.macros:
            spec = self.macros[cname]
            m_ast = ast.parse(spec["source"]).body[0]
            if isinstance(m_ast, ast.FunctionDef):
                saved_aliases = dict(self.view_aliases)
                saved_macros = dict(self.macros)
                for ek, ev in (spec.get("env") or {}).items():
                    if isinstance(ev, dict) and ev.get("__tl_kind__") == "macro":
                        self.macros[ek] = ev
                    elif isinstance(ev, dict) and ev.get("__tl_kind__") == "namespace":
                        for mk, mv in (ev.get("members") or {}).items():
                            if isinstance(mv, dict) and mv.get("__tl_kind__") == "macro":
                                self.macros[f"{ek}.{mk}"] = mv
                new_aliases: list[tuple[str, str | None]] = []
                for m_arg, actual in zip(m_ast.args.args, node.args):
                    b = self._base_name(actual)
                    resolved = self._resolve_param(b) if b else None
                    new_aliases.append((m_arg.arg, resolved))
                for arg_nm, resolved in new_aliases:
                    if resolved:
                        self.view_aliases[arg_nm] = resolved
                    else:
                        self.view_aliases.pop(arg_nm, None)
                for s in m_ast.body:
                    self.visit(s)
                self.view_aliases = saved_aliases
                self.macros = saved_macros
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load):
            b = self._base_name(node.value)
            if b:
                p = self._resolve_param(b)
                if p is not None:
                    self.reads.add(p)
        self.generic_visit(node)


class TileASTImporter:
    """Emit `tl_tile` Root MLIR from a captured `@T.prim_func` payload."""

    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode("utf-8")).hexdigest()[:10]
        self.sym_name: str = f"{payload['name']}_{digest}"
        self.source: str = payload["source"]
        self.source_loc: str = payload.get("source_loc", "<tilelang>:1")
        self.param_specs: dict[str, Any] = dict(payload.get("param_specs") or {})
        self.static_env: dict[str, Any] = {}
        self.macros: dict[str, dict[str, Any]] = {}
        self.namespaces: dict[str, dict[str, Any]] = {}
        self.declared_sym_dims: list[str] = []
        self.shape_symbols: list[str] = []
        self.shape_sym_ids: dict[str, int] = {}
        self.shape_multiples: dict[str, int] = {}

        for k, v in (payload.get("env") or {}).items():
            self._ingest_env_entry(k, v)

        self._ssa_counter = 0
        self._axis_counter = 0
        self._domain_counter = 0
        self._local_shape_counter = 1 << 32
        self.named_axes: dict[str, int] = {}
        self.active_parallel_axes: set[int] = set()
        self.lines: list[str] = []
        self.preamble_decl_lines: list[str] = []
        self._indent = 2

        self.emitted_encodings: dict[str, Encoding] = {}
        self.emitted_derives: set[str] = set()

        self.views: dict[str, ViewRef] = {}
        self.abi_view_params: set[str] = set()
        self.ptrs: dict[str, PtrRef] = {}
        self.scalars: dict[str, SSAVal] = {}
        self.symbol_ssa: dict[str, SSAVal] = {}
        self.locals: dict[str, LocalVar] = {}
        self.records: dict[str, RecordVar] = {}
        self.slice_bindings: dict[str, SliceSpec] = {}
        self.domain_points: dict[str, DomainPointVal] = {}
        self.atomic_local_names: set[str] = set()
        self.contraction_axis_hints: dict[tuple[str, int], int] = {}
        self.actual_slot_reads: set[int] = set()
        self.actual_slot_writes: set[int] = set()
        self.const_int_map: dict[str, int] = {}
        self.nonneg_u32_map: dict[str, SSAVal] = {}

        self.func_attrs: dict[str, Any] = {}
        self.cpu_num_threads: int = 0
        self.author_grain: int = 0
        self.grid_json_list: list[Any] = [1]
        self.pid_vals: list[SSAVal] = []

        root_dom_ssa = "%root_dom_init"
        self.root_domain = DomainInfo(root_dom_ssa, "root", 0, -1, 0, "root", "exact", 1)
        self.active_domain: DomainInfo = self.root_domain

        self._helper_stack: list[dict[str, Any]] = []

    def _record_declared_sym(self, name: str) -> None:
        if name not in self.declared_sym_dims:
            self.declared_sym_dims.append(name)

    def _ingest_env_entry(self, key: str, val: Any) -> None:
        if isinstance(val, dict):
            kind = val.get("__tl_kind__")
            if kind == "symbolic_dim":
                self._record_declared_sym(val["name"])
                self.static_env[key] = val
                return
            if kind == "auto_tile":
                self.static_env[key] = int(val["default"])
                return
            if kind == "macro":
                self.macros[key] = val
                return
            if kind == "scalar_dtype":
                self.static_env[key] = val["canonical"]
                return
            if kind == "namespace":
                items = val.get("items") or {}
                self.namespaces[key] = items
                for nk, nv in items.items():
                    if isinstance(nv, dict) and nv.get("__tl_kind__") == "macro":
                        self.macros[f"{key}.{nk}"] = nv
                return
        self.static_env[key] = val

    def _ensure_shape_symbol(self, name: str) -> int:
        if name not in self.shape_sym_ids:
            idx = -len(self.shape_symbols) - 1
            self.shape_symbols.append(name)
            self.shape_sym_ids[name] = idx
        return self.shape_sym_ids[name]

    def fresh_ssa(self, prefix: str = "v") -> str:
        idx = self._ssa_counter
        self._ssa_counter += 1
        return f"%{prefix}{idx}"

    def fresh_axis(self) -> int:
        self._axis_counter += 1
        return self._axis_counter

    def axis_for_name(self, name: str) -> int:
        if name not in self.named_axes:
            self.named_axes[name] = self.fresh_axis()
        return self.named_axes[name]

    def emit(self, line: str) -> None:
        self.lines.append("  " * self._indent + line)

    # ------------------------------------------------------------------
    # Encoding & Derived Layout Declaration Emitters
    # ------------------------------------------------------------------
    def _ensure_encoding_declared(self, schema_dict: dict[str, Any]) -> Encoding:
        schema = Encoding.from_dict(schema_dict)
        if schema.name in self.emitted_encodings:
            return self.emitted_encodings[schema.name]
        self.emitted_encodings[schema.name] = schema
        attrs = schema.attributes()
        f_names = format_str_array([f.name for f in schema.fields])
        # Parse field_types, field_shapes, field_layouts as string array attributes for tl_tile.encoding_decl
        f_types = format_str_array([emit_scalar_type(f.dtype) for f in schema.fields])
        f_shapes = format_str_array([_w_i64_arr(f.shape) for f in schema.fields])
        layouts_strs: list[str] = []
        for fld in schema.fields:
            atoms: list[str] = []
            for atom in fld.layouts:
                vals = ["kind = " + json.dumps(atom["kind"])]
                for k_atom in ("size", "fields", "low_bits"):
                    if atom.get(k_atom):
                        vals.append(f"{k_atom} = {atom[k_atom]} : i64")
                if atom.get("order"):
                    vals.append("order = " + json.dumps(atom["order"]))
                if atom.get("role", -1) >= 0:
                    vals.append(f"role = {atom['role']} : i64")
                atoms.append("{" + ", ".join(vals) + "}")
            layouts_strs.append("[" + ", ".join(atoms) + "]")
        f_layouts = format_str_array(layouts_strs)
        f_offsets = format_i64_array([f.bit_offset for f in schema.fields])
        f_sbits = format_i64_array([f.storage_bits for f in schema.fields])
        pad_flat = format_i64_array([c for pad in schema.padding for c in pad])

        line = (
            f'    "tl_tile.encoding_decl"() <{{'
            f"alignment = {schema.alignment} : i64, "
            f"bit_order = {json.dumps(schema.bit_order)}, "
            f"byte_order = {json.dumps(schema.byte_order)}, "
            f"elements = {schema.elements} : i64, "
            f"field_bit_offsets = {f_offsets}, "
            f"field_layouts = {f_layouts}, "
            f"field_names = {f_names}, "
            f"field_shapes = {f_shapes}, "
            f"field_storage_bits = {f_sbits}, "
            f"field_types = {f_types}, "
            f"padding = {pad_flat}, "
            f"storage_bits = {schema.storage_bits} : i64, "
            f"sym_name = {json.dumps(schema.name)}"
            f"}}>: () -> ()"
        )
        _ = attrs
        self.preamble_decl_lines.append(line)
        return schema

    def _ensure_derive_declared(
        self, spec: dict[str, Any], shape: tuple[int, ...], axes: tuple[int, ...]
    ) -> Encoding:
        base_schema = self._ensure_encoding_declared(spec["source"])
        self.emitted_encodings[spec["family"]] = base_schema
        identity = str(spec["identity"])
        if identity in self.emitted_derives:
            return base_schema
        self.emitted_derives.add(identity)
        # Ensure positive static shape for derive region declaration
        decl_shape = tuple(
            d if d > 0 else max(base_schema.elements, int(spec["rows"])) for d in shape
        )
        line = (
            f'    "tl_tile.derive_decl"() <{{'
            f"axes = {format_i64_array(axes)}, "
            f"field_chunks = {format_i64_array(spec['field_chunks'])}, "
            f"layout_identity = {json.dumps(identity)}, "
            f"parameter_names = {format_str_array(spec['parameter_names'])}, "
            f"parameter_values = {format_i64_array(spec['parameters'])}, "
            f"result_family = {json.dumps(spec['family'])}, "
            f"rows = {int(spec['rows'])} : i64, "
            f"shape = {format_i64_array(decl_shape)}, "
            f"source_family = {json.dumps(base_schema.name)}, "
            f"sym_name = {json.dumps(spec['sym_name'])}"
            f"}}>: () -> ()"
        )
        self.preamble_decl_lines.append(line)
        return base_schema

    def _resolve_encoding_arg(
        self,
        enc_val: Any,
        fallback_dt: str,
        shape_for_derive: tuple[int, ...],
        axes_for_derive: tuple[int, ...],
    ) -> tuple[str, str, str, tuple[int, ...], Encoding | None]:
        """Returns `(elem_dtype_or_family, encoding_kind, layout_id, encoding_params, schema)`."""
        if enc_val is None or isinstance(enc_val, str):
            dt = canon_dtype(enc_val) if enc_val is not None else fallback_dt
            return dt, "dense", f"dense.{dt}", (), None
        if isinstance(enc_val, dict):
            kind = enc_val.get("__tl_kind__")
            if kind == "scalar_dtype":
                dt = enc_val["canonical"]
                return dt, "dense", f"dense.{dt}", (), None
            if kind == "encoding_def":
                schema = self._ensure_encoding_declared(enc_val["schema"])
                return schema.name, "base", schema.name, (), schema
            if kind == "derived_encoding":
                schema = self._ensure_derive_declared(enc_val, shape_for_derive, axes_for_derive)
                return (
                    str(enc_val["family"]),
                    "derived_instance",
                    str(enc_val["identity"]),
                    tuple(int(p) for p in enc_val["parameters"]),
                    schema,
                )
        raise TypeError(f"unsupported T.view encoding specification: {enc_val!r}")

    # ------------------------------------------------------------------
    # Top-Level Entry Compilation
    # ------------------------------------------------------------------
    def compile(self) -> str:
        tree = ast.parse(self.source)
        fn_def = next((n for n in tree.body if isinstance(n, ast.FunctionDef)), None)
        if fn_def is None:
            raise ValueError("expected a Python def decorated with @T.prim_func")

        body_stmts = list(fn_def.body)
        param_order = [a.arg for a in fn_def.args.args]
        for stmt in body_stmts:
            self._prescan_top_stmt(stmt)

        tensor_param_set: set[str] = set()
        ordered_param_syms: list[str] = []
        for pname in param_order:
            spec = self.param_specs.get(pname)
            if isinstance(spec, dict) and spec.get("__tl_kind__") == "tensor_annot":
                tensor_param_set.add(pname)
                for dim in spec["shape"]:
                    _extract_dim_symbols(dim, ordered_param_syms)
        for s_dim in ordered_param_syms:
            self._record_declared_sym(s_dim)

        scanner = _AccessPreScanner(tensor_param_set, self.macros, self._try_eval_static)
        for stmt in body_stmts:
            scanner.visit(stmt)
        self.atomic_local_names = set(scanner.atomic_locals)
        self._prescan_contraction_axes(body_stmts)

        # Pre-register ABI View shape_symbols FIRST so scalar parameters with matching names become shape_param!
        abi_view_parsed: dict[str, tuple[Any, tuple[int, ...], tuple[Any, ...], tuple[int, ...], bool]] = {}
        for pname, vcall in scanner.abi_view_calls.items():
            kw_map = {kw.arg: kw.value for kw in vcall.keywords if kw.arg}
            sh_node = self._unwrap_static_ifexp(kw_map["shape"])
            sh_elts = sh_node.elts if isinstance(sh_node, (ast.Tuple, ast.List)) else [sh_node]
            enc_shape_list: list[int] = []
            decl_dims_list: list[Any] = []
            for e in sh_elts:
                st = self._try_eval_static(e)
                if isinstance(st, int) and st > 0:
                    enc_shape_list.append(st)
                    decl_dims_list.append(st)
                elif isinstance(st, dict) and st.get("__tl_kind__") == "symbolic_dim":
                    sname = str(st["name"])
                    enc_shape_list.append(self._ensure_shape_symbol(sname))
                    decl_dims_list.append(sname)
                elif isinstance(e, ast.Name) and (e.id in self.declared_sym_dims or e.id in param_order):
                    enc_shape_list.append(self._ensure_shape_symbol(e.id))
                    decl_dims_list.append(e.id)
                else:
                    raise ValueError(f"ABI View extent must be a positive constant or named runtime symbol: {ast.dump(e)}")
            ax_node = self._unwrap_static_ifexp(kw_map["axes"]) if "axes" in kw_map else None
            ax_names = (
                tuple(str(self._eval_static(elt)) for elt in ax_node.elts)  # type: ignore[attr-defined]
                if ax_node is not None
                else tuple(f"axis{i}" for i in range(len(enc_shape_list)))
            )
            axes = tuple(self.axis_for_name(a) for a in ax_names)
            enc_raw = self._eval_static(kw_map["encoding"]) if "encoding" in kw_map else None
            st_node = self._unwrap_static_ifexp(kw_map["strides"]) if "strides" in kw_map else None
            has_strides = st_node is not None and not (isinstance(st_node, ast.Constant) and st_node.value is None)
            abi_view_parsed[pname] = (enc_raw, tuple(enc_shape_list), tuple(decl_dims_list), axes, has_strides)

        abi_entries: list[dict[str, Any]] = []
        arg_names: list[str] = []
        arg_access: list[str] = []
        arg_aliases: list[int] = []
        strided_slots: list[int] = []
        block_arg_sigs: list[str] = []

        noalias = bool(self.func_attrs.get("tir.noalias", False))
        alias_groups_cfg = {str(k): str(v) for k, v in (self.func_attrs.get("weft.alias_groups") or {}).items()}
        alias_group_ids = {g: idx + 1 for idx, g in enumerate(sorted(set(alias_groups_cfg.values())))}

        preamble_ops: list[tuple[str, Any]] = []
        next_noalias_id = 1

        for slot, pname in enumerate(param_order):
            spec = self.param_specs.get(pname)
            if spec is None:
                raise ValueError(f"parameter {pname!r} in @T.prim_func is missing a TileLang type annotation")
            raw_ssa = f"%arg{slot}"

            if isinstance(spec, dict) and spec.get("__tl_kind__") == "tensor_annot":
                dt = canon_dtype(spec["dtype"])
                decl_dims = tuple(spec["shape"])
                is_strided = bool(spec.get("strided", False))
                rd = pname in scanner.reads
                wr = pname in scanner.writes
                acc = "readwrite" if (rd and wr) else ("write" if wr else ("read" if rd else "none"))
                if noalias:
                    alias_id = next_noalias_id
                    next_noalias_id += 1
                elif pname in alias_groups_cfg:
                    alias_id = alias_group_ids[alias_groups_cfg[pname]]
                else:
                    alias_id = 0

                arg_names.append(pname)
                arg_access.append(acc)
                arg_aliases.append(alias_id)
                block_arg_sigs.append(f"{raw_ssa}: index")

                use_view = (pname in abi_view_parsed) or is_strided
                if not use_view:
                    abi_entries.append(
                        {
                            "name": pname,
                            "kind": "pointer",
                            "dtype": dt,
                            "shape": list(decl_dims),
                            "direction": "Out" if acc == "write" else ("InOut" if acc == "readwrite" else "In"),
                        }
                    )
                    preamble_ops.append(("ptr", (raw_ssa, pname, slot, dt, decl_dims)))
                else:
                    if pname in abi_view_parsed:
                        enc_raw, enc_shape, v_decl_dims, axes, v_has_strides = abi_view_parsed[pname]
                        if v_has_strides:
                            is_strided = True
                    else:
                        enc_raw = None
                        v_decl_dims = decl_dims
                        enc_shape = tuple(
                            d if isinstance(d, int) else self._ensure_shape_symbol(str(d))
                            for d in decl_dims
                        )
                        axes = tuple(self.fresh_axis() for _ in decl_dims)

                    if is_strided:
                        strided_slots.append(slot)
                    elem_fam, enc_kind, layout_id, enc_params, schema = self._resolve_encoding_arg(
                        enc_raw, dt, enc_shape, axes
                    )
                    if enc_shape and enc_shape[-1] < 0 and schema is not None and enc_kind != "dense":
                        sym_nm = self.shape_symbols[-enc_shape[-1] - 1]
                        self.shape_multiples[sym_nm] = math.lcm(
                            self.shape_multiples.get(sym_nm, 1), schema.elements
                        )

                    abi_entries.append(
                        {
                            "name": pname,
                            "kind": "view",
                            "dtype": dt,
                            "shape": list(decl_dims),
                            "logical_shape": list(v_decl_dims),
                            "strided": is_strided,
                            "direction": "Out" if acc == "write" else ("InOut" if acc == "readwrite" else "In"),
                        }
                    )
                    self.abi_view_params.add(pname)
                    preamble_ops.append(
                        (
                            "view",
                            (
                                raw_ssa,
                                pname,
                                slot,
                                elem_fam,
                                enc_kind,
                                layout_id,
                                enc_params,
                                enc_shape,
                                v_decl_dims,
                                axes,
                                schema,
                            ),
                        )
                    )
            else:
                dt = canon_dtype(spec)
                if pname in self.shape_sym_ids:
                    # Explicit Python shape parameter (`K: T.int64` alongside `K = T.dynamic("K")`)!
                    arg_names.append(pname)
                    arg_access.append("none")
                    arg_aliases.append(-1)
                    abi_entries.append(
                        {
                            "name": pname,
                            "kind": "shape_param",
                            "dtype": dt,
                            "shape": [],
                            "direction": "In",
                        }
                    )
                    continue

                arg_names.append(pname)
                arg_access.append("none")
                arg_aliases.append(-1)
                m_ty = mlir_scalar_type(dt)
                block_arg_sigs.append(f"{raw_ssa}: {m_ty}")
                self.scalars[pname] = SSAVal(raw_ssa, dt)
                abi_entries.append(
                    {
                        "name": pname,
                        "kind": "scalar",
                        "dtype": dt,
                        "shape": [],
                        "direction": "In",
                    }
                )

        # Any symbolic dimension NOT already bound by a `view` or explicit scalar is passed as an implicit si64 scalar arg!
        all_sym_candidates = list(ordered_param_syms)
        for d in self.declared_sym_dims:
            if d not in all_sym_candidates:
                all_sym_candidates.append(d)
        for sym_d in all_sym_candidates:
            if sym_d in self.shape_sym_ids or sym_d in self.scalars:
                continue
            dim_ssa = f"%dim_{sym_d}"
            arg_names.append(sym_d)
            arg_access.append("none")
            arg_aliases.append(-1)
            block_arg_sigs.append(f"{dim_ssa}: si64")
            self.scalars[sym_d] = SSAVal(dim_ssa, "i64")
            abi_entries.append(
                {
                    "name": sym_d,
                    "kind": "implicit_dim",
                    "dtype": "i64",
                    "shape": [],
                    "direction": "In",
                }
            )

        # Inspect top-level T.Kernel(...)
        kernel_with: ast.With | None = None
        pre_kernel_stmts: list[ast.stmt] = []
        for stmt in body_stmts:
            if isinstance(stmt, ast.With) and _t_call_name(stmt.items[0].context_expr) == "Kernel":
                kernel_with = stmt
                break
            pre_kernel_stmts.append(stmt)

        if kernel_with is not None:
            kcall = kernel_with.items[0].context_expr
            assert isinstance(kcall, ast.Call)
            self.grid_json_list = [self._grid_expr_spec(arg) for arg in kcall.args] or [1]
            for kw in kcall.keywords:
                if kw.arg == "cpu_num_threads":
                    val = self._eval_static(kw.value)
                    if isinstance(val, int):
                        self.cpu_num_threads = val
                elif kw.arg == "grain":
                    val = self._eval_static(kw.value)
                    if isinstance(val, int) and val > 0:
                        self.author_grain = val
        else:
            self.grid_json_list = [1]

        max_pids = max(1, len(self.grid_json_list))
        for p in range(max_pids):
            pssa = f"%pid{p}"
            self.pid_vals.append(SSAVal(pssa, "index"))

        # Emit root_domain & shape symbols inside tl_tile.program body
        rdom_ssa = self.fresh_ssa("rdom_")
        self.emit(f'{rdom_ssa} = "tl_tile.symbol"() <{{name = "__root_domain__"}}> : () -> index')
        self.root_domain.ssa_name = rdom_ssa

        for sym in self.shape_symbols:
            s_ssa = self.fresh_ssa(f"sym_{sym}_")
            self.emit(f'{s_ssa} = "tl_tile.symbol"() <{{name = {json.dumps(sym)}}}> : () -> index')
            self.symbol_ssa[sym] = SSAVal(s_ssa, "index")

        for kind, info in preamble_ops:
            if kind == "ptr":
                raw_ssa, pname, slot, dt, decl_dims = info
                p_ssa = self.fresh_ssa(f"ptr_{pname}_")
                self.emit(
                    f'{p_ssa} = "tl_tile.ptr_decl"({raw_ssa}) <{{elem_dtype = {json.dumps(dt)}, slot = {slot} : i64}}> : (index) -> index'
                )
                self.ptrs[pname] = PtrRef(p_ssa, pname, slot, dt, decl_dims)
            else:
                (
                    raw_ssa,
                    pname,
                    slot,
                    elem_fam,
                    enc_kind,
                    layout_id,
                    enc_params,
                    enc_shape,
                    v_decl_dims,
                    axes,
                    schema,
                ) = info
                v_ssa = self.fresh_ssa(f"view_{pname}_")
                self.emit(
                    f'{v_ssa} = "tl_tile.view_decl"({raw_ssa}) <{{'
                    f"axes = {format_i64_array(axes)}, "
                    f"elem_dtype = {json.dumps(elem_fam)}, "
                    f"encoding_kind = {json.dumps(enc_kind)}, "
                    f"encoding_params = {format_i64_array(enc_params)}, "
                    f"layout_id = {json.dumps(layout_id)}, "
                    f"shape = {format_i64_array(enc_shape)}, "
                    f"slot = {slot} : i64"
                    f"}}>: (index) -> index"
                )
                self.views[pname] = ViewRef(
                    v_ssa,
                    pname,
                    slot,
                    elem_fam,
                    enc_kind,
                    layout_id,
                    enc_params,
                    enc_shape,
                    v_decl_dims,
                    axes,
                    schema=schema,
                )

        for stmt in pre_kernel_stmts:
            self._import_stmt(stmt)

        pid_cast_lines: list[tuple[int, int]] = []  # (pid_idx, line_idx)
        if kernel_with is not None:
            opt_vars = kernel_with.items[0].optional_vars
            if isinstance(opt_vars, ast.Name):
                l_idx = len(self.lines)
                self.scalars[opt_vars.id] = self.emit_cast(self.pid_vals[0], "i64")
                pid_cast_lines.append((0, l_idx))
            elif isinstance(opt_vars, (ast.Tuple, ast.List)):
                for idx, elt in enumerate(opt_vars.elts):
                    if isinstance(elt, ast.Name) and idx < len(self.pid_vals):
                        l_idx = len(self.lines)
                        self.scalars[elt.id] = self.emit_cast(self.pid_vals[idx], "i64")
                        pid_cast_lines.append((idx, l_idx))
            for s in kernel_with.body:
                self._import_stmt(s)

        # Prune unused %pid casts and determine exact pid_count (0 when grid vars are unused!)
        joined_after = "\n".join(self.lines)
        dead_line_indices: set[int] = set()
        for _pidx, l_idx in pid_cast_lines:
            cast_line = self.lines[l_idx].strip()
            cast_lhs = cast_line.split("=", 1)[0].strip()
            # Count occurrences of cast_lhs across all other lines
            other_uses = sum(
                1 for idx2, ln in enumerate(self.lines) if idx2 != l_idx and cast_lhs in ln
            )
            if other_uses == 0:
                dead_line_indices.add(l_idx)
        if dead_line_indices:
            self.lines = [ln for idx2, ln in enumerate(self.lines) if idx2 not in dead_line_indices]

        joined_final = "\n".join(self.lines)
        used_max_pid = -1
        for p in range(max_pids):
            if f"%pid{p}" in joined_final:
                used_max_pid = p
        pid_count = used_max_pid + 1
        for p in range(pid_count):
            block_arg_sigs.append(f"%pid{p}: index")

        # Recompute exact ABI argument access effects from actual emitted memory ops (pruning static-false branches)
        for slot_idx, entry in enumerate(abi_entries):
            if entry.get("kind") in ("pointer", "view"):
                rd = slot_idx in self.actual_slot_reads
                wr = slot_idx in self.actual_slot_writes
                acc_str = "readwrite" if (rd and wr) else ("write" if wr else ("read" if rd else "none"))
                arg_access[slot_idx] = acc_str
                entry["direction"] = "Out" if acc_str == "write" else ("InOut" if acc_str == "readwrite" else "In")

        self.emit('"tl_tile.end"() : () -> ()')

        all_body_lines = self.preamble_decl_lines + self.lines
        abi_json_str = json.dumps(abi_entries, sort_keys=True)
        grid_json_str = json.dumps(self.grid_json_list, sort_keys=True)
        b_sig_str = f"\n  ^bb0({', '.join(block_arg_sigs)}):\n" if block_arg_sigs else "\n  ^bb0:\n"
        header = (
            "module {\n"
            f'  "tl_tile.program"() <{{'
            f"abi_json = {json.dumps(abi_json_str)}, "
            f"arg_access = {format_str_array(arg_access)}, "
            f"arg_aliases = {format_i64_array(arg_aliases)}, "
            f"arg_names = {format_str_array(arg_names)}, "
            f"cpu_num_threads = {self.cpu_num_threads} : i64, "
            f"grid_json = {json.dumps(grid_json_str)}, "
            f"pid_count = {pid_count} : i64, "
            f"shape_symbols = {format_str_array(self.shape_symbols)}, "
            f"source_loc = {json.dumps(self.source_loc)}, "
            f"strided_slots = {format_i64_array(strided_slots)}, "
            f"sym_name = {json.dumps(self.sym_name)}"
            f"}}>({{"
            f"{b_sig_str}"
        )
        discardable_attrs: list[str] = []
        eff_grain = self.author_grain or int(self.func_attrs.get("tl.author_grain", 0) or 0)
        if eff_grain > 0:
            discardable_attrs.append(f'"tl.author_grain" = {eff_grain} : i64')
        tb_cfg = self.func_attrs.get("tl.author_tile_blocking")
        if isinstance(tb_cfg, (list, tuple)) and len(tb_cfg) == 3:
            discardable_attrs.append(
                f'"tl.author_tile_blocking" = {format_i64_array([int(x) for x in tb_cfg])}'
            )
        bs_val = int(self.func_attrs.get("tl.barrier_split", 0) or 0)
        if bs_val > 0:
            discardable_attrs.append(f'"tl.barrier_split" = {bs_val} : i64')
        disc_suffix = (" {" + ", ".join(discardable_attrs) + "}") if discardable_attrs else ""
        footer = f"\n  }}){disc_suffix} : () -> ()\n}}\n"
        return header + "\n".join(all_body_lines) + footer

    # ------------------------------------------------------------------
    # Pre-scan & Static / Grid Expression Helpers
    # ------------------------------------------------------------------
    def _prescan_contraction_axes(self, stmts: list[ast.stmt]) -> None:
        requests: dict[tuple[str, int], set[int]] = {}

        class _CScan(ast.NodeVisitor):
            def __init__(self, outer: TileASTImporter) -> None:
                self.outer = outer

            def visit_Call(self, node: ast.Call) -> None:
                cn = _t_call_name(node)
                kw_map = {kw.arg: kw.value for kw in node.keywords if kw.arg}
                over_names: tuple[str, ...] = ()
                if cn == "mac_groups" and "over" in kw_map:
                    st = self.outer._try_eval_static(kw_map["over"])
                    if isinstance(st, str):
                        over_names = (st,)
                elif cn in ("reduce_dot", "dot_scaled") and "over" in kw_map:
                    st = self.outer._try_eval_static(kw_map["over"])
                    if isinstance(st, str):
                        over_names = (st,)
                    elif isinstance(st, tuple):
                        over_names = tuple(str(x) for x in st)
                if over_names and len(node.args) >= 2:
                    ids = tuple(self.outer.axis_for_name(nm) for nm in over_names)
                    for arg in node.args[:2]:
                        if isinstance(arg, ast.Name):
                            for offset_idx, ax_id in enumerate(ids):
                                neg_pos = offset_idx - len(ids)
                                requests.setdefault((arg.id, neg_pos), set()).add(ax_id)
                self.generic_visit(node)

        cs = _CScan(self)
        for s in stmts:
            cs.visit(s)
        for key, id_set in requests.items():
            if len(id_set) == 1:
                self.contraction_axis_hints[key] = next(iter(id_set))

    def _prescan_top_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            cname = _t_call_name(stmt.value)
            if cname in ("dynamic", "Symbolic", "const"):
                assert isinstance(stmt.value, ast.Call)
                parts: list[str] = []
                for a in stmt.value.args:
                    if isinstance(a, ast.Constant) and isinstance(a.value, str):
                        parts.extend(tok.strip() for tok in a.value.replace(",", " ").split() if tok.strip())
                for p in parts:
                    self._record_declared_sym(p)
                if len(parts) == 1 and isinstance(stmt.targets[0], ast.Name):
                    self.static_env[stmt.targets[0].id] = {"__tl_kind__": "symbolic_dim", "name": parts[0]}
                elif isinstance(stmt.targets[0], (ast.Tuple, ast.List)):
                    for elt, p in zip(stmt.targets[0].elts, parts):
                        if isinstance(elt, ast.Name):
                            self.static_env[elt.id] = {"__tl_kind__": "symbolic_dim", "name": p}
            elif isinstance(stmt.targets[0], ast.Name):
                val = self._try_eval_static(stmt.value)
                if val is not None and not isinstance(val, dict):
                    self.static_env[stmt.targets[0].id] = val
        elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name) and stmt.value is None:
            ann_spec = self._eval_tensor_annot_ast(stmt.annotation)
            if ann_spec is not None:
                self.param_specs[stmt.target.id] = ann_spec
        elif isinstance(stmt, ast.Expr) and _t_call_name(stmt.value) == "func_attr":
            assert isinstance(stmt.value, ast.Call)
            if stmt.value.args:
                d = self._eval_static(stmt.value.args[0])
                if isinstance(d, dict):
                    self.func_attrs.update(d)

    def _eval_tensor_annot_ast(self, ann: ast.AST) -> dict[str, Any] | None:
        if isinstance(ann, ast.Subscript) and isinstance(ann.value, ast.Attribute) and ann.value.attr == "Tensor":
            elts = ann.slice.elts if isinstance(ann.slice, ast.Tuple) else [ann.slice]
            raw_shape = elts[0]
            dt = str(self._eval_static(elts[1])) if len(elts) >= 2 else "float32"
            s_elts = raw_shape.elts if isinstance(raw_shape, (ast.Tuple, ast.List)) else [raw_shape]
            dims = [
                e.id if isinstance(e, ast.Name) and e.id in self.declared_sym_dims else int(self._eval_static(e))
                for e in s_elts
            ]
            return {"__tl_kind__": "tensor_annot", "shape": dims, "dtype": dt, "strided": False, "scope": "global"}

        cname = _t_call_name(ann)
        if cname in ("Tensor", "StridedTensor", "Buffer") and isinstance(ann, ast.Call):
            raw_shape = ann.args[0]
            elts = raw_shape.elts if isinstance(raw_shape, (ast.Tuple, ast.List)) else [raw_shape]
            dims_c: list[int | str] = []
            for e in elts:
                if isinstance(e, ast.Name) and e.id in self.declared_sym_dims:
                    dims_c.append(e.id)
                else:
                    v = self._eval_static(e)
                    if isinstance(v, dict) and v.get("__tl_kind__") == "symbolic_dim":
                        dims_c.append(str(v["name"]))
                    else:
                        dims_c.append(int(v) if isinstance(v, int) else str(v))
            dt = "float32"
            if len(ann.args) >= 2:
                dt = str(self._eval_static(ann.args[1]))
            return {
                "__tl_kind__": "tensor_annot",
                "shape": dims_c,
                "dtype": dt,
                "strided": cname == "StridedTensor",
                "scope": "global",
            }
        return None

    _NOT_STATIC = object()

    def _try_eval_static_sentinel(self, node: ast.AST) -> Any:
        try:
            return self._eval_static(node)
        except Exception:
            return self._NOT_STATIC

    def _unwrap_static_ifexp(self, node: ast.AST) -> ast.AST:
        cur = node
        while isinstance(cur, ast.IfExp):
            st_t = self._try_eval_static_sentinel(cur.test)
            if st_t is self._NOT_STATIC:
                break
            cur = cur.body if bool(st_t) else cur.orelse
        return cur

    def _try_eval_static(self, node: ast.AST) -> Any:
        try:
            return self._eval_static(node)
        except Exception:
            return None

    def _eval_static(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.locals or node.id in self.scalars or node.id in self.records or node.id in self.domain_points:
                raise KeyError(f"runtime variable {node.id!r}")
            if node.id in self.static_env:
                v = self.static_env[node.id]
                if isinstance(v, dict) and v.get("__tl_kind__") == "symbolic_dim":
                    raise KeyError(f"symbolic dim {node.id!r}")
                return v
            raise KeyError(f"non-static name {node.id!r}")
        if isinstance(node, ast.Attribute):
            if isinstance(node.value, ast.Name):
                if node.value.id in _DSL_MODULE_NAMES and node.attr in _CANON_DTYPE:
                    return canon_dtype(node.attr)
                if node.value.id in self.namespaces and node.attr in self.namespaces[node.value.id]:
                    return self.namespaces[node.value.id][node.attr]
            base_v = self._eval_static(node.value)
            if isinstance(base_v, dict):
                if base_v.get("__tl_kind__") == "encoding_def" and node.attr == "schema":
                    return base_v["schema"]
                if node.attr in base_v:
                    return base_v[node.attr]
            return getattr(base_v, node.attr)
        if isinstance(node, ast.Subscript):
            base_v = self._eval_static(node.value)
            sub_v = self._eval_static(node.slice)
            if isinstance(base_v, dict) and base_v.get("__tl_kind__") == "derived_family":
                params = sub_v if isinstance(sub_v, tuple) else (sub_v,)
                probe = base_v.get("probe_1")
                if probe is not None and len(params) == 1:
                    r_val = int(params[0])
                    return {
                        "__tl_kind__": "derived_encoding",
                        "family": base_v["family"],
                        "identity": f"{base_v['family']}[{r_val}]",
                        "sym_name": f"{base_v['family']}${r_val}",
                        "parameter_names": base_v["parameter_names"],
                        "parameters": [r_val],
                        "rows": r_val,
                        "field_chunks": probe["field_chunks"],
                        "source": base_v["base"]["schema"],
                    }
            return base_v[sub_v]
        if isinstance(node, (ast.Tuple, ast.List)):
            return tuple(self._eval_static(e) for e in node.elts)
        if isinstance(node, ast.Dict):
            return {self._eval_static(k): self._eval_static(v) for k, v in zip(node.keys, node.values)}
        if isinstance(node, ast.UnaryOp):
            v = self._eval_static(node.operand)
            if isinstance(node.op, ast.USub):
                return -v
            if isinstance(node.op, ast.UAdd):
                return +v
            if isinstance(node.op, ast.Not):
                return not v
        if isinstance(node, ast.BinOp):
            l = self._eval_static(node.left)
            r = self._eval_static(node.right)
            if isinstance(node.op, ast.Add):
                return l + r
            if isinstance(node.op, ast.Sub):
                return l - r
            if isinstance(node.op, ast.Mult):
                return l * r
            if isinstance(node.op, ast.FloorDiv):
                return l // r
            if isinstance(node.op, ast.Div):
                return l / r
            if isinstance(node.op, ast.Mod):
                return l % r
            if isinstance(node.op, ast.LShift):
                return l << r
            if isinstance(node.op, ast.RShift):
                return l >> r
            if isinstance(node.op, ast.BitAnd):
                return l & r
            if isinstance(node.op, ast.BitOr):
                return l | r
            if isinstance(node.op, ast.BitXor):
                return l ^ r
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            l = self._eval_static(node.left)
            r = self._eval_static(node.comparators[0])
            op = node.ops[0]
            if isinstance(op, ast.Eq):
                return l == r
            if isinstance(op, ast.NotEq):
                return l != r
            if isinstance(op, ast.Lt):
                return l < r
            if isinstance(op, ast.LtE):
                return l <= r
            if isinstance(op, ast.Gt):
                return l > r
            if isinstance(op, ast.GtE):
                return l >= r
            if isinstance(op, ast.In):
                return l in r
            if isinstance(op, ast.NotIn):
                return l not in r
            if isinstance(op, ast.Is):
                return l is r
            if isinstance(op, ast.IsNot):
                return l is not r
        if isinstance(node, ast.BoolOp):
            if isinstance(node.op, ast.And):
                for v in node.values:
                    if not self._eval_static(v):
                        return False
                return True
            for v in node.values:
                if self._eval_static(v):
                    return True
            return False
        if isinstance(node, ast.IfExp):
            return self._eval_static(node.body) if self._eval_static(node.test) else self._eval_static(node.orelse)
        if isinstance(node, ast.Call):
            cname = _t_call_name(node)
            if cname == "float" and len(node.args) == 1:
                return float(self._eval_static(node.args[0]))
            if cname == "int" and len(node.args) == 1:
                return int(self._eval_static(node.args[0]))
            if cname == "ceildiv":
                a = int(self._eval_static(node.args[0]))
                b = int(self._eval_static(node.args[1]))
                return (a + b - 1) // b
            if cname == "min":
                return min(self._eval_static(a) for a in node.args)
            if cname == "max":
                return max(self._eval_static(a) for a in node.args)
        raise ValueError(f"cannot statically evaluate AST node: {ast.dump(node)}")

    def _grid_expr_spec(self, node: ast.AST) -> Any:
        st = self._try_eval_static(node)
        if isinstance(st, int):
            return st
        if isinstance(node, ast.Name):
            sv = self.static_env.get(node.id)
            if isinstance(sv, dict) and sv.get("__tl_kind__") == "symbolic_dim":
                return str(sv["name"])
            if node.id in self.declared_sym_dims or node.id in self.shape_sym_ids or node.id in self.scalars:
                return node.id
        if isinstance(node, ast.Call) and _t_call_name(node) == "ceildiv":
            return {
                "op": "ceildiv",
                "lhs": self._grid_expr_spec(node.args[0]),
                "rhs": self._grid_expr_spec(node.args[1]),
            }
        if isinstance(node, ast.BinOp):
            op_map = {
                ast.Add: "add",
                ast.Sub: "sub",
                ast.Mult: "mul",
                ast.FloorDiv: "floordiv",
            }
            for cls, name in op_map.items():
                if isinstance(node.op, cls):
                    return {
                        "op": name,
                        "lhs": self._grid_expr_spec(node.left),
                        "rhs": self._grid_expr_spec(node.right),
                    }
        raise ValueError(f"unsupported T.Kernel grid expression: {ast.dump(node)}")

    # ------------------------------------------------------------------
    # Low-Level `tl_tile` Op Emitters
    # ------------------------------------------------------------------
    def emit_const(self, val: int | float | bool, dt: str) -> SSAVal:
        ssa = self.fresh_ssa("c")
        m_ty = mlir_scalar_type(dt)
        if dt == "i1":
            lit = "true" if bool(val) else "false"
        elif is_float_dt(dt):
            fval = float(val)
            if math.isnan(fval):
                lit = "0x7FC00000" if dt == "f32" else ("0x7FF8000000000000" if dt == "f64" else "0x7E00")
            elif math.isinf(fval):
                if dt == "f32":
                    lit = "0x7F800000" if fval > 0 else "0xFF800000"
                elif dt == "f64":
                    lit = "0x7FF0000000000000" if fval > 0 else "0xFFF0000000000000"
                else:
                    lit = "0x7C00" if fval > 0 else "0xFC00"
            else:
                lit = repr(fval)
                if "." not in lit and "e" not in lit and "E" not in lit:
                    lit += ".0"
        else:
            lit = str(int(val))
        self.emit(f'{ssa} = "tl_tile.const"() <{{lit = {json.dumps(lit)}}}> : () -> {m_ty}')
        res = SSAVal(ssa, dt)
        if dt != "i1" and (is_int_dt(dt) or dt == "index"):
            ival = int(val)
            self.const_int_map[ssa] = ival
            if dt == "u32" and 0 <= ival < (1 << 32):
                self.nonneg_u32_map[ssa] = res
        return res

    def emit_fill_tile(
        self,
        scalar: SSAVal,
        shape: tuple[int, ...],
        axes: tuple[int, ...],
        residency: str = "local",
        *,
        force_new: bool = False,
    ) -> SSAVal:
        if not shape and not force_new:
            return scalar
        if scalar.shape:
            scalar = self.emit_reshape(scalar, (), ())
        if not force_new:
            # Numerical scalar->tile broadcast is pure (not a state birth): build explicit domain via iota+eq+select.
            pred = self.emit_const(True, "i1")
            for sz, ax in zip(shape, axes):
                iota_ssa = self.fresh_ssa("bcast_i_")
                u32_ty = mlir_tensor_type((sz,), "u32")
                self.emit(
                    f'{iota_ssa} = "tl_tile.iota"() <{{axis = {ax} : i64, end = {sz} : i64, start = 0 : i64}}> : () -> {u32_ty}'
                )
                coord = SSAVal(iota_ssa, "u32", (sz,), (ax,))
                eq = self.emit_compare(coord, coord, "eq")
                pred = self.emit_binary(pred, eq, "and", align_disjoint=False)
            return self.emit_select(pred, scalar, scalar)
        ssa = self.fresh_ssa("fill")
        out_ty = mlir_tensor_type(shape, scalar.dtype)
        in_ty = scalar.mlir_type
        self.emit(
            f'{ssa} = "tl_tile.fill_tile"({scalar.name}) <{{'
            f"axes = {format_i64_array(axes)}, residency = {json.dumps(residency)}"
            f"}}>: ({in_ty}) -> {out_ty}"
        )
        return SSAVal(ssa, scalar.dtype, shape, axes)

    def emit_materialize(self, val: SSAVal) -> SSAVal:
        ssa = self.fresh_ssa("mat")
        enc_attr = f", elem_encoding = {json.dumps(val.elem_encoding)}" if val.elem_encoding else ""
        self.emit(
            f'{ssa} = "tl_tile.materialize"({val.name}) <{{axes = {format_i64_array(val.axes)}{enc_attr}}}> : ({val.mlir_type}) -> {val.mlir_type}'
        )
        return SSAVal(ssa, val.dtype, val.shape, val.axes, val.elem_encoding)

    def emit_cast(self, val: SSAVal, target_dt: str) -> SSAVal:
        if val.dtype == target_dt:
            return val
        if target_dt == "u32" and val.name in self.nonneg_u32_map:
            u_orig = self.nonneg_u32_map[val.name]
            if u_orig.shape == val.shape and u_orig.axes == val.axes:
                return u_orig
        op_kind = "cast"
        if is_int_dt(val.dtype) and is_int_dt(target_dt):
            sb, ss = _INT_BITS[val.dtype]
            tb, ts = _INT_BITS[target_dt]
            if tb > sb and (ss == ts or ts == "signed"):
                op_kind = "widen"
        ssa = self.fresh_ssa("cast")
        out_ty = mlir_tensor_type(val.shape, target_dt)
        self.emit(
            f'{ssa} = "tl_tile.cast"({val.name}) <{{'
            f"axes = {format_i64_array(val.axes)}, op_kind = {json.dumps(op_kind)}"
            f"}}>: ({val.mlir_type}) -> {out_ty}"
        )
        res = SSAVal(ssa, target_dt, val.shape, val.axes)
        if not val.shape and val.name in self.const_int_map and (is_int_dt(target_dt) or target_dt == "index"):
            self.const_int_map[ssa] = self.const_int_map[val.name]
        if val.name in self.nonneg_u32_map and target_dt in ("i32", "u32", "i64", "u64"):
            self.nonneg_u32_map[ssa] = self.nonneg_u32_map[val.name]
        return res

    def emit_narrow(self, val: SSAVal, target_dt: str, rounding: str = "rne", saturate: bool = False) -> SSAVal:
        ssa = self.fresh_ssa("nrw")
        out_ty = mlir_tensor_type(val.shape, target_dt)
        sat_str = "true" if saturate else "false"
        self.emit(
            f'{ssa} = "tl_tile.narrow"({val.name}) <{{'
            f"axes = {format_i64_array(val.axes)}, rounding = {json.dumps(rounding)}, saturate = {sat_str}"
            f"}}>: ({val.mlir_type}) -> {out_ty}"
        )
        return SSAVal(ssa, target_dt, val.shape, val.axes)

    def emit_bitcast(self, val: SSAVal, target_dt: str) -> SSAVal:
        ssa = self.fresh_ssa("bc")
        out_ty = mlir_tensor_type(val.shape, target_dt)
        self.emit(
            f'{ssa} = "tl_tile.bitcast"({val.name}) <{{axes = {format_i64_array(val.axes)}}}> : ({val.mlir_type}) -> {out_ty}'
        )
        return SSAVal(ssa, target_dt, val.shape, val.axes)

    def emit_reshape(
        self, val: SSAVal, out_shape: tuple[int, ...], out_axes: tuple[int, ...], order: tuple[int, ...] | None = None
    ) -> SSAVal:
        if val.shape == out_shape and val.axes == out_axes and order is None:
            return val
        if not out_shape:
            if not val.shape:
                return val
            zeros = [self.emit_const(0, "index") for _ in val.shape]
            ssa = self.fresh_ssa("ext")
            sels = ["index"] * len(val.shape)
            ops = ", ".join([val.name, *(z.name for z in zeros)])
            tys = ", ".join([val.mlir_type, *("index" for _ in zeros)])
            out_ty = mlir_scalar_type(val.dtype)
            enc_attr = f", elem_encoding = {json.dumps(val.elem_encoding)}" if val.elem_encoding else ""
            self.emit(
                f'{ssa} = "tl_tile.extract"({ops}) <{{'
                f"in_axes = {format_i64_array(val.axes)}, "
                f"index_types = {format_str_array(['index'] * len(zeros))}, "
                f"out_axes = array<i64>, "
                f"selectors = {format_str_array(sels)}{enc_attr}"
                f"}}>: ({tys}) -> {out_ty}"
            )
            return SSAVal(ssa, val.dtype, (), (), val.elem_encoding)
        if not val.shape:
            return self.emit_fill_tile(val, out_shape, out_axes)
        if math.prod(val.shape) != math.prod(out_shape):
            # Drop unit axes not present in out_axes before sub-domain broadcast
            if any(s == 1 and a not in out_axes for s, a in zip(val.shape, val.axes)):
                kept = [(s, a) for s, a in zip(val.shape, val.axes) if a in out_axes or s != 1]
                if not kept:
                    sc = self.emit_reshape(val, (), ())
                    return self.emit_fill_tile(sc, out_shape, out_axes)
                k_sh, k_ax = zip(*kept)
                val = self.emit_reshape(val, tuple(k_sh), tuple(k_ax))
                if val.shape == out_shape and val.axes == out_axes and order is None:
                    return val
            if set(val.axes) <= set(out_axes) and math.prod(val.shape) < math.prod(out_shape):
                cond = self.emit_fill_tile(self.emit_const(True, "i1"), out_shape, out_axes)
                sel = self.emit_select(cond, val, val)
                return self.emit_reshape(sel, out_shape, out_axes, order=order)
        eff_order = order if order is not None else (out_axes if set(out_axes) == set(val.axes) else val.axes)
        ssa = self.fresh_ssa("rsh")
        out_ty = mlir_tensor_type(out_shape, val.dtype)
        enc_attr = f", elem_encoding = {json.dumps(val.elem_encoding)}" if val.elem_encoding else ""
        self.emit(
            f'{ssa} = "tl_tile.reshape"({val.name}) <{{'
            f"in_axes = {format_i64_array(val.axes)}, "
            f"order = {format_i64_array(eff_order)}, "
            f"out_axes = {format_i64_array(out_axes)}{enc_attr}"
            f"}}>: ({val.mlir_type}) -> {out_ty}"
        )
        return SSAVal(ssa, val.dtype, out_shape, out_axes, val.elem_encoding)

    def _unify_domain(self, *vals: SSAVal) -> tuple[tuple[int, ...], tuple[int, ...]]:
        extents: dict[int, int] = {}
        for v in vals:
            for ax, sz in zip(v.axes, v.shape):
                if ax in extents and extents[ax] not in (1, sz) and sz != 1:
                    raise ValueError(f"conflicting extents on axis {ax}: {extents[ax]} vs {sz}")
                if ax not in extents or extents[ax] == 1:
                    extents[ax] = sz
        return tuple(extents.values()), tuple(extents.keys())

    def _align_positional_axes_if_disjoint(self, lhs: SSAVal, rhs: SSAVal) -> tuple[SSAVal, SSAVal]:
        if not lhs.shape or not rhs.shape:
            return lhs, rhs
        named_set = set(self.named_axes.values()) | self.active_parallel_axes
        if lhs.shape == rhs.shape and lhs.axes != rhs.axes:
            if (set(lhs.axes) & named_set) and (set(rhs.axes) & named_set):
                return lhs, rhs
            if set(rhs.axes) <= named_set:
                lhs = self.emit_reshape(lhs, lhs.shape, rhs.axes)
            else:
                rhs = self.emit_reshape(rhs, rhs.shape, lhs.axes)
            return lhs, rhs
        if len(lhs.shape) == 2 and len(rhs.shape) == 1:
            if rhs.axes[0] not in lhs.axes and rhs.axes[0] not in named_set:
                if rhs.shape[0] == lhs.shape[0] and lhs.shape[0] != lhs.shape[1]:
                    rhs = self.emit_reshape(rhs, rhs.shape, (lhs.axes[0],))
                elif rhs.shape[0] == lhs.shape[1]:
                    rhs = self.emit_reshape(rhs, rhs.shape, (lhs.axes[1],))
        elif len(rhs.shape) == 2 and len(lhs.shape) == 1:
            if lhs.axes[0] not in rhs.axes and lhs.axes[0] not in named_set:
                if lhs.shape[0] == rhs.shape[0] and rhs.shape[0] != rhs.shape[1]:
                    lhs = self.emit_reshape(lhs, lhs.shape, (rhs.axes[0],))
                elif lhs.shape[0] == rhs.shape[1]:
                    lhs = self.emit_reshape(lhs, lhs.shape, (rhs.axes[1],))
        return lhs, rhs

    def _promote_pair(self, lhs: SSAVal, rhs: SSAVal) -> tuple[SSAVal, SSAVal]:
        if lhs.shape or rhs.shape:
            if lhs.dtype == "index":
                lhs = self.emit_cast(lhs, "i64")
            if rhs.dtype == "index":
                rhs = self.emit_cast(rhs, "i64")
        if lhs.dtype == rhs.dtype:
            return lhs, rhs
        if lhs.dtype == "index" and is_int_dt(rhs.dtype):
            return lhs, self.emit_cast(rhs, "index")
        if rhs.dtype == "index" and is_int_dt(lhs.dtype):
            return self.emit_cast(lhs, "index"), rhs
        if is_float_dt(lhs.dtype) and not is_float_dt(rhs.dtype):
            return lhs, self.emit_cast(rhs, lhs.dtype)
        if is_float_dt(rhs.dtype) and not is_float_dt(lhs.dtype):
            return self.emit_cast(lhs, rhs.dtype), rhs
        if is_float_dt(lhs.dtype) and is_float_dt(rhs.dtype):
            order = {"f16": 1, "bf16": 2, "f32": 3, "f64": 4}
            tgt = lhs.dtype if order[lhs.dtype] >= order[rhs.dtype] else rhs.dtype
            return self.emit_cast(lhs, tgt), self.emit_cast(rhs, tgt)
        if is_int_dt(lhs.dtype) and is_int_dt(rhs.dtype):
            lb, ls = _INT_BITS[lhs.dtype]
            rb, rs = _INT_BITS[rhs.dtype]
            # If one side is a Python literal i64 and the other is an explicit narrow int (i8/u8/i16/u16/i32/u32),
            # narrow the i64 constant/scalar to the explicit narrow type when safe, matching TileLang TIRx!
            if lhs.dtype == "i64" and not lhs.shape and rb <= 32:
                return self.emit_cast(lhs, rhs.dtype), rhs
            if rhs.dtype == "i64" and not rhs.shape and lb <= 32:
                return lhs, self.emit_cast(rhs, lhs.dtype)
            if ls == rs and max(lb, rb) <= 32:
                tgt = lhs.dtype if lb >= rb else rhs.dtype
                return self.emit_cast(lhs, tgt), self.emit_cast(rhs, tgt)
            tgt = "i64" if max(lb, rb) >= 64 else "i32"
            return self.emit_cast(lhs, tgt), self.emit_cast(rhs, tgt)
        return lhs, self.emit_cast(rhs, lhs.dtype)

    def emit_unary(self, val: SSAVal, kind: str) -> SSAVal:
        ssa = self.fresh_ssa("u")
        self.emit(
            f'{ssa} = "tl_tile.unary"({val.name}) <{{'
            f"axes = {format_i64_array(val.axes)}, kind = {json.dumps(kind)}"
            f"}}>: ({val.mlir_type}) -> {val.mlir_type}"
        )
        return SSAVal(ssa, val.dtype, val.shape, val.axes)

    def emit_binary(self, lhs: SSAVal, rhs: SSAVal, kind: str, *, align_disjoint: bool = True) -> SSAVal:
        if (
            kind in ("div", "mod")
            and lhs.name in self.nonneg_u32_map
            and self.const_int_map.get(rhs.name, 0) > 0
            and is_int_dt(lhs.dtype)
            and _INT_BITS[lhs.dtype][1] == "signed"
        ):
            orig_dt = self._promote_pair(lhs, rhs)[0].dtype
            u_lhs = self.nonneg_u32_map[lhs.name]
            u_rhs = self.emit_const(self.const_int_map[rhs.name], "u32")
            u_res = self.emit_binary(u_lhs, u_rhs, kind, align_disjoint=align_disjoint)
            self.nonneg_u32_map[u_res.name] = u_res
            if orig_dt == "u32":
                return u_res
            cast_res = self.emit_cast(u_res, orig_dt)
            self.nonneg_u32_map[cast_res.name] = u_res
            return cast_res

        lhs, rhs = self._promote_pair(lhs, rhs)
        if align_disjoint:
            lhs, rhs = self._align_positional_axes_if_disjoint(lhs, rhs)
        out_shape, out_axes = self._unify_domain(lhs, rhs)
        out_ty = mlir_tensor_type(out_shape, lhs.dtype)
        ssa = self.fresh_ssa("b")
        self.emit(
            f'{ssa} = "tl_tile.binary"({lhs.name}, {rhs.name}) <{{'
            f"kind = {json.dumps(kind)}, "
            f"lhs_axes = {format_i64_array(lhs.axes)}, "
            f"out_axes = {format_i64_array(out_axes)}, "
            f"rhs_axes = {format_i64_array(rhs.axes)}"
            f"}}>: ({lhs.mlir_type}, {rhs.mlir_type}) -> {out_ty}"
        )
        res = SSAVal(ssa, lhs.dtype, out_shape, out_axes)
        if lhs.dtype == "u32":
            self.nonneg_u32_map[ssa] = res
        return res

    def emit_compare(self, lhs: SSAVal, rhs: SSAVal, pred: str) -> SSAVal:
        lhs, rhs = self._promote_pair(lhs, rhs)
        lhs, rhs = self._align_positional_axes_if_disjoint(lhs, rhs)
        out_shape, out_axes = self._unify_domain(lhs, rhs)
        out_ty = mlir_tensor_type(out_shape, "i1")
        ssa = self.fresh_ssa("cmp")
        self.emit(
            f'{ssa} = "tl_tile.compare"({lhs.name}, {rhs.name}) <{{'
            f"lhs_axes = {format_i64_array(lhs.axes)}, "
            f"out_axes = {format_i64_array(out_axes)}, "
            f"predicate = {json.dumps(pred)}, "
            f"rhs_axes = {format_i64_array(rhs.axes)}"
            f"}}>: ({lhs.mlir_type}, {rhs.mlir_type}) -> {out_ty}"
        )
        return SSAVal(ssa, "i1", out_shape, out_axes)

    def emit_select(self, cond: SSAVal, tval: SSAVal, fval: SSAVal) -> SSAVal:
        tval, fval = self._promote_pair(tval, fval)
        tval, fval = self._align_positional_axes_if_disjoint(tval, fval)
        if cond.shape and tval.shape and cond.shape == tval.shape and cond.axes != tval.axes:
            cond = self.emit_reshape(cond, cond.shape, tval.axes)
        out_shape, out_axes = self._unify_domain(tval, fval, cond)
        out_ty = mlir_tensor_type(out_shape, tval.dtype)
        ssa = self.fresh_ssa("sel")
        enc_attr = f", elem_encoding = {json.dumps(tval.elem_encoding)}" if tval.elem_encoding else ""
        self.emit(
            f'{ssa} = "tl_tile.select"({cond.name}, {tval.name}, {fval.name}) <{{'
            f"cond_axes = {format_i64_array(cond.axes)}, "
            f"false_axes = {format_i64_array(fval.axes)}, "
            f"out_axes = {format_i64_array(out_axes)}, "
            f"true_axes = {format_i64_array(tval.axes)}{enc_attr}"
            f"}}>: ({cond.mlir_type}, {tval.mlir_type}, {fval.mlir_type}) -> {out_ty}"
        )
        return SSAVal(ssa, tval.dtype, out_shape, out_axes, tval.elem_encoding)

    # ------------------------------------------------------------------
    # Masked N-D Pointer Region Load, Store & Atomics
    # ------------------------------------------------------------------
    def _dim_as_i64(self, d: Any) -> SSAVal:
        if isinstance(d, int):
            return self.emit_const(d, "i64")
        if isinstance(d, str):
            if d in self.scalars:
                return self.emit_cast(self.scalars[d], "i64")
            if d in self.symbol_ssa:
                return self.emit_cast(self.symbol_ssa[d], "i64")
        if isinstance(d, dict) and "op" in d:
            lhs = self._dim_as_i64(d["lhs"])
            rhs = self._dim_as_i64(d["rhs"])
            op_m = {"add": "add", "sub": "sub", "mul": "mul", "floordiv": "div"}
            return self.emit_binary(lhs, rhs, op_m[d["op"]])
        raise KeyError(f"unknown tensor dimension symbol {d!r}")

    def _is_ptr_rooted(self, expr: ast.AST) -> bool:
        cur = self._unwrap_static_ifexp(expr)
        while isinstance(cur, ast.Subscript):
            cur = self._unwrap_static_ifexp(cur.value)
        return isinstance(cur, ast.Name) and cur.id in self.ptrs

    def _compute_ptr_scalar_or_parallel_offset(
        self,
        ptr: PtrRef,
        sub_node: ast.AST,
        par_extents: tuple[int, ...],
        par_axes: tuple[int, ...],
        par_coord_map: dict[str, tuple[int, int]],
        active_mask: SSAVal | None,
    ) -> tuple[SSAVal, SSAVal]:
        raw_elts = list(sub_node.elts) if isinstance(sub_node, ast.Tuple) else [sub_node]
        rank = len(ptr.decl_dims)
        if rank == 0:
            z = self.emit_const(0, "i64")
            t = self.emit_const(True, "i1")
            if par_extents:
                return self.emit_fill_tile(z, par_extents, par_axes), self.emit_fill_tile(t, par_extents, par_axes)
            return z, t
        if len(raw_elts) != rank:
            raise ValueError(f"pointer tensor {ptr.param_name!r} has rank {rank}, got {len(raw_elts)} indices")
        strides: list[SSAVal] = [self.emit_const(1, "i64")] * rank
        for r in range(rank - 2, -1, -1):
            strides[r] = self.emit_binary(strides[r + 1], self._dim_as_i64(ptr.decl_dims[r + 1]), "mul")
        coords: list[SSAVal] = []
        masks: list[SSAVal] = []
        for r, (elt, decl_d) in enumerate(zip(raw_elts, ptr.decl_dims)):
            c = self.emit_cast(
                self._expr_parallel(elt, par_extents, par_axes, par_coord_map, active_mask), "i64"
            )
            coords.append(c)
            dim_v = self._dim_as_i64(decl_d)
            masks.append(self.emit_compare(c, dim_v, "lt"))
        off = self.emit_binary(coords[0], strides[0], "mul") if rank > 1 else coords[0]
        for r in range(1, rank):
            term = coords[r] if r == rank - 1 else self.emit_binary(coords[r], strides[r], "mul")
            off = self.emit_binary(off, term, "add")
        msk = masks[0]
        for m in masks[1:]:
            msk = self.emit_binary(msk, m, "and")
        if active_mask is not None:
            msk = self.emit_binary(msk, active_mask, "and")
        if par_extents:
            off = self.emit_reshape(off, par_extents, par_axes)
            msk = self.emit_reshape(msk, par_extents, par_axes)
        return off, msk

    def _build_ptr_region_address(
        self, expr: ast.AST, expected_extents: tuple[int, ...] | None = None
    ) -> tuple[PtrRef, SSAVal, SSAVal, tuple[int, ...], tuple[int, ...]]:
        if isinstance(expr, ast.Name) and expr.id in self.ptrs:
            ptr = self.ptrs[expr.id]
            raw_elts: list[ast.AST] = [ast.Slice(lower=None, upper=None, step=None) for _ in ptr.decl_dims]
        elif isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name) and expr.value.id in self.ptrs:
            ptr = self.ptrs[expr.value.id]
            raw_elts = list(expr.slice.elts) if isinstance(expr.slice, ast.Tuple) else [expr.slice]
        else:
            raise ValueError(f"expected pointer-backed Tensor subscript region, got {ast.dump(expr)}")

        rank = len(ptr.decl_dims)
        if len(raw_elts) != rank:
            raise ValueError(f"tensor {ptr.param_name!r} has rank {rank}, got {len(raw_elts)} subscripts")

        strides: list[SSAVal] = [self.emit_const(1, "i64")] * rank
        for r in range(rank - 2, -1, -1):
            strides[r] = self.emit_binary(strides[r + 1], self._dim_as_i64(ptr.decl_dims[r + 1]), "mul")

        all_non_slice = all(not isinstance(e, ast.Slice) for e in raw_elts)
        shorthand_tile_offsets = (
            all_non_slice and expected_extents is not None and len(expected_extents) == rank
        )

        tile_shape: list[int] = []
        tile_axes: list[int] = []
        coords: list[SSAVal] = []
        masks: list[SSAVal] = []

        for r, (sub_item, decl_d) in enumerate(zip(raw_elts, ptr.decl_dims)):
            dim_i64 = self._dim_as_i64(decl_d)
            if shorthand_tile_offsets:
                assert expected_extents is not None
                ext = expected_extents[r]
                ax = self.fresh_axis()
                lo_i64 = self.emit_cast(self._expr(sub_item), "i64")
                iota_ssa = self.fresh_ssa("riota")
                self.emit(
                    f'{iota_ssa} = "tl_tile.iota"() <{{axis = {ax} : i64, end = {ext} : i64, start = 0 : i64}}> : () -> {mlir_tensor_type((ext,), "u32")}'
                )
                iota_i64 = self.emit_cast(SSAVal(iota_ssa, "u32", (ext,), (ax,)), "i64")
                coord = self.emit_binary(lo_i64, iota_i64, "add")
                msk = self.emit_compare(coord, dim_i64, "lt")
                tile_shape.append(ext)
                tile_axes.append(ax)
                coords.append(coord)
                masks.append(msk)
            elif isinstance(sub_item, ast.Slice):
                lo_i64 = (
                    self.emit_cast(self._expr(sub_item.lower), "i64")
                    if sub_item.lower is not None
                    else self.emit_const(0, "i64")
                )
                p_static = decl_d if isinstance(decl_d, int) else -1
                ext = self._infer_slice_extent(sub_item, expected_extents, len(tile_shape), p_static)
                ax = self.fresh_axis()
                iota_ssa = self.fresh_ssa("riota")
                self.emit(
                    f'{iota_ssa} = "tl_tile.iota"() <{{axis = {ax} : i64, end = {ext} : i64, start = 0 : i64}}> : () -> {mlir_tensor_type((ext,), "u32")}'
                )
                iota_i64 = self.emit_cast(SSAVal(iota_ssa, "u32", (ext,), (ax,)), "i64")
                coord = self.emit_binary(lo_i64, iota_i64, "add")
                msk = self.emit_compare(coord, dim_i64, "lt")
                tile_shape.append(ext)
                tile_axes.append(ax)
                coords.append(coord)
                masks.append(msk)
            else:
                coord = self.emit_cast(self._expr(sub_item), "i64")
                msk = self.emit_compare(coord, dim_i64, "lt")
                coords.append(coord)
                masks.append(msk)

        t_shape = tuple(tile_shape)
        t_axes = tuple(tile_axes)

        total_off = self.emit_binary(coords[0], strides[0], "mul", align_disjoint=False) if rank > 1 else coords[0]
        for r in range(1, rank):
            term = coords[r] if r == rank - 1 else self.emit_binary(coords[r], strides[r], "mul", align_disjoint=False)
            total_off = self.emit_binary(total_off, term, "add", align_disjoint=False)
        total_off = self.emit_reshape(total_off, t_shape, t_axes)

        total_msk = masks[0]
        for m in masks[1:]:
            total_msk = self.emit_binary(total_msk, m, "and", align_disjoint=False)
        total_msk = self.emit_reshape(total_msk, t_shape, t_axes)

        return ptr, total_off, total_msk, t_shape, t_axes

    def emit_ptr_region_load(
        self, expr: ast.AST, expected_extents: tuple[int, ...] | None = None
    ) -> tuple[SSAVal, SSAVal]:
        ptr, offs, msk, t_shape, t_axes = self._build_ptr_region_address(expr, expected_extents)
        if ptr.slot >= 0:
            self.actual_slot_reads.add(ptr.slot)
        z_scalar = self.emit_const(0.0 if is_float_dt(ptr.elem_dtype) else 0, ptr.elem_dtype)
        other = self.emit_fill_tile(z_scalar, t_shape, t_axes)
        out_ty = mlir_tensor_type(t_shape, ptr.elem_dtype)
        ssa = self.fresh_ssa("pld")
        self.emit(
            f'{ssa} = "tl_tile.ptr_load"({ptr.ssa_name}, {offs.name}, {msk.name}, {other.name}) <{{'
            f"axes = {format_i64_array(t_axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
            f"}}>: (index, {offs.mlir_type}, {msk.mlir_type}, {other.mlir_type}) -> {out_ty}"
        )
        return SSAVal(ssa, ptr.elem_dtype, t_shape, t_axes), msk

    def emit_ptr_region_store(self, val: SSAVal, expr: ast.AST) -> None:
        ptr, offs, msk, t_shape, t_axes = self._build_ptr_region_address(expr, expected_extents=val.shape)
        if ptr.slot >= 0:
            self.actual_slot_writes.add(ptr.slot)
        v_cast = self.emit_cast(val, ptr.elem_dtype)
        v_aligned = self.emit_reshape(v_cast, t_shape, t_axes)
        self.emit(
            f'"tl_tile.ptr_store"({ptr.ssa_name}, {offs.name}, {msk.name}, {v_aligned.name}) <{{'
            f"axes = {format_i64_array(t_axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
            f"}}>: (index, {offs.mlir_type}, {msk.mlir_type}, {v_aligned.mlir_type}) -> ()"
        )

    def _emit_atomic_call(
        self,
        cname: str,
        call: ast.Call,
        par_extents: tuple[int, ...],
        par_axes: tuple[int, ...],
        par_coord_map: dict[str, tuple[int, int]],
        active_mask: SSAVal | None,
    ) -> SSAVal:
        target = call.args[0]
        if not (isinstance(target, ast.Subscript) and isinstance(target.value, ast.Name) and target.value.id in self.ptrs):
            raise ValueError(f"{cname} requires an indexed pointer or atomic local buffer, got {ast.dump(target)}")
        ptr = self.ptrs[target.value.id]
        dt = ptr.elem_dtype
        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        ordering = str(self._eval_static(kw_map["memory_order"])) if "memory_order" in kw_map else "acq_rel"
        if ordering not in ("relaxed", "acquire", "release", "acq_rel", "seq_cst"):
            raise ValueError(f"unsupported atomic memory_order: {ordering!r}")

        off, msk = self._compute_ptr_scalar_or_parallel_offset(
            ptr, target.slice, par_extents, par_axes, par_coord_map, active_mask
        )

        raw_kind = cname.removeprefix("atomic_")
        if raw_kind == "add" and is_float_dt(dt):
            kind = "fadd"
        elif raw_kind in ("min", "max") and dt in _INT_BITS and _INT_BITS[dt][1] == "unsigned":
            kind = "u" + raw_kind
        else:
            kind = raw_kind

        z_sc = self.emit_const(0.0 if is_float_dt(dt) else 0, dt)
        if raw_kind == "load":
            val_op = z_sc
            cmp_op = z_sc
        elif raw_kind == "cas":
            cmp_op = self.emit_cast(
                self._expr_parallel(call.args[1], par_extents, par_axes, par_coord_map, active_mask), dt
            )
            val_op = self.emit_cast(
                self._expr_parallel(call.args[2], par_extents, par_axes, par_coord_map, active_mask), dt
            )
        else:
            val_op = self.emit_cast(
                self._expr_parallel(call.args[1], par_extents, par_axes, par_coord_map, active_mask), dt
            )
            cmp_op = z_sc

        val_op = self.emit_reshape(val_op, par_extents, par_axes)
        cmp_op = self.emit_reshape(cmp_op, par_extents, par_axes)
        out_ty = mlir_tensor_type(par_extents, dt)
        ssa = self.fresh_ssa("atm")
        if ptr.slot >= 0:
            if kind == "load":
                self.actual_slot_reads.add(ptr.slot)
            elif kind == "store":
                self.actual_slot_writes.add(ptr.slot)
            else:
                self.actual_slot_reads.add(ptr.slot)
                self.actual_slot_writes.add(ptr.slot)
        self.emit(
            f'{ssa} = "tl_tile.ptr_atomic"({ptr.ssa_name}, {off.name}, {msk.name}, {val_op.name}, {cmp_op.name}) <{{'
            f"axes = {format_i64_array(par_axes)}, "
            f"elem_dtype = {json.dumps(dt)}, "
            f"kind = {json.dumps(kind)}, "
            f"ordering = {json.dumps(ordering)}"
            f"}}>: (index, {off.mlir_type}, {msk.mlir_type}, {val_op.mlir_type}, {cmp_op.mlir_type}) -> {out_ty}"
        )
        return SSAVal(ssa, dt, par_extents, par_axes)

    # ------------------------------------------------------------------
    # Explicit `View` / `bind_view` / `slice` / `subview` / `field` / `admit` / `commit`
    # ------------------------------------------------------------------
    def _emit_bind_view(self, call: ast.Call) -> ViewRef:
        src = call.args[0]
        if not (isinstance(src, ast.Name) and src.id in self.ptrs):
            raise ValueError(f"T.view requires pointer storage, got {ast.dump(src)}")
        ptr = self.ptrs[src.id]
        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        sh_node = self._unwrap_static_ifexp(kw_map["shape"])
        sh_elts = sh_node.elts if isinstance(sh_node, (ast.Tuple, ast.List)) else [sh_node]
        ext_vals: list[SSAVal] = []
        enc_shape_list: list[int] = []
        decl_dims_list: list[Any] = []
        for e in sh_elts:
            idx_v = self._expr_index(e)
            ext_vals.append(idx_v)
            st = self._try_eval_static(e)
            if isinstance(st, int) and st > 0:
                enc_shape_list.append(st)
                decl_dims_list.append(st)
            else:
                self._local_shape_counter += 1
                ls_id = self._local_shape_counter
                ls_ssa = self.fresh_ssa("lsh")
                self.emit(
                    f'{ls_ssa} = "tl_tile.local_shape"({idx_v.name}) <{{id = {ls_id} : i64}}> : (index) -> index'
                )
                enc_shape_list.append(-ls_id)
                decl_dims_list.append(-ls_id)

        enc_shape = tuple(enc_shape_list)
        ax_node = self._unwrap_static_ifexp(kw_map["axes"]) if "axes" in kw_map else None
        ax_names = (
            tuple(str(self._eval_static(elt)) for elt in ax_node.elts)  # type: ignore[attr-defined]
            if ax_node is not None
            else tuple(f"axis{i}" for i in range(len(enc_shape)))
        )
        axes = tuple(self.axis_for_name(a) for a in ax_names)
        enc_raw = self._eval_static(kw_map["encoding"]) if "encoding" in kw_map else None
        elem_fam, enc_kind, layout_id, enc_params, schema = self._resolve_encoding_arg(
            enc_raw, ptr.elem_dtype, enc_shape, axes
        )

        stride_vals: list[SSAVal] = []
        st_node = self._unwrap_static_ifexp(kw_map["strides"]) if "strides" in kw_map else None
        if st_node is not None and not (isinstance(st_node, ast.Constant) and st_node.value is None):
            st_elts = st_node.elts if isinstance(st_node, (ast.Tuple, ast.List)) else [st_node]
            stride_vals = [self._expr_index(se) for se in st_elts]

        ptr_ty = f"!weft_kernel.pointer<{mlir_scalar_type(ptr.elem_dtype)}>"
        view_ty = format_weft_container_str(
            "view", elem_fam, enc_kind, layout_id, enc_params, enc_shape, axes
        )
        all_ops = ", ".join([ptr.ssa_name, *(v.name for v in ext_vals), *(s.name for s in stride_vals)])
        all_tys = ", ".join(["index"] * (1 + len(ext_vals) + len(stride_vals)))
        bv_ssa = self.fresh_ssa("bvw")
        self.emit(
            f'{bv_ssa} = "tl_tile.bind_view"({all_ops}) <{{'
            f"num_extents = {len(ext_vals)} : i64, "
            f"num_strides = {len(stride_vals)} : i64, "
            f"ptr_type = {json.dumps(ptr_ty)}, "
            f"view_type = {json.dumps(view_ty)}"
            f"}}>: ({all_tys}) -> index"
        )
        return ViewRef(
            bv_ssa,
            ptr.param_name,
            ptr.slot,
            elem_fam,
            enc_kind,
            layout_id,
            enc_params,
            enc_shape,
            tuple(decl_dims_list),
            axes,
            schema=schema,
            is_slice=False,
        )

    def _emit_field_on_view(self, vw: ViewRef, field_name: str) -> ViewRef:
        if vw.schema is None:
            raise ValueError(f"View {vw.param_name!r} has dense encoding and no record field {field_name!r}")
        fld = next((f for f in vw.schema.fields if f.name == field_name), None)
        if fld is None:
            raise AttributeError(f"Encoding {vw.schema.name!r} has no field {field_name!r}")
        dt = canon_dtype(fld.dtype)
        out_shape = vw.shape[:-1] + tuple(int(s) for s in fld.shape)
        out_axes = (
            vw.axes[:-1]
            + tuple(self.fresh_axis() for _ in fld.shape[:-1])
            + (vw.axes[-1:] if fld.shape else ())
        )
        in_ty = vw.weft_type_str
        out_ty = format_weft_container_str("slice", dt, "dense", f"dense.{dt}", (), out_shape, out_axes)
        f_ssa = self.fresh_ssa(f"fv_{field_name}_")
        self.emit(
            f'{f_ssa} = "tl_tile.field"({vw.ssa_name}) <{{'
            f"in_type = {json.dumps(in_ty)}, "
            f"name = {json.dumps(field_name)}, "
            f"out_type = {json.dumps(out_ty)}"
            f"}}>: (index) -> index"
        )
        return ViewRef(
            f_ssa,
            f"{vw.param_name}.{field_name}",
            vw.slot,
            dt,
            "dense",
            f"dense.{dt}",
            (),
            out_shape,
            out_shape,
            out_axes,
            schema=None,
            is_slice=True,
            field_record_elements=vw.schema.elements if fld.shape else None,
            origin_slots=vw.origin_slots,
        )

    def _materialize_slice_as_viewref(
        self, spec: SliceSpec, fallback_extents: tuple[int, ...] | None = None
    ) -> ViewRef:
        cur_handle = spec.view.ssa_name
        cur_is_slice = spec.view.is_slice
        cur_shape = spec.view.shape
        cur_axes = spec.view.axes

        # 1. If non-trivial selectors (index / domain / group_index), emit tl_tile.slice first
        if any(s != "all" for s in spec.selectors):
            in_vw_ty = format_weft_container_str(
                "slice" if cur_is_slice else "view",
                spec.view.elem_dtype,
                spec.view.encoding_kind,
                spec.view.layout_id,
                spec.view.encoding_params,
                cur_shape,
                cur_axes,
            )
            out_sl_ty = format_weft_container_str(
                "slice",
                spec.view.elem_dtype,
                spec.view.encoding_kind,
                spec.view.layout_id,
                spec.view.encoding_params,
                spec.slice_shape,
                spec.slice_axes,
            )
            sl_ssa = self.fresh_ssa("sl")
            ops = ", ".join([cur_handle, *(v.name for v in spec.index_operands)])
            tys = ", ".join(["index"] * (1 + len(spec.index_operands)))
            self.emit(
                f'{sl_ssa} = "tl_tile.slice"({ops}) <{{'
                f"index_types = {format_str_array(spec.index_types)}, "
                f"selectors = {format_str_array(spec.selectors)}, "
                f"slice_type = {json.dumps(out_sl_ty)}, "
                f"view_type = {json.dumps(in_vw_ty)}"
                f"}}>: ({tys}) -> index"
            )
            cur_handle = sl_ssa
            cur_is_slice = True
            cur_shape = spec.slice_shape
            cur_axes = spec.slice_axes

        # 2. If subview offsets / extents present, emit tl_tile.subview
        exts = (
            spec.subview_extents
            if spec.subview_extents is not None
            else (
                fallback_extents
                if fallback_extents is not None
                and len(fallback_extents) == len(cur_shape)
                and any(d < 0 for d in cur_shape)
                else None
            )
        )
        offs = spec.subview_offsets
        if exts is not None and (offs is not None or exts != cur_shape):
            raw_offs = offs if offs is not None else [0 for _ in exts]
            static_offs: list[int] = []
            static_exts: list[int] = [int(x) for x in exts]
            dyn_ops: list[str] = []
            for ax_i, (ro, cur_d) in enumerate(zip(raw_offs, cur_shape)):
                if isinstance(ro, int):
                    static_offs.append(ro)
                    if cur_d > 0 and 0 <= ro < cur_d and static_exts[ax_i] > cur_d - ro:
                        static_exts[ax_i] = cur_d - ro
                else:
                    static_offs.append(-1)
                    dyn_ops.append(ro.name)
                    if cur_d > 0 and static_exts[ax_i] > cur_d:
                        static_exts[ax_i] = cur_d
            if not (all(so == 0 for so in static_offs) and tuple(static_exts) == cur_shape):
                in_sl_ty = format_weft_container_str(
                    "slice" if cur_is_slice else "view",
                    spec.view.elem_dtype,
                    spec.view.encoding_kind,
                    spec.view.layout_id,
                    spec.view.encoding_params,
                    cur_shape,
                    cur_axes,
                )
                out_sub_ty = format_weft_container_str(
                    "slice",
                    spec.view.elem_dtype,
                    spec.view.encoding_kind,
                    spec.view.layout_id,
                    spec.view.encoding_params,
                    tuple(static_exts),
                    cur_axes,
                )
                sub_ssa = self.fresh_ssa("sub")
                s_ops = ", ".join([cur_handle, *dyn_ops])
                s_tys = ", ".join(["index"] * (1 + len(dyn_ops)))
                self.emit(
                    f'{sub_ssa} = "tl_tile.subview"({s_ops}) <{{'
                    f"in_slice_type = {json.dumps(in_sl_ty)}, "
                    f"out_slice_type = {json.dumps(out_sub_ty)}, "
                    f"static_extents = {format_i64_array(static_exts)}, "
                    f"static_offsets = {format_i64_array(static_offs)}"
                    f"}}>: ({s_tys}) -> index"
                )
                cur_handle = sub_ssa
                cur_is_slice = True
                cur_shape = tuple(static_exts)

        return ViewRef(
            cur_handle,
            spec.view.param_name,
            spec.view.slot,
            spec.view.elem_dtype,
            spec.view.encoding_kind,
            spec.view.layout_id,
            spec.view.encoding_params,
            cur_shape,
            cur_shape,
            cur_axes,
            schema=spec.view.schema,
            is_slice=cur_is_slice,
            field_record_elements=spec.view.field_record_elements,
            origin_slots=spec.view.origin_slots,
        )

    def _is_view_rooted(self, expr: ast.AST) -> bool:
        expr = self._unwrap_static_ifexp(expr)
        if isinstance(expr, ast.Name):
            return expr.id in self.views or expr.id in self.slice_bindings
        if isinstance(expr, ast.Subscript):
            return self._is_view_rooted(expr.value)
        if isinstance(expr, ast.Attribute):
            return self._is_view_rooted(expr.value)
        return False

    def _parse_view_region(
        self, expr: ast.AST, expected_extents: tuple[int, ...] | None = None
    ) -> SliceSpec:
        expr = self._unwrap_static_ifexp(expr)
        if isinstance(expr, ast.Name):
            if expr.id in self.slice_bindings:
                return self.slice_bindings[expr.id]
            if expr.id in self.views:
                vw = self.views[expr.id]
                return SliceSpec(vw, ["all"] * len(vw.shape), [], [], vw.shape, vw.axes)
            raise ValueError(f"unknown view or slice identifier: {expr.id!r}")

        if isinstance(expr, ast.Attribute):
            base_spec = self._parse_view_region(expr.value)
            mat_vw = self._materialize_slice_as_viewref(base_spec)
            fld_vw = self._emit_field_on_view(mat_vw, expr.attr)
            return SliceSpec(fld_vw, ["all"] * len(fld_vw.shape), [], [], fld_vw.shape, fld_vw.axes)

        if not isinstance(expr, ast.Subscript):
            raise ValueError(f"expected view/slice subscript region, got {ast.dump(expr)}")

        base = self._parse_view_region(expr.value)
        # If base already has non-all selectors or subviews and we're chaining subscripts (`weights[col, part][0, :]`),
        # materialize base into a clean Slice ViewRef first so rank & selectors stay 1-to-1!
        if any(s != "all" for s in base.selectors) or base.subview_extents is not None:
            mat_vw = self._materialize_slice_as_viewref(base)
            base = SliceSpec(mat_vw, ["all"] * len(mat_vw.shape), [], [], mat_vw.shape, mat_vw.axes)

        raw_elts = list(expr.slice.elts) if isinstance(expr.slice, ast.Tuple) else [expr.slice]
        if len(raw_elts) < len(base.slice_shape):
            raw_elts.extend(ast.Slice(lower=None, upper=None, step=None) for _ in range(len(base.slice_shape) - len(raw_elts)))
        if len(raw_elts) > len(base.slice_shape):
            raise IndexError(f"View selectors ({len(raw_elts)}) exceed logical rank ({len(base.slice_shape)})")

        # Check if any element is a range slice (`a:b`), which requires `subview` first before point/index selectors!
        has_range_slice = any(
            isinstance(e, ast.Slice) and (e.lower is not None or e.upper is not None) for e in raw_elts
        )
        if has_range_slice:
            sub_offs: list[SSAVal | int] = []
            sub_exts: list[int] = []
            rem_elts: list[ast.AST] = []
            for pos, (dim_sz, sub_e) in enumerate(zip(base.slice_shape, raw_elts)):
                if isinstance(sub_e, ast.Slice) and (sub_e.lower is not None or sub_e.upper is not None):
                    st_lo = self._try_eval_static(sub_e.lower) if sub_e.lower is not None else 0
                    lo_op: SSAVal | int = int(st_lo) if isinstance(st_lo, int) else self._expr_index(sub_e.lower)  # type: ignore[arg-type]
                    ext = self._infer_slice_extent(sub_e, expected_extents, pos, dim_sz)
                    sub_offs.append(lo_op)
                    sub_exts.append(ext)
                    rem_elts.append(ast.Slice(lower=None, upper=None, step=None))
                else:
                    sub_offs.append(0)
                    sub_exts.append(dim_sz)
                    rem_elts.append(sub_e)
            sub_spec = SliceSpec(
                view=base.view,
                selectors=["all"] * len(base.slice_shape),
                index_operands=[],
                index_types=[],
                slice_shape=base.slice_shape,
                slice_axes=base.slice_axes,
                subview_offsets=sub_offs,
                subview_extents=tuple(sub_exts),
            )
            if all(isinstance(re, ast.Slice) and re.lower is None and re.upper is None for re in rem_elts):
                return sub_spec
            mat_sub = self._materialize_slice_as_viewref(sub_spec)
            base = SliceSpec(mat_sub, ["all"] * len(mat_sub.shape), [], [], mat_sub.shape, mat_sub.axes)
            raw_elts = rem_elts

        selectors: list[str] = []
        idx_ops: list[SSAVal] = []
        idx_tys: list[str] = []
        out_shape: list[int] = []
        out_axes: list[int] = []

        for dim_sz, dim_ax, sub_e in zip(base.slice_shape, base.slice_axes, raw_elts):
            if isinstance(sub_e, ast.Slice) and sub_e.lower is None and sub_e.upper is None:
                selectors.append("all")
                out_shape.append(dim_sz)
                out_axes.append(dim_ax)
            elif isinstance(sub_e, ast.Name) and sub_e.id in self.domain_points:
                pt = self.domain_points[sub_e.id]
                if pt.domain.axis_id != dim_ax:
                    raise ValueError(
                        f"View domain selector {sub_e.id!r} (axis {pt.domain.axis_id}) does not match View axis {dim_ax}"
                    )
                frec = base.view.field_record_elements
                grouped = frec is not None and dim_ax == base.slice_axes[-1] and 0 < dim_sz < frec
                if grouped:
                    if pt.domain.partition * dim_sz != frec:
                        raise ValueError("compressed field projection requires one complete field group")
                    selectors.append("group_index")
                else:
                    selectors.append("domain")
                    out_shape.append(pt.domain.partition)
                    out_axes.append(dim_ax)
                idx_ops.append(SSAVal(pt.ssa_name, "index"))
                idx_tys.append(pt.domain.point_type_str)
            else:
                iv = self._expr_index(sub_e)
                selectors.append("index")
                idx_ops.append(iv)
                idx_tys.append("index")

        return SliceSpec(
            view=base.view,
            selectors=selectors,
            index_operands=idx_ops,
            index_types=idx_tys,
            slice_shape=tuple(out_shape),
            slice_axes=tuple(out_axes),
        )

    def _infer_slice_extent(
        self, sl: ast.Slice, expected: tuple[int, ...] | None, pos: int, parent_dim: int
    ) -> int:
        lo_st = self._try_eval_static(sl.lower) if sl.lower is not None else 0
        hi_st = self._try_eval_static(sl.upper) if sl.upper is not None else None
        if isinstance(lo_st, int) and isinstance(hi_st, int):
            return hi_st - lo_st
        if sl.lower is not None and sl.upper is not None:
            diff = self._algebraic_extent(sl.lower, sl.upper)
            if diff is not None:
                return diff
        if expected is not None and pos < len(expected):
            return expected[pos]
        if parent_dim > 0:
            return parent_dim
        raise ValueError(f"cannot infer constant tile extent for slice {ast.dump(sl)}")

    def _algebraic_extent(self, lo: ast.AST, hi: ast.AST) -> int | None:
        if isinstance(hi, ast.BinOp) and isinstance(hi.op, ast.Add):
            if ast.dump(hi.left) == ast.dump(lo):
                c = self._try_eval_static(hi.right)
                if isinstance(c, int) and c > 0:
                    return c
            if ast.dump(hi.right) == ast.dump(lo):
                c = self._try_eval_static(hi.left)
                if isinstance(c, int) and c > 0:
                    return c
        if (
            isinstance(lo, ast.BinOp)
            and isinstance(lo.op, ast.Mult)
            and isinstance(hi, ast.BinOp)
            and isinstance(hi.op, ast.Mult)
        ):
            c1 = self._try_eval_static(lo.right)
            c2 = self._try_eval_static(hi.right)
            if isinstance(c1, int) and c1 == c2 and isinstance(hi.left, ast.BinOp) and isinstance(hi.left.op, ast.Add):
                one = self._try_eval_static(hi.left.right)
                if one == 1 and ast.dump(hi.left.left) == ast.dump(lo.left):
                    return c1
        return None

    def emit_admit_dense(self, spec: SliceSpec, expected_extents: tuple[int, ...] | None = None) -> SSAVal:
        vw = self._materialize_slice_as_viewref(spec, expected_extents)
        if any(d < 0 for d in vw.shape):
            raise ValueError(f"admit on dynamic view {vw.param_name!r} requires static tile slice extents")
        self.actual_slot_reads.update(vw.origin_slots)
        dt = canon_dtype(vw.elem_dtype)
        out_ty = mlir_tensor_type(vw.shape, dt)
        ssa = self.fresh_ssa("adm")
        self.emit(
            f'{ssa} = "tl_tile.admit"({vw.ssa_name}) <{{'
            f"axes = {format_i64_array(vw.axes)}, slice_type = {json.dumps(vw.weft_type_str)}"
            f"}}>: (index) -> {out_ty}"
        )
        return SSAVal(ssa, dt, vw.shape, vw.axes)

    def emit_admit_record(self, spec: SliceSpec) -> RecordVar:
        vw = self._materialize_slice_as_viewref(spec)
        assert vw.schema is not None
        self.actual_slot_reads.update(vw.origin_slots)
        enc_str = format_weft_encoding_str(vw.elem_dtype, vw.encoding_kind, vw.layout_id, vw.encoding_params)
        out_ty = mlir_tensor_type(vw.shape, "u8")
        ssa = self.fresh_ssa("rec")
        self.emit(
            f'{ssa} = "tl_tile.admit"({vw.ssa_name}) <{{'
            f"axes = {format_i64_array(vw.axes)}, "
            f"elem_encoding = {json.dumps(enc_str)}, "
            f"slice_type = {json.dumps(vw.weft_type_str)}"
            f"}}>: (index) -> {out_ty}"
        )
        rval = SSAVal(ssa, "u8", vw.shape, vw.axes, elem_encoding=enc_str)
        return RecordVar("_anon_rec", rval, vw.schema, vw.encoding_kind, vw.layout_id, vw.encoding_params)

    def emit_field_on_record(self, rec: RecordVar, field_name: str) -> tuple[SSAVal, int | None]:
        fld = next((f for f in rec.schema.fields if f.name == field_name), None)
        if fld is None:
            raise AttributeError(f"Record {rec.schema.name!r} has no field {field_name!r}")
        dt = canon_dtype(fld.dtype)
        out_shape = rec.val.shape[:-1] + tuple(int(s) for s in fld.shape)
        out_axes = (
            rec.val.axes[:-1]
            + tuple(self.fresh_axis() for _ in fld.shape[:-1])
            + (rec.val.axes[-1:] if fld.shape else ())
        )
        in_ty_str = rec.val.weft_type_str
        out_ty_str = format_weft_value_str(dt, out_shape, out_axes)
        out_mlir = mlir_tensor_type(out_shape, dt)
        ssa = self.fresh_ssa(f"rf_{field_name}_")
        self.emit(
            f'{ssa} = "tl_tile.field"({rec.val.name}) <{{'
            f"in_type = {json.dumps(in_ty_str)}, "
            f"name = {json.dumps(field_name)}, "
            f"out_type = {json.dumps(out_ty_str)}"
            f"}}>: ({rec.val.mlir_type}) -> {out_mlir}"
        )
        frec = rec.schema.elements if fld.shape else None
        return SSAVal(ssa, dt, out_shape, out_axes), frec

    def emit_commit(self, val: SSAVal, spec: SliceSpec) -> None:
        vw = self._materialize_slice_as_viewref(spec, val.shape)
        self.actual_slot_writes.update(vw.origin_slots)
        dt = canon_dtype(vw.elem_dtype)
        v = self.emit_cast(val, dt)
        v = self.emit_reshape(v, vw.shape, vw.axes)
        self.emit(
            f'"tl_tile.commit"({v.name}, {vw.ssa_name}) <{{'
            f"slice_type = {json.dumps(vw.weft_type_str)}, val_axes = {format_i64_array(vw.axes)}"
            f"}}>: ({v.mlir_type}, index) -> ()"
        )

    # ------------------------------------------------------------------
    # Local Tile Helpers & Subscript Read/Update
    # ------------------------------------------------------------------
    def _default_axes_for_local(self, name: str, shape: tuple[int, ...]) -> tuple[int, ...]:
        if not shape:
            return ()
        axes: list[int] = []
        for idx, sz in enumerate(shape):
            neg_idx = idx - len(shape)
            if (name, neg_idx) in self.contraction_axis_hints:
                axes.append(self.contraction_axis_hints[(name, neg_idx)])
            elif len(shape) == 1 and self.active_domain.domain_id != 0 and sz == self.active_domain.partition:
                axes.append(self.active_domain.axis_id)
            else:
                axes.append(self.fresh_axis())
        return tuple(axes)

    def emit_empty_tile(self, dtype: str, shape: tuple[int, ...], axes: tuple[int, ...]) -> SSAVal:
        ext_ops = [self.emit_const(sz, "index") for sz in shape]
        ssa = self.fresh_ssa("emp")
        ops_str = ", ".join(op.name for op in ext_ops)
        tys_str = ", ".join("index" for _ in ext_ops)
        out_ty = mlir_tensor_type(shape, dtype)
        self.emit(
            f'{ssa} = "tl_tile.empty"({ops_str}) <{{axes = {format_i64_array(axes)}}}> : ({tys_str}) -> {out_ty}'
        )
        return SSAVal(ssa, dtype, shape, axes)

    def _ensure_local_initialized(self, loc: LocalVar) -> SSAVal:
        if loc.val is not None:
            return loc.val
        axes = loc.pinned_axes if loc.pinned_axes is not None else self._default_axes_for_local(loc.name, loc.shape)
        loc.pinned_axes = axes
        if not loc.shape:
            loc.val = self.emit_const(0.0 if is_float_dt(loc.dtype) else 0, loc.dtype)
        else:
            loc.val = self.emit_empty_tile(loc.dtype, loc.shape, axes)
        return loc.val

    def _check_mutable_local(self, loc: LocalVar) -> None:
        if loc.immutable:
            raise ValueError(f"staged buffer {loc.name!r} is an immutable snapshot")

    def _set_local_val(self, loc: LocalVar, val: SSAVal, validity_mask: SSAVal | None = None) -> None:
        self._check_mutable_local(loc)
        val = self.emit_cast(val, loc.dtype)
        if loc.pinned_axes is not None and val.shape == loc.shape:
            val = self.emit_reshape(val, loc.shape, loc.pinned_axes)
        elif loc.shape and not val.shape:
            axes = loc.pinned_axes or self._default_axes_for_local(loc.name, loc.shape)
            loc.pinned_axes = axes
            val = self.emit_fill_tile(val, loc.shape, axes, loc.residency)
        elif val.shape != loc.shape:
            axes = loc.pinned_axes or self._default_axes_for_local(loc.name, loc.shape)
            loc.pinned_axes = axes
            val = self.emit_reshape(val, loc.shape, axes)
        loc.val = val
        if validity_mask is not None and val.shape == validity_mask.shape:
            loc.validity_mask = self.emit_reshape(validity_mask, val.shape, val.axes)
        else:
            loc.validity_mask = None

    def _read_local_region(self, node: ast.AST) -> tuple[SSAVal, int | None]:
        node = self._unwrap_static_ifexp(node)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in self.records:
            return self.emit_field_on_record(self.records[node.value.id], node.attr)
        if isinstance(node, ast.Name) and node.id in self.locals:
            loc = self.locals[node.id]
            return self._ensure_local_initialized(loc), loc.field_record_elements
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.locals:
            loc = self.locals[node.value.id]
            val = self._ensure_local_initialized(loc)
            if isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 0:
                return val, loc.field_record_elements
            raw_subs = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
            if len(raw_subs) < len(val.shape):
                raw_subs.extend(ast.Slice(lower=None, upper=None, step=None) for _ in range(len(val.shape) - len(raw_subs)))
            selectors: list[str] = []
            idx_ops: list[SSAVal] = []
            idx_tys: list[str] = []
            out_shape: list[int] = []
            out_axes: list[int] = []
            for pos, (sz, ax, sub_e) in enumerate(zip(val.shape, val.axes, raw_subs)):
                if isinstance(sub_e, ast.Slice):
                    if sub_e.lower is None and sub_e.upper is None:
                        selectors.append("all")
                        out_shape.append(sz)
                        out_axes.append(ax)
                    else:
                        ext = self._infer_slice_extent(sub_e, None, pos, sz)
                        iota_ssa = self.fresh_ssa("liota")
                        self.emit(
                            f'{iota_ssa} = "tl_tile.iota"() <{{axis = {ax} : i64, end = {ext} : i64, start = 0 : i64}}> : () -> {mlir_tensor_type((ext,), "u32")}'
                        )
                        coord = SSAVal(iota_ssa, "u32", (ext,), (ax,))
                        if sub_e.lower is not None:
                            lo_u32 = self.emit_cast(self._expr(sub_e.lower), "u32")
                            coord = self.emit_binary(coord, lo_u32, "add")
                        selectors.append("gather")
                        idx_ops.append(coord)
                        idx_tys.append(coord.weft_type_str)
                        out_shape.append(ext)
                        out_axes.append(ax)
                else:
                    iv = self._expr_index(sub_e)
                    selectors.append("index")
                    idx_ops.append(iv)
                    idx_tys.append("index")
            if all(s == "all" for s in selectors):
                return val, loc.field_record_elements
            ssa = self.fresh_ssa("lext")
            ops = ", ".join([val.name, *(o.name for o in idx_ops)])
            tys = ", ".join([val.mlir_type, *(o.mlir_type for o in idx_ops)])
            out_ty = mlir_tensor_type(tuple(out_shape), val.dtype)
            self.emit(
                f'{ssa} = "tl_tile.extract"({ops}) <{{'
                f"in_axes = {format_i64_array(val.axes)}, "
                f"index_types = {format_str_array(idx_tys)}, "
                f"out_axes = {format_i64_array(tuple(out_axes))}, "
                f"selectors = {format_str_array(selectors)}"
                f"}}>: ({tys}) -> {out_ty}"
            )
            return SSAVal(ssa, val.dtype, tuple(out_shape), tuple(out_axes)), None
        raise ValueError(f"expected local tile or slice, got {ast.dump(node)}")

    def _write_local_element_or_slice(self, loc: LocalVar, sub_node: ast.AST, val: SSAVal) -> None:
        self._check_mutable_local(loc)
        if not loc.shape or (isinstance(sub_node, ast.Tuple) and len(sub_node.elts) == 0):
            self._set_local_val(loc, val)
            return
        if loc.shape == (1,):
            raw_s = list(sub_node.elts) if isinstance(sub_node, ast.Tuple) else [sub_node]
            if len(raw_s) == 1 and self._try_eval_static(raw_s[0]) == 0 and not val.shape:
                self._set_local_val(loc, val)
                return
        orig = self._ensure_local_initialized(loc)
        raw_subs = list(sub_node.elts) if isinstance(sub_node, ast.Tuple) else [sub_node]
        idx_ops: list[SSAVal] = []
        idx_tys: list[str] = []
        sels: list[str] = []
        for s in raw_subs:
            iv = self._expr_index(s)
            idx_ops.append(iv)
            idx_tys.append("index")
            sels.append("index")
        v_cast = self.emit_cast(val, loc.dtype)
        if v_cast.shape:
            v_cast = self.emit_reshape(v_cast, (), ())
        ssa = self.fresh_ssa("upd")
        ops = ", ".join([orig.name, v_cast.name, *(i.name for i in idx_ops)])
        tys = ", ".join([orig.mlir_type, v_cast.mlir_type, *("index" for _ in idx_ops)])
        self.emit(
            f'{ssa} = "tl_tile.update"({ops}) <{{'
            f"index_types = {format_str_array(idx_tys)}, "
            f"orig_axes = {format_i64_array(orig.axes)}, "
            f"selectors = {format_str_array(sels)}, "
            f"val_axes = array<i64>"
            f"}}>: ({tys}) -> {orig.mlir_type}"
        )
        loc.val = SSAVal(ssa, loc.dtype, orig.shape, orig.axes)

    # ------------------------------------------------------------------
    # Statement & Control Flow Import
    # ------------------------------------------------------------------
    def _import_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, (ast.Pass, ast.AnnAssign)):
            if isinstance(stmt, ast.AnnAssign) and stmt.value is not None and isinstance(stmt.target, ast.Name):
                self._import_assign_name(stmt.target.id, stmt.value)
            return
        if isinstance(stmt, ast.Expr):
            if isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
                return
            self._import_call_stmt(stmt.value)
            return
        if isinstance(stmt, ast.Return):
            self._import_helper_return(stmt)
            return
        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise ValueError("multiple assignment targets not supported in @T.prim_func")
            tgt = stmt.targets[0]
            if isinstance(tgt, ast.Name):
                self._import_assign_name(tgt.id, stmt.value)
                return
            if isinstance(tgt, (ast.Tuple, ast.List)):
                self._import_tuple_assign(tgt, stmt.value)
                return
            if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                bname = tgt.value.id
                if bname in self.locals:
                    loc = self.locals[bname]
                    v = self._expr(stmt.value)
                    self._write_local_element_or_slice(loc, tgt.slice, v)
                    return
                if bname in self.ptrs:
                    ptr = self.ptrs[bname]
                    if ptr.slot >= 0:
                        self.actual_slot_writes.add(ptr.slot)
                    off, msk = self._compute_ptr_scalar_or_parallel_offset(ptr, tgt.slice, (), (), {}, None)
                    v = self.emit_cast(self._expr(stmt.value), ptr.elem_dtype)
                    if v.shape:
                        v = self.emit_reshape(v, (), ())
                    self.emit(
                        f'"tl_tile.ptr_store"({ptr.ssa_name}, {off.name}, {msk.name}, {v.name}) <{{'
                        f"axes = array<i64>, elem_dtype = {json.dumps(ptr.elem_dtype)}"
                        f"}}>: (index, {off.mlir_type}, {msk.mlir_type}, {v.mlir_type}) -> ()"
                    )
                    return
            raise ValueError(f"unsupported assignment outside T.Parallel: {ast.dump(stmt)}")
        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id in self.locals:
                loc = self.locals[stmt.target.id]
                cur = self._ensure_local_initialized(loc)
                rhs = self._expr(stmt.value)
                self._set_local_val(loc, self.emit_binary(cur, rhs, self._binop_kind(stmt.op)))
                return
            if isinstance(stmt.target, ast.Name) and stmt.target.id in self.scalars:
                cur = self.scalars[stmt.target.id]
                rhs = self._expr(stmt.value)
                self.scalars[stmt.target.id] = self.emit_binary(cur, rhs, self._binop_kind(stmt.op))
                return
            if isinstance(stmt.target, ast.Subscript) and isinstance(stmt.target.value, ast.Name):
                bname = stmt.target.value.id
                if bname in self.locals:
                    loc = self.locals[bname]
                    prev_elem = self._expr(stmt.target)
                    rhs = self._expr(stmt.value)
                    upd = self.emit_binary(prev_elem, rhs, self._binop_kind(stmt.op))
                    self._write_local_element_or_slice(loc, stmt.target.slice, upd)
                    return
            raise ValueError(f"unsupported augmented assignment outside T.Parallel: {ast.dump(stmt)}")
        if isinstance(stmt, ast.For):
            self._import_for(stmt)
            return
        if isinstance(stmt, ast.With):
            self._import_with(stmt)
            return
        if isinstance(stmt, ast.If):
            self._import_if(stmt)
            return
        if isinstance(stmt, ast.Assert):
            return
        raise ValueError(f"unsupported statement in @T.prim_func: {ast.dump(stmt)}")

    def _import_tuple_assign(self, tgt: ast.Tuple | ast.List, value: ast.AST) -> None:
        if isinstance(value, (ast.Tuple, ast.List)) and len(tgt.elts) == len(value.elts):
            for t_elt, v_elt in zip(tgt.elts, value.elts):
                if isinstance(t_elt, ast.Name):
                    self._import_assign_name(t_elt.id, v_elt)
                else:
                    raise ValueError(f"unsupported tuple unpack target: {ast.dump(t_elt)}")
            return
        if isinstance(value, ast.Call):
            cname = _t_call_name(value)
            if cname in ("dynamic", "Symbolic", "const"):
                return
            if cname in self.macros:
                results = self._invoke_macro_for_values(self.macros[cname], value.args, value.keywords)
                if len(results) != len(tgt.elts):
                    raise ValueError(f"macro {cname!r} returned {len(results)} values, expected {len(tgt.elts)}")
                for t_elt, r_item in zip(tgt.elts, results):
                    if not isinstance(t_elt, ast.Name):
                        raise ValueError("macro tuple return targets must be variable names")
                    self._bind_macro_return_item(t_elt.id, r_item)
                return
        raise ValueError(f"unsupported tuple assignment: {ast.dump(tgt)} = {ast.dump(value)}")

    def _import_assign_name(self, name: str, value: ast.AST) -> None:
        if name in self.locals and self.locals[name].immutable:
            raise ValueError(f"staged value {name!r} is an immutable snapshot and cannot be rebound")
        if name in self.records and self.records[name].immutable:
            raise ValueError(f"staged record {name!r} is an immutable snapshot and cannot be rebound")

        value = self._unwrap_static_ifexp(value)
        cname = _t_call_name(value)
        if cname in ("dynamic", "Symbolic", "const"):
            return
        if cname == "view":
            assert isinstance(value, ast.Call)
            src = value.args[0]
            is_abi = any(
                kw.arg == "abi" and isinstance(kw.value, ast.Constant) and bool(kw.value.value)
                for kw in value.keywords
            )
            if is_abi and isinstance(src, ast.Name) and src.id in self.views:
                self.views[name] = self.views[src.id]
                return
            if isinstance(src, ast.Name) and src.id in self.ptrs:
                self.views[name] = self._emit_bind_view(value)
                return
            if isinstance(src, ast.Name) and src.id in self.views and src.id not in self.abi_view_params:
                self.views[name] = self.views[src.id]
                return
            raise ValueError(f"T.view requires pointer storage or entry ABI buffer, got {ast.dump(value)}")

        if cname in ("alloc_shared", "alloc_fragment", "alloc_local", "alloc_tile"):
            assert isinstance(value, ast.Call)
            raw_sh = self._eval_static(value.args[0])
            shape = (int(raw_sh),) if isinstance(raw_sh, int) else tuple(int(d) for d in raw_sh)
            dt = canon_dtype(self._eval_static(value.args[1]) if len(value.args) >= 2 else "float32")
            if name in self.atomic_local_names:
                elems = max(1, math.prod(shape))
                item_bits = _INT_BITS[dt][0] if dt in _INT_BITS else (64 if dt == "f64" else (16 if dt in ("f16", "bf16") else 32))
                align = max(4, (item_bits + 7) // 8)
                la_ssa = self.fresh_ssa(f"lalloc_{name}_")
                self.emit(
                    f'{la_ssa} = "tl_tile.local_alloc"() <{{alignment = {align} : i64, elem_dtype = {json.dumps(dt)}, elements = {elems} : i64}}> : () -> index'
                )
                self.ptrs[name] = PtrRef(la_ssa, name, -1, dt, shape, is_local_alloc=True)
                return
            res = "shared" if cname == "alloc_shared" else "local"
            self.locals[name] = LocalVar(name, dt, shape, res)
            return

        if cname == "state":
            assert isinstance(value, ast.Call)
            raw_sh = self._eval_static(value.args[0])
            shape = (int(raw_sh),) if isinstance(raw_sh, int) else tuple(int(d) for d in raw_sh)
            dt = canon_dtype(self._eval_static(value.args[1]) if len(value.args) >= 2 else "float32")
            init_node = next((kw.value for kw in value.keywords if kw.arg == "init"), None)
            if init_node is not None and self._is_local_ref(init_node):
                init_val, _ = self._read_local_region(init_node)
                init_val = self.emit_cast(init_val, dt)
                axes = init_val.axes if init_val.shape == shape else self._default_axes_for_local(name, shape)
                tile_val = self.emit_reshape(init_val, shape, axes)
            else:
                init_val = self._expr(init_node) if init_node is not None else self.emit_const(0.0 if is_float_dt(dt) else 0, dt)
                init_val = self.emit_cast(init_val, dt)
                axes = self._default_axes_for_local(name, shape)
                tile_val = self.emit_fill_tile(init_val, shape, axes, "local", force_new=True)
            self.locals[name] = LocalVar(name, dt, shape, "local", val=tile_val, pinned_axes=axes, is_state=True)
            return

        if cname == "stage":
            assert isinstance(value, ast.Call)
            arg0 = value.args[0]
            if isinstance(arg0, ast.Name) and arg0.id in self.records:
                rec = self.records[arg0.id]
                mat_v = self.emit_materialize(rec.val)
                self.records[name] = RecordVar(
                    name, mat_v, rec.schema, rec.encoding_kind, rec.layout_id, rec.encoding_params, immutable=True
                )
                return
            if isinstance(arg0, ast.Call) and _t_call_name(arg0) == "load":
                tmp_name = f"__stg_src_{self._ssa_counter}"
                self._import_assign_name(tmp_name, arg0)
                if tmp_name in self.records:
                    rec = self.records.pop(tmp_name)
                    mat_v = self.emit_materialize(rec.val)
                    self.records[name] = RecordVar(
                        name, mat_v, rec.schema, rec.encoding_kind, rec.layout_id, rec.encoding_params, immutable=True
                    )
                    return
                loc = self.locals.pop(tmp_name)
                mat_v = self.emit_materialize(self._ensure_local_initialized(loc))
                self.locals[name] = LocalVar(
                    name,
                    mat_v.dtype,
                    mat_v.shape,
                    "local",
                    val=mat_v,
                    pinned_axes=mat_v.axes,
                    validity_mask=loc.validity_mask,
                    immutable=True,
                    field_record_elements=loc.field_record_elements,
                )
                return
            if self._is_local_ref(arg0):
                v, frec = self._read_local_region(arg0)
                mat_v = self.emit_materialize(v)
                self.locals[name] = LocalVar(
                    name, mat_v.dtype, mat_v.shape, "local", val=mat_v, pinned_axes=mat_v.axes, immutable=True, field_record_elements=frec
                )
                return
            v = self._expr(arg0)
            mat_v = self.emit_materialize(v)
            self.locals[name] = LocalVar(name, mat_v.dtype, mat_v.shape, "local", val=mat_v, pinned_axes=mat_v.axes, immutable=True)
            return

        if cname == "alloc_var":
            assert isinstance(value, ast.Call)
            dt = canon_dtype(self._eval_static(value.args[0]))
            init_node = next((kw.value for kw in value.keywords if kw.arg == "init"), None)
            init_val = self._expr(init_node) if init_node is not None else self.emit_const(0.0 if is_float_dt(dt) else 0, dt)
            init_val = self.emit_cast(init_val, dt)
            if init_val.shape:
                init_val = self.emit_reshape(init_val, (), ())
            self.locals[name] = LocalVar(name, dt, (), "local", val=init_val, pinned_axes=())
            return

        if cname == "load":
            assert isinstance(value, ast.Call)
            self._import_load_into_name(name, value)
            return

        if cname in ("sum_pairs", "fold2"):
            assert isinstance(value, ast.Call)
            src_v, _ = self._read_local_region(value.args[0])
            if not src_v.shape or src_v.shape[-1] % 2 != 0:
                raise ValueError("sum_pairs/fold2 requires an even nonempty final dimension")
            out_sh = (*src_v.shape[:-1], src_v.shape[-1] // 2)
            out_ty = mlir_tensor_type(out_sh, "i32")
            ssa = self.fresh_ssa("fld2")
            self.emit(
                f'{ssa} = "tl_tile.fold2"({src_v.name}) <{{axes = {format_i64_array(src_v.axes)}}}> : ({src_v.mlir_type}) -> {out_ty}'
            )
            fv = SSAVal(ssa, "i32", out_sh, src_v.axes)
            self.locals[name] = LocalVar(name, "i32", out_sh, "local", val=fv, pinned_axes=src_v.axes)
            return

        if cname == "reshape":
            assert isinstance(value, ast.Call)
            src_arg = value.args[0]
            raw_sh = self._eval_static(value.args[1])
            new_shape = (int(raw_sh),) if isinstance(raw_sh, int) else tuple(int(d) for d in raw_sh)
            kw_map = {kw.arg: kw.value for kw in value.keywords if kw.arg}
            if isinstance(src_arg, ast.Name) and src_arg.id in self.records:
                rec = self.records[src_arg.id]
                ax_names = tuple(str(self._eval_static(e)) for e in kw_map["axes"].elts)  # type: ignore[attr-defined]
                new_axes = tuple(self.axis_for_name(a) for a in ax_names)
                r_val = self.emit_reshape(rec.val, new_shape, new_axes, order=rec.val.axes)
                self.records[name] = RecordVar(
                    name, r_val, rec.schema, rec.encoding_kind, rec.layout_id, rec.encoding_params, rec.immutable
                )
                return
            v, _ = self._read_local_region(src_arg)
            new_axes = tuple(self.fresh_axis() for _ in new_shape)
            r_val = self.emit_reshape(v, new_shape, new_axes, order=v.axes)
            self.locals[name] = LocalVar(name, v.dtype, new_shape, "local", val=r_val, pinned_axes=new_axes)
            return

        # Record field access (`q = weight.q`)
        if isinstance(value, ast.Attribute) and isinstance(value.value, ast.Name) and value.value.id in self.records:
            rec = self.records[value.value.id]
            f_val, frec = self.emit_field_on_record(rec, value.attr)
            self.locals[name] = LocalVar(
                name, f_val.dtype, f_val.shape, "local", val=f_val, pinned_axes=f_val.axes, field_record_elements=frec
            )
            return

        # View field or slice binding (`grid = grid_table.values` or `sub = xv[part]`)
        if isinstance(value, (ast.Subscript, ast.Attribute)) and self._is_view_rooted(value):
            spec = self._parse_view_region(value)
            self.views.pop(name, None)
            self.records.pop(name, None)
            self.slice_bindings[name] = spec
            return

        # Alias to existing view (`grid = Grid`)
        if isinstance(value, ast.Name):
            if value.id in self.slice_bindings:
                self.views.pop(name, None)
                self.records.pop(name, None)
                self.slice_bindings[name] = self.slice_bindings[value.id]
                return
            if value.id in self.views:
                self.slice_bindings.pop(name, None)
                self.records.pop(name, None)
                self.views[name] = self.views[value.id]
                return
            if value.id in self.ptrs:
                self.ptrs[name] = self.ptrs[value.id]
                return
            if value.id in self.records:
                self.views.pop(name, None)
                self.slice_bindings.pop(name, None)
                self.records[name] = self.records[value.id]
                return

        if isinstance(value, ast.Call) and _t_call_name(value) in self.macros:
            mname = _t_call_name(value)
            assert mname is not None
            results = self._invoke_macro_for_values(self.macros[mname], value.args, value.keywords)
            if len(results) != 1:
                raise ValueError(f"macro {mname!r} returned {len(results)} values, expected 1")
            self._bind_macro_return_item(name, results[0])
            return

        if name not in self.locals:
            st = self._try_eval_static_sentinel(value)
            if st is not self._NOT_STATIC and isinstance(st, (type(None), bool, int, float, str)):
                self.static_env[name] = st
                return

        v = self._expr(value)
        if name in self.locals:
            self._set_local_val(self.locals[name], v)
        elif v.shape:
            self.locals[name] = LocalVar(name, v.dtype, v.shape, "local", val=v, pinned_axes=v.axes)
        else:
            self.scalars[name] = v

    def _import_load_into_name(self, name: str, call: ast.Call) -> None:
        src = self._unwrap_static_ifexp(call.args[0])
        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        at_node = kw_map.get("at")
        bounds_node = kw_map.get("bounds")
        axis_node = kw_map.get("axis")

        if isinstance(src, ast.Name) and src.id in self.records:
            if at_node is not None or bounds_node is not None:
                raise ValueError("select the saved record's logical coordinates before loading its fields")
            self.records[name] = self.records[src.id]
            return

        # 1. DomainPoint projection of local Value (`T.load(codes, at=sub, axis=...)`)
        if at_node is not None and isinstance(at_node, ast.Name) and at_node.id in self.domain_points:
            pt = self.domain_points[at_node.id]
            v, frec = self._read_local_region(src)
            ax_pos = int(self._eval_static(axis_node)) if axis_node is not None else -1
            ax_pos = ax_pos % len(v.shape)
            if v.axes[ax_pos] != pt.domain.axis_id:
                raise ValueError("Level projection requires the Value's existing logical axis")
            out_sh = list(v.shape)
            out_ax = list(v.axes)
            grouped = frec is not None and out_sh[ax_pos] < frec
            if grouped:
                if pt.domain.partition * out_sh[ax_pos] != frec:
                    raise ValueError("field projection must select complete declared field groups")
                del out_sh[ax_pos]
                del out_ax[ax_pos]
                sel_kind = "group_index"
            else:
                out_sh[ax_pos] = pt.domain.partition
                sel_kind = "domain"
            sels = [sel_kind if i == ax_pos else "all" for i in range(len(v.shape))]
            ssa = self.fresh_ssa("dproj")
            out_ty = mlir_tensor_type(tuple(out_sh), v.dtype)
            self.emit(
                f'{ssa} = "tl_tile.extract"({v.name}, {pt.ssa_name}) <{{'
                f"in_axes = {format_i64_array(v.axes)}, "
                f"index_types = {format_str_array([pt.domain.point_type_str])}, "
                f"out_axes = {format_i64_array(tuple(out_ax))}, "
                f"selectors = {format_str_array(sels)}"
                f"}}>: ({v.mlir_type}, index) -> {out_ty}"
            )
            res = SSAVal(ssa, v.dtype, tuple(out_sh), tuple(out_ax))
            self.locals[name] = LocalVar(name, v.dtype, tuple(out_sh), "local", val=res, pinned_axes=tuple(out_ax))
            return

        # 2. Indexed table lookup (`T.load(table, at=idx, bounds="in_bounds")`)
        if at_node is not None:
            b_str = str(self._eval_static(bounds_node)) if bounds_node is not None else ""
            if b_str != "in_bounds":
                raise ValueError("indexed loads require bounds='in_bounds'")
            idx_val = self._read_local_region(at_node)[0] if self._is_local_ref(at_node) else self._expr(at_node)
            if self._is_ptr_rooted(src):
                ptr = self.ptrs[src.id] if isinstance(src, ast.Name) else self.ptrs[src.value.id]  # type: ignore[attr-defined]
                if ptr.slot >= 0:
                    self.actual_slot_reads.add(ptr.slot)
                idx_i64 = self.emit_cast(idx_val, "i64")
                t_msk = self.emit_fill_tile(self.emit_const(True, "i1"), idx_i64.shape, idx_i64.axes)
                z_sc = self.emit_const(0.0 if is_float_dt(ptr.elem_dtype) else 0, ptr.elem_dtype)
                other = self.emit_fill_tile(z_sc, idx_i64.shape, idx_i64.axes)
                out_ty = mlir_tensor_type(idx_i64.shape, ptr.elem_dtype)
                ssa = self.fresh_ssa("lkp_p")
                self.emit(
                    f'{ssa} = "tl_tile.ptr_load"({ptr.ssa_name}, {idx_i64.name}, {t_msk.name}, {other.name}) <{{'
                    f"axes = {format_i64_array(idx_i64.axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
                    f"}}>: (index, {idx_i64.mlir_type}, {t_msk.mlir_type}, {other.mlir_type}) -> {out_ty}"
                )
                rv = SSAVal(ssa, ptr.elem_dtype, idx_i64.shape, idx_i64.axes)
                self.locals[name] = LocalVar(name, rv.dtype, rv.shape, "local", val=rv, pinned_axes=rv.axes)
                return
            if self._is_view_rooted(src):
                tbl_val = self.emit_admit_dense(self._parse_view_region(src))
            else:
                tbl_val, _ = self._read_local_region(src)
            out_ty = mlir_tensor_type(idx_val.shape, tbl_val.dtype)
            ssa = self.fresh_ssa("lkp")
            self.emit(
                f'{ssa} = "tl_tile.lookup"({tbl_val.name}, {idx_val.name}) <{{'
                f"bounds = {json.dumps(b_str)}, "
                f"idx_axes = {format_i64_array(idx_val.axes)}, "
                f"table_axes = {format_i64_array(tbl_val.axes)}"
                f"}}>: ({tbl_val.mlir_type}, {idx_val.mlir_type}) -> {out_ty}"
            )
            rv = SSAVal(ssa, tbl_val.dtype, idx_val.shape, idx_val.axes)
            self.locals[name] = LocalVar(name, rv.dtype, rv.shape, "local", val=rv, pinned_axes=rv.axes)
            return

        # 3. Direct load from local, pointer, or view
        if self._is_local_ref(src):
            v, frec = self._read_local_region(src)
            self.locals[name] = LocalVar(
                name, v.dtype, v.shape, "local", val=v, pinned_axes=v.axes, field_record_elements=frec
            )
            return
        if self._is_ptr_rooted(src):
            v, msk = self.emit_ptr_region_load(src)
            self.locals[name] = LocalVar(name, v.dtype, v.shape, "local", val=v, pinned_axes=v.axes, validity_mask=msk)
            return
        spec = self._parse_view_region(src)
        if spec.view.schema is not None and spec.view.encoding_kind != "dense":
            rec = self.emit_admit_record(spec)
            rec.name = name
            self.records[name] = rec
        else:
            v = self.emit_admit_dense(spec)
            self.locals[name] = LocalVar(
                name,
                v.dtype,
                v.shape,
                "local",
                val=v,
                pinned_axes=v.axes,
                field_record_elements=spec.view.field_record_elements,
            )

    def _import_call_stmt(self, expr: ast.AST) -> None:
        if not isinstance(expr, ast.Call):
            return
        cname = _t_call_name(expr)
        if cname == "func_attr":
            return
        if cname in _ATOMIC_CALLS:
            self._emit_atomic_call(cname, expr, (), (), {}, None)
            return
        if cname == "clear":
            loc = self._lookup_local(expr.args[0])
            self._check_mutable_local(loc)
            z = self.emit_const(0.0 if is_float_dt(loc.dtype) else 0, loc.dtype)
            axes = loc.pinned_axes or self._default_axes_for_local(loc.name, loc.shape)
            loc.pinned_axes = axes
            loc.val = self.emit_fill_tile(z, loc.shape, axes, loc.residency)
            loc.validity_mask = None
            return
        if cname == "fill":
            loc = self._lookup_local(expr.args[0])
            self._check_mutable_local(loc)
            v = self.emit_cast(self._expr(expr.args[1]), loc.dtype)
            axes = loc.pinned_axes or self._default_axes_for_local(loc.name, loc.shape)
            loc.pinned_axes = axes
            loc.val = self.emit_fill_tile(v, loc.shape, axes, loc.residency)
            loc.validity_mask = None
            return
        if cname == "copy":
            src, dst = self._unwrap_static_ifexp(expr.args[0]), self._unwrap_static_ifexp(expr.args[1])
            if isinstance(src, ast.Call):
                s_val = self._expr(src)
                if self._is_local_ref(dst):
                    d_loc = self._lookup_local(dst)
                    self._check_mutable_local(d_loc)
                    self._set_local_val(d_loc, s_val)
                elif self._is_ptr_rooted(dst):
                    self.emit_ptr_region_store(s_val, dst)
                else:
                    spec = self._parse_view_region(dst, expected_extents=s_val.shape)
                    self.emit_commit(s_val, spec)
                return
            src_is_local = self._is_local_ref(src)
            dst_is_local = self._is_local_ref(dst)
            if not src_is_local and dst_is_local:
                loc = self._lookup_local(dst)
                self._check_mutable_local(loc)
                if self._is_ptr_rooted(src):
                    loaded, msk = self.emit_ptr_region_load(src, expected_extents=loc.shape)
                    self._set_local_val(loc, loaded, validity_mask=msk)
                else:
                    spec = self._parse_view_region(src, expected_extents=loc.shape)
                    loaded = self.emit_admit_dense(spec, expected_extents=loc.shape)
                    self._set_local_val(loc, loaded)
                return
            if src_is_local and not dst_is_local:
                val, _ = self._read_local_region(src)
                if self._is_ptr_rooted(dst):
                    self.emit_ptr_region_store(val, dst)
                else:
                    spec = self._parse_view_region(dst, expected_extents=val.shape)
                    self.emit_commit(val, spec)
                return
            if src_is_local and dst_is_local:
                s_val, _ = self._read_local_region(src)
                d_loc = self._lookup_local(dst)
                self._set_local_val(d_loc, s_val)
                return
            if self._is_ptr_rooted(src):
                v, _ = self.emit_ptr_region_load(src)
            else:
                v = self.emit_admit_dense(self._parse_view_region(src))
            if self._is_ptr_rooted(dst):
                self.emit_ptr_region_store(v, dst)
            else:
                self.emit_commit(v, self._parse_view_region(dst, expected_extents=v.shape))
            return
        if cname == "gemm":
            self._import_gemm(expr)
            return
        if cname in ("reduce_dot", "dot_scaled"):
            self._import_reduce_dot(expr)
            return
        if cname == "mac_groups":
            self._import_mac_groups(expr)
            return
        if cname in ("cumsum", "cummax", "scan"):
            self._import_scan(cname, expr)
            return
        if cname in ("reduce", "reduce_sum", "reduce_max", "reduce_min", "reduce_abssum", "reduce_absmax"):
            self._import_reduce(cname, expr)
            return
        if cname in self.macros:
            self._invoke_macro_stmt(self.macros[cname], expr.args, expr.keywords)
            return
        raise ValueError(f"unsupported statement call in @T.prim_func: {ast.dump(expr)}")

    def _is_local_ref(self, node: ast.AST) -> bool:
        node = self._unwrap_static_ifexp(node)
        if isinstance(node, ast.Name):
            return node.id in self.locals
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return node.value.id in self.locals
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            return node.value.id in self.records
        return False

    def _lookup_local(self, node: ast.AST) -> LocalVar:
        node = self._unwrap_static_ifexp(node)
        if isinstance(node, ast.Name) and node.id in self.locals:
            return self.locals[node.id]
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.locals:
            return self.locals[node.value.id]
        raise ValueError(f"expected local tile/var buffer, got {ast.dump(node)}")

    # ------------------------------------------------------------------
    # Contractions (`gemm`, `reduce_dot`/`dot_scaled`, `mac_groups`)
    # ------------------------------------------------------------------
    def _import_gemm(self, call: ast.Call) -> None:
        a_val, _ = self._read_local_region(call.args[0])
        b_val, _ = self._read_local_region(call.args[1])
        c_loc = self._lookup_local(call.args[2])
        self._check_mutable_local(c_loc)

        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        trans_a = bool(self._eval_static(call.args[3])) if len(call.args) >= 4 else bool(self._eval_static(kw_map["transpose_A"])) if "transpose_A" in kw_map else False
        trans_b = bool(self._eval_static(call.args[4])) if len(call.args) >= 5 else bool(self._eval_static(kw_map["transpose_B"])) if "transpose_B" in kw_map else False
        clear_acc = bool(self._eval_static(call.args[6])) if len(call.args) >= 7 else bool(self._eval_static(kw_map["clear_accum"])) if "clear_accum" in kw_map else False
        engine = str(self._eval_static(kw_map["engine"])) if "engine" in kw_map else "auto"

        if len(a_val.shape) != 2 or len(b_val.shape) != 2 or len(c_loc.shape) != 2:
            raise ValueError("T.gemm requires rank-2 local tile operands")

        if c_loc.pinned_axes is not None and len(c_loc.pinned_axes) == 2:
            row_ax, col_ax = c_loc.pinned_axes
        else:
            row_ax = a_val.axes[1 if trans_a else 0]
            col_ax = b_val.axes[0 if trans_b else 1]
            if row_ax == col_ax:
                col_ax = self.fresh_axis()
            c_loc.pinned_axes = (row_ax, col_ax)
        red_ax = self.fresh_axis()

        lhs_axes = (red_ax, row_ax) if trans_a else (row_ax, red_ax)
        rhs_axes = (col_ax, red_ax) if trans_b else (red_ax, col_ax)
        out_axes = (row_ax, col_ax)

        a_aligned = self.emit_reshape(a_val, a_val.shape, lhs_axes)
        b_aligned = self.emit_reshape(b_val, b_val.shape, rhs_axes)

        acc_dt = c_loc.dtype
        out_ty = mlir_tensor_type(c_loc.shape, acc_dt)
        ssa = self.fresh_ssa("gemm")

        if clear_acc:
            ops_str = f"{a_aligned.name}, {b_aligned.name}"
            tys_str = f"{a_aligned.mlir_type}, {b_aligned.mlir_type}"
        else:
            c_val = self._ensure_local_initialized(c_loc)
            c_aligned = self.emit_reshape(c_val, c_loc.shape, out_axes)
            ops_str = f"{a_aligned.name}, {b_aligned.name}, {c_aligned.name}"
            tys_str = f"{a_aligned.mlir_type}, {b_aligned.mlir_type}, {c_aligned.mlir_type}"

        self.emit(
            f'{ssa} = "tl_tile.gemm"({ops_str}) <{{'
            f"acc_type = {json.dumps(mlir_scalar_type(acc_dt))}, "
            f"engine = {json.dumps(engine)}, "
            f"lhs_axes = {format_i64_array(lhs_axes)}, "
            f"out_axes = {format_i64_array(out_axes)}, "
            f"over = {format_i64_array((red_ax,))}, "
            f"rhs_axes = {format_i64_array(rhs_axes)}"
            f"}}>: ({tys_str}) -> {out_ty}"
        )
        c_loc.val = SSAVal(ssa, acc_dt, c_loc.shape, out_axes)
        c_loc.validity_mask = None

    def _align_contraction_operands(
        self, left: SSAVal, right: SSAVal, over_names: tuple[str, ...], dst_free_shape: tuple[int, ...]
    ) -> tuple[SSAVal, SSAVal, tuple[int, ...]]:
        red_axes = tuple(self.axis_for_name(nm) for nm in over_names)
        l_ax = list(left.axes)
        r_ax = list(right.axes)
        named_set = set(self.named_axes.values())

        if len(red_axes) == 1:
            rax = red_axes[0]
            if rax not in l_ax:
                l_ax[-1] = rax
            if rax not in r_ax:
                r_ax[-1] = rax
        else:
            for pos, rax in enumerate(red_axes, start=len(l_ax) - len(red_axes)):
                if rax not in l_ax:
                    l_ax[pos] = rax
            for pos, rax in enumerate(red_axes, start=len(r_ax) - len(red_axes)):
                if rax not in r_ax:
                    r_ax[pos] = rax

        def _fits(la: list[int], ra: list[int]) -> bool:
            try:
                d_sh, d_ax = self._unify_domain(
                    SSAVal("", left.dtype, left.shape, tuple(la)),
                    SSAVal("", right.dtype, right.shape, tuple(ra)),
                )
            except ValueError:
                return False
            free = tuple(sz for sz, ax in zip(d_sh, d_ax) if ax not in red_axes)
            return free == dst_free_shape or (not free and dst_free_shape == (1,))

        l_free_sh = [s for s, a in zip(left.shape, l_ax) if a not in red_axes]
        r_free_sh = [s for s, a in zip(right.shape, r_ax) if a not in red_axes]
        is_outer_matrix = tuple(l_free_sh + r_free_sh) == dst_free_shape and bool(l_free_sh) and bool(r_free_sh)

        if is_outer_matrix:
            l_free_set = {a for a in l_ax if a not in red_axes}
            for i, a in enumerate(r_ax):
                if a not in red_axes and a in l_free_set:
                    r_ax[i] = self.fresh_axis()
        elif not _fits(l_ax, r_ax):
            for matrix_mode in (True, False):
                cand_l = list(l_ax)
                cand_r = list(r_ax)
                start_off = (len(red_axes) + 2) if matrix_mode else (len(red_axes) + 1)
                for offset in range(start_off, min(len(left.shape), len(right.shape)) + 1):
                    if left.shape[-offset] != right.shape[-offset] and 1 not in (left.shape[-offset], right.shape[-offset]):
                        continue
                    if cand_l[-offset] not in named_set and cand_r[-offset] in named_set:
                        cand_l[-offset] = cand_r[-offset]
                    elif cand_r[-offset] not in named_set:
                        cand_r[-offset] = cand_l[-offset]
                if _fits(cand_l, cand_r):
                    l_ax, r_ax = cand_l, cand_r
                    break

        left = self.emit_reshape(left, left.shape, tuple(l_ax))
        right = self.emit_reshape(right, right.shape, tuple(r_ax))
        return left, right, red_axes

    def _import_mac_groups(self, call: ast.Call) -> None:
        left, _ = self._read_local_region(call.args[0])
        right, _ = self._read_local_region(call.args[1])
        dst_loc = self._lookup_local(call.args[2])
        self._check_mutable_local(dst_loc)

        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        grp = int(self._eval_static(kw_map["n"]))
        into_dt = canon_dtype(self._eval_static(kw_map["into"]))
        over_nm = str(self._eval_static(kw_map["over"]))

        left, right, (rax,) = self._align_contraction_operands(left, right, (over_nm,), dst_loc.shape[:-1])
        dom_sh, dom_ax = self._unify_domain(left, right)
        pos = dom_ax.index(rax)
        if dom_sh[pos] <= 0 or dom_sh[pos] % grp != 0:
            raise ValueError("mac_groups requires a complete group domain")
        out_sh = dom_sh[:pos] + dom_sh[pos + 1 :] + (dom_sh[pos] // grp,)
        out_ax = dom_ax[:pos] + dom_ax[pos + 1 :] + (rax,)
        out_ty = mlir_tensor_type(out_sh, into_dt)
        ssa = self.fresh_ssa("macg")
        self.emit(
            f'{ssa} = "tl_tile.mac_groups"({left.name}, {right.name}) <{{'
            f"group = {grp} : i64, "
            f"lhs_axes = {format_i64_array(left.axes)}, "
            f"out_axes = {format_i64_array(out_ax)}, "
            f"rhs_axes = {format_i64_array(right.axes)}"
            f"}}>: ({left.mlir_type}, {right.mlir_type}) -> {out_ty}"
        )
        dst_loc.pinned_axes = out_ax
        self._set_local_val(dst_loc, SSAVal(ssa, into_dt, out_sh, out_ax))

    def _import_reduce_dot(self, call: ast.Call) -> None:
        left, _ = self._read_local_region(call.args[0])
        right, _ = self._read_local_region(call.args[1])
        dst_loc = self._lookup_local(call.args[2])
        self._check_mutable_local(dst_loc)

        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        raw_over = self._eval_static(kw_map["over"])
        over_names = (str(raw_over),) if isinstance(raw_over, str) else tuple(str(x) for x in raw_over)
        acc_dt = canon_dtype(self._eval_static(kw_map["acc_dtype"])) if "acc_dtype" in kw_map else dst_loc.dtype
        engine = str(self._eval_static(kw_map["engine"])) if "engine" in kw_map else "auto"

        target_free = () if dst_loc.shape == (1,) and len(left.shape) == 1 and len(right.shape) == 1 else dst_loc.shape
        left, right, red_axes = self._align_contraction_operands(left, right, over_names, target_free)
        dom_sh, dom_ax = self._unify_domain(left, right)
        free_sh = tuple(s for s, a in zip(dom_sh, dom_ax) if a not in red_axes)
        free_ax = tuple(a for a in dom_ax if a not in red_axes)

        out_ty = mlir_tensor_type(free_sh, acc_dt)
        ssa = self.fresh_ssa("dot")
        self.emit(
            f'{ssa} = "tl_tile.dot"({left.name}, {right.name}) <{{'
            f"acc_type = {json.dumps(mlir_scalar_type(acc_dt))}, "
            f"engine = {json.dumps(engine)}, "
            f"lhs_axes = {format_i64_array(left.axes)}, "
            f"out_axes = {format_i64_array(free_ax)}, "
            f"over = {format_i64_array(red_axes)}, "
            f"rhs_axes = {format_i64_array(right.axes)}"
            f"}}>: ({left.mlir_type}, {right.mlir_type}) -> {out_ty}"
        )
        res = SSAVal(ssa, acc_dt, free_sh, free_ax)
        if dst_loc.shape == (1,) and not free_sh:
            ax1 = dst_loc.pinned_axes or self._default_axes_for_local(dst_loc.name, (1,))
            dst_loc.pinned_axes = ax1
            res = self.emit_fill_tile(res, (1,), ax1, dst_loc.residency)
        else:
            dst_loc.pinned_axes = free_ax
        self._set_local_val(dst_loc, res)

    # ------------------------------------------------------------------
    # Reductions & Scans (Scalar & Custom Tuple Combiners)
    # ------------------------------------------------------------------
    def _import_scan(self, cname: str, call: ast.Call) -> None:
        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        reverse = bool(self._eval_static(kw_map["reverse"])) if "reverse" in kw_map else False
        dim_raw = int(self._eval_static(kw_map["dim"])) if "dim" in kw_map else 0

        if cname in ("cumsum", "cummax"):
            src_loc = self._lookup_local(call.args[0])
            dst_loc = self._lookup_local(call.args[1]) if len(call.args) >= 2 and self._is_local_ref(call.args[1]) else src_loc
            src_val = self._ensure_local_initialized(src_loc)
            axis = dim_raw + len(src_val.shape) if dim_raw < 0 else dim_raw
            a_ssa = self.fresh_ssa("sc_a")
            b_ssa = self.fresh_ssa("sc_b")
            sc_ty = mlir_scalar_type(src_val.dtype)
            scan_ssa = self.fresh_ssa("scan")
            self.emit(
                f'{scan_ssa} = "tl_tile.scan"({src_val.name}) <{{'
                f"axis = {axis} : i64, "
                f"in_axes = {format_axes_list_attr([src_val.axes])}, "
                f"reverse = {'true' if reverse else 'false'}"
                f'}}> ({{\n'
                + "  " * (self._indent + 1)
                + f"^bb0({a_ssa}: {sc_ty}, {b_ssa}: {sc_ty}):"
            )
            self._indent += 2
            comb = self.emit_binary(SSAVal(a_ssa, src_val.dtype), SSAVal(b_ssa, src_val.dtype), "add" if cname == "cumsum" else "max")
            self.emit(f'"tl_tile.scan_yield"({comb.name}) : ({sc_ty}) -> ()')
            self._indent -= 2
            self.emit(f"}}) : ({src_val.mlir_type}) -> {src_val.mlir_type}")
            self._set_local_val(dst_loc, SSAVal(scan_ssa, src_val.dtype, src_val.shape, src_val.axes))
            return

        # Tuple / custom combiner `T.scan(inputs, outputs, combine=...)`
        self._emit_combined_region("scan", call.args[0], call.args[1], kw_map["combine"], dim_raw, reverse)

    def _emit_combined_region(
        self, kind: str, in_ast: ast.AST, out_ast: ast.AST, comb_ast: ast.AST, dim_raw: int, reverse: bool
    ) -> None:
        in_nodes = list(in_ast.elts) if isinstance(in_ast, (ast.Tuple, ast.List)) else [in_ast]
        out_nodes = list(out_ast.elts) if isinstance(out_ast, (ast.Tuple, ast.List)) else [out_ast]
        in_vals = [self._read_local_region(n)[0] for n in in_nodes]
        out_locs = [self._lookup_local(n) for n in out_nodes]
        for ol in out_locs:
            self._check_mutable_local(ol)

        sh0 = in_vals[0].shape
        shared_axes = tuple(self.fresh_axis() for _ in sh0)
        aligned_ins = [self.emit_reshape(v, sh0, shared_axes) for v in in_vals]
        axis = dim_raw + len(sh0) if dim_raw < 0 else dim_raw
        out_sh = sh0 if kind == "scan" else (sh0[:axis] + sh0[axis + 1 :])
        out_ax = shared_axes if kind == "scan" else (shared_axes[:axis] + shared_axes[axis + 1 :])

        comb_name = comb_ast.id if isinstance(comb_ast, ast.Name) else _t_call_name(comb_ast)
        if comb_name not in self.macros:
            raise ValueError(f"combiner {ast.dump(comb_ast)} must be a @T.macro function")
        mspec = self.macros[comb_name]
        m_fn = ast.parse(mspec["source"]).body[0]
        assert isinstance(m_fn, ast.FunctionDef)

        n_elems = len(aligned_ins)
        b_sigs: list[str] = []
        arg_ssas: list[SSAVal] = []
        for half in range(2):
            for idx, iv in enumerate(aligned_ins):
                s_nm = self.fresh_ssa(f"cb_{half}_{idx}_")
                b_sigs.append(f"{s_nm}: {mlir_scalar_type(iv.dtype)}")
                arg_ssas.append(SSAVal(s_nm, iv.dtype))

        op_base = self.fresh_ssa("comb")
        lhs_prefix = f"{op_base} = " if n_elems == 1 else f"{op_base}:{n_elems} = "
        in_ops = ", ".join(v.name for v in aligned_ins)
        in_tys = ", ".join(v.mlir_type for v in aligned_ins)
        out_tys = ", ".join(mlir_tensor_type(out_sh, v.dtype) for v in aligned_ins)

        if kind == "scan":
            self.emit(
                f'{lhs_prefix}"tl_tile.scan"({in_ops}) <{{'
                f"axis = {axis} : i64, "
                f"in_axes = {format_axes_list_attr([shared_axes] * n_elems)}, "
                f"reverse = {'true' if reverse else 'false'}"
                f'}}> ({{\n'
                + "  " * (self._indent + 1)
                + f'^bb0({", ".join(b_sigs)}):'
            )
        else:
            self.emit(
                f'{lhs_prefix}"tl_tile.reduce_region"({in_ops}) <{{'
                f"axis = {axis} : i64, "
                f"in_axes = {format_axes_list_attr([shared_axes] * n_elems)}, "
                f"out_axes = {format_axes_list_attr([out_ax] * n_elems)}"
                f'}}> ({{\n'
                + "  " * (self._indent + 1)
                + f'^bb0({", ".join(b_sigs)}):'
            )

        saved_scalars = dict(self.scalars)
        saved_locals = dict(self.locals)
        self.scalars = {f_arg.arg: s_val for f_arg, s_val in zip(m_fn.args.args, arg_ssas)}
        self.locals = {}
        self._indent += 2
        ret_vals: list[SSAVal] = []
        try:
            for s in m_fn.body:
                if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                    self.scalars[s.targets[0].id] = self._expr(s.value)
                elif isinstance(s, ast.Return) and s.value is not None:
                    r_elts = list(s.value.elts) if isinstance(s.value, (ast.Tuple, ast.List)) else [s.value]
                    ret_vals = [self.emit_cast(self._expr(re), iv.dtype) for re, iv in zip(r_elts, aligned_ins)]
                    break
        finally:
            self.scalars = saved_scalars
            self.locals = saved_locals

        y_ops = ", ".join(rv.name for rv in ret_vals)
        y_tys = ", ".join(mlir_scalar_type(rv.dtype) for rv in ret_vals)
        y_mnem = "scan_yield" if kind == "scan" else "reduce_yield"
        self.emit(f'"tl_tile.{y_mnem}"({y_ops}) : ({y_tys}) -> ()')
        self._indent -= 2
        self.emit(f"}}) : ({in_tys}) -> ({out_tys})")

        for idx, (ol, iv) in enumerate(zip(out_locs, aligned_ins)):
            r_nm = op_base if n_elems == 1 else f"{op_base}#{idx}"
            res_v = SSAVal(r_nm, iv.dtype, out_sh, out_ax)
            if ol.shape != out_sh and ol.shape == out_sh[:axis] + (1,) + out_sh[axis:]:
                exp_ax = out_ax[:axis] + (shared_axes[axis],) + out_ax[axis:]
                ol.pinned_axes = exp_ax
                res_v = self.emit_reshape(res_v, ol.shape, exp_ax)
            else:
                ol.pinned_axes = out_ax
            self._set_local_val(ol, res_v)

    def _import_reduce(self, cname: str, call: ast.Call) -> None:
        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        if cname == "reduce" and "combine" in kw_map:
            dim_raw = int(self._eval_static(kw_map["dim"])) if "dim" in kw_map else -1
            self._emit_combined_region("reduce", call.args[0], call.args[1], kw_map["combine"], dim_raw, False)
            return

        src_loc = self._lookup_local(call.args[0])
        dst_loc = self._lookup_local(call.args[1])
        self._check_mutable_local(dst_loc)

        if cname == "reduce":
            rtype = str(self._eval_static(call.args[2] if len(call.args) >= 3 else kw_map["reduce_type"]))
            dim_node = call.args[3] if len(call.args) >= 4 else kw_map.get("dim")
            clear_node = call.args[4] if len(call.args) >= 5 else kw_map.get("clear")
        else:
            rtype = cname.removeprefix("reduce_")
            dim_node = call.args[2] if len(call.args) >= 3 else kw_map.get("dim")
            clear_node = call.args[3] if len(call.args) >= 4 else kw_map.get("clear")

        kind_map = {"sum": "add", "add": "add", "max": "max", "min": "min", "abssum": "abssum", "absmax": "absmax"}
        if rtype not in kind_map:
            raise ValueError(f"unsupported reduction kind: {rtype!r}")
        kind = kind_map[rtype]

        src_val = self._ensure_local_initialized(src_loc)
        if src_loc.validity_mask is not None and src_loc.validity_mask.shape == src_val.shape:
            msk_aligned = self.emit_reshape(src_loc.validity_mask, src_val.shape, src_val.axes)
            if kind == "max":
                ident = -3.40282347e38 if is_float_dt(src_val.dtype) else -2147483648
            elif kind == "min":
                ident = 3.40282347e38 if is_float_dt(src_val.dtype) else 2147483647
            else:
                ident = 0.0 if is_float_dt(src_val.dtype) else 0
            ident_tile = self.emit_fill_tile(self.emit_const(ident, src_val.dtype), src_val.shape, src_val.axes)
            src_val = self.emit_select(msk_aligned, src_val, ident_tile)

        rank = len(src_val.shape)
        axis = int(self._eval_static(dim_node)) if dim_node is not None else -1
        if axis < 0:
            axis += rank
        clear = bool(self._eval_static(clear_node)) if clear_node is not None else True

        red_shape = src_val.shape[:axis] + src_val.shape[axis + 1 :]
        red_axes = src_val.axes[:axis] + src_val.axes[axis + 1 :]
        red_ty = mlir_tensor_type(red_shape, src_val.dtype)
        ssa = self.fresh_ssa("red")
        self.emit(
            f'{ssa} = "tl_tile.reduce"({src_val.name}) <{{'
            f"axis = {axis} : i64, "
            f"in_axes = {format_i64_array(src_val.axes)}, "
            f"kind = {json.dumps(kind)}, "
            f"out_axes = {format_i64_array(red_axes)}"
            f"}}>: ({src_val.mlir_type}) -> {red_ty}"
        )
        res = SSAVal(ssa, src_val.dtype, red_shape, red_axes)

        if dst_loc.shape and dst_loc.shape != red_shape:
            keep_axes = dst_loc.pinned_axes or (
                src_val.axes if len(dst_loc.shape) == rank else self._default_axes_for_local(dst_loc.name, dst_loc.shape)
            )
            dst_loc.pinned_axes = keep_axes
            res = self.emit_reshape(res, dst_loc.shape, keep_axes)

        if not clear and dst_loc.val is not None:
            comb_kind = "add" if kind == "abssum" else ("max" if kind == "absmax" else kind)
            prev = self._ensure_local_initialized(dst_loc)
            res = self.emit_binary(prev, res, comb_kind)

        self._set_local_val(dst_loc, res)

    # ------------------------------------------------------------------
    # Semantic `T.level.{rows, cols, blocks, tiles, subtiles}` Regions
    # ------------------------------------------------------------------
    def _import_with(self, stmt: ast.With) -> None:
        ctx = stmt.items[0].context_expr
        cname = _t_call_name(ctx)
        if cname in ("level.rows", "level.cols", "level.blocks", "level.tiles", "level.subtiles"):
            assert isinstance(ctx, ast.Call)
            self._import_semantic_level(cname.removeprefix("level."), ctx, stmt.items[0].optional_vars, stmt.body)
            return
        raise ValueError(f"unsupported `with` context in @T.prim_func: {ast.dump(ctx)}")

    def _import_semantic_level(
        self, kind: str, call: ast.Call, opt_vars: ast.AST | None, body_stmts: list[ast.stmt]
    ) -> None:
        rel_map = {"rows": "rows", "cols": "cols", "blocks": "blocks", "tiles": "tiles", "subtiles": "subs"}
        def_axis = {"rows": "m", "cols": "n", "blocks": "k", "tiles": "k", "subtiles": "k"}[kind]
        relation = rel_map[kind]

        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        part_node = kw_map.get("group") if kind in ("rows", "cols") else kw_map.get("extent")
        if part_node is None:
            part_node = kw_map.get("extent") or kw_map.get("group") or (call.args[1] if len(call.args) >= 2 else None)
        if part_node is None:
            raise ValueError(f"T.level.{kind} requires positive compile-time group/extent")
        partition = int(self._eval_static(part_node))
        if partition <= 0:
            raise ValueError("Level partition requires a positive compile-time integer")

        dom_arg = call.args[0]
        parent_point: DomainPointVal | None = None
        if isinstance(dom_arg, ast.Name) and dom_arg.id in self.domain_points:
            parent_point = self.domain_points[dom_arg.id]

        if parent_point is not None:
            axis_name = parent_point.domain.axis_name.split(".")[0]
            ext_static: int | None = parent_point.domain.partition
            ext_idx = self.emit_const(ext_static, "index")
            mult_multiple = ext_static
        else:
            axis_name = str(self._eval_static(kw_map["axis"])) if "axis" in kw_map else def_axis
            ext_st = self._try_eval_static(dom_arg)
            if isinstance(ext_st, int):
                ext_static = ext_st
                ext_idx = self.emit_const(ext_st, "index")
                mult_multiple = ext_st
            else:
                ext_static = None
                ext_idx = self._expr_index(dom_arg)
                sym_nm: str | None = None
                if isinstance(dom_arg, ast.Name):
                    sv = self.static_env.get(dom_arg.id)
                    if isinstance(sv, dict) and sv.get("__tl_kind__") == "symbolic_dim":
                        sym_nm = str(sv["name"])
                    elif dom_arg.id in self.shape_multiples:
                        sym_nm = dom_arg.id
                mult_multiple = self.shape_multiples.get(sym_nm, 1) if sym_nm else 1

        part_idx = self.emit_const(partition, "index")
        mult_ssa = self.fresh_ssa("mult")
        self.emit(f'{mult_ssa} = "tl_tile.ceildivui"({ext_idx.name}, {part_idx.name}) : (index, index) -> index')

        self._domain_counter += 1
        dom_id = self._domain_counter
        axis_id = parent_point.domain.axis_id if parent_point is not None else self.axis_for_name(axis_name)
        tail = "exact" if (mult_multiple % partition == 0) else "tail"
        if parent_point is not None and parent_point.domain.tail == "tail":
            tail = "tail"

        dom_info = DomainInfo(
            ssa_name="",
            axis_name=f"{axis_name}.{dom_id}",
            domain_id=dom_id,
            parent_domain_id=self.active_domain.domain_id,
            axis_id=axis_id,
            relation=relation,
            tail=tail,
            partition=partition,
        )
        dom_ssa = self.fresh_ssa(f"dom_{dom_id}_")
        dom_info.ssa_name = dom_ssa
        self.emit(
            f'{dom_ssa} = "tl_tile.domain"({self.active_domain.ssa_name}, {ext_idx.name}, {part_idx.name}, {mult_ssa}) <{{'
            f"domain_type = {json.dumps(dom_info.domain_type_str)}, "
            f"parent_type = {json.dumps(self.active_domain.domain_type_str)}"
            f"}}>: (index, index, index, index) -> index"
        )

        pt_var_name = opt_vars.id if isinstance(opt_vars, ast.Name) else f"_pt_{dom_id}"

        # Partition direct level statements into `state` births, `staged` births, and `body` statements!
        state_stmts: list[ast.Assign] = []
        staged_stmts: list[ast.Assign] = []
        exec_stmts: list[ast.stmt] = []
        body_defined_vars: set[str] = set()

        for st in body_stmts:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Call)
            ):
                cn = _t_call_name(st.value)
                tgt_nm = st.targets[0].id
                used_loads = {
                    n.id for n in ast.walk(st.value) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                }
                if cn == "state" and not (used_loads & body_defined_vars):
                    state_stmts.append(st)
                    body_defined_vars.add(tgt_nm)
                    continue
                if cn == "stage" and not (used_loads & body_defined_vars):
                    staged_stmts.append(st)
                    body_defined_vars.add(tgt_nm)
                    continue
                body_defined_vars.add(tgt_nm)
            exec_stmts.append(st)

        # Ensure incoming outer locals referenced or mutated inside the level are initialized beforehand
        outer_keys = list(self.locals.keys())
        for ok in outer_keys:
            self._ensure_local_initialized(self.locals[ok])
            self.locals[ok].pinned_axes = self.locals[ok].val.axes  # type: ignore[union-attr]

        mutated_outer = [
            ok for ok in outer_keys if ok in self._find_mutated_locals(exec_stmts)
        ]

        saved_lines = self.lines
        saved_indent = self._indent
        saved_domain = self.active_domain
        saved_locals = {k: v.clone() for k, v in self.locals.items()}
        saved_records = dict(self.records)
        saved_scalars = dict(self.scalars)
        saved_slices = dict(self.slice_bindings)
        saved_points = dict(self.domain_points)

        self.active_domain = dom_info

        # Region 0: state births
        pt0_ssa = self.fresh_ssa("pt_st_")
        r0_lines: list[str] = []
        self.lines = r0_lines
        self._indent = saved_indent + 2
        self.domain_points[pt_var_name] = DomainPointVal(pt0_ssa, dom_info)
        state_births: list[tuple[str, LocalVar, SSAVal]] = []
        for sst in state_stmts:
            bname = sst.targets[0].id  # type: ignore[attr-defined]
            self._import_assign_name(bname, sst.value)
            bloc = self.locals[bname]
            bval = self._ensure_local_initialized(bloc)
            state_births.append((bname, bloc, bval))
        s_y_ops = ", ".join(bv.name for _, _, bv in state_births)
        s_y_tys = ", ".join(bv.mlir_type for _, _, bv in state_births)
        s_axes_attr = format_axes_list_attr([bv.axes for _, _, bv in state_births])
        s_encs_attr = format_str_array([bv.elem_encoding for _, _, bv in state_births])
        self.emit(
            f'"tl_tile.births_yield"({s_y_ops}) <{{val_axes = {s_axes_attr}, val_encodings = {s_encs_attr}}}> : ({s_y_tys}) -> ()'
        )

        # Region 1: staged births
        self.locals = {k: v.clone() for k, v in saved_locals.items()}
        self.records = dict(saved_records)
        self.scalars = dict(saved_scalars)
        self.slice_bindings = dict(saved_slices)
        self.domain_points = dict(saved_points)
        pt1_ssa = self.fresh_ssa("pt_sg_")
        r1_lines: list[str] = []
        self.lines = r1_lines
        self._indent = saved_indent + 2
        self.domain_points[pt_var_name] = DomainPointVal(pt1_ssa, dom_info)
        staged_births: list[tuple[str, str, Any, SSAVal]] = []  # (kind, name, meta, val)
        for gst in staged_stmts:
            gname = gst.targets[0].id  # type: ignore[attr-defined]
            self._import_assign_name(gname, gst.value)
            if gname in self.records:
                grec = self.records[gname]
                staged_births.append(("record", gname, grec, grec.val))
            else:
                gloc = self.locals[gname]
                gval = self._ensure_local_initialized(gloc)
                staged_births.append(("local", gname, gloc, gval))
        g_y_ops = ", ".join(gv.name for _, _, _, gv in staged_births)
        g_y_tys = ", ".join(gv.mlir_type for _, _, _, gv in staged_births)
        g_axes_attr = format_axes_list_attr([gv.axes for _, _, _, gv in staged_births])
        g_encs_attr = format_str_array([gv.elem_encoding for _, _, _, gv in staged_births])
        self.emit(
            f'"tl_tile.births_yield"({g_y_ops}) <{{val_axes = {g_axes_attr}, val_encodings = {g_encs_attr}}}> : ({g_y_tys}) -> ()'
        )

        # Region 2: body + handoff
        self.locals = {k: v.clone() for k, v in saved_locals.items()}
        self.records = dict(saved_records)
        self.scalars = dict(saved_scalars)
        self.slice_bindings = dict(saved_slices)
        self.domain_points = dict(saved_points)

        pt2_ssa = self.fresh_ssa("pt_bd_")
        self.domain_points[pt_var_name] = DomainPointVal(pt2_ssa, dom_info)

        b2_sigs = [f"{pt2_ssa}: index"]
        carried_init_vals: list[SSAVal] = []
        for ok in mutated_outer:
            init_v = saved_locals[ok].val
            assert init_v is not None
            carried_init_vals.append(init_v)
            carg_ssa = self.fresh_ssa(f"lc_{ok}_")
            b2_sigs.append(f"{carg_ssa}: {init_v.mlir_type}")
            self.locals[ok].val = SSAVal(carg_ssa, init_v.dtype, init_v.shape, init_v.axes, init_v.elem_encoding)

        for bname, bloc, bv in state_births:
            sarg_ssa = self.fresh_ssa(f"ls_{bname}_")
            b2_sigs.append(f"{sarg_ssa}: {bv.mlir_type}")
            self.locals[bname] = LocalVar(
                bname, bloc.dtype, bloc.shape, bloc.residency, val=SSAVal(sarg_ssa, bv.dtype, bv.shape, bv.axes), pinned_axes=bv.axes
            )

        for gkind, gname, gmeta, gv in staged_births:
            garg_ssa = self.fresh_ssa(f"lg_{gname}_")
            b2_sigs.append(f"{garg_ssa}: {gv.mlir_type}")
            bound_v = SSAVal(garg_ssa, gv.dtype, gv.shape, gv.axes, gv.elem_encoding)
            if gkind == "record":
                self.records[gname] = RecordVar(
                    gname, bound_v, gmeta.schema, gmeta.encoding_kind, gmeta.layout_id, gmeta.encoding_params, immutable=True
                )
            else:
                self.locals[gname] = LocalVar(
                    gname,
                    gmeta.dtype,
                    gmeta.shape,
                    gmeta.residency,
                    val=bound_v,
                    pinned_axes=gv.axes,
                    immutable=True,
                    field_record_elements=gmeta.field_record_elements,
                )

        r2_lines: list[str] = []
        self.lines = r2_lines
        self._indent = saved_indent + 2
        for est in exec_stmts:
            self._import_stmt(est)

        handoff_vals: list[SSAVal] = []
        for ok, init_v in zip(mutated_outer, carried_init_vals):
            fv = self._ensure_local_initialized(self.locals[ok])
            fv = self.emit_cast(fv, init_v.dtype)
            fv = self.emit_reshape(fv, init_v.shape, init_v.axes)
            handoff_vals.append(fv)

        c_axes_attr = format_axes_list_attr([iv.axes for iv in carried_init_vals])
        c_encs_attr = format_str_array([iv.elem_encoding for iv in carried_init_vals])
        h_ops = ", ".join(hv.name for hv in handoff_vals)
        h_tys = ", ".join(hv.mlir_type for hv in handoff_vals)
        self.emit(
            f'"tl_tile.handoff"({h_ops}) <{{val_axes = {c_axes_attr}, val_encodings = {c_encs_attr}}}> : ({h_tys}) -> ()'
        )

        # Restore outer state and emit the complete 3-region tl_tile.level op
        self.lines = saved_lines
        self._indent = saved_indent
        self.active_domain = saved_domain
        self.locals = saved_locals
        self.records = saved_records
        self.scalars = saved_scalars
        self.slice_bindings = saved_slices
        self.domain_points = saved_points

        lvl_res = self.fresh_ssa("lvl") if carried_init_vals else ""
        lhs_prefix = (
            f"{lvl_res} = "
            if len(carried_init_vals) == 1
            else (f"{lvl_res}:{len(carried_init_vals)} = " if len(carried_init_vals) > 1 else "")
        )
        lvl_ops = ", ".join([dom_ssa, *(iv.name for iv in carried_init_vals)])
        lvl_in_tys = ", ".join(["index", *(iv.mlir_type for iv in carried_init_vals)])
        lvl_out_tys = ", ".join(iv.mlir_type for iv in carried_init_vals)

        self.emit(
            f'{lhs_prefix}"tl_tile.level"({lvl_ops}) <{{'
            f"carried_axes = {c_axes_attr}, "
            f"carried_encodings = {c_encs_attr}, "
            f"domain_type = {json.dumps(dom_info.domain_type_str)}, "
            f"point_type = {json.dumps(dom_info.point_type_str)}, "
            f"staged_axes = {g_axes_attr}, "
            f"staged_encodings = {g_encs_attr}, "
            f"state_axes = {s_axes_attr}, "
            f"state_encodings = {s_encs_attr}"
            f'}}> ({{'
        )
        self.lines.append("  " * (self._indent + 1) + f"^bb0({pt0_ssa}: index):")
        self.lines.extend(r0_lines)
        self.emit("}, {")
        self.lines.append("  " * (self._indent + 1) + f"^bb0({pt1_ssa}: index):")
        self.lines.extend(r1_lines)
        self.emit("}, {")
        self.lines.append("  " * (self._indent + 1) + f'^bb0({", ".join(b2_sigs)}):')
        self.lines.extend(r2_lines)
        self.emit(f"}}) : ({lvl_in_tys}) -> ({lvl_out_tys})")

        for idx, (ok, init_v) in enumerate(zip(mutated_outer, carried_init_vals)):
            r_nm = lvl_res if len(carried_init_vals) == 1 else f"{lvl_res}#{idx}"
            self.locals[ok].val = SSAVal(r_nm, init_v.dtype, init_v.shape, init_v.axes, init_v.elem_encoding)
            self.locals[ok].validity_mask = None

    # ------------------------------------------------------------------
    # Structured Loops (`T.serial`, `T.Pipelined`, `T.unroll`, `T.Parallel`) & `if`
    # ------------------------------------------------------------------
    def _import_for(self, stmt: ast.For) -> None:
        cname = _t_call_name(stmt.iter)
        if cname == "Parallel":
            self._import_parallel_for(stmt)
            return
        if cname == "unroll":
            assert isinstance(stmt.iter, ast.Call)
            lo, hi, st = self._static_range_bounds(stmt.iter)
            iv_name = stmt.target.id if isinstance(stmt.target, ast.Name) else "_u"
            saved_st = self.static_env.get(iv_name, _MISSING)
            saved_sc = self.scalars.pop(iv_name, _MISSING)
            try:
                for val in range(lo, hi, st):
                    self.static_env[iv_name] = val
                    for s in stmt.body:
                        self._import_stmt(s)
            finally:
                if saved_st is _MISSING:
                    self.static_env.pop(iv_name, None)
                else:
                    self.static_env[iv_name] = saved_st
                if saved_sc is not _MISSING:
                    self.scalars[iv_name] = saved_sc  # type: ignore[assignment]
            return
        if cname in ("serial", "Pipelined", "vectorized", "range"):
            assert isinstance(stmt.iter, ast.Call)
            lb, ub, step, stages, has_pipe = self._dynamic_loop_bounds(cname, stmt.iter)
            iv_name = stmt.target.id if isinstance(stmt.target, ast.Name) else "_i"
            self._emit_structured_for(iv_name, lb, ub, step, num_stages=stages, has_pipeline=has_pipe, body=stmt.body)
            return
        raise ValueError(f"unsupported `for` iterator in @T.prim_func: {ast.dump(stmt.iter)}")

    def _static_range_bounds(self, call: ast.Call) -> tuple[int, int, int]:
        vals = [int(self._eval_static(a)) for a in call.args]
        if len(vals) == 1:
            return 0, vals[0], 1
        if len(vals) == 2:
            return vals[0], vals[1], 1
        return vals[0], vals[1], vals[2]

    def _dynamic_loop_bounds(self, cname: str, call: ast.Call) -> tuple[SSAVal, SSAVal, SSAVal, int, bool]:
        args = call.args
        if len(args) == 1:
            lb = self.emit_const(0, "index")
            ub = self._expr_index(args[0])
            step = self.emit_const(1, "index")
        elif len(args) == 2:
            lb = self._expr_index(args[0])
            ub = self._expr_index(args[1])
            step = self.emit_const(1, "index")
        else:
            lb = self._expr_index(args[0])
            ub = self._expr_index(args[1])
            step = self._expr_index(args[2])

        stages = 1
        has_pipe = False
        if cname == "Pipelined":
            has_pipe = True
            stages = 0
            if len(args) >= 4:
                stages = int(self._eval_static(args[3]))
            for kw in call.keywords:
                if kw.arg == "num_stages":
                    stages = int(self._eval_static(kw.value))
        return lb, ub, step, stages, has_pipe

    def _find_mutated_locals(self, stmts: list[ast.stmt]) -> list[str]:
        mutated: list[str] = []
        seen: set[str] = set()

        def _record(name: str) -> None:
            if name in self.locals and name not in seen:
                seen.add(name)
                mutated.append(name)

        class _MutVisitor(ast.NodeVisitor):
            def __init__(self, outer: TileASTImporter) -> None:
                self.outer = outer

            def visit_Assign(self, node: ast.Assign) -> None:
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        _record(t.id)
                    elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                        _record(t.value.id)
                self.generic_visit(node)

            def visit_AugAssign(self, node: ast.AugAssign) -> None:
                if isinstance(node.target, ast.Name):
                    _record(node.target.id)
                elif isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
                    _record(node.target.value.id)
                self.generic_visit(node)

            def visit_Call(self, node: ast.Call) -> None:
                cn = _t_call_name(node)
                if cn in ("clear", "fill", "cumsum", "cummax") and node.args and isinstance(node.args[0], ast.Name):
                    _record(node.args[0].id)
                elif cn == "copy" and len(node.args) >= 2:
                    dst = node.args[1]
                    while isinstance(dst, ast.Subscript):
                        dst = dst.value
                    if isinstance(dst, ast.Name):
                        _record(dst.id)
                elif cn in ("gemm", "reduce_dot", "dot_scaled", "mac_groups") and len(node.args) >= 3 and isinstance(node.args[2], ast.Name):
                    _record(node.args[2].id)
                elif cn in ("reduce", "reduce_sum", "reduce_max", "reduce_min", "reduce_abssum", "reduce_absmax", "scan") and len(node.args) >= 2:
                    dst = node.args[1]
                    for e in (dst.elts if isinstance(dst, (ast.Tuple, ast.List)) else [dst]):
                        if isinstance(e, ast.Name):
                            _record(e.id)
                elif cn in self.outer.macros:
                    mspec = self.outer.macros[cn]
                    m_fn = ast.parse(mspec["source"]).body[0]
                    if isinstance(m_fn, ast.FunctionDef):
                        arg_map = {
                            fa.arg: ac.id
                            for fa, ac in zip(m_fn.args.args, node.args)
                            if isinstance(ac, ast.Name) and ac.id in self.outer.locals
                        }
                        if arg_map:
                            sub_mut = self.outer._find_mutated_names_raw(m_fn.body)
                            for pm, caller_nm in arg_map.items():
                                if pm in sub_mut:
                                    _record(caller_nm)
                self.generic_visit(node)

        vis = _MutVisitor(self)
        for s in stmts:
            vis.visit(s)
        return mutated

    def _find_mutated_names_raw(self, stmts: list[ast.stmt]) -> set[str]:
        names: set[str] = set()
        for node in ast.walk(ast.Module(body=stmts, type_ignores=[])):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
                    elif isinstance(t, ast.Subscript) and isinstance(t.value, ast.Name):
                        names.add(t.value.id)
            elif isinstance(node, ast.AugAssign):
                if isinstance(node.target, ast.Name):
                    names.add(node.target.id)
                elif isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
                    names.add(node.target.value.id)
            elif isinstance(node, ast.Call):
                cn = _t_call_name(node)
                if cn in ("clear", "fill") and node.args and isinstance(node.args[0], ast.Name):
                    names.add(node.args[0].id)
                elif cn == "copy" and len(node.args) >= 2 and isinstance(node.args[1], ast.Name):
                    names.add(node.args[1].id)
                elif cn in ("gemm", "reduce_dot", "dot_scaled", "mac_groups") and len(node.args) >= 3 and isinstance(node.args[2], ast.Name):
                    names.add(node.args[2].id)
                elif cn in ("reduce", "reduce_sum", "reduce_max", "reduce_min") and len(node.args) >= 2 and isinstance(node.args[1], ast.Name):
                    names.add(node.args[1].id)
        return names

    def _emit_structured_for(
        self,
        iv_name: str,
        lb: SSAVal,
        ub: SSAVal,
        step: SSAVal,
        *,
        num_stages: int,
        has_pipeline: bool,
        body: list[ast.stmt],
    ) -> None:
        carried_names = self._find_mutated_locals(body)
        init_vals: list[SSAVal] = []
        iter_axes: list[tuple[int, ...]] = []
        iter_encs: list[str] = []
        saved_pinned: dict[str, tuple[int, ...] | None] = {}

        for cname in carried_names:
            loc = self.locals[cname]
            saved_pinned[cname] = loc.pinned_axes
            v = self._ensure_local_initialized(loc)
            loc.pinned_axes = v.axes
            init_vals.append(v)
            iter_axes.append(v.axes)
            iter_encs.append(v.elem_encoding)

        iv_ssa = self.fresh_ssa("iv")
        carry_args: list[SSAVal] = []
        b_arg_sigs = [f"{iv_ssa}: index"]
        for cname, iv in zip(carried_names, init_vals):
            arg_ssa = self.fresh_ssa(f"it_{cname}_")
            b_arg_sigs.append(f"{arg_ssa}: {iv.mlir_type}")
            carry_args.append(SSAVal(arg_ssa, iv.dtype, iv.shape, iv.axes, iv.elem_encoding))

        all_ops = ", ".join([lb.name, ub.name, step.name, *(v.name for v in init_vals)])
        in_tys = ", ".join(["index", "index", "index", *(v.mlir_type for v in init_vals)])
        out_tys = ", ".join(v.mlir_type for v in init_vals)

        for_res_base = self.fresh_ssa("for") if init_vals else ""
        lhs_prefix = (
            f"{for_res_base} = "
            if len(init_vals) == 1
            else (f"{for_res_base}:{len(init_vals)} = " if len(init_vals) > 1 else "")
        )

        self.emit(
            f'{lhs_prefix}"tl_tile.for"({all_ops}) <{{'
            f"has_pipeline = {'true' if has_pipeline else 'false'}, "
            f"iter_axes = {format_axes_list_attr(iter_axes)}, "
            f"iter_encodings = {format_str_array(iter_encs)}, "
            f"num_stages = {num_stages} : i64"
            f'}}> ({{\n'
            + "  " * (self._indent + 1)
            + f'^bb0({", ".join(b_arg_sigs)}):'
        )

        outer_locals_snapshot = dict(self.locals)
        outer_records_snapshot = dict(self.records)
        outer_scalars_snapshot = dict(self.scalars)
        outer_slice_snapshot = dict(self.slice_bindings)
        self.scalars[iv_name] = self.emit_cast(SSAVal(iv_ssa, "index"), "i64")
        for cname, c_arg in zip(carried_names, carry_args):
            self.locals[cname].val = c_arg
            self.locals[cname].validity_mask = None

        self._indent += 2
        for s in body:
            self._import_stmt(s)

        yield_vals: list[SSAVal] = []
        for cname, req_axes, init_v in zip(carried_names, iter_axes, init_vals):
            cur_v = self._ensure_local_initialized(self.locals[cname])
            cur_v = self.emit_cast(cur_v, init_v.dtype)
            cur_v = self.emit_reshape(cur_v, init_v.shape, req_axes)
            yield_vals.append(cur_v)

        self._emit_yield(yield_vals, iter_axes, iter_encs)
        self._indent -= 2
        self.emit(f"}}) : ({in_tys}) -> ({out_tys})")

        self.scalars = outer_scalars_snapshot
        self.slice_bindings = outer_slice_snapshot
        self.records = outer_records_snapshot
        self.locals = outer_locals_snapshot
        for idx, (cname, init_v) in enumerate(zip(carried_names, init_vals)):
            r_name = for_res_base if len(init_vals) == 1 else f"{for_res_base}#{idx}"
            self.locals[cname].val = SSAVal(r_name, init_v.dtype, init_v.shape, init_v.axes, init_v.elem_encoding)
            self.locals[cname].pinned_axes = saved_pinned[cname] or init_v.axes
            self.locals[cname].validity_mask = None

    def _import_if(self, stmt: ast.If) -> None:
        st_cond = self._try_eval_static_sentinel(stmt.test)
        if st_cond is not self._NOT_STATIC:
            chosen = stmt.body if bool(st_cond) else stmt.orelse
            for s in chosen:
                self._import_stmt(s)
            return

        cond = self._expr(stmt.test)
        if cond.dtype != "i1" or cond.shape:
            raise ValueError("structured `if` requires a scalar boolean condition")

        mutated = self._find_mutated_locals(stmt.body + stmt.orelse)
        pre_vals: list[SSAVal] = []
        res_axes: list[tuple[int, ...]] = []
        res_encs: list[str] = []
        for cname in mutated:
            v = self._ensure_local_initialized(self.locals[cname])
            self.locals[cname].pinned_axes = v.axes
            pre_vals.append(v)
            res_axes.append(v.axes)
            res_encs.append(v.elem_encoding)

        out_tys = ", ".join(v.mlir_type for v in pre_vals)
        if_res = self.fresh_ssa("if") if pre_vals else ""
        lhs_prefix = (
            f"{if_res} = "
            if len(pre_vals) == 1
            else (f"{if_res}:{len(pre_vals)} = " if len(pre_vals) > 1 else "")
        )

        self.emit(
            f'{lhs_prefix}"tl_tile.if"({cond.name}) <{{'
            f"res_axes = {format_axes_list_attr(res_axes)}, "
            f"res_encodings = {format_str_array(res_encs)}"
            f"}}>({{"
        )

        then_saved_locals = {k: v.val for k, v in self.locals.items()}
        outer_scalars = dict(self.scalars)
        outer_slices = dict(self.slice_bindings)
        outer_records = dict(self.records)

        self._indent += 2
        for s in stmt.body:
            self._import_stmt(s)
        then_yield = [
            self.emit_reshape(self.emit_cast(self._ensure_local_initialized(self.locals[c]), pv.dtype), pv.shape, ax)
            for c, pv, ax in zip(mutated, pre_vals, res_axes)
        ]
        self._emit_yield(then_yield, res_axes, res_encs)
        self._indent -= 2

        self.scalars = dict(outer_scalars)
        self.slice_bindings = dict(outer_slices)
        self.records = dict(outer_records)
        self.locals = {k: v for k, v in self.locals.items() if k in then_saved_locals}
        for k, sv in then_saved_locals.items():
            self.locals[k].val = sv

        if stmt.orelse or pre_vals:
            self.emit("}, {")
            self._indent += 2
            for s in stmt.orelse:
                self._import_stmt(s)
            else_yield = [
                self.emit_reshape(self.emit_cast(self._ensure_local_initialized(self.locals[c]), pv.dtype), pv.shape, ax)
                for c, pv, ax in zip(mutated, pre_vals, res_axes)
            ]
            self._emit_yield(else_yield, res_axes, res_encs)
            self._indent -= 2
            self.emit(f"}}) : (i1) -> ({out_tys})")
        else:
            self.emit("}, {}) : (i1) -> ()")

        self.scalars = outer_scalars
        self.slice_bindings = outer_slices
        self.records = outer_records
        self.locals = {k: v for k, v in self.locals.items() if k in then_saved_locals}
        for idx, (cname, pv) in enumerate(zip(mutated, pre_vals)):
            r_name = if_res if len(pre_vals) == 1 else f"{if_res}#{idx}"
            self.locals[cname].val = SSAVal(r_name, pv.dtype, pv.shape, pv.axes, pv.elem_encoding)

    def _emit_yield(
        self, vals: list[SSAVal], axes_list: list[tuple[int, ...]], encs_list: list[str] | None = None
    ) -> None:
        encs = encs_list if encs_list is not None else ["" for _ in vals]
        if vals:
            ops = ", ".join(v.name for v in vals)
            tys = ", ".join(v.mlir_type for v in vals)
            self.emit(
                f'"tl_tile.yield"({ops}) <{{'
                f"val_axes = {format_axes_list_attr(axes_list)}, "
                f"val_encodings = {format_str_array(encs)}"
                f"}}>: ({tys}) -> ()"
            )
        else:
            self.emit('"tl_tile.yield"() <{val_axes = [], val_encodings = []}> : () -> ()')

    # ------------------------------------------------------------------
    # `@T.macro` Structured `weft_kernel.helper` / `weft_kernel.helper_return` & Inline Expansion
    # ------------------------------------------------------------------
    def _macro_needs_helper_region(self, mspec: dict[str, Any], m_fn: ast.FunctionDef) -> bool:
        if mspec.get("noinline"):
            return True
        returns = [n for n in ast.walk(m_fn) if isinstance(n, ast.Return) and n.value is not None]
        if len(returns) > 1:
            return True
        if len(returns) == 1:
            # Check if the single return is nested inside control flow (if/for/with) rather than top-level tail return
            if not (m_fn.body and m_fn.body[-1] is returns[0]):
                return True
        return False

    def _bind_macro_arguments(
        self, m_fn: ast.FunctionDef, args: list[ast.AST], keywords: list[ast.keyword]
    ) -> None:
        n_req = len(m_fn.args.args) - len(m_fn.args.defaults)
        resolved_bindings: list[tuple[str, str, Any]] = []
        for idx, f_arg in enumerate(m_fn.args.args):
            pname = f_arg.arg
            if idx < len(args):
                actual = args[idx]
            else:
                kw_match = next((kw.value for kw in keywords if kw.arg == pname), None)
                actual = kw_match if kw_match is not None else m_fn.args.defaults[idx - n_req]

            if isinstance(actual, ast.Constant) and actual.value is None:
                resolved_bindings.append((pname, "static", None))
            elif isinstance(actual, ast.Name) and actual.id in self.views:
                resolved_bindings.append((pname, "view", self.views[actual.id]))
            elif isinstance(actual, ast.Name) and actual.id in self.ptrs:
                resolved_bindings.append((pname, "ptr", self.ptrs[actual.id]))
            elif isinstance(actual, ast.Name) and actual.id in self.slice_bindings:
                resolved_bindings.append((pname, "slice", self.slice_bindings[actual.id]))
            elif isinstance(actual, (ast.Subscript, ast.Attribute)) and self._is_view_rooted(actual):
                resolved_bindings.append((pname, "slice", self._parse_view_region(actual)))
            elif isinstance(actual, ast.Name) and actual.id in self.records:
                resolved_bindings.append((pname, "record", self.records[actual.id]))
            elif isinstance(actual, ast.Name) and actual.id in self.locals:
                resolved_bindings.append((pname, "local", self.locals[actual.id]))
            elif isinstance(actual, ast.Name) and actual.id in self.domain_points:
                resolved_bindings.append((pname, "domain_point", self.domain_points[actual.id]))
            elif isinstance(actual, ast.Name) and actual.id in self.shape_sym_ids:
                resolved_bindings.append((pname, "shape_sym", (self.shape_sym_ids[actual.id], self.symbol_ssa[actual.id])))
            else:
                st = self._try_eval_static_sentinel(actual)
                if st is not self._NOT_STATIC:
                    resolved_bindings.append((pname, "static", st))
                else:
                    resolved_bindings.append((pname, "scalar", self._expr(actual)))

        for pname, kind, payload in resolved_bindings:
            for tbl in (self.views, self.ptrs, self.slice_bindings, self.records, self.locals, self.domain_points, self.scalars, self.static_env):
                tbl.pop(pname, None)
            if kind == "static":
                self.static_env[pname] = payload
            elif kind == "view":
                self.views[pname] = payload
            elif kind == "ptr":
                self.ptrs[pname] = payload
            elif kind == "slice":
                self.slice_bindings[pname] = payload
            elif kind == "record":
                self.records[pname] = payload
            elif kind == "local":
                self.locals[pname] = payload
            elif kind == "domain_point":
                self.domain_points[pname] = payload
            elif kind == "shape_sym":
                self.shape_sym_ids[pname], self.symbol_ssa[pname] = payload
            elif kind == "scalar":
                self.scalars[pname] = payload

    def _invoke_macro_stmt(
        self, mspec: dict[str, Any], args: list[ast.AST], keywords: list[ast.keyword]
    ) -> None:
        m_fn = ast.parse(mspec["source"]).body[0]
        assert isinstance(m_fn, ast.FunctionDef)
        n_req = len(m_fn.args.args) - len(m_fn.args.defaults)
        caller_local_links: list[tuple[LocalVar, str]] = []
        for idx, f_arg in enumerate(m_fn.args.args):
            pname = f_arg.arg
            actual = args[idx] if idx < len(args) else next((kw.value for kw in keywords if kw.arg == pname), m_fn.args.defaults[idx - n_req])
            if isinstance(actual, ast.Name) and actual.id in self.locals:
                caller_local_links.append((self.locals[actual.id], pname))
        saved = (
            dict(self.scalars),
            dict(self.static_env),
            dict(self.views),
            dict(self.ptrs),
            dict(self.slice_bindings),
            dict(self.records),
            dict(self.locals),
            dict(self.domain_points),
            dict(self.contraction_axis_hints),
        )
        for k, v in (mspec.get("env") or {}).items():
            self._ingest_env_entry(k, v)
        self._bind_macro_arguments(m_fn, args, keywords)
        self._prescan_contraction_axes(m_fn.body)
        try:
            for s in m_fn.body:
                if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                    continue
                self._import_stmt(s)
            for caller_loc, pname in caller_local_links:
                if pname in self.locals:
                    inner_loc = self.locals[pname]
                    caller_loc.val = inner_loc.val
                    caller_loc.pinned_axes = inner_loc.pinned_axes
                    caller_loc.validity_mask = inner_loc.validity_mask
        finally:
            (
                self.scalars,
                self.static_env,
                self.views,
                self.ptrs,
                self.slice_bindings,
                self.records,
                self.locals,
                self.domain_points,
                self.contraction_axis_hints,
            ) = saved

    def _invoke_macro_for_values(
        self, mspec: dict[str, Any], args: list[ast.AST], keywords: list[ast.keyword]
    ) -> list[Any]:
        m_fn = ast.parse(mspec["source"]).body[0]
        assert isinstance(m_fn, ast.FunctionDef)
        if not self._macro_needs_helper_region(mspec, m_fn):
            val = self._expand_macro_expr(mspec, args, keywords, (), (), {}, None)
            return [val]

        # Structured `tl_tile.helper` region supporting returns through if / serial / level!
        outer_keys = list(self.locals.keys())
        for ok in outer_keys:
            self._ensure_local_initialized(self.locals[ok])
        mutated_outer = [ok for ok in outer_keys if ok in self._find_mutated_names_raw(m_fn.body)]
        carried_init = [self.locals[ok].val for ok in mutated_outer]

        saved_lines = self.lines
        saved_indent = self._indent
        saved_state = (
            dict(self.scalars),
            dict(self.static_env),
            dict(self.views),
            dict(self.ptrs),
            dict(self.slice_bindings),
            dict(self.records),
            {k: v.clone() for k, v in self.locals.items()},
            dict(self.domain_points),
        )

        for k, v in (mspec.get("env") or {}).items():
            self._ingest_env_entry(k, v)
        self._bind_macro_arguments(m_fn, args, keywords)

        h_lines: list[str] = []
        self.lines = h_lines
        self._indent = saved_indent + 2
        ctx: dict[str, Any] = {
            "mutated_outer": mutated_outer,
            "carried_init": carried_init,
            "ret_specs": None,  # list of (kind, meta, mlir_ty, weft_ty_str)
        }
        self._helper_stack.append(ctx)
        try:
            for s in m_fn.body:
                if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                    continue
                self._import_stmt(s)
        finally:
            self._helper_stack.pop()
            self.lines = saved_lines
            self._indent = saved_indent
            (
                self.scalars,
                self.static_env,
                self.views,
                self.ptrs,
                self.slice_bindings,
                self.records,
                self.locals,
                self.domain_points,
            ) = saved_state

        if ctx["ret_specs"] is None:
            raise ValueError(f"helper {mspec['name']!r} has no typed return path")

        ret_specs: list[tuple[str, Any, str, str]] = ctx["ret_specs"]
        all_mlir_tys = [rs[2] for rs in ret_specs] + [iv.mlir_type for iv in carried_init if iv is not None]
        all_weft_strs = [rs[3] for rs in ret_specs] + [iv.weft_type_str for iv in carried_init if iv is not None]
        n_total = len(all_mlir_tys)
        h_base = self.fresh_ssa("hlp") if n_total else ""
        lhs_prefix = f"{h_base} = " if n_total == 1 else (f"{h_base}:{n_total} = " if n_total > 1 else "")

        self.emit(
            f'{lhs_prefix}"tl_tile.helper"() <{{'
            f"name = {json.dumps(mspec['name'])}, "
            f"noinline = {'true' if mspec.get('noinline') else 'false'}, "
            f"res_types_str = {format_str_array(all_weft_strs)}"
            f"}}>({{"
        )
        self.lines.extend(h_lines)
        self.lines.append("  " * (self._indent + 2) + '"tl_tile.helper_end"() : () -> ()')
        self.emit(f"}}) : () -> ({', '.join(all_mlir_tys)})")

        n_ret = len(ret_specs)
        for idx, (ok, init_v) in enumerate(zip(mutated_outer, carried_init)):
            assert init_v is not None
            pos = n_ret + idx
            r_nm = h_base if n_total == 1 else f"{h_base}#{pos}"
            self.locals[ok].val = SSAVal(r_nm, init_v.dtype, init_v.shape, init_v.axes, init_v.elem_encoding)

        results: list[Any] = []
        for idx, (rkind, rmeta, _mty, _wstr) in enumerate(ret_specs):
            r_nm = h_base if n_total == 1 else f"{h_base}#{idx}"
            if rkind == "view":
                vw_proto: ViewRef = rmeta
                results.append(
                    ViewRef(
                        r_nm,
                        vw_proto.param_name,
                        vw_proto.slot,
                        vw_proto.elem_dtype,
                        vw_proto.encoding_kind,
                        vw_proto.layout_id,
                        vw_proto.encoding_params,
                        vw_proto.shape,
                        vw_proto.decl_dims,
                        vw_proto.axes,
                        schema=vw_proto.schema,
                        is_slice=vw_proto.is_slice,
                        field_record_elements=vw_proto.field_record_elements,
                        origin_slots=vw_proto.origin_slots,
                    )
                )
            elif rkind == "record":
                rec_proto: RecordVar = rmeta
                results.append(
                    RecordVar(
                        rec_proto.name,
                        SSAVal(r_nm, "u8", rec_proto.val.shape, rec_proto.val.axes, rec_proto.val.elem_encoding),
                        rec_proto.schema,
                        rec_proto.encoding_kind,
                        rec_proto.layout_id,
                        rec_proto.encoding_params,
                    )
                )
            else:
                v_proto: SSAVal = rmeta
                results.append(SSAVal(r_nm, v_proto.dtype, v_proto.shape, v_proto.axes, v_proto.elem_encoding))
        return results

    def _bind_macro_return_item(self, target_name: str, item: Any) -> None:
        if isinstance(item, ViewRef):
            self.views[target_name] = item
        elif isinstance(item, RecordVar):
            item.name = target_name
            self.records[target_name] = item
        elif isinstance(item, SSAVal):
            if item.shape:
                self.locals[target_name] = LocalVar(
                    target_name, item.dtype, item.shape, "local", val=item, pinned_axes=item.axes
                )
            elif target_name in self.locals:
                self._set_local_val(self.locals[target_name], item)
            else:
                self.scalars[target_name] = item

    def _import_helper_return(self, stmt: ast.Return) -> None:
        if not self._helper_stack:
            raise ValueError("return statement outside @T.macro helper")
        ctx = self._helper_stack[-1]
        elts = (
            []
            if stmt.value is None
            else (list(stmt.value.elts) if isinstance(stmt.value, (ast.Tuple, ast.List)) else [stmt.value])
        )

        cur_specs: list[tuple[str, Any, str, str]] = []
        op_names: list[str] = []
        op_mlir_tys: list[str] = []
        op_weft_strs: list[str] = []

        for idx, elt in enumerate(elts):
            if isinstance(elt, ast.Name) and elt.id in self.views:
                vw = self.views[elt.id]
                cur_specs.append(("view", vw, "index", vw.weft_type_str))
                op_names.append(vw.ssa_name)
                op_mlir_tys.append("index")
                op_weft_strs.append(vw.weft_type_str)
            elif self._is_view_rooted(elt):
                vw = self._materialize_slice_as_viewref(self._parse_view_region(elt))
                cur_specs.append(("view", vw, "index", vw.weft_type_str))
                op_names.append(vw.ssa_name)
                op_mlir_tys.append("index")
                op_weft_strs.append(vw.weft_type_str)
            elif isinstance(elt, ast.Name) and elt.id in self.records:
                rec = self.records[elt.id]
                cur_specs.append(("record", rec, rec.val.mlir_type, rec.val.weft_type_str))
                op_names.append(rec.val.name)
                op_mlir_tys.append(rec.val.mlir_type)
                op_weft_strs.append(rec.val.weft_type_str)
            elif self._is_local_ref(elt):
                v, _ = self._read_local_region(elt)
                if ctx["ret_specs"] is not None and idx < len(ctx["ret_specs"]):
                    exp_kind, exp_meta, _, _ = ctx["ret_specs"][idx]
                    if exp_kind == "value" and isinstance(exp_meta, SSAVal):
                        if v.dtype != exp_meta.dtype or v.shape != exp_meta.shape:
                            raise ValueError("helper return paths must preserve dtype and logical shape")
                        v = self.emit_reshape(v, exp_meta.shape, exp_meta.axes)
                cur_specs.append(("value", v, v.mlir_type, v.weft_type_str))
                op_names.append(v.name)
                op_mlir_tys.append(v.mlir_type)
                op_weft_strs.append(v.weft_type_str)
            else:
                v = self._expr(elt)
                if ctx["ret_specs"] is not None and idx < len(ctx["ret_specs"]):
                    exp_kind, exp_meta, _, _ = ctx["ret_specs"][idx]
                    if exp_kind == "value" and isinstance(exp_meta, SSAVal):
                        v = self.emit_cast(v, exp_meta.dtype)
                        v = self.emit_reshape(v, exp_meta.shape, exp_meta.axes)
                cur_specs.append(("value", v, v.mlir_type, v.weft_type_str))
                op_names.append(v.name)
                op_mlir_tys.append(v.mlir_type)
                op_weft_strs.append(v.weft_type_str)

        if ctx["ret_specs"] is None:
            ctx["ret_specs"] = cur_specs
        else:
            prev_specs = ctx["ret_specs"]
            if len(cur_specs) != len(prev_specs):
                raise ValueError("helper return paths must preserve result count")
            for (ck, cm, _cmty, cwstr), (pk, pm, _pmty, pwstr) in zip(cur_specs, prev_specs):
                if ck != pk or cwstr != pwstr:
                    if ck == "view" or pk == "view" or ck == "record" or pk == "record":
                        raise ValueError("helper return paths must preserve Encoding and logical axis identity")
                    raise ValueError("helper return paths must preserve dtype and logical shape")
                if ck == "view" and isinstance(cm, ViewRef) and isinstance(pm, ViewRef):
                    merged = tuple(sorted(set(pm.origin_slots) | set(cm.origin_slots)))
                    pm.origin_slots = merged

        for ok, init_v in zip(ctx["mutated_outer"], ctx["carried_init"]):
            assert init_v is not None
            fv = self._ensure_local_initialized(self.locals[ok])
            fv = self.emit_cast(fv, init_v.dtype)
            fv = self.emit_reshape(fv, init_v.shape, init_v.axes)
            op_names.append(fv.name)
            op_mlir_tys.append(fv.mlir_type)
            op_weft_strs.append(fv.weft_type_str)

        self.emit(
            f'"tl_tile.helper_return"({", ".join(op_names)}) <{{'
            f"val_types_str = {format_str_array(op_weft_strs)}"
            f"}}>: ({', '.join(op_mlir_tys)}) -> ()"
        )

    # ------------------------------------------------------------------
    # `T.Parallel(...)` Vectorized Tile & Masked Pointer Body Import
    # ------------------------------------------------------------------
    def _import_parallel_for(self, stmt: ast.For) -> None:
        assert isinstance(stmt.iter, ast.Call)
        extents = tuple(int(self._eval_static(a)) for a in stmt.iter.args)
        if isinstance(stmt.target, ast.Name):
            iter_vars = (stmt.target.id,)
        elif isinstance(stmt.target, (ast.Tuple, ast.List)):
            iter_vars = tuple(e.id for e in stmt.target.elts if isinstance(e, ast.Name))
        else:
            raise ValueError("invalid T.Parallel loop target")
        if len(iter_vars) != len(extents):
            raise ValueError(f"T.Parallel target variables {iter_vars} do not match extents {extents}")

        par_axes = self._resolve_parallel_axes(iter_vars, extents, stmt.body)
        par_coord_map: dict[str, tuple[int, int]] = {
            var_name: (ext, ax) for var_name, ext, ax in zip(iter_vars, extents, par_axes)
        }
        used_as_value = self._parallel_vars_used_as_values(stmt.body, set(iter_vars), par_coord_map)

        saved_scalars = dict(self.scalars)
        par_local_vars: set[str] = set()
        for var_name, ext, ax in zip(iter_vars, extents, par_axes):
            if var_name in used_as_value:
                iota_ssa = self.fresh_ssa(f"lane_{var_name}_")
                u32_ty = mlir_tensor_type((ext,), "u32")
                self.emit(
                    f'{iota_ssa} = "tl_tile.iota"() <{{axis = {ax} : i64, end = {ext} : i64, start = 0 : i64}}> : () -> {u32_ty}'
                )
                u32_val = SSAVal(iota_ssa, "u32", (ext,), (ax,))
                self.nonneg_u32_map[iota_ssa] = u32_val
                i32_val = self.emit_cast(u32_val, "i32")
                self.nonneg_u32_map[i32_val.name] = u32_val
                self.scalars[var_name] = i32_val

        saved_par_axes = set(self.active_parallel_axes)
        self.active_parallel_axes.update(par_axes)
        try:
            self._import_parallel_stmts(stmt.body, extents, par_axes, par_coord_map, par_local_vars, active_mask=None)
        finally:
            self.active_parallel_axes = saved_par_axes
            self.scalars = saved_scalars
            for pvar in par_local_vars:
                self.locals.pop(pvar, None)

    def _expr_is_iter_alias(self, node: ast.AST, target_var: str, aliases: dict[str, str]) -> bool:
        node = self._unwrap_static_ifexp(node)
        if isinstance(node, ast.Name):
            cur = node.id
            seen: set[str] = set()
            while cur in aliases and cur not in seen:
                seen.add(cur)
                cur = aliases[cur]
            return cur == target_var
        if isinstance(node, ast.Call):
            cn = _t_call_name(node)
            if cn == "cast" and len(node.args) >= 1:
                return self._expr_is_iter_alias(node.args[0], target_var, aliases)
            if cn in _CANON_DTYPE and len(node.args) == 1:
                return self._expr_is_iter_alias(node.args[0], target_var, aliases)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub)):
            if isinstance(node.op, ast.Add):
                l0 = self._try_eval_static(node.left)
                if isinstance(l0, int) and l0 == 0:
                    return self._expr_is_iter_alias(node.right, target_var, aliases)
            r0 = self._try_eval_static(node.right)
            if isinstance(r0, int) and r0 == 0:
                return self._expr_is_iter_alias(node.left, target_var, aliases)
        return False

    def _resolve_parallel_axes(
        self, iter_vars: tuple[str, ...], extents: tuple[int, ...], stmts: list[ast.stmt]
    ) -> tuple[int, ...]:
        aliases: dict[str, str] = {}
        for s in stmts:
            if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                lhs_nm = s.targets[0].id
                for iv in iter_vars:
                    if self._expr_is_iter_alias(s.value, iv, aliases):
                        aliases[lhs_nm] = iv
                        break

        aug_targets: set[int] = set()
        for node in ast.walk(ast.Module(body=stmts, type_ignores=[])):
            if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Subscript):
                aug_targets.add(id(node.target))

        used_axes: set[int] = set(self.active_parallel_axes)
        named_set: set[int] = set(self.named_axes.values())
        chosen: list[int] = []

        for iv, ext in zip(iter_vars, extents):
            candidates: set[int] = set()
            destinations: set[int] = set()
            sources: set[int] = set()
            compressed_sources: set[int] = set()

            for node in ast.walk(ast.Module(body=stmts, type_ignores=[])):
                if not isinstance(node, ast.Subscript):
                    continue
                raw_subs = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                loc_shape: tuple[int, ...] | None = None
                loc_axes: tuple[int | None, ...] | None = None
                has_val = False
                frec: int | None = None

                if isinstance(node.value, ast.Name) and node.value.id in self.locals:
                    loc = self.locals[node.value.id]
                    if not loc.shape or len(raw_subs) != len(loc.shape):
                        continue
                    loc_shape = loc.shape
                    has_val = loc.val is not None
                    frec = loc.field_record_elements
                    if loc.val is not None and len(loc.val.axes) == len(loc.shape):
                        loc_axes = loc.val.axes
                    elif loc.pinned_axes is not None and len(loc.pinned_axes) == len(loc.shape):
                        loc_axes = loc.pinned_axes
                    else:
                        loc_axes = tuple(
                            self.contraction_axis_hints.get((loc.name, d - len(loc.shape)))
                            for d in range(len(loc.shape))
                        )
                elif (
                    isinstance(node.value, ast.Attribute)
                    and isinstance(node.value.value, ast.Name)
                    and node.value.value.id in self.records
                ):
                    rec = self.records[node.value.value.id]
                    fld = next((f for f in rec.schema.fields if f.name == node.value.attr), None)
                    if fld is not None:
                        f_sh = rec.val.shape[:-1] + tuple(int(x) for x in fld.shape)
                        if f_sh and len(raw_subs) == len(f_sh):
                            loc_shape = f_sh
                            loc_axes = (
                                tuple(rec.val.axes[:-1])
                                + tuple(None for _ in fld.shape[:-1])
                                + (tuple(rec.val.axes[-1:]) if fld.shape else ())
                            )
                            has_val = True
                            frec = rec.schema.elements if fld.shape else None

                if loc_shape is None or loc_axes is None:
                    continue

                is_aug = id(node) in aug_targets
                is_store = isinstance(node.ctx, ast.Store) or is_aug
                is_load = isinstance(node.ctx, ast.Load) or is_aug

                for dim, (sub_e, dim_sz) in enumerate(zip(raw_subs, loc_shape)):
                    ax_cand = loc_axes[dim]
                    if ax_cand is None or dim_sz != ext:
                        continue
                    if not self._expr_is_iter_alias(sub_e, iv, aliases):
                        continue
                    candidates.add(ax_cand)
                    if is_store:
                        destinations.add(ax_cand)
                    if is_load and has_val:
                        sources.add(ax_cand)
                        if frec is not None and dim == len(loc_shape) - 1 and dim_sz < frec:
                            compressed_sources.add(ax_cand)

            named = (candidates & named_set) - used_axes
            picked: int | None = None
            if len(named) == 1 and named <= compressed_sources:
                computed = (sources - compressed_sources) - used_axes
                if len(computed) == 1:
                    picked = next(iter(computed))
            if picked is None and len(named) == 1:
                picked = next(iter(named))
            if picked is None and not named:
                src_avail = sources - used_axes
                dst_avail = destinations - used_axes
                cand_avail = candidates - used_axes
                if len(src_avail) == 1:
                    picked = next(iter(src_avail))
                elif len(dst_avail) == 1:
                    picked = next(iter(dst_avail))
                elif len(cand_avail) == 1:
                    picked = next(iter(cand_avail))
            if (
                picked is None
                and len(extents) == 1
                and self.active_domain.domain_id != 0
                and ext == self.active_domain.partition
                and self.active_domain.axis_id not in used_axes
            ):
                picked = self.active_domain.axis_id
            if picked is None:
                picked = self.fresh_axis()
            used_axes.add(picked)
            chosen.append(picked)

        return tuple(chosen)

    def _parallel_vars_used_as_values(
        self, stmts: list[ast.stmt], pvars: set[str], par_coord_map: dict[str, tuple[int, int]]
    ) -> set[str]:
        used: set[str] = set()

        class _ValUse(ast.NodeVisitor):
            def __init__(self, outer: TileASTImporter) -> None:
                self.outer = outer

            def visit_Subscript(self, node: ast.Subscript) -> None:
                if isinstance(node.value, ast.Name) and node.value.id in self.outer.locals:
                    loc = self.outer.locals[node.value.id]
                    raw_subs = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                    if (
                        len(raw_subs) == len(loc.shape)
                        and loc.field_record_elements is None
                        and all(
                            isinstance(e, ast.Name)
                            and e.id in par_coord_map
                            and par_coord_map[e.id][0] == dim_sz
                            for e, dim_sz in zip(raw_subs, loc.shape)
                        )
                        and len({e.id for e in raw_subs if isinstance(e, ast.Name)}) == len(raw_subs)
                    ):
                        return
                self.generic_visit(node)

            def visit_Name(self, node: ast.Name) -> None:
                if isinstance(node.ctx, ast.Load) and node.id in pvars:
                    used.add(node.id)

        v = _ValUse(self)
        for s in stmts:
            v.visit(s)
        return used

    def _collect_rhs_validity_mask(
        self, rhs_ast: ast.AST, extents: tuple[int, ...], par_axes: tuple[int, ...]
    ) -> SSAVal | None:
        acc_mask: SSAVal | None = None
        seen_locs: set[str] = set()
        for node in ast.walk(rhs_ast):
            if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
                lname = node.value.id
                if lname in self.locals and lname not in seen_locs:
                    seen_locs.add(lname)
                    loc = self.locals[lname]
                    if loc.validity_mask is not None and loc.validity_mask.shape == extents:
                        m = self.emit_reshape(loc.validity_mask, extents, par_axes)
                        acc_mask = m if acc_mask is None else self.emit_binary(acc_mask, m, "and")
        return acc_mask

    def _import_parallel_stmts(
        self,
        stmts: list[ast.stmt],
        extents: tuple[int, ...],
        par_axes: tuple[int, ...],
        par_coord_map: dict[str, tuple[int, int]],
        par_local_vars: set[str],
        active_mask: SSAVal | None,
    ) -> None:
        for s in stmts:
            if isinstance(s, ast.Pass):
                continue
            if isinstance(s, ast.Expr) and isinstance(s.value, ast.Call):
                cn = _t_call_name(s.value)
                if cn in _ATOMIC_CALLS:
                    self._emit_atomic_call(cn, s.value, extents, par_axes, par_coord_map, active_mask)
                    continue

            if isinstance(s, ast.If):
                st_cond = self._try_eval_static(s.test)
                if isinstance(st_cond, bool):
                    chosen = s.body if st_cond else s.orelse
                    self._import_parallel_stmts(chosen, extents, par_axes, par_coord_map, par_local_vars, active_mask)
                    continue
                cond = self._expr_parallel(s.test, extents, par_axes, par_coord_map, active_mask)
                then_mask = self.emit_binary(active_mask, cond, "and") if active_mask is not None else cond
                self._import_parallel_stmts(s.body, extents, par_axes, par_coord_map, par_local_vars, then_mask)
                if s.orelse:
                    false_c = self.emit_const(False, "i1")
                    inv_cond = self.emit_compare(cond, false_c, "eq")
                    else_mask = self.emit_binary(active_mask, inv_cond, "and") if active_mask is not None else inv_cond
                    self._import_parallel_stmts(s.orelse, extents, par_axes, par_coord_map, par_local_vars, else_mask)
                continue

            if (
                isinstance(s, ast.Assign)
                and len(s.targets) == 1
                and isinstance(s.targets[0], (ast.Tuple, ast.List))
                and isinstance(s.value, (ast.Tuple, ast.List))
                and len(s.targets[0].elts) == len(s.value.elts)
            ):
                expanded = [ast.Assign(targets=[te], value=ve) for te, ve in zip(s.targets[0].elts, s.value.elts)]
                self._import_parallel_stmts(expanded, extents, par_axes, par_coord_map, par_local_vars, active_mask)
                continue

            if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Name):
                desugared = ast.Assign(
                    targets=[ast.Name(id=s.target.id, ctx=ast.Store())],
                    value=ast.BinOp(left=ast.Name(id=s.target.id, ctx=ast.Load()), op=s.op, right=s.value),
                )
                self._import_parallel_stmts([desugared], extents, par_axes, par_coord_map, par_local_vars, active_mask)
                continue

            if isinstance(s, ast.Assign) and len(s.targets) == 1:
                tgt = s.targets[0]
                # Per-lane `T.alloc_var` inside `T.Parallel` (Test #33)!
                if isinstance(tgt, ast.Name) and _t_call_name(s.value) == "alloc_var":
                    assert isinstance(s.value, ast.Call)
                    dt = canon_dtype(self._eval_static(s.value.args[0]))
                    init_node = next((kw.value for kw in s.value.keywords if kw.arg == "init"), None)
                    init_v = (
                        self._expr_parallel(init_node, extents, par_axes, par_coord_map, active_mask)
                        if init_node is not None
                        else self.emit_const(0.0 if is_float_dt(dt) else 0, dt)
                    )
                    init_v = self.emit_reshape(self.emit_cast(init_v, dt), extents, par_axes)
                    self.locals[tgt.id] = LocalVar(tgt.id, dt, extents, "local", val=init_v, pinned_axes=par_axes)
                    par_local_vars.add(tgt.id)
                    continue

                rhs = self._expr_parallel(s.value, extents, par_axes, par_coord_map, active_mask)
                if isinstance(tgt, ast.Name):
                    if tgt.id in self.locals:
                        loc = self.locals[tgt.id]
                        rhs_tile = self.emit_reshape(self.emit_cast(rhs, loc.dtype), extents, par_axes)
                        if active_mask is not None:
                            prev = self._ensure_local_initialized(loc)
                            prev_tile = self.emit_reshape(prev, extents, par_axes)
                            rhs_tile = self.emit_select(active_mask, rhs_tile, prev_tile)
                        loc.shape = extents
                        loc.pinned_axes = par_axes
                        self._set_local_val(loc, rhs_tile)
                    else:
                        self.scalars[tgt.id] = rhs
                    continue

                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                    bname = tgt.value.id
                    if bname in self.locals:
                        loc = self.locals[bname]
                        self._check_mutable_local(loc)
                        rhs_cast = self.emit_cast(rhs, loc.dtype)
                        inh_mask = self._collect_rhs_validity_mask(s.value, extents, par_axes)
                        # Check if writing to a slice/offset of a larger local tile (e.g. `scores[r, base + k] = ...`)
                        raw_subs = list(tgt.slice.elts) if isinstance(tgt.slice, ast.Tuple) else [tgt.slice]
                        direct_full = (
                            len(raw_subs) == len(loc.shape)
                            and all(
                                isinstance(e, ast.Name)
                                and e.id in par_coord_map
                                and par_coord_map[e.id][0] == dim_sz
                                for e, dim_sz in zip(raw_subs, loc.shape)
                            )
                            and len({e.id for e in raw_subs if isinstance(e, ast.Name)}) == len(raw_subs)
                        )
                        if direct_full:
                            sub_ax = tuple(par_coord_map[e.id][1] for e in raw_subs if isinstance(e, ast.Name))
                            target_axes = (
                                loc.pinned_axes
                                if (loc.is_state or loc.val is not None)
                                and loc.pinned_axes is not None
                                and len(loc.pinned_axes) == len(loc.shape)
                                else sub_ax
                            )
                            rhs_tile = self.emit_reshape(rhs_cast, loc.shape, sub_ax)
                            if target_axes != sub_ax:
                                rhs_tile = self.emit_reshape(rhs_tile, loc.shape, target_axes)
                            if active_mask is not None:
                                prev = self._ensure_local_initialized(loc)
                                prev_aligned = self.emit_reshape(prev, loc.shape, target_axes)
                                msk_aligned = self.emit_reshape(active_mask, loc.shape, target_axes)
                                rhs_tile = self.emit_select(msk_aligned, rhs_tile, prev_aligned)
                                inh_mask = None
                            loc.pinned_axes = target_axes
                            self._set_local_val(loc, rhs_tile, validity_mask=inh_mask)
                        else:
                            # Gather/index update into `loc`
                            orig = self._ensure_local_initialized(loc)
                            if active_mask is not None:
                                old_v = self._expr_parallel(tgt, extents, par_axes, par_coord_map, active_mask)
                                rhs_cast = self.emit_select(active_mask, rhs_cast, old_v)
                            idx_ops: list[SSAVal] = []
                            idx_tys: list[str] = []
                            sels: list[str] = []
                            upd_sh: tuple[int, ...] = ()
                            upd_ax: tuple[int, ...] = ()
                            for se in raw_subs:
                                iv = self._expr_parallel(se, extents, par_axes, par_coord_map, active_mask)
                                if iv.shape:
                                    iv_u32 = self.emit_cast(iv, "u32")
                                    sels.append("gather")
                                    idx_ops.append(iv_u32)
                                    idx_tys.append(iv_u32.weft_type_str)
                                    upd_sh, upd_ax = self._unify_domain(SSAVal("", "u32", upd_sh, upd_ax), iv_u32)
                                else:
                                    iv_idx = self.emit_cast(iv, "index")
                                    sels.append("index")
                                    idx_ops.append(iv_idx)
                                    idx_tys.append("index")
                            v_upd = self.emit_reshape(self.emit_cast(rhs_cast, loc.dtype), upd_sh, upd_ax)
                            ssa = self.fresh_ssa("pupd")
                            ops = ", ".join([orig.name, v_upd.name, *(o.name for o in idx_ops)])
                            tys = ", ".join([orig.mlir_type, v_upd.mlir_type, *(o.mlir_type for o in idx_ops)])
                            self.emit(
                                f'{ssa} = "tl_tile.update"({ops}) <{{'
                                f"index_types = {format_str_array(idx_tys)}, "
                                f"orig_axes = {format_i64_array(orig.axes)}, "
                                f"selectors = {format_str_array(sels)}, "
                                f"val_axes = {format_i64_array(upd_ax)}"
                                f"}}>: ({tys}) -> {orig.mlir_type}"
                            )
                            loc.val = SSAVal(ssa, loc.dtype, orig.shape, orig.axes)
                        continue

                    if bname in self.ptrs:
                        ptr = self.ptrs[bname]
                        if ptr.slot >= 0:
                            self.actual_slot_writes.add(ptr.slot)
                        off_i64, msk_val = self._compute_ptr_scalar_or_parallel_offset(
                            ptr, tgt.slice, extents, par_axes, par_coord_map, active_mask
                        )
                        val_tile = self.emit_reshape(self.emit_cast(rhs, ptr.elem_dtype), extents, par_axes)
                        self.emit(
                            f'"tl_tile.ptr_store"({ptr.ssa_name}, {off_i64.name}, {msk_val.name}, {val_tile.name}) <{{'
                            f"axes = {format_i64_array(par_axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
                            f"}}>: (index, {off_i64.mlir_type}, {msk_val.mlir_type}, {val_tile.mlir_type}) -> ()"
                        )
                        continue

            if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Subscript) and isinstance(s.target.value, ast.Name):
                bname = s.target.value.id
                rhs = self._expr_parallel(s.value, extents, par_axes, par_coord_map, active_mask)
                if bname in self.locals:
                    loc = self.locals[bname]
                    self._check_mutable_local(loc)
                    prev = self._ensure_local_initialized(loc)
                    prev_aligned = self.emit_reshape(prev, extents, par_axes)
                    updated = self.emit_binary(prev_aligned, rhs, self._binop_kind(s.op))
                    updated = self.emit_reshape(self.emit_cast(updated, loc.dtype), extents, par_axes)
                    eff_mask = active_mask
                    rhs_mask = self._collect_rhs_validity_mask(s.value, extents, par_axes)
                    if rhs_mask is not None:
                        eff_mask = rhs_mask if eff_mask is None else self.emit_binary(eff_mask, rhs_mask, "and")
                    if eff_mask is not None:
                        updated = self.emit_select(eff_mask, updated, prev_aligned)
                    self._set_local_val(loc, updated)
                    continue
                if bname in self.ptrs:
                    ptr = self.ptrs[bname]
                    if ptr.slot >= 0:
                        self.actual_slot_reads.add(ptr.slot)
                        self.actual_slot_writes.add(ptr.slot)
                    off_i64, msk_val = self._compute_ptr_scalar_or_parallel_offset(
                        ptr, s.target.slice, extents, par_axes, par_coord_map, active_mask
                    )
                    z_sc = self.emit_const(0.0 if is_float_dt(ptr.elem_dtype) else 0, ptr.elem_dtype)
                    other = self.emit_fill_tile(z_sc, extents, par_axes)
                    out_ty = mlir_tensor_type(extents, ptr.elem_dtype)
                    ld_ssa = self.fresh_ssa("pld_aug")
                    self.emit(
                        f'{ld_ssa} = "tl_tile.ptr_load"({ptr.ssa_name}, {off_i64.name}, {msk_val.name}, {other.name}) <{{'
                        f"axes = {format_i64_array(par_axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
                        f"}}>: (index, {off_i64.mlir_type}, {msk_val.mlir_type}, {other.mlir_type}) -> {out_ty}"
                    )
                    prev_p = SSAVal(ld_ssa, ptr.elem_dtype, extents, par_axes)
                    upd_p = self.emit_reshape(
                        self.emit_cast(self.emit_binary(prev_p, rhs, self._binop_kind(s.op)), ptr.elem_dtype),
                        extents,
                        par_axes,
                    )
                    self.emit(
                        f'"tl_tile.ptr_store"({ptr.ssa_name}, {off_i64.name}, {msk_val.name}, {upd_p.name}) <{{'
                        f"axes = {format_i64_array(par_axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
                        f"}}>: (index, {off_i64.mlir_type}, {msk_val.mlir_type}, {upd_p.mlir_type}) -> ()"
                    )
                    continue

            raise ValueError(f"unsupported statement inside T.Parallel: {ast.dump(s)}")

    # ------------------------------------------------------------------
    # Expression Evaluation (Scalar & Vectorized Tile SSA)
    # ------------------------------------------------------------------
    def _expr_index(self, node: ast.AST) -> SSAVal:
        st = self._try_eval_static(node)
        if isinstance(st, int):
            return self.emit_const(st, "index")
        v = self._expr(node)
        return self.emit_cast(v, "index")

    def _expr(self, node: ast.AST) -> SSAVal:
        return self._expr_parallel(node, (), (), {}, None)

    def _expr_parallel(
        self,
        node: ast.AST,
        par_extents: tuple[int, ...],
        par_axes: tuple[int, ...],
        par_coord_map: dict[str, tuple[int, int]],
        active_mask: SSAVal | None,
    ) -> SSAVal:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return self.emit_const(node.value, "i1")
            if isinstance(node.value, int):
                return self.emit_const(node.value, "i64")
            if isinstance(node.value, float):
                return self.emit_const(node.value, "f32")
            raise ValueError(f"unsupported constant literal: {node.value!r}")

        if isinstance(node, ast.Name):
            if node.id in self.scalars:
                return self.scalars[node.id]
            if node.id in self.locals:
                loc = self.locals[node.id]
                v = self._ensure_local_initialized(loc)
                if not loc.shape or set(v.axes) <= set(par_axes):
                    return v
                return v
            if node.id in self.symbol_ssa:
                return self.emit_cast(self.symbol_ssa[node.id], "i64")
            if node.id in self.static_env:
                sv = self.static_env[node.id]
                if isinstance(sv, dict) and sv.get("__tl_kind__") == "symbolic_dim":
                    sname = str(sv["name"])
                    if sname in self.symbol_ssa:
                        return self.emit_cast(self.symbol_ssa[sname], "i64")
                    if sname in self.scalars:
                        return self.scalars[sname]
                if isinstance(sv, bool):
                    return self.emit_const(sv, "i1")
                if isinstance(sv, int):
                    return self.emit_const(sv, "i64")
                if isinstance(sv, float):
                    return self.emit_const(sv, "f32")
            raise KeyError(f"unbound variable in @T.prim_func expression: {node.id!r}")

        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in self.records:
            rec = self.records[node.value.id]
            f_val, _ = self.emit_field_on_record(rec, node.attr)
            return f_val

        if isinstance(node, ast.Subscript):
            # Support `x.d[()]` where `x.d` is a record field!
            if isinstance(node.value, ast.Attribute) and isinstance(node.value.value, ast.Name) and node.value.value.id in self.records:
                f_val, frec = self.emit_field_on_record(self.records[node.value.value.id], node.value.attr)
                tmp_nm = f"__rf_tmp_{self._ssa_counter}"
                self.locals[tmp_nm] = LocalVar(
                    tmp_nm, f_val.dtype, f_val.shape, "local", val=f_val, pinned_axes=f_val.axes, field_record_elements=frec
                )
                try:
                    return self._expr_parallel(
                        ast.Subscript(value=ast.Name(id=tmp_nm, ctx=ast.Load()), slice=node.slice, ctx=ast.Load()),
                        par_extents,
                        par_axes,
                        par_coord_map,
                        active_mask,
                    )
                finally:
                    self.locals.pop(tmp_nm, None)

            if isinstance(node.value, ast.Name):
                bname = node.value.id
                if bname in self.locals:
                    loc = self.locals[bname]
                    val = self._ensure_local_initialized(loc)
                    if not val.shape or (isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 0):
                        return self.emit_reshape(val, (), ()) if val.shape == (1,) else val
                    raw_subs = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                    if val.shape == (1,) and len(raw_subs) == 1 and self._try_eval_static(raw_subs[0]) == 0:
                        return self.emit_reshape(val, (), ())
                    if par_coord_map and len(raw_subs) == len(val.shape):
                        sub_axes: list[int] = []
                        matched = True
                        for pos_i, sub_e in enumerate(raw_subs):
                            if isinstance(sub_e, ast.Name) and sub_e.id in par_coord_map and par_coord_map[sub_e.id][0] == val.shape[pos_i]:
                                sub_axes.append(par_coord_map[sub_e.id][1])
                            else:
                                matched = False
                                break
                        if matched and (loc.field_record_elements is None or tuple(sub_axes) == val.axes):
                            return self.emit_reshape(val, val.shape, tuple(sub_axes))

                    selectors: list[str] = []
                    idx_ops: list[SSAVal] = []
                    idx_tys: list[str] = []
                    out_sh: tuple[int, ...] = ()
                    out_ax: tuple[int, ...] = ()
                    for pos_i, sub_e in enumerate(raw_subs):
                        if (
                            isinstance(sub_e, ast.Name)
                            and sub_e.id in par_coord_map
                            and par_coord_map[sub_e.id][0] == val.shape[pos_i]
                            and (val.axes[pos_i] == par_coord_map[sub_e.id][1] or loc.field_record_elements is None)
                        ):
                            p_ext, p_ax = par_coord_map[sub_e.id]
                            selectors.append("all")
                            out_sh, out_ax = self._unify_domain(
                                SSAVal("", val.dtype, out_sh, out_ax), SSAVal("", val.dtype, (p_ext,), (p_ax,))
                            )
                            if val.axes[pos_i] != p_ax:
                                new_val_ax = list(val.axes)
                                new_val_ax[pos_i] = p_ax
                                val = self.emit_reshape(val, val.shape, tuple(new_val_ax))
                        else:
                            iv = self._expr_parallel(sub_e, par_extents, par_axes, par_coord_map, active_mask)
                            if iv.shape:
                                iv_u32 = self.emit_cast(iv, "u32")
                                selectors.append("gather")
                                idx_ops.append(iv_u32)
                                idx_tys.append(iv_u32.weft_type_str)
                                out_sh, out_ax = self._unify_domain(SSAVal("", val.dtype, out_sh, out_ax), iv_u32)
                            else:
                                iv_idx = self.emit_cast(iv, "index")
                                selectors.append("index")
                                idx_ops.append(iv_idx)
                                idx_tys.append("index")

                    if all(s == "all" for s in selectors):
                        return val
                    ssa = self.fresh_ssa("ext")
                    ops = ", ".join([val.name, *(iv.name for iv in idx_ops)])
                    tys = ", ".join([val.mlir_type, *(iv.mlir_type for iv in idx_ops)])
                    out_ty = mlir_tensor_type(out_sh, val.dtype)
                    self.emit(
                        f'{ssa} = "tl_tile.extract"({ops}) <{{'
                        f"in_axes = {format_i64_array(val.axes)}, "
                        f"index_types = {format_str_array(idx_tys)}, "
                        f"out_axes = {format_i64_array(out_ax)}, "
                        f"selectors = {format_str_array(selectors)}"
                        f"}}>: ({tys}) -> {out_ty}"
                    )
                    return SSAVal(ssa, val.dtype, out_sh, out_ax)

                if bname in self.ptrs:
                    ptr = self.ptrs[bname]
                    if ptr.slot >= 0:
                        self.actual_slot_reads.add(ptr.slot)
                    off_i64, msk_val = self._compute_ptr_scalar_or_parallel_offset(
                        ptr, node.slice, par_extents, par_axes, par_coord_map, active_mask
                    )
                    z_scalar = self.emit_const(0.0 if is_float_dt(ptr.elem_dtype) else 0, ptr.elem_dtype)
                    other_val = self.emit_fill_tile(z_scalar, off_i64.shape, off_i64.axes)
                    out_ty = mlir_tensor_type(off_i64.shape, ptr.elem_dtype)
                    ssa = self.fresh_ssa("pld")
                    self.emit(
                        f'{ssa} = "tl_tile.ptr_load"({ptr.ssa_name}, {off_i64.name}, {msk_val.name}, {other_val.name}) <{{'
                        f"axes = {format_i64_array(off_i64.axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
                        f"}}>: (index, {off_i64.mlir_type}, {msk_val.mlir_type}, {other_val.mlir_type}) -> {out_ty}"
                    )
                    return SSAVal(ssa, ptr.elem_dtype, off_i64.shape, off_i64.axes)

                if bname in self.views or bname in self.slice_bindings:
                    # Direct subscript on a dense table view (`Scale[idx]`, `Powers[m]`)!
                    vw_spec = self._parse_view_region(node.value)
                    tbl = self.emit_admit_dense(vw_spec)
                    tmp_nm = f"__vw_tbl_{self._ssa_counter}"
                    self.locals[tmp_nm] = LocalVar(tmp_nm, tbl.dtype, tbl.shape, "local", val=tbl, pinned_axes=tbl.axes)
                    try:
                        return self._expr_parallel(
                            ast.Subscript(value=ast.Name(id=tmp_nm, ctx=ast.Load()), slice=node.slice, ctx=ast.Load()),
                            par_extents,
                            par_axes,
                            par_coord_map,
                            active_mask,
                        )
                    finally:
                        self.locals.pop(tmp_nm, None)

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub) and isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, (int, float)):
                # Preserve exact negative zero `-0.0` signbit and negative constants!
                val_neg = -node.operand.value
                return self.emit_const(val_neg, "f32" if isinstance(val_neg, float) else "i64")
            v = self._expr_parallel(node.operand, par_extents, par_axes, par_coord_map, active_mask)
            if isinstance(node.op, ast.USub):
                return self.emit_unary(v, "neg")
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.Invert):
                all_ones = self.emit_const((1 << _INT_BITS[v.dtype][0]) - 1 if _INT_BITS[v.dtype][1] == "unsigned" else -1, v.dtype)
                return self.emit_binary(v, all_ones, "xor")
            if isinstance(node.op, ast.Not):
                fc = self.emit_const(False, "i1")
                return self.emit_compare(v, fc, "eq")

        if isinstance(node, ast.BinOp):
            lhs = self._expr_parallel(node.left, par_extents, par_axes, par_coord_map, active_mask)
            rhs = self._expr_parallel(node.right, par_extents, par_axes, par_coord_map, active_mask)
            if isinstance(node.op, ast.Div) and not is_float_dt(lhs.dtype) and not is_float_dt(rhs.dtype):
                lhs = self.emit_cast(lhs, "f32")
                rhs = self.emit_cast(rhs, "f32")
            return self.emit_binary(lhs, rhs, self._binop_kind(node.op))

        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            lhs = self._expr_parallel(node.left, par_extents, par_axes, par_coord_map, active_mask)
            rhs = self._expr_parallel(node.comparators[0], par_extents, par_axes, par_coord_map, active_mask)
            pred_map = {
                ast.Eq: "eq",
                ast.NotEq: "ne",
                ast.Lt: "lt",
                ast.LtE: "le",
                ast.Gt: "gt",
                ast.GtE: "ge",
            }
            for cls, pname in pred_map.items():
                if isinstance(node.ops[0], cls):
                    return self.emit_compare(lhs, rhs, pname)

        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            dyn_nodes: list[ast.AST] = []
            for v in node.values:
                st_v = self._try_eval_static(v)
                if isinstance(st_v, bool):
                    if is_and and not st_v:
                        return self.emit_const(False, "i1")
                    if (not is_and) and st_v:
                        return self.emit_const(True, "i1")
                else:
                    dyn_nodes.append(v)
            if not dyn_nodes:
                return self.emit_const(is_and, "i1")
            vals = [self._expr_parallel(v, par_extents, par_axes, par_coord_map, active_mask) for v in dyn_nodes]
            k = "and" if is_and else "or"
            acc = vals[0]
            for nxt in vals[1:]:
                acc = self.emit_binary(acc, nxt, k)
            return acc

        if isinstance(node, ast.IfExp):
            st_c = self._try_eval_static_sentinel(node.test)
            if st_c is not self._NOT_STATIC:
                return self._expr_parallel(
                    node.body if bool(st_c) else node.orelse,
                    par_extents,
                    par_axes,
                    par_coord_map,
                    active_mask,
                )
            c = self._expr_parallel(node.test, par_extents, par_axes, par_coord_map, active_mask)
            tv = self._expr_parallel(node.body, par_extents, par_axes, par_coord_map, active_mask)
            fv = self._expr_parallel(node.orelse, par_extents, par_axes, par_coord_map, active_mask)
            return self.emit_select(c, tv, fv)

        if isinstance(node, ast.Call):
            return self._expr_call(node, par_extents, par_axes, par_coord_map, active_mask)

        raise ValueError(f"unsupported expression in @T.prim_func: {ast.dump(node)}")

    def _expr_call(
        self,
        call: ast.Call,
        par_extents: tuple[int, ...],
        par_axes: tuple[int, ...],
        par_coord_map: dict[str, tuple[int, int]],
        active_mask: SSAVal | None,
    ) -> SSAVal:
        cname = _t_call_name(call)
        if cname == "float" and len(call.args) == 1:
            st_f = self._try_eval_static(call.args[0])
            if isinstance(st_f, (int, float, str)):
                return self.emit_const(float(st_f), "f32")
            v = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            return self.emit_cast(v, "f32")
        if cname == "int" and len(call.args) == 1:
            st_i = self._try_eval_static(call.args[0])
            if isinstance(st_i, (int, float, str)):
                return self.emit_const(int(st_i), "i64")
            v = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            return self.emit_cast(v, "i64")
        if cname in _ATOMIC_CALLS:
            return self._emit_atomic_call(cname, call, par_extents, par_axes, par_coord_map, active_mask)
        if cname in ("exp", "exp2", "log", "log2", "sqrt", "rsqrt", "abs", "ceil", "relu", "sigmoid", "silu", "softplus", "tanh"):
            v = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            if not is_float_dt(v.dtype) and cname != "abs":
                v = self.emit_cast(v, "f32")
            return self.emit_unary(v, cname)
        if cname in ("rint", "round"):
            v = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            return self.emit_narrow(v, v.dtype, rounding="rne", saturate=False)
        if cname == "narrow":
            v = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            dt = canon_dtype(self._eval_static(call.args[1]))
            kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
            rnd = str(self._eval_static(kw_map["rounding"])) if "rounding" in kw_map else "rne"
            sat = bool(self._eval_static(kw_map["saturation"])) if "saturation" in kw_map else False
            return self.emit_narrow(v, dt, rounding=rnd, saturate=sat)
        if cname == "bitcast":
            v = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            dt = canon_dtype(self._eval_static(call.args[1]))
            return self.emit_bitcast(v, dt)
        if cname in ("max", "min"):
            lhs = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            rhs = self._expr_parallel(call.args[1], par_extents, par_axes, par_coord_map, active_mask)
            return self.emit_binary(lhs, rhs, cname)
        if cname == "if_then_else":
            c = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            tv = self._expr_parallel(call.args[1], par_extents, par_axes, par_coord_map, active_mask)
            fv = self._expr_parallel(call.args[2], par_extents, par_axes, par_coord_map, active_mask)
            return self.emit_select(c, tv, fv)
        if cname == "cast":
            v = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            dt = canon_dtype(self._eval_static(call.args[1]))
            return self.emit_cast(v, dt)
        if cname in _CANON_DTYPE:
            v = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            return self.emit_cast(v, canon_dtype(cname))
        if cname == "ceildiv":
            a = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            b = self._expr_parallel(call.args[1], par_extents, par_axes, par_coord_map, active_mask)
            a, b = self._promote_pair(a, b)
            one = self.emit_const(1, a.dtype)
            num = self.emit_binary(a, self.emit_binary(b, one, "sub"), "add")
            return self.emit_binary(num, b, "div")
        if cname == "load":
            tmp_nm = f"__ld_expr_{self._ssa_counter}"
            self._import_load_into_name(tmp_nm, call)
            loc = self.locals.pop(tmp_nm)
            return self._ensure_local_initialized(loc)
        if cname == "extent":
            spec = self._parse_view_region(call.args[0])
            vw = self._materialize_slice_as_viewref(spec)
            kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
            ax_idx = int(self._eval_static(call.args[1] if len(call.args) >= 2 else kw_map.get("axis", ast.Constant(0))))
            ex_ssa = self.fresh_ssa("extn")
            self.emit(
                f'{ex_ssa} = "tl_tile.extent"({vw.ssa_name}) <{{axis = {ax_idx} : i64, handle_type = {json.dumps(vw.weft_type_str)}}}> : (index) -> index'
            )
            return self.emit_cast(SSAVal(ex_ssa, "index"), "i64")
        if cname in self.macros:
            mspec = self.macros[cname]
            m_fn = ast.parse(mspec["source"]).body[0]
            assert isinstance(m_fn, ast.FunctionDef)
            if not par_extents and self._macro_needs_helper_region(mspec, m_fn):
                res_list = self._invoke_macro_for_values(mspec, call.args, call.keywords)
                if len(res_list) == 1 and isinstance(res_list[0], SSAVal):
                    return res_list[0]
                raise ValueError(f"helper {cname!r} returned non-scalar/tuple in scalar expression context")
            return self._expand_macro_expr(
                mspec, call.args, call.keywords, par_extents, par_axes, par_coord_map, active_mask
            )
        raise ValueError(f"unsupported call expression in @T.prim_func: {ast.dump(call)}")

    def _expand_macro_expr(
        self,
        mspec: dict[str, Any],
        args: list[ast.AST],
        keywords: list[ast.keyword],
        par_extents: tuple[int, ...],
        par_axes: tuple[int, ...],
        par_coord_map: dict[str, tuple[int, int]],
        active_mask: SSAVal | None,
    ) -> SSAVal:
        m_fn = ast.parse(mspec["source"]).body[0]
        assert isinstance(m_fn, ast.FunctionDef)
        eval_args = [self._expr_parallel(a, par_extents, par_axes, par_coord_map, active_mask) for a in args]
        saved_scalars = dict(self.scalars)
        saved_static = dict(self.static_env)
        for k, v in (mspec.get("env") or {}).items():
            self._ingest_env_entry(k, v)
        for f_arg, val in zip(m_fn.args.args, eval_args):
            self.scalars[f_arg.arg] = val
        for kw in keywords:
            if kw.arg:
                self.scalars[kw.arg] = self._expr_parallel(kw.value, par_extents, par_axes, par_coord_map, active_mask)
        try:
            for s in m_fn.body:
                if isinstance(s, ast.Assign) and len(s.targets) == 1 and isinstance(s.targets[0], ast.Name):
                    self.scalars[s.targets[0].id] = self._expr_parallel(
                        s.value, par_extents, par_axes, par_coord_map, active_mask
                    )
                elif isinstance(s, ast.Return) and s.value is not None:
                    return self._expr_parallel(s.value, par_extents, par_axes, par_coord_map, active_mask)
                elif isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                    continue
                else:
                    raise ValueError(f"unsupported statement in expression @T.macro: {ast.dump(s)}")
            raise ValueError(f"@T.macro {mspec['name']} used as expression did not return a value")
        finally:
            self.scalars = saved_scalars
            self.static_env = saved_static

    @staticmethod
    def _binop_kind(op: ast.operator) -> str:
        if isinstance(op, ast.Add):
            return "add"
        if isinstance(op, ast.Sub):
            return "sub"
        if isinstance(op, ast.Mult):
            return "mul"
        if isinstance(op, (ast.Div, ast.FloorDiv)):
            return "div"
        if isinstance(op, ast.Mod):
            return "mod"
        if isinstance(op, ast.BitAnd):
            return "and"
        if isinstance(op, ast.BitOr):
            return "or"
        if isinstance(op, ast.BitXor):
            return "xor"
        if isinstance(op, ast.LShift):
            return "shl"
        if isinstance(op, ast.RShift):
            return "shr"
        raise ValueError(f"unsupported binary operator: {op}")


def import_prim_func_payload(payload: dict[str, Any]) -> bytes:
    """Entry function translating a serialized `PrimFunc` payload dict into `tl_tile` Root MLIR UTF-8 bytes."""
    mlir_text = TileASTImporter(payload).compile()
    return mlir_text.encode("utf-8")
