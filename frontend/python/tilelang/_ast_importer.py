"""AST-to-`tl_tile` Root MLIR importer for TileLang-Weft 2.0.

Translates `@T.prim_func` AST + closure metadata into `tl_tile` Root MLIR
without any TVM or TIRx dependency.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import hashlib
import json
from typing import Any


_CANON_DTYPE: dict[str, str] = {
    "float16": "f16",
    "fp16": "f16",
    "f16": "f16",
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
    "i1": "i1",
    "index": "index",
}

_MLIR_SCALAR_TYPE: dict[str, str] = {
    "f16": "f16",
    "bf16": "bf16",
    "f32": "f32",
    "f64": "f64",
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
    "i8": (8, "signed"),
    "u8": (8, "unsigned"),
    "i16": (16, "signed"),
    "u16": (16, "unsigned"),
    "i32": (32, "signed"),
    "u32": (32, "unsigned"),
    "i64": (64, "signed"),
    "u64": (64, "unsigned"),
}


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


@dataclass(frozen=True)
class SSAVal:
    name: str
    dtype: str  # canonical dtype ("f32", "i32", "i64", "index", "i1", etc.)
    shape: tuple[int, ...] = ()
    axes: tuple[int, ...] = ()

    @property
    def mlir_type(self) -> str:
        return mlir_tensor_type(self.shape, self.dtype)


@dataclass
class ViewRef:
    ssa_name: str
    param_name: str
    slot: int
    elem_dtype: str
    encoding_kind: str
    layout_id: str
    shape: tuple[int, ...]
    decl_dims: tuple[int | str, ...]
    axes: tuple[int, ...]


@dataclass
class SliceSpec:
    view: ViewRef
    selectors: list[str]
    index_operands: list[SSAVal]
    slice_shape: tuple[int, ...]
    slice_axes: tuple[int, ...]
    subview_offsets: list[SSAVal] | None = None
    subview_extents: tuple[int, ...] | None = None


@dataclass
class PtrRef:
    ssa_name: str
    param_name: str
    slot: int
    elem_dtype: str
    decl_dims: tuple[int | str, ...]


@dataclass
class LocalVar:
    name: str
    dtype: str
    shape: tuple[int, ...]
    residency: str
    val: SSAVal | None = None
    pinned_axes: tuple[int, ...] | None = None
    validity_mask: SSAVal | None = None


def _t_call_name(node: ast.AST) -> str | None:
    if not isinstance(node, ast.Call):
        return None
    fn = node.func
    if isinstance(fn, ast.Attribute):
        if isinstance(fn.value, ast.Name) and fn.value.id == "T":
            return fn.attr
        if (
            isinstance(fn.value, ast.Attribute)
            and isinstance(fn.value.value, ast.Name)
            and fn.value.value.id == "T"
            and fn.value.attr == "level"
        ):
            return f"level.{fn.attr}"
    if isinstance(fn, ast.Name):
        return fn.id
    return None


class _AccessPreScanner(ast.NodeVisitor):
    """Scan AST before codegen to classify buffer access modes and explicit ABI Views vs Pointers."""

    def __init__(self, tensor_params: set[str], env: dict[str, Any]) -> None:
        self.tensor_params = tensor_params
        self.env = env
        self.reads: set[str] = set()
        self.writes: set[str] = set()
        self.explicit_abi_views: set[str] = set()
        self.view_aliases: dict[str, tuple[str, tuple[str, ...] | None]] = {}

    def _resolve_param(self, name: str) -> str | None:
        if name in self.tensor_params:
            return name
        if name in self.view_aliases:
            return self.view_aliases[name][0]
        return None

    def visit_Assign(self, node: ast.Assign) -> None:
        if (
            len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and _t_call_name(node.value) == "view"
            and node.value.args
            and isinstance(node.value.args[0], ast.Name)
        ):
            src = node.value.args[0].id
            if src in self.tensor_params:
                is_abi = any(
                    kw.arg == "abi" and isinstance(kw.value, ast.Constant) and bool(kw.value.value)
                    for kw in node.value.keywords
                )
                if is_abi:
                    self.explicit_abi_views.add(src)
                axes_names = None
                for kw in node.value.keywords:
                    if kw.arg == "axes" and isinstance(kw.value, (ast.Tuple, ast.List)):
                        axes_names = tuple(
                            elt.value for elt in kw.value.elts if isinstance(elt, ast.Constant)
                        )
                self.view_aliases[node.targets[0].id] = (src, axes_names)
                return

        for tgt in node.targets:
            if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                p = self._resolve_param(tgt.value.id)
                if p is not None:
                    self.writes.add(p)
        self.visit(node.value)

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        if isinstance(node.target, ast.Subscript) and isinstance(node.target.value, ast.Name):
            p = self._resolve_param(node.target.value.id)
            if p is not None:
                self.reads.add(p)
                self.writes.add(p)
        self.visit(node.value)

    def visit_Call(self, node: ast.Call) -> None:
        cname = _t_call_name(node)
        if cname == "copy" and len(node.args) >= 2:
            src_p = self._base_param_of_region(node.args[0])
            dst_p = self._base_param_of_region(node.args[1])
            if src_p:
                self.reads.add(src_p)
            if dst_p:
                self.writes.add(dst_p)
            for a in node.args:
                if isinstance(a, ast.Subscript):
                    self.visit(a.slice)
            return
        if cname == "load" and len(node.args) >= 1:
            src_p = self._base_param_of_region(node.args[0])
            if src_p:
                self.reads.add(src_p)
            if isinstance(node.args[0], ast.Subscript):
                self.visit(node.args[0].slice)
            return
        if cname in self.env:
            spec = self.env[cname]
            if isinstance(spec, dict) and spec.get("__tl_kind__") == "macro":
                m_ast = ast.parse(spec["source"]).body[0]
                if isinstance(m_ast, ast.FunctionDef):
                    for m_arg, actual in zip(m_ast.args.args, node.args):
                        if isinstance(actual, ast.Name):
                            resolved = self._resolve_param(actual.id)
                            if resolved:
                                self.view_aliases[m_arg.arg] = (resolved, None)
                    for s in m_ast.body:
                        self.visit(s)
        self.generic_visit(node)

    def visit_Subscript(self, node: ast.Subscript) -> None:
        if isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name):
            p = self._resolve_param(node.value.id)
            if p is not None:
                self.reads.add(p)
        self.generic_visit(node)

    def _base_param_of_region(self, expr: ast.AST) -> str | None:
        cur = expr
        while isinstance(cur, ast.Subscript):
            cur = cur.value
        if isinstance(cur, ast.Name):
            return self._resolve_param(cur.id)
        return None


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
        self.declared_sym_dims: list[str] = []
        self.shape_symbols: list[str] = []
        self.shape_sym_ids: dict[str, int] = {}

        for k, v in (payload.get("env") or {}).items():
            self._ingest_env_entry(k, v)

        self._ssa_counter = 0
        self._axis_counter = 0
        self.named_axes: dict[str, int] = {}
        self.lines: list[str] = []
        self._indent = 2

        self.views: dict[str, ViewRef] = {}
        self.ptrs: dict[str, PtrRef] = {}
        self.scalars: dict[str, SSAVal] = {}
        self.symbol_ssa: dict[str, SSAVal] = {}
        self.locals: dict[str, LocalVar] = {}
        self.slice_bindings: dict[str, SliceSpec] = {}
        self.func_attrs: dict[str, Any] = {}
        self.cpu_num_threads: int = 0
        self.grid_json_list: list[Any] = [1]
        self.pid_vals: list[SSAVal] = []

    def _record_declared_sym(self, name: str) -> None:
        if name not in self.declared_sym_dims:
            self.declared_sym_dims.append(name)

    def _ingest_env_entry(self, key: str, val: Any) -> None:
        if isinstance(val, dict):
            kind = val.get("__tl_kind__")
            if kind == "symbolic_dim":
                self._record_declared_sym(val["name"])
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
                    if isinstance(dim, str) and dim not in ordered_param_syms:
                        ordered_param_syms.append(dim)
                        self._record_declared_sym(dim)

        scanner = _AccessPreScanner(tensor_param_set, {**self.static_env, **self.macros})
        for stmt in body_stmts:
            scanner.visit(stmt)

        abi_entries: list[dict[str, Any]] = []
        arg_names: list[str] = []
        arg_access: list[str] = []
        arg_aliases: list[int] = []
        strided_slots: list[int] = []
        block_arg_sigs: list[str] = []

        alias_groups_cfg = dict(self.func_attrs.get("weft.alias_groups") or {})
        alias_group_ids = {g: idx + 1 for idx, g in enumerate(sorted(set(alias_groups_cfg.values())))}

        preamble_ops: list[tuple[str, Any]] = []

        for slot, pname in enumerate(param_order):
            spec = self.param_specs.get(pname)
            if spec is None:
                raise ValueError(f"parameter {pname!r} in @T.prim_func is missing a TileLang type annotation")
            raw_ssa = f"%arg{slot}"
            arg_names.append(pname)

            if isinstance(spec, dict) and spec.get("__tl_kind__") == "tensor_annot":
                dt = canon_dtype(spec["dtype"])
                decl_dims = tuple(int(d) if isinstance(d, int) else str(d) for d in spec["shape"])
                is_strided = bool(spec.get("strided", False))
                rd = pname in scanner.reads
                wr = pname in scanner.writes
                acc = "readwrite" if (rd and wr) else ("write" if wr else "read")
                arg_access.append(acc)
                arg_aliases.append(alias_group_ids.get(alias_groups_cfg.get(pname, ""), 0))
                block_arg_sigs.append(f"{raw_ssa}: index")

                use_view = (pname in scanner.explicit_abi_views) or is_strided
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
                    if is_strided:
                        strided_slots.append(slot)
                    enc_shape = tuple(
                        d if isinstance(d, int) else self._ensure_shape_symbol(d) for d in decl_dims
                    )
                    explicit_axes = None
                    for _alias_var, (orig_p, ax_names) in scanner.view_aliases.items():
                        if orig_p == pname and ax_names is not None:
                            explicit_axes = tuple(self.axis_for_name(a) for a in ax_names)
                            break
                    axes = explicit_axes if explicit_axes is not None else tuple(self.fresh_axis() for _ in decl_dims)
                    weft_dt = dt
                    abi_entries.append(
                        {
                            "name": pname,
                            "kind": "view",
                            "dtype": dt,
                            "shape": list(decl_dims),
                            "strided": is_strided,
                            "direction": "Out" if acc == "write" else ("InOut" if acc == "readwrite" else "In"),
                        }
                    )
                    preamble_ops.append(
                        ("view", (raw_ssa, pname, slot, weft_dt, "dense", f"dense.{weft_dt}", enc_shape, decl_dims, axes))
                    )
            else:
                dt = canon_dtype(spec)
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

        # Any symbolic dimension NOT already bound by a `view` is passed as an implicit si64 scalar arg!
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
        else:
            self.grid_json_list = [1]

        pid_count = max(1, len(self.grid_json_list))
        for p in range(pid_count):
            pssa = f"%pid{p}"
            block_arg_sigs.append(f"{pssa}: index")
            self.pid_vals.append(SSAVal(pssa, "index"))

        # Emit preamble inside tl_tile.program body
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
                raw_ssa, pname, slot, weft_dt, enc_kind, layout_id, enc_shape, decl_dims, axes = info
                v_ssa = self.fresh_ssa(f"view_{pname}_")
                self.emit(
                    f'{v_ssa} = "tl_tile.view_decl"({raw_ssa}) <{{'
                    f"axes = {format_i64_array(axes)}, "
                    f"elem_dtype = {json.dumps(weft_dt)}, "
                    f"encoding_kind = {json.dumps(enc_kind)}, "
                    f"layout_id = {json.dumps(layout_id)}, "
                    f"shape = {format_i64_array(enc_shape)}, "
                    f"slot = {slot} : i64"
                    f"}}>: (index) -> index"
                )
                self.views[pname] = ViewRef(
                    v_ssa, pname, slot, weft_dt, enc_kind, layout_id, enc_shape, decl_dims, axes
                )

        for stmt in pre_kernel_stmts:
            self._import_stmt(stmt)

        if kernel_with is not None:
            opt_vars = kernel_with.items[0].optional_vars
            if isinstance(opt_vars, ast.Name):
                self.scalars[opt_vars.id] = self.emit_cast(self.pid_vals[0], "i64")
            elif isinstance(opt_vars, (ast.Tuple, ast.List)):
                for idx, elt in enumerate(opt_vars.elts):
                    if isinstance(elt, ast.Name) and idx < len(self.pid_vals):
                        self.scalars[elt.id] = self.emit_cast(self.pid_vals[idx], "i64")
            for s in kernel_with.body:
                self._import_stmt(s)

        self.emit('"tl_tile.end"() : () -> ()')

        abi_json_str = json.dumps(abi_entries, sort_keys=True)
        grid_json_str = json.dumps(self.grid_json_list, sort_keys=True)
        header = (
            'module {\n'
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
            f'}}> ({{\n'
            f'  ^bb0({", ".join(block_arg_sigs)}):\n'
        )
        footer = "\n  }) : () -> ()\n}\n"
        return header + "\n".join(self.lines) + footer

    # ------------------------------------------------------------------
    # Pre-scan & Static / Grid Expression Helpers
    # ------------------------------------------------------------------
    def _prescan_top_stmt(self, stmt: ast.stmt) -> None:
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            cname = _t_call_name(stmt.value)
            if cname in ("dynamic", "Symbolic"):
                assert isinstance(stmt.value, ast.Call)
                names = [a.value for a in stmt.value.args if isinstance(a, ast.Constant)]
                if len(names) == 1 and isinstance(stmt.targets[0], ast.Name):
                    self._record_declared_sym(str(names[0]))
            elif isinstance(stmt.targets[0], ast.Name):
                val = self._try_eval_static(stmt.value)
                if val is not None:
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
        cname = _t_call_name(ann)
        if cname in ("Tensor", "StridedTensor", "Buffer") and isinstance(ann, ast.Call):
            raw_shape = ann.args[0]
            elts = raw_shape.elts if isinstance(raw_shape, (ast.Tuple, ast.List)) else [raw_shape]
            dims: list[int | str] = []
            for e in elts:
                if isinstance(e, ast.Name) and e.id in self.declared_sym_dims:
                    dims.append(e.id)
                else:
                    v = self._eval_static(e)
                    dims.append(int(v) if isinstance(v, int) else str(v))
            dt = "float32"
            if len(ann.args) >= 2:
                dt = str(self._eval_static(ann.args[1]))
            return {
                "__tl_kind__": "tensor_annot",
                "shape": dims,
                "dtype": dt,
                "strided": cname == "StridedTensor",
                "scope": "global",
            }
        return None

    def _try_eval_static(self, node: ast.AST) -> Any:
        try:
            return self._eval_static(node)
        except Exception:
            return None

    def _eval_static(self, node: ast.AST) -> Any:
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self.static_env:
                return self.static_env[node.id]
            raise KeyError(f"non-static name {node.id!r}")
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
        if isinstance(node, ast.BoolOp):
            vals = [self._eval_static(v) for v in node.values]
            return all(vals) if isinstance(node.op, ast.And) else any(vals)
        if isinstance(node, ast.IfExp):
            return self._eval_static(node.body) if self._eval_static(node.test) else self._eval_static(node.orelse)
        if isinstance(node, ast.Call):
            cname = _t_call_name(node)
            if cname == "ceildiv":
                a = int(self._eval_static(node.args[0]))
                b = int(self._eval_static(node.args[1]))
                return (a + b - 1) // b
            if cname == "min":
                return min(self._eval_static(a) for a in node.args)
            if cname == "max":
                return max(self._eval_static(a) for a in node.args)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "T":
            return canon_dtype(node.attr)
        raise ValueError(f"cannot statically evaluate AST node: {ast.dump(node)}")

    def _grid_expr_spec(self, node: ast.AST) -> Any:
        st = self._try_eval_static(node)
        if isinstance(st, int):
            return st
        if isinstance(node, ast.Name) and (node.id in self.declared_sym_dims or node.id in self.shape_sym_ids or node.id in self.scalars):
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
            lit = repr(fval)
            if "." not in lit and "e" not in lit and "E" not in lit:
                lit += ".0"
        else:
            lit = str(int(val))
        self.emit(f'{ssa} = "tl_tile.const"() <{{lit = {json.dumps(lit)}}}> : () -> {m_ty}')
        return SSAVal(ssa, dt)

    def emit_fill_tile(
        self, scalar: SSAVal, shape: tuple[int, ...], axes: tuple[int, ...], residency: str = "local"
    ) -> SSAVal:
        if not shape:
            return scalar
        ssa = self.fresh_ssa("fill")
        out_ty = mlir_tensor_type(shape, scalar.dtype)
        in_ty = scalar.mlir_type
        self.emit(
            f'{ssa} = "tl_tile.fill_tile"({scalar.name}) <{{'
            f"axes = {format_i64_array(axes)}, residency = {json.dumps(residency)}"
            f"}}>: ({in_ty}) -> {out_ty}"
        )
        return SSAVal(ssa, scalar.dtype, shape, axes)

    def emit_cast(self, val: SSAVal, target_dt: str) -> SSAVal:
        if val.dtype == target_dt:
            return val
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
            self.emit(
                f'{ssa} = "tl_tile.extract"({ops}) <{{'
                f"in_axes = {format_i64_array(val.axes)}, "
                f"out_axes = array<i64>, "
                f"selectors = {format_str_array(sels)}"
                f"}}>: ({tys}) -> {out_ty}"
            )
            return SSAVal(ssa, val.dtype, (), ())
        if not val.shape:
            return self.emit_fill_tile(val, out_shape, out_axes)
        eff_order = order if order is not None else (out_axes if set(out_axes) == set(val.axes) else val.axes)
        ssa = self.fresh_ssa("rsh")
        out_ty = mlir_tensor_type(out_shape, val.dtype)
        self.emit(
            f'{ssa} = "tl_tile.reshape"({val.name}) <{{'
            f"in_axes = {format_i64_array(val.axes)}, "
            f"order = {format_i64_array(eff_order)}, "
            f"out_axes = {format_i64_array(out_axes)}"
            f"}}>: ({val.mlir_type}) -> {out_ty}"
        )
        return SSAVal(ssa, val.dtype, out_shape, out_axes)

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
        if lhs.shape == rhs.shape and lhs.axes != rhs.axes:
            rhs = self.emit_reshape(rhs, lhs.shape, lhs.axes)
            return lhs, rhs
        if len(lhs.shape) == 2 and len(rhs.shape) == 1:
            if rhs.axes[0] not in lhs.axes:
                if rhs.shape[0] == lhs.shape[0] and lhs.shape[0] != lhs.shape[1]:
                    rhs = self.emit_reshape(rhs, rhs.shape, (lhs.axes[0],))
                elif rhs.shape[0] == lhs.shape[1]:
                    rhs = self.emit_reshape(rhs, rhs.shape, (lhs.axes[1],))
        elif len(rhs.shape) == 2 and len(lhs.shape) == 1:
            if lhs.axes[0] not in rhs.axes:
                if lhs.shape[0] == rhs.shape[0] and rhs.shape[0] != rhs.shape[1]:
                    lhs = self.emit_reshape(lhs, lhs.shape, (rhs.axes[0],))
                elif lhs.shape[0] == rhs.shape[1]:
                    lhs = self.emit_reshape(lhs, lhs.shape, (rhs.axes[1],))
        return lhs, rhs

    def _promote_pair(self, lhs: SSAVal, rhs: SSAVal) -> tuple[SSAVal, SSAVal]:
        # Never construct shaped `tensor<...xindex>` values; promote index to i64 when combined with tiles!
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
            lb, _ = _INT_BITS[lhs.dtype]
            rb, _ = _INT_BITS[rhs.dtype]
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
        return SSAVal(ssa, lhs.dtype, out_shape, out_axes)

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
        out_shape, out_axes = self._unify_domain(cond, tval, fval)
        out_ty = mlir_tensor_type(out_shape, tval.dtype)
        ssa = self.fresh_ssa("sel")
        self.emit(
            f'{ssa} = "tl_tile.select"({cond.name}, {tval.name}, {fval.name}) <{{'
            f"cond_axes = {format_i64_array(cond.axes)}, "
            f"false_axes = {format_i64_array(fval.axes)}, "
            f"out_axes = {format_i64_array(out_axes)}, "
            f"true_axes = {format_i64_array(tval.axes)}"
            f"}}>: ({cond.mlir_type}, {tval.mlir_type}, {fval.mlir_type}) -> {out_ty}"
        )
        return SSAVal(ssa, tval.dtype, out_shape, out_axes)

    # ------------------------------------------------------------------
    # Masked N-D Pointer Region Load & Store (`T.Tensor` / `T.copy` / `T.load`)
    # ------------------------------------------------------------------
    def _dim_as_i64(self, d: int | str) -> SSAVal:
        if isinstance(d, int):
            return self.emit_const(d, "i64")
        if d in self.scalars:
            return self.emit_cast(self.scalars[d], "i64")
        if d in self.symbol_ssa:
            return self.emit_cast(self.symbol_ssa[d], "i64")
        raise KeyError(f"unknown tensor dimension symbol {d!r}")

    def _is_ptr_rooted(self, expr: ast.AST) -> bool:
        cur = expr
        while isinstance(cur, ast.Subscript):
            cur = cur.value
        return isinstance(cur, ast.Name) and cur.id in self.ptrs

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

        # Contiguous row-major strides in si64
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
            elif isinstance(sub_item, ast.Name) and sub_item.id in self._block_iter_extents:
                blk_iv, blk_ext = self._block_iter_extents[sub_item.id]
                ax = self.fresh_axis()
                lo_i64 = self.emit_binary(self.emit_cast(blk_iv, "i64"), self.emit_const(blk_ext, "i64"), "mul")
                iota_ssa = self.fresh_ssa("riota")
                self.emit(
                    f'{iota_ssa} = "tl_tile.iota"() <{{axis = {ax} : i64, end = {blk_ext} : i64, start = 0 : i64}}> : () -> {mlir_tensor_type((blk_ext,), "u32")}'
                )
                iota_i64 = self.emit_cast(SSAVal(iota_ssa, "u32", (blk_ext,), (ax,)), "i64")
                coord = self.emit_binary(lo_i64, iota_i64, "add")
                msk = self.emit_compare(coord, dim_i64, "lt")
                tile_shape.append(blk_ext)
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
        v_cast = self.emit_cast(val, ptr.elem_dtype)
        v_aligned = self.emit_reshape(v_cast, t_shape, t_axes)
        self.emit(
            f'"tl_tile.ptr_store"({ptr.ssa_name}, {offs.name}, {msk.name}, {v_aligned.name}) <{{'
            f"axes = {format_i64_array(t_axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
            f"}}>: (index, {offs.mlir_type}, {msk.mlir_type}, {v_aligned.mlir_type}) -> ()"
        )

    # ------------------------------------------------------------------
    # Explicit `View` Slice / Subview / Admit / Commit Helpers
    # ------------------------------------------------------------------
    def _materialize_slice_handle(
        self, spec: SliceSpec, fallback_extents: tuple[int, ...] | None = None
    ) -> tuple[str, tuple[int, ...], tuple[int, ...], str]:
        sl_ssa = self.fresh_ssa("sl")
        ops = ", ".join([spec.view.ssa_name, *(v.name for v in spec.index_operands)])
        tys = ", ".join(["index", *("index" for _ in spec.index_operands)])
        self.emit(
            f'{sl_ssa} = "tl_tile.slice"({ops}) <{{'
            f"axes = {format_i64_array(spec.slice_axes)}, "
            f"elem_dtype = {json.dumps(spec.view.elem_dtype)}, "
            f"encoding_kind = {json.dumps(spec.view.encoding_kind)}, "
            f"layout_id = {json.dumps(spec.view.layout_id)}, "
            f"parent_axes = {format_i64_array(spec.view.axes)}, "
            f"parent_shape = {format_i64_array(spec.view.shape)}, "
            f"selectors = {format_str_array(spec.selectors)}, "
            f"shape = {format_i64_array(spec.slice_shape)}"
            f"}}>: ({tys}) -> index"
        )

        exts = spec.subview_extents if spec.subview_extents is not None else fallback_extents
        offs = spec.subview_offsets
        if exts is not None:
            if offs is None:
                offs = [self.emit_const(0, "index") for _ in exts]
            sub_ssa = self.fresh_ssa("sub")
            s_ops = ", ".join([sl_ssa, *(o.name for o in offs)])
            s_tys = ", ".join(["index", *("index" for _ in offs)])
            self.emit(
                f'{sub_ssa} = "tl_tile.subview"({s_ops}) <{{'
                f"axes = {format_i64_array(spec.slice_axes)}, "
                f"elem_dtype = {json.dumps(spec.view.elem_dtype)}, "
                f"encoding_kind = {json.dumps(spec.view.encoding_kind)}, "
                f"extents = {format_i64_array(exts)}, "
                f"layout_id = {json.dumps(spec.view.layout_id)}, "
                f"parent_shape = {format_i64_array(spec.slice_shape)}"
                f"}}>: ({s_tys}) -> index"
            )
            return sub_ssa, exts, spec.slice_axes, canon_dtype(spec.view.elem_dtype)

        if any(d < 0 for d in spec.slice_shape):
            raise ValueError("admit/commit on dynamic view requires static tile slice extents")
        return sl_ssa, spec.slice_shape, spec.slice_axes, canon_dtype(spec.view.elem_dtype)

    def _parse_view_region(
        self, expr: ast.AST, expected_extents: tuple[int, ...] | None = None
    ) -> SliceSpec:
        if isinstance(expr, ast.Name):
            if expr.id in self.slice_bindings:
                return self.slice_bindings[expr.id]
            if expr.id in self.views:
                vw = self.views[expr.id]
                return SliceSpec(vw, ["all"] * len(vw.shape), [], vw.shape, vw.axes)
            raise ValueError(f"unknown view or slice identifier: {expr.id!r}")

        if not isinstance(expr, ast.Subscript):
            raise ValueError(f"expected view/tensor subscript region, got {ast.dump(expr)}")

        base = self._parse_view_region(expr.value)
        raw_elts = list(expr.slice.elts) if isinstance(expr.slice, ast.Tuple) else [expr.slice]

        all_non_slice = all(not isinstance(e, ast.Slice) for e in raw_elts)
        shorthand_tile_offsets = (
            all_non_slice
            and expected_extents is not None
            and len(expected_extents) == len(raw_elts)
            and base.subview_extents is None
        )

        if shorthand_tile_offsets:
            offs = [self._expr_index(e) for e in raw_elts]
            return SliceSpec(
                view=base.view,
                selectors=list(base.selectors),
                index_operands=list(base.index_operands),
                slice_shape=base.slice_shape,
                slice_axes=base.slice_axes,
                subview_offsets=offs,
                subview_extents=expected_extents,
            )

        if len(raw_elts) != len(base.slice_shape):
            raise ValueError(
                f"subscript count {len(raw_elts)} does not match view/slice rank {len(base.slice_shape)}"
            )

        kept_shape: list[int] = []
        kept_axes: list[int] = []
        sub_offs: list[SSAVal] = []
        sub_exts: list[int] = []
        has_subview = False

        rebuilt_selectors: list[str] = []
        rebuilt_idx_ops: list[SSAVal] = []
        old_idx_cursor = 0
        active_cursor = 0

        for _orig_dim, sel in enumerate(base.selectors):
            if sel != "all":
                rebuilt_selectors.append(sel)
                rebuilt_idx_ops.append(base.index_operands[old_idx_cursor])
                old_idx_cursor += 1
                continue

            sub_item = raw_elts[active_cursor]
            dim_size = base.slice_shape[active_cursor]
            dim_axis = base.slice_axes[active_cursor]
            base_off = base.subview_offsets[active_cursor] if base.subview_offsets else None
            active_cursor += 1

            if isinstance(sub_item, ast.Name) and sub_item.id in self._block_iter_extents:
                blk_iv, blk_ext = self._block_iter_extents[sub_item.id]
                off_val = self.emit_binary(blk_iv, self.emit_const(blk_ext, "index"), "mul")
                if base_off is not None:
                    off_val = self.emit_binary(base_off, off_val, "add")
                rebuilt_selectors.append("all")
                kept_shape.append(dim_size)
                kept_axes.append(dim_axis)
                sub_offs.append(off_val)
                sub_exts.append(blk_ext)
                has_subview = True
            elif isinstance(sub_item, ast.Slice):
                rebuilt_selectors.append("all")
                kept_shape.append(dim_size)
                kept_axes.append(dim_axis)
                if sub_item.lower is None and sub_item.upper is None:
                    if base_off is not None and base.subview_extents is not None:
                        sub_offs.append(base_off)
                        sub_exts.append(base.subview_extents[active_cursor - 1])
                        has_subview = True
                    else:
                        if dim_size < 0 and expected_extents is not None and len(kept_shape) - 1 < len(expected_extents):
                            ext = expected_extents[len(kept_shape) - 1]
                            sub_offs.append(self.emit_const(0, "index"))
                            sub_exts.append(ext)
                            has_subview = True
                        elif dim_size > 0:
                            sub_offs.append(self.emit_const(0, "index"))
                            sub_exts.append(dim_size)
                else:
                    lo_val = self._expr_index(sub_item.lower) if sub_item.lower is not None else self.emit_const(0, "index")
                    if base_off is not None:
                        lo_val = self.emit_binary(base_off, lo_val, "add")
                    ext = self._infer_slice_extent(sub_item, expected_extents, len(kept_shape) - 1, dim_size)
                    sub_offs.append(lo_val)
                    sub_exts.append(ext)
                    has_subview = True
            else:
                idx_val = self._expr_index(sub_item)
                if base_off is not None:
                    idx_val = self.emit_binary(base_off, idx_val, "add")
                rebuilt_selectors.append("index")
                rebuilt_idx_ops.append(idx_val)

        return SliceSpec(
            view=base.view,
            selectors=rebuilt_selectors,
            index_operands=rebuilt_idx_ops,
            slice_shape=tuple(kept_shape),
            slice_axes=tuple(kept_axes),
            subview_offsets=sub_offs if has_subview else None,
            subview_extents=tuple(sub_exts) if has_subview else None,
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

    def emit_admit(self, spec: SliceSpec, expected_extents: tuple[int, ...] | None = None) -> SSAVal:
        handle, exts, axes, dt = self._materialize_slice_handle(spec, expected_extents)
        out_ty = mlir_tensor_type(exts, dt)
        ssa = self.fresh_ssa("adm")
        self.emit(
            f'{ssa} = "tl_tile.admit"({handle}) <{{axes = {format_i64_array(axes)}}}> : (index) -> {out_ty}'
        )
        return SSAVal(ssa, dt, exts, axes)

    def emit_commit(self, val: SSAVal, spec: SliceSpec) -> None:
        handle, exts, axes, dt = self._materialize_slice_handle(spec, val.shape)
        v = self.emit_cast(val, dt)
        v = self.emit_reshape(v, exts, axes)
        self.emit(
            f'"tl_tile.commit"({v.name}, {handle}) <{{val_axes = {format_i64_array(axes)}}}> : ({v.mlir_type}, index) -> ()'
        )

    # ------------------------------------------------------------------
    # Statement & Loop Import
    # ------------------------------------------------------------------
    @property
    def _block_iter_extents(self) -> dict[str, tuple[SSAVal, int]]:
        if not hasattr(self, "__block_iters"):
            self.__block_iters: dict[str, tuple[SSAVal, int]] = {}
        return self.__block_iters

    def _ensure_local_initialized(self, loc: LocalVar) -> SSAVal:
        if loc.val is not None:
            return loc.val
        z = self.emit_const(0.0 if is_float_dt(loc.dtype) else 0, loc.dtype)
        axes = loc.pinned_axes if loc.pinned_axes is not None else tuple(self.fresh_axis() for _ in loc.shape)
        loc.pinned_axes = axes
        loc.val = self.emit_fill_tile(z, loc.shape, axes, loc.residency)
        return loc.val

    def _set_local_val(self, loc: LocalVar, val: SSAVal, validity_mask: SSAVal | None = None) -> None:
        val = self.emit_cast(val, loc.dtype)
        if loc.pinned_axes is not None and val.shape == loc.shape:
            val = self.emit_reshape(val, loc.shape, loc.pinned_axes)
        elif loc.shape and not val.shape:
            axes = loc.pinned_axes or tuple(self.fresh_axis() for _ in loc.shape)
            loc.pinned_axes = axes
            val = self.emit_fill_tile(val, loc.shape, axes, loc.residency)
        elif val.shape != loc.shape:
            axes = loc.pinned_axes or tuple(self.fresh_axis() for _ in loc.shape)
            loc.pinned_axes = axes
            val = self.emit_reshape(val, loc.shape, axes)
        loc.val = val
        if validity_mask is not None and val.shape == validity_mask.shape:
            loc.validity_mask = self.emit_reshape(validity_mask, val.shape, val.axes)
        else:
            loc.validity_mask = None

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
            if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in self.locals:
                loc = self.locals[tgt.value.id]
                if loc.shape in ((), (1,)):
                    v = self._expr(stmt.value)
                    self._set_local_val(loc, v)
                    return
            raise ValueError(f"unsupported assignment outside T.Parallel: {ast.dump(stmt)}")
        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name) and stmt.target.id in self.locals:
                loc = self.locals[stmt.target.id]
                cur = self._ensure_local_initialized(loc)
                rhs = self._expr(stmt.value)
                op_kind = self._binop_kind(stmt.op)
                self._set_local_val(loc, self.emit_binary(cur, rhs, op_kind))
                return
            if (
                isinstance(stmt.target, ast.Subscript)
                and isinstance(stmt.target.value, ast.Name)
                and stmt.target.value.id in self.locals
                and self.locals[stmt.target.value.id].shape in ((), (1,))
            ):
                loc = self.locals[stmt.target.value.id]
                cur = self._ensure_local_initialized(loc)
                rhs = self._expr(stmt.value)
                op_kind = self._binop_kind(stmt.op)
                self._set_local_val(loc, self.emit_binary(cur, rhs, op_kind))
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

    def _import_assign_name(self, name: str, value: ast.AST) -> None:
        cname = _t_call_name(value)
        if cname in ("dynamic", "Symbolic"):
            return
        if cname == "view":
            assert isinstance(value, ast.Call)
            src = value.args[0]
            if isinstance(src, ast.Name) and src.id in self.views:
                self.views[name] = self.views[src.id]
                return
        if cname in ("alloc_shared", "alloc_fragment", "alloc_local", "alloc_tile"):
            assert isinstance(value, ast.Call)
            raw_sh = self._eval_static(value.args[0])
            shape = (int(raw_sh),) if isinstance(raw_sh, int) else tuple(int(d) for d in raw_sh)
            dt = canon_dtype(self._eval_static(value.args[1]) if len(value.args) >= 2 else "float32")
            res = "shared" if cname == "alloc_shared" else "local"
            self.locals[name] = LocalVar(name, dt, shape, res)
            return
        if cname == "state":
            assert isinstance(value, ast.Call)
            raw_sh = self._eval_static(value.args[0])
            shape = (int(raw_sh),) if isinstance(raw_sh, int) else tuple(int(d) for d in raw_sh)
            dt = canon_dtype(self._eval_static(value.args[1]) if len(value.args) >= 2 else "float32")
            init_node = next((kw.value for kw in value.keywords if kw.arg == "init"), None)
            init_val = self._expr(init_node) if init_node is not None else self.emit_const(0.0 if is_float_dt(dt) else 0, dt)
            init_val = self.emit_cast(init_val, dt)
            axes = tuple(self.fresh_axis() for _ in shape)
            tile_val = self.emit_fill_tile(init_val, shape, axes, "local")
            self.locals[name] = LocalVar(name, dt, shape, "local", val=tile_val, pinned_axes=axes)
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
            if self._is_ptr_rooted(value.args[0]):
                v, msk = self.emit_ptr_region_load(value.args[0])
                self.locals[name] = LocalVar(name, v.dtype, v.shape, "local", val=v, validity_mask=msk)
            else:
                spec = self._parse_view_region(value.args[0])
                v = self.emit_admit(spec)
                self.locals[name] = LocalVar(name, v.dtype, v.shape, "local", val=v)
            return

        if isinstance(value, ast.Subscript) and self._is_view_rooted(value):
            spec = self._parse_view_region(value)
            self.slice_bindings[name] = spec
            return

        if name not in self.locals:
            st = self._try_eval_static(value)
            if isinstance(st, (bool, int, float, str)):
                self.static_env[name] = st
                return

        v = self._expr(value)
        if name in self.locals:
            self._set_local_val(self.locals[name], v)
        else:
            self.scalars[name] = v

    def _is_view_rooted(self, expr: ast.AST) -> bool:
        cur = expr
        while isinstance(cur, ast.Subscript):
            cur = cur.value
        return isinstance(cur, ast.Name) and (cur.id in self.views or cur.id in self.slice_bindings)

    def _import_call_stmt(self, expr: ast.AST) -> None:
        if not isinstance(expr, ast.Call):
            return
        cname = _t_call_name(expr)
        if cname == "func_attr":
            return
        if cname == "clear":
            loc = self._lookup_local(expr.args[0])
            z = self.emit_const(0.0 if is_float_dt(loc.dtype) else 0, loc.dtype)
            axes = loc.pinned_axes or tuple(self.fresh_axis() for _ in loc.shape)
            loc.pinned_axes = axes
            loc.val = self.emit_fill_tile(z, loc.shape, axes, loc.residency)
            loc.validity_mask = None
            return
        if cname == "fill":
            loc = self._lookup_local(expr.args[0])
            v = self.emit_cast(self._expr(expr.args[1]), loc.dtype)
            axes = loc.pinned_axes or tuple(self.fresh_axis() for _ in loc.shape)
            loc.pinned_axes = axes
            loc.val = self.emit_fill_tile(v, loc.shape, axes, loc.residency)
            loc.validity_mask = None
            return
        if cname == "copy":
            src, dst = expr.args[0], expr.args[1]
            src_is_local = self._is_local_ref(src)
            dst_is_local = self._is_local_ref(dst)
            if not src_is_local and dst_is_local:
                loc = self._lookup_local(dst)
                if self._is_ptr_rooted(src):
                    loaded, msk = self.emit_ptr_region_load(src, expected_extents=loc.shape)
                    self._set_local_val(loc, loaded, validity_mask=msk)
                else:
                    spec = self._parse_view_region(src, expected_extents=loc.shape)
                    loaded = self.emit_admit(spec, expected_extents=loc.shape)
                    self._set_local_val(loc, loaded)
                return
            if src_is_local and not dst_is_local:
                loc = self._lookup_local(src)
                val = self._ensure_local_initialized(loc)
                if self._is_ptr_rooted(dst):
                    self.emit_ptr_region_store(val, dst)
                else:
                    spec = self._parse_view_region(dst, expected_extents=val.shape)
                    self.emit_commit(val, spec)
                return
            if src_is_local and dst_is_local:
                s_loc = self._lookup_local(src)
                d_loc = self._lookup_local(dst)
                self._set_local_val(d_loc, self._ensure_local_initialized(s_loc), validity_mask=s_loc.validity_mask)
                return
            if self._is_ptr_rooted(src):
                v, _ = self.emit_ptr_region_load(src)
            else:
                v = self.emit_admit(self._parse_view_region(src))
            if self._is_ptr_rooted(dst):
                self.emit_ptr_region_store(v, dst)
            else:
                self.emit_commit(v, self._parse_view_region(dst, expected_extents=v.shape))
            return
        if cname == "gemm":
            self._import_gemm(expr)
            return
        if cname in ("reduce", "reduce_sum", "reduce_max", "reduce_min", "reduce_abssum", "reduce_absmax"):
            self._import_reduce(cname, expr)
            return
        if cname in self.macros:
            self._expand_macro_stmt(self.macros[cname], expr.args, expr.keywords)
            return
        raise ValueError(f"unsupported statement call in @T.prim_func: {ast.dump(expr)}")

    def _is_local_ref(self, node: ast.AST) -> bool:
        if isinstance(node, ast.Name):
            return node.id in self.locals
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            return node.value.id in self.locals
        return False

    def _lookup_local(self, node: ast.AST) -> LocalVar:
        if isinstance(node, ast.Name) and node.id in self.locals:
            return self.locals[node.id]
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id in self.locals:
            return self.locals[node.value.id]
        raise ValueError(f"expected local tile/var buffer, got {ast.dump(node)}")

    def _import_gemm(self, call: ast.Call) -> None:
        a_loc = self._lookup_local(call.args[0])
        b_loc = self._lookup_local(call.args[1])
        c_loc = self._lookup_local(call.args[2])

        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
        trans_a = bool(self._eval_static(call.args[3])) if len(call.args) >= 4 else bool(self._eval_static(kw_map["transpose_A"])) if "transpose_A" in kw_map else False
        trans_b = bool(self._eval_static(call.args[4])) if len(call.args) >= 5 else bool(self._eval_static(kw_map["transpose_B"])) if "transpose_B" in kw_map else False
        clear_acc = bool(self._eval_static(call.args[6])) if len(call.args) >= 7 else bool(self._eval_static(kw_map["clear_accum"])) if "clear_accum" in kw_map else False
        engine = str(self._eval_static(kw_map["engine"])) if "engine" in kw_map else "auto"

        a_val = self._ensure_local_initialized(a_loc)
        b_val = self._ensure_local_initialized(b_loc)
        if len(a_val.shape) != 2 or len(b_val.shape) != 2 or len(c_loc.shape) != 2:
            raise ValueError("T.gemm requires rank-2 local tile operands")

        if c_loc.pinned_axes is not None and len(c_loc.pinned_axes) == 2:
            row_ax, col_ax = c_loc.pinned_axes
        else:
            row_ax, col_ax = self.fresh_axis(), self.fresh_axis()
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
            f"acc_type = {json.dumps(acc_dt)}, "
            f"engine = {json.dumps(engine)}, "
            f"lhs_axes = {format_i64_array(lhs_axes)}, "
            f"out_axes = {format_i64_array(out_axes)}, "
            f"over = {format_i64_array((red_ax,))}, "
            f"rhs_axes = {format_i64_array(rhs_axes)}"
            f"}}>: ({tys_str}) -> {out_ty}"
        )
        c_loc.val = SSAVal(ssa, acc_dt, c_loc.shape, out_axes)
        c_loc.validity_mask = None

    def _import_reduce(self, cname: str, call: ast.Call) -> None:
        src_loc = self._lookup_local(call.args[0])
        dst_loc = self._lookup_local(call.args[1])
        kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}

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
                src_val.axes if len(dst_loc.shape) == rank else tuple(self.fresh_axis() for _ in dst_loc.shape)
            )
            dst_loc.pinned_axes = keep_axes
            res = self.emit_reshape(res, dst_loc.shape, keep_axes)

        if not clear and dst_loc.val is not None:
            comb_kind = "add" if kind == "abssum" else ("max" if kind == "absmax" else kind)
            prev = self._ensure_local_initialized(dst_loc)
            res = self.emit_binary(prev, res, comb_kind)

        self._set_local_val(dst_loc, res)

    # ------------------------------------------------------------------
    # Structured Loops (`T.serial`, `T.Pipelined`, `T.unroll`, `T.Parallel`, `T.level.*`)
    # ------------------------------------------------------------------
    def _import_with(self, stmt: ast.With) -> None:
        ctx = stmt.items[0].context_expr
        cname = _t_call_name(ctx)
        if cname in ("level.blocks", "level.rows", "level.cols"):
            assert isinstance(ctx, ast.Call)
            total_idx = self._expr_index(ctx.args[0])
            kw_map = {kw.arg: kw.value for kw in ctx.keywords if kw.arg}
            ext_node = kw_map.get("extent") or kw_map.get("group") or (ctx.args[1] if len(ctx.args) >= 2 else None)
            if ext_node is None:
                raise ValueError(f"T.{cname} requires extent/group")
            ext = int(self._eval_static(ext_node))
            c_ext_m1 = self.emit_const(ext - 1, "index")
            c_ext = self.emit_const(ext, "index")
            trips = self.emit_binary(self.emit_binary(total_idx, c_ext_m1, "add"), c_ext, "div")
            var_name = stmt.items[0].optional_vars.id if isinstance(stmt.items[0].optional_vars, ast.Name) else "_part"
            self._emit_structured_for(
                var_name,
                self.emit_const(0, "index"),
                trips,
                self.emit_const(1, "index"),
                num_stages=1,
                body=stmt.body,
                block_extent=ext,
            )
            return
        raise ValueError(f"unsupported `with` context in @T.prim_func: {ast.dump(ctx)}")

    def _import_for(self, stmt: ast.For) -> None:
        cname = _t_call_name(stmt.iter)
        if cname == "Parallel":
            self._import_parallel_for(stmt)
            return
        if cname in ("unroll",):
            assert isinstance(stmt.iter, ast.Call)
            lo, hi, st = self._static_range_bounds(stmt.iter)
            iv_name = stmt.target.id if isinstance(stmt.target, ast.Name) else "_u"
            saved = self.static_env.get(iv_name, _MISSING)
            try:
                for val in range(lo, hi, st):
                    self.static_env[iv_name] = val
                    for s in stmt.body:
                        self._import_stmt(s)
            finally:
                if saved is _MISSING:
                    self.static_env.pop(iv_name, None)
                else:
                    self.static_env[iv_name] = saved
            return
        if cname in ("serial", "Pipelined", "vectorized", "range"):
            assert isinstance(stmt.iter, ast.Call)
            lb, ub, step, stages = self._dynamic_loop_bounds(cname, stmt.iter)
            iv_name = stmt.target.id if isinstance(stmt.target, ast.Name) else "_i"
            self._emit_structured_for(iv_name, lb, ub, step, num_stages=stages, body=stmt.body)
            return
        raise ValueError(f"unsupported `for` iterator in @T.prim_func: {ast.dump(stmt.iter)}")

    def _static_range_bounds(self, call: ast.Call) -> tuple[int, int, int]:
        vals = [int(self._eval_static(a)) for a in call.args]
        if len(vals) == 1:
            return 0, vals[0], 1
        if len(vals) == 2:
            return vals[0], vals[1], 1
        return vals[0], vals[1], vals[2]

    def _dynamic_loop_bounds(self, cname: str, call: ast.Call) -> tuple[SSAVal, SSAVal, SSAVal, int]:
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
        if cname == "Pipelined":
            stages = 0
            if len(args) >= 4:
                stages = int(self._eval_static(args[3]))
            for kw in call.keywords:
                if kw.arg == "num_stages":
                    stages = int(self._eval_static(kw.value))
        return lb, ub, step, stages

    def _find_mutated_locals(self, stmts: list[ast.stmt]) -> list[str]:
        mutated: list[str] = []
        seen: set[str] = set()

        def _record(name: str) -> None:
            if name in self.locals and name not in seen:
                seen.add(name)
                mutated.append(name)

        class _MutVisitor(ast.NodeVisitor):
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
                if cn in ("clear", "fill") and node.args and isinstance(node.args[0], ast.Name):
                    _record(node.args[0].id)
                elif cn == "copy" and len(node.args) >= 2 and isinstance(node.args[1], ast.Name):
                    _record(node.args[1].id)
                elif cn == "gemm" and len(node.args) >= 3 and isinstance(node.args[2], ast.Name):
                    _record(node.args[2].id)
                elif cn in ("reduce", "reduce_sum", "reduce_max", "reduce_min", "reduce_abssum", "reduce_absmax") and len(node.args) >= 2 and isinstance(node.args[1], ast.Name):
                    _record(node.args[1].id)
                self.generic_visit(node)

        vis = _MutVisitor()
        for s in stmts:
            vis.visit(s)
        return mutated

    def _emit_structured_for(
        self,
        iv_name: str,
        lb: SSAVal,
        ub: SSAVal,
        step: SSAVal,
        *,
        num_stages: int,
        body: list[ast.stmt],
        block_extent: int | None = None,
    ) -> None:
        carried_names = self._find_mutated_locals(body)
        init_vals: list[SSAVal] = []
        iter_axes: list[tuple[int, ...]] = []
        saved_pinned: dict[str, tuple[int, ...] | None] = {}

        for cname in carried_names:
            loc = self.locals[cname]
            saved_pinned[cname] = loc.pinned_axes
            v = self._ensure_local_initialized(loc)
            loc.pinned_axes = v.axes
            init_vals.append(v)
            iter_axes.append(v.axes)

        iv_ssa = self.fresh_ssa("iv")
        carry_args: list[SSAVal] = []
        b_arg_sigs = [f"{iv_ssa}: index"]
        for cname, iv in zip(carried_names, init_vals):
            arg_ssa = self.fresh_ssa(f"it_{cname}_")
            b_arg_sigs.append(f"{arg_ssa}: {iv.mlir_type}")
            carry_args.append(SSAVal(arg_ssa, iv.dtype, iv.shape, iv.axes))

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
            f"iter_axes = {format_axes_list_attr(iter_axes)}, "
            f"num_stages = {num_stages} : i64"
            f'}}> ({{\n'
            + "  " * (self._indent + 1)
            + f'^bb0({", ".join(b_arg_sigs)}):'
        )

        outer_locals_snapshot = dict(self.locals)
        outer_scalars_snapshot = dict(self.scalars)
        outer_slice_snapshot = dict(self.slice_bindings)
        self.scalars[iv_name] = self.emit_cast(SSAVal(iv_ssa, "index"), "i64")
        if block_extent is not None:
            self._block_iter_extents[iv_name] = (SSAVal(iv_ssa, "index"), block_extent)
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

        self._emit_yield(yield_vals, iter_axes)
        self._indent -= 2
        self.emit(f"}}) : ({in_tys}) -> ({out_tys})")

        if block_extent is not None:
            self._block_iter_extents.pop(iv_name, None)
        self.scalars = outer_scalars_snapshot
        self.slice_bindings = outer_slice_snapshot
        self.locals = outer_locals_snapshot
        for idx, (cname, init_v) in enumerate(zip(carried_names, init_vals)):
            r_name = for_res_base if len(init_vals) == 1 else f"{for_res_base}#{idx}"
            self.locals[cname].val = SSAVal(r_name, init_v.dtype, init_v.shape, init_v.axes)
            self.locals[cname].pinned_axes = saved_pinned[cname] or init_v.axes
            self.locals[cname].validity_mask = None

    def _import_if(self, stmt: ast.If) -> None:
        st_cond = self._try_eval_static(stmt.test)
        if isinstance(st_cond, bool):
            chosen = stmt.body if st_cond else stmt.orelse
            for s in chosen:
                self._import_stmt(s)
            return

        cond = self._expr(stmt.test)
        if cond.dtype != "i1" or cond.shape:
            raise ValueError("structured `if` requires a scalar boolean condition")

        mutated = self._find_mutated_locals(stmt.body + stmt.orelse)
        pre_vals: list[SSAVal] = []
        res_axes: list[tuple[int, ...]] = []
        for cname in mutated:
            v = self._ensure_local_initialized(self.locals[cname])
            self.locals[cname].pinned_axes = v.axes
            pre_vals.append(v)
            res_axes.append(v.axes)

        out_tys = ", ".join(v.mlir_type for v in pre_vals)
        if_res = self.fresh_ssa("if") if pre_vals else ""
        lhs_prefix = (
            f"{if_res} = "
            if len(pre_vals) == 1
            else (f"{if_res}:{len(pre_vals)} = " if len(pre_vals) > 1 else "")
        )

        self.emit(
            f'{lhs_prefix}"tl_tile.if"({cond.name}) <{{res_axes = {format_axes_list_attr(res_axes)}}}> ({{'
        )

        then_saved = {k: v.val for k, v in self.locals.items()}
        self._indent += 2
        for s in stmt.body:
            self._import_stmt(s)
        then_yield = [
            self.emit_reshape(self.emit_cast(self._ensure_local_initialized(self.locals[c]), pv.dtype), pv.shape, ax)
            for c, pv, ax in zip(mutated, pre_vals, res_axes)
        ]
        self._emit_yield(then_yield, res_axes)
        self._indent -= 2

        for k, sv in then_saved.items():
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
            self._emit_yield(else_yield, res_axes)
            self._indent -= 2
            self.emit(f"}}) : (i1) -> ({out_tys})")
        else:
            self.emit("}, {}) : (i1) -> ()")

        for idx, (cname, pv) in enumerate(zip(mutated, pre_vals)):
            r_name = if_res if len(pre_vals) == 1 else f"{if_res}#{idx}"
            self.locals[cname].val = SSAVal(r_name, pv.dtype, pv.shape, pv.axes)

    def _emit_yield(self, vals: list[SSAVal], axes_list: list[tuple[int, ...]]) -> None:
        if vals:
            ops = ", ".join(v.name for v in vals)
            tys = ", ".join(v.mlir_type for v in vals)
            self.emit(f'"tl_tile.yield"({ops}) <{{val_axes = {format_axes_list_attr(axes_list)}}}> : ({tys}) -> ()')
        else:
            self.emit('"tl_tile.yield"() <{val_axes = []}> : () -> ()')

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

        # Reuse existing source or destination local tile axes when matching rank/extents!
        par_axes_list: list[int] | None = None
        for s in stmt.body:
            if isinstance(s, (ast.Assign, ast.AugAssign)):
                tgt = s.targets[0] if isinstance(s, ast.Assign) else s.target
                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name) and tgt.value.id in self.locals:
                    loc = self.locals[tgt.value.id]
                    if loc.pinned_axes is not None and len(loc.pinned_axes) == len(extents):
                        par_axes_list = list(loc.pinned_axes)
                        break
                    if loc.val is not None and len(loc.val.axes) == len(extents):
                        par_axes_list = list(loc.val.axes)
                        break
        if par_axes_list is None:
            # Check read local tiles of matching shape so we preserve their coordinate axes without extra reshapes
            for node in ast.walk(stmt):
                if isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load) and isinstance(node.value, ast.Name):
                    if node.value.id in self.locals:
                        rloc = self.locals[node.value.id]
                        if rloc.val is not None and rloc.val.shape == extents:
                            par_axes_list = list(rloc.val.axes)
                            break
        par_axes = tuple(par_axes_list) if par_axes_list is not None else tuple(self.fresh_axis() for _ in extents)

        # Only emit iota when an iter_var is actually referenced as a coordinate value (not merely local tile subscript)!
        used_as_value = self._parallel_vars_used_as_values(stmt.body, set(iter_vars))

        saved_scalars = dict(self.scalars)
        par_coord_map: dict[str, tuple[int, int]] = {}
        for var_name, ext, ax in zip(iter_vars, extents, par_axes):
            par_coord_map[var_name] = (ext, ax)
            if var_name in used_as_value:
                iota_ssa = self.fresh_ssa(f"lane_{var_name}_")
                u32_ty = mlir_tensor_type((ext,), "u32")
                self.emit(
                    f'{iota_ssa} = "tl_tile.iota"() <{{axis = {ax} : i64, end = {ext} : i64, start = 0 : i64}}> : () -> {u32_ty}'
                )
                u32_val = SSAVal(iota_ssa, "u32", (ext,), (ax,))
                self.scalars[var_name] = self.emit_cast(u32_val, "i64")

        try:
            self._import_parallel_stmts(stmt.body, extents, par_axes, par_coord_map, active_mask=None)
        finally:
            self.scalars = saved_scalars

    def _parallel_vars_used_as_values(self, stmts: list[ast.stmt], pvars: set[str]) -> set[str]:
        used: set[str] = set()

        class _ValUse(ast.NodeVisitor):
            def __init__(self, outer: TileASTImporter) -> None:
                self.outer = outer

            def visit_Subscript(self, node: ast.Subscript) -> None:
                if isinstance(node.value, ast.Name) and node.value.id in self.outer.locals:
                    loc = self.outer.locals[node.value.id]
                    raw_subs = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                    if len(raw_subs) == len(loc.shape) and all(
                        isinstance(e, ast.Name) and e.id in pvars for e in raw_subs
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
        active_mask: SSAVal | None,
    ) -> None:
        for s in stmts:
            if isinstance(s, ast.If):
                st_cond = self._try_eval_static(s.test)
                if isinstance(st_cond, bool):
                    chosen = s.body if st_cond else s.orelse
                    self._import_parallel_stmts(chosen, extents, par_axes, par_coord_map, active_mask)
                    continue
                cond = self._expr_parallel(s.test, extents, par_axes, par_coord_map, active_mask)
                then_mask = self.emit_binary(active_mask, cond, "and") if active_mask is not None else cond
                self._import_parallel_stmts(s.body, extents, par_axes, par_coord_map, then_mask)
                if s.orelse:
                    false_c = self.emit_const(False, "i1")
                    inv_cond = self.emit_compare(cond, false_c, "eq")
                    else_mask = self.emit_binary(active_mask, inv_cond, "and") if active_mask is not None else inv_cond
                    self._import_parallel_stmts(s.orelse, extents, par_axes, par_coord_map, else_mask)
                continue

            if isinstance(s, ast.Assign) and len(s.targets) == 1:
                tgt = s.targets[0]
                rhs = self._expr_parallel(s.value, extents, par_axes, par_coord_map, active_mask)
                if isinstance(tgt, ast.Name):
                    self.scalars[tgt.id] = rhs
                    continue
                if isinstance(tgt, ast.Subscript) and isinstance(tgt.value, ast.Name):
                    bname = tgt.value.id
                    if bname in self.locals:
                        loc = self.locals[bname]
                        rhs_cast = self.emit_cast(rhs, loc.dtype)
                        rhs_tile = self.emit_reshape(rhs_cast, extents, par_axes)
                        inh_mask = self._collect_rhs_validity_mask(s.value, extents, par_axes)
                        if active_mask is not None:
                            prev = self._ensure_local_initialized(loc)
                            prev_aligned = self.emit_reshape(prev, extents, par_axes)
                            rhs_tile = self.emit_select(active_mask, rhs_tile, prev_aligned)
                            inh_mask = None
                        self._set_local_val(loc, rhs_tile, validity_mask=inh_mask)
                        continue
                    if bname in self.ptrs:
                        ptr = self.ptrs[bname]
                        idx_val = self._expr_parallel(tgt.slice, extents, par_axes, par_coord_map, active_mask)
                        idx_i64 = self.emit_reshape(self.emit_cast(idx_val, "i64"), extents, par_axes)
                        mask_val = (
                            self.emit_reshape(active_mask, extents, par_axes)
                            if active_mask is not None
                            else self.emit_fill_tile(self.emit_const(True, "i1"), extents, par_axes)
                        )
                        val_tile = self.emit_reshape(self.emit_cast(rhs, ptr.elem_dtype), extents, par_axes)
                        self.emit(
                            f'"tl_tile.ptr_store"({ptr.ssa_name}, {idx_i64.name}, {mask_val.name}, {val_tile.name}) <{{'
                            f"axes = {format_i64_array(par_axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
                            f"}}>: (index, {idx_i64.mlir_type}, {mask_val.mlir_type}, {val_tile.mlir_type}) -> ()"
                        )
                        continue

            if isinstance(s, ast.AugAssign) and isinstance(s.target, ast.Subscript) and isinstance(s.target.value, ast.Name):
                bname = s.target.value.id
                if bname in self.locals:
                    loc = self.locals[bname]
                    prev = self._ensure_local_initialized(loc)
                    prev_aligned = self.emit_reshape(prev, extents, par_axes)
                    rhs = self._expr_parallel(s.value, extents, par_axes, par_coord_map, active_mask)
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
                return self._ensure_local_initialized(self.locals[node.id])
            if node.id in self.symbol_ssa:
                return self.emit_cast(self.symbol_ssa[node.id], "i64")
            if node.id in self.static_env:
                sv = self.static_env[node.id]
                if isinstance(sv, bool):
                    return self.emit_const(sv, "i1")
                if isinstance(sv, int):
                    return self.emit_const(sv, "i64")
                if isinstance(sv, float):
                    return self.emit_const(sv, "f32")
            raise KeyError(f"unbound variable in @T.prim_func expression: {node.id!r}")

        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name):
            bname = node.value.id
            if bname in self.locals:
                loc = self.locals[bname]
                val = self._ensure_local_initialized(loc)
                raw_subs = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
                if not val.shape:
                    return val
                if val.shape == (1,) and len(raw_subs) == 1:
                    st0 = self._try_eval_static(raw_subs[0])
                    if st0 == 0 or (isinstance(node.slice, ast.Tuple) and len(node.slice.elts) == 0):
                        return self.emit_reshape(val, (), ())
                if par_coord_map and len(raw_subs) == len(val.shape):
                    sub_axes: list[int] = []
                    matched = True
                    for sub_e in raw_subs:
                        if isinstance(sub_e, ast.Name) and sub_e.id in par_coord_map:
                            sub_axes.append(par_coord_map[sub_e.id][1])
                        else:
                            matched = False
                            break
                    if matched:
                        return self.emit_reshape(val, val.shape, tuple(sub_axes))
                idx_vals = [self._expr_index(s) for s in raw_subs]
                ssa = self.fresh_ssa("ext")
                ops = ", ".join([val.name, *(iv.name for iv in idx_vals)])
                tys = ", ".join([val.mlir_type, *("index" for _ in idx_vals)])
                out_ty = mlir_scalar_type(val.dtype)
                self.emit(
                    f'{ssa} = "tl_tile.extract"({ops}) <{{'
                    f"in_axes = {format_i64_array(val.axes)}, "
                    f"out_axes = array<i64>, "
                    f"selectors = {format_str_array(['index'] * len(idx_vals))}"
                    f"}}>: ({tys}) -> {out_ty}"
                )
                return SSAVal(ssa, val.dtype, (), ())

            if bname in self.ptrs and par_extents:
                ptr = self.ptrs[bname]
                idx_val = self._expr_parallel(node.slice, par_extents, par_axes, par_coord_map, active_mask)
                idx_i64 = self.emit_reshape(self.emit_cast(idx_val, "i64"), par_extents, par_axes)
                mask_val = (
                    self.emit_reshape(active_mask, par_extents, par_axes)
                    if active_mask is not None
                    else self.emit_fill_tile(self.emit_const(True, "i1"), par_extents, par_axes)
                )
                z_scalar = self.emit_const(0.0 if is_float_dt(ptr.elem_dtype) else 0, ptr.elem_dtype)
                other_val = self.emit_fill_tile(z_scalar, par_extents, par_axes)
                out_ty = mlir_tensor_type(par_extents, ptr.elem_dtype)
                ssa = self.fresh_ssa("pld")
                self.emit(
                    f'{ssa} = "tl_tile.ptr_load"({ptr.ssa_name}, {idx_i64.name}, {mask_val.name}, {other_val.name}) <{{'
                    f"axes = {format_i64_array(par_axes)}, elem_dtype = {json.dumps(ptr.elem_dtype)}"
                    f"}}>: (index, {idx_i64.mlir_type}, {mask_val.mlir_type}, {other_val.mlir_type}) -> {out_ty}"
                )
                return SSAVal(ssa, ptr.elem_dtype, par_extents, par_axes)

        if isinstance(node, ast.UnaryOp):
            v = self._expr_parallel(node.operand, par_extents, par_axes, par_coord_map, active_mask)
            if isinstance(node.op, ast.USub):
                return self.emit_unary(v, "neg")
            if isinstance(node.op, ast.UAdd):
                return v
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
            vals = [self._expr_parallel(v, par_extents, par_axes, par_coord_map, active_mask) for v in node.values]
            k = "and" if isinstance(node.op, ast.And) else "or"
            acc = vals[0]
            for nxt in vals[1:]:
                acc = self.emit_binary(acc, nxt, k)
            return acc

        if isinstance(node, ast.IfExp):
            st_c = self._try_eval_static(node.test)
            if isinstance(st_c, bool):
                return self._expr_parallel(node.body if st_c else node.orelse, par_extents, par_axes, par_coord_map, active_mask)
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
        if cname in ("exp", "exp2", "log", "log2", "sqrt", "rsqrt", "abs", "relu", "sigmoid", "silu", "tanh"):
            v = self._expr_parallel(call.args[0], par_extents, par_axes, par_coord_map, active_mask)
            if not is_float_dt(v.dtype) and cname != "abs":
                v = self.emit_cast(v, "f32")
            return self.emit_unary(v, cname)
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
            if self._is_ptr_rooted(call.args[0]):
                v, _ = self.emit_ptr_region_load(call.args[0])
                return v
            spec = self._parse_view_region(call.args[0])
            return self.emit_admit(spec)
        if cname == "extent":
            spec = self._parse_view_region(call.args[0])
            kw_map = {kw.arg: kw.value for kw in call.keywords if kw.arg}
            ax_idx = int(self._eval_static(call.args[1] if len(call.args) >= 2 else kw_map.get("axis", ast.Constant(0))))
            if spec.subview_extents is not None and spec.subview_offsets is not None:
                p_dim = spec.slice_shape[ax_idx]
                if p_dim > 0:
                    p_val = self.emit_const(p_dim, "i64")
                else:
                    sym_name = self.shape_symbols[-p_dim - 1]
                    p_val = self.emit_cast(self.symbol_ssa[sym_name], "i64")
                off_val = self.emit_cast(spec.subview_offsets[ax_idx], "i64")
                rem = self.emit_binary(p_val, off_val, "sub")
                ext_val = self.emit_const(spec.subview_extents[ax_idx], "i64")
                zero_val = self.emit_const(0, "i64")
                return self.emit_binary(self.emit_binary(rem, ext_val, "min"), zero_val, "max")
            d = spec.slice_shape[ax_idx]
            if d > 0:
                return self.emit_const(d, "i64")
            sym_name = self.shape_symbols[-d - 1]
            return self.emit_cast(self.symbol_ssa[sym_name], "i64")
        if cname in self.macros:
            return self._expand_macro_expr(
                self.macros[cname], call.args, call.keywords, par_extents, par_axes, par_coord_map, active_mask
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

    def _expand_macro_stmt(
        self, mspec: dict[str, Any], args: list[ast.AST], keywords: list[ast.keyword]
    ) -> None:
        m_fn = ast.parse(mspec["source"]).body[0]
        assert isinstance(m_fn, ast.FunctionDef)
        saved_scalars = dict(self.scalars)
        saved_static = dict(self.static_env)
        saved_views = dict(self.views)
        saved_slices = dict(self.slice_bindings)
        saved_locals = dict(self.locals)

        for k, v in (mspec.get("env") or {}).items():
            self._ingest_env_entry(k, v)

        n_req = len(m_fn.args.args) - len(m_fn.args.defaults)
        for idx, f_arg in enumerate(m_fn.args.args):
            pname = f_arg.arg
            if idx < len(args):
                actual = args[idx]
            else:
                kw_match = next((kw.value for kw in keywords if kw.arg == pname), None)
                actual = kw_match if kw_match is not None else m_fn.args.defaults[idx - n_req]

            if isinstance(actual, ast.Name) and actual.id in self.views:
                self.views[pname] = self.views[actual.id]
            elif isinstance(actual, ast.Name) and actual.id in self.ptrs:
                self.ptrs[pname] = self.ptrs[actual.id]
            elif isinstance(actual, ast.Name) and actual.id in self.slice_bindings:
                self.slice_bindings[pname] = self.slice_bindings[actual.id]
            elif isinstance(actual, ast.Subscript) and self._is_view_rooted(actual):
                self.slice_bindings[pname] = self._parse_view_region(actual)
            elif isinstance(actual, ast.Name) and actual.id in self.locals:
                self.locals[pname] = self.locals[actual.id]
            elif isinstance(actual, ast.Name) and actual.id in self.shape_sym_ids:
                self.shape_sym_ids[pname] = self.shape_sym_ids[actual.id]
                self.symbol_ssa[pname] = self.symbol_ssa[actual.id]
            else:
                st = self._try_eval_static(actual)
                if st is not None:
                    self.static_env[pname] = st
                else:
                    self.scalars[pname] = self._expr(actual)

        try:
            for s in m_fn.body:
                if isinstance(s, ast.Expr) and isinstance(s.value, ast.Constant):
                    continue
                self._import_stmt(s)
        finally:
            self.scalars = saved_scalars
            self.static_env = saved_static
            self.views = saved_views
            self.slice_bindings = saved_slices
            self.locals = saved_locals

    def _import_tuple_assign(self, tgt: ast.Tuple | ast.List, value: ast.AST) -> None:
        raise ValueError(f"tuple assignment not supported in M1: {ast.dump(tgt)}")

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
        raise ValueError(f"unsupported binary operator: {op!r}")


_MISSING = object()


def import_prim_func_payload(payload: dict[str, Any]) -> bytes:
    """Import a serialized `@T.prim_func` payload dictionary into UTF-8 `tl_tile` Root MLIR bytes."""
    mlir_text = TileASTImporter(payload).compile()
    return mlir_text.encode("utf-8")
