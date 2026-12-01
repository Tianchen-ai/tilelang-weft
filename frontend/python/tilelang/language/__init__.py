"""TileLang-Weft 2.0 native Python authoring DSL (`import tilelang.language as T`).

Zero TVM / TIRx dependency: `@T.prim_func` and `@T.macro` capture Python ASTs
and closure metadata directly for compilation into `tl_tile` Root MLIR.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
import inspect
import json
import textwrap
import types
from typing import Any, Callable

from ..encoding import (
    DerivedEncodingDefinition,
    DerivedEncodingInstance,
    EncodingDefinition,
    Field,
    View,
    ViewAnnotation,
    bit_layers,
    bitorder,
    byteorder,
    derive,
    encoding,
    grouped,
    hi_first,
    interleave,
    lo_first,
    pack_fields,
    padding,
)


class ScalarDType:
    """Authoring scalar dtype token usable as both type annotation and cast helper."""

    def __init__(self, name: str, canonical: str) -> None:
        self.name = name
        self.canonical = canonical

    def __call__(self, value: Any) -> Any:
        return value

    def __str__(self) -> str:
        return self.name

    def __repr__(self) -> str:
        return f"T.{self.name}"


dtype = ScalarDType

float16 = ScalarDType("float16", "f16")
fp16 = float16
f16 = float16
bfloat16 = ScalarDType("bfloat16", "bf16")
bf16 = bfloat16
float32 = ScalarDType("float32", "f32")
fp32 = float32
f32 = float32
float64 = ScalarDType("float64", "f64")
fp64 = float64
f64 = float64

uint1 = ScalarDType("uint1", "u1")
u1 = uint1
uint2 = ScalarDType("uint2", "u2")
u2 = uint2
int4 = ScalarDType("int4", "i4")
i4 = int4
uint4 = ScalarDType("uint4", "u4")
u4 = uint4
uint6 = ScalarDType("uint6", "u6")
u6 = uint6

int8 = ScalarDType("int8", "i8")
i8 = int8
uint8 = ScalarDType("uint8", "u8")
u8 = uint8
int16 = ScalarDType("int16", "i16")
i16 = int16
uint16 = ScalarDType("uint16", "u16")
u16 = uint16
int32 = ScalarDType("int32", "i32")
i32 = int32
uint32 = ScalarDType("uint32", "u32")
u32 = uint32
int64 = ScalarDType("int64", "i64")
i64 = int64
uint64 = ScalarDType("uint64", "u64")
u64 = uint64
bool_ = ScalarDType("bool", "i1")
index = ScalarDType("index", "index")
ptr = ScalarDType("ptr", "index")


def _norm_dim_operand(val: Any) -> Any:
    if isinstance(val, SymbolicDim):
        return val.name
    if isinstance(val, DimExpr):
        return val.to_spec()
    if isinstance(val, AutoTile):
        return int(val.default)
    if isinstance(val, int):
        return int(val)
    if isinstance(val, str):
        return val
    raise TypeError(f"unsupported symbolic dimension operand: {val!r}")


class _DimArithmeticMixin:
    def __add__(self, other: Any) -> DimExpr:
        return DimExpr("add", _norm_dim_operand(self), _norm_dim_operand(other))

    def __radd__(self, other: Any) -> DimExpr:
        return DimExpr("add", _norm_dim_operand(other), _norm_dim_operand(self))

    def __sub__(self, other: Any) -> DimExpr:
        return DimExpr("sub", _norm_dim_operand(self), _norm_dim_operand(other))

    def __rsub__(self, other: Any) -> DimExpr:
        return DimExpr("sub", _norm_dim_operand(other), _norm_dim_operand(self))

    def __mul__(self, other: Any) -> DimExpr:
        return DimExpr("mul", _norm_dim_operand(self), _norm_dim_operand(other))

    def __rmul__(self, other: Any) -> DimExpr:
        return DimExpr("mul", _norm_dim_operand(other), _norm_dim_operand(self))

    def __floordiv__(self, other: Any) -> DimExpr:
        return DimExpr("floordiv", _norm_dim_operand(self), _norm_dim_operand(other))


@dataclass(frozen=True)
class DimExpr(_DimArithmeticMixin):
    """Symbolic arithmetic expression over runtime dimensions (`K // 256 * 144`)."""

    op: str
    lhs: Any
    rhs: Any

    def to_spec(self) -> dict[str, Any]:
        return {"op": self.op, "lhs": self.lhs, "rhs": self.rhs}


@dataclass(frozen=True)
class SymbolicDim(_DimArithmeticMixin):
    """Symbolic runtime shape dimension (`T.dynamic('N')` or `T.Symbolic('N')`)."""

    name: str
    dtype: str = "i64"

    def to_spec(self) -> dict[str, Any]:
        return {"__tl_kind__": "symbolic_dim", "name": self.name, "dtype": self.dtype}


@dataclass(frozen=True)
class AutoTile:
    """Searchable tile size placeholder (`T.auto_tile(...)`)."""

    default: int = 64
    choices: tuple[int, ...] = (32, 64, 128)

    def __int__(self) -> int:
        return int(self.default)

    def to_spec(self) -> dict[str, Any]:
        return {
            "__tl_kind__": "auto_tile",
            "default": int(self.default),
            "choices": [int(c) for c in self.choices],
        }


def _norm_shape_tuple(seq: tuple[Any, ...] | list[Any]) -> list[Any]:
    out: list[Any] = []
    for dim in seq:
        if isinstance(dim, SymbolicDim):
            out.append(dim.name)
        elif isinstance(dim, DimExpr):
            out.append(dim.to_spec())
        elif isinstance(dim, AutoTile):
            out.append(int(dim.default))
        elif isinstance(dim, int):
            out.append(int(dim))
        elif isinstance(dim, str):
            out.append(dim)
        elif isinstance(dim, dict) and "op" in dim:
            out.append(dim)
        else:
            raise TypeError(f"unsupported Tensor shape dimension: {dim!r}")
    return out


@dataclass(frozen=True)
class TensorAnnotation:
    """Parameter buffer annotation (`T.Tensor` / `T.StridedTensor` / `T.Buffer`)."""

    shape: tuple[Any, ...]
    dtype: str = "float32"
    strided: bool = False
    strides: tuple[Any, ...] | None = None
    scope: str = "global"

    def to_spec(self) -> dict[str, Any]:
        dt = self.dtype.name if isinstance(self.dtype, ScalarDType) else str(self.dtype)
        res: dict[str, Any] = {
            "__tl_kind__": "tensor_annot",
            "shape": _norm_shape_tuple(self.shape),
            "dtype": dt,
            "strided": bool(self.strided),
            "scope": self.scope,
        }
        if self.strides is not None:
            res["strides"] = _norm_shape_tuple(self.strides)
        return res


class _TensorFactory:
    def __call__(
        self, shape: tuple[Any, ...] | list[Any] | Any, dtype: str | ScalarDType = "float32"
    ) -> TensorAnnotation:
        if not isinstance(shape, (tuple, list)):
            shape = (shape,)
        dt = dtype.name if isinstance(dtype, ScalarDType) else str(dtype)
        return TensorAnnotation(tuple(shape), dt, False)

    def __getitem__(self, item: Any) -> TensorAnnotation:
        if isinstance(item, tuple) and len(item) == 2:
            shape, dt = item
            return self(shape, dt)
        return self(item)


Tensor = _TensorFactory()


def StridedTensor(
    shape: tuple[Any, ...] | list[Any] | Any,
    second: Any = "float32",
    third: Any = None,
    *,
    dtype: str | ScalarDType | None = None,
    strides: tuple[Any, ...] | list[Any] | None = None,
) -> TensorAnnotation:
    """Supports both `StridedTensor(shape, strides, dtype)` and `StridedTensor(shape, dtype, strides)`."""
    if not isinstance(shape, (tuple, list)):
        shape = (shape,)
    if dtype is not None:
        resolved_dt = dtype
        resolved_st = strides if strides is not None else (second if isinstance(second, (tuple, list)) else third)
    elif isinstance(second, (tuple, list)):
        resolved_st = second
        resolved_dt = third if third is not None else "float32"
    else:
        resolved_dt = second
        resolved_st = strides if strides is not None else third
    dt_str = resolved_dt.name if isinstance(resolved_dt, ScalarDType) else str(resolved_dt)
    st_tup = tuple(resolved_st) if resolved_st is not None else None
    return TensorAnnotation(tuple(shape), dt_str, True, st_tup)


def Buffer(
    shape: tuple[Any, ...] | list[Any] | Any,
    dtype: str | ScalarDType = "float32",
    scope: str = "global",
) -> TensorAnnotation:
    if not isinstance(shape, (tuple, list)):
        shape = (shape,)
    return TensorAnnotation(
        tuple(shape),
        dtype.name if isinstance(dtype, ScalarDType) else str(dtype),
        False,
        None,
        scope,
    )


def dynamic(*names: str, dtype: str = "i64") -> SymbolicDim | tuple[SymbolicDim, ...]:
    parts: list[str] = []
    for raw in names:
        for tok in str(raw).replace(",", " ").split():
            if tok.strip():
                parts.append(tok.strip())
    if not parts:
        raise ValueError("T.dynamic requires at least one dimension name")
    dims = tuple(SymbolicDim(p, dtype=dtype) for p in parts)
    return dims[0] if len(dims) == 1 else dims


Symbolic = dynamic
const = dynamic


def auto_tile(default: int = 64, choices: tuple[int, ...] = (32, 64, 128)) -> AutoTile:
    return AutoTile(default=int(default), choices=tuple(int(c) for c in choices))


_UNSERIALIZABLE = object()


def _capture_closure_value(val: Any, *, _depth: int = 0) -> Any:
    if _depth > 4:
        return _UNSERIALIZABLE
    if isinstance(val, (bool, int, float, str)) or val is None:
        return val
    if isinstance(val, ScalarDType):
        return {"__tl_kind__": "scalar_dtype", "name": val.name, "canonical": val.canonical}
    if isinstance(
        val,
        (
            SymbolicDim,
            DimExpr,
            AutoTile,
            TensorAnnotation,
            MacroFunc,
            EncodingDefinition,
            DerivedEncodingInstance,
        ),
    ):
        return val.to_spec()
    if isinstance(val, DerivedEncodingDefinition):
        return {
            "__tl_kind__": "derived_family",
            "family": val.__name__,
            "parameter_names": list(val.parameters),
            "probe_1": val[tuple(1 for _ in val.parameters)].to_spec() if len(val.parameters) == 1 else None,
            "base": val.base.to_spec(),
        }
    if isinstance(val, types.ModuleType) and _depth <= 1:
        mod_name = getattr(val, "__name__", "")
        if mod_name in ("tilelang", "tilelang.language", "tilelang.weft.language"):
            return _UNSERIALIZABLE
        items: dict[str, Any] = {}
        pub_keys = getattr(val, "__all__", None) or [
            k for k in vars(val) if not k.startswith("_")
        ]
        for attr_k in pub_keys:
            if not hasattr(val, attr_k):
                continue
            attr_v = getattr(val, attr_k)
            if isinstance(attr_v, types.ModuleType):
                continue
            cap = _capture_closure_value(attr_v, _depth=_depth + 1)
            if cap is not _UNSERIALIZABLE:
                items[attr_k] = cap
        if items:
            return {"__tl_kind__": "namespace", "name": mod_name, "items": items}
        return _UNSERIALIZABLE
    if isinstance(val, (tuple, list)):
        out = []
        for item in val:
            cap = _capture_closure_value(item, _depth=_depth + 1)
            if cap is _UNSERIALIZABLE:
                return _UNSERIALIZABLE
            out.append(cap)
        return out
    if isinstance(val, dict):
        out_d = {}
        for k, v in val.items():
            if not isinstance(k, str):
                return _UNSERIALIZABLE
            cap = _capture_closure_value(v, _depth=_depth + 1)
            if cap is _UNSERIALIZABLE:
                return _UNSERIALIZABLE
            out_d[k] = cap
        return out_d
    return _UNSERIALIZABLE


def _extract_env(fn: Callable[..., Any]) -> dict[str, Any]:
    env: dict[str, Any] = {}
    globs = getattr(fn, "__globals__", {}) or {}
    code = getattr(fn, "__code__", None)
    if code is not None:
        for name in code.co_names:
            if name in globs:
                cap = _capture_closure_value(globs[name])
                if cap is not _UNSERIALIZABLE:
                    env[name] = cap
        freevars = code.co_freevars or ()
        closure = getattr(fn, "__closure__", None) or ()
        for name, cell in zip(freevars, closure):
            try:
                cell_val = cell.cell_contents
            except ValueError:
                continue
            cap = _capture_closure_value(cell_val)
            if cap is not _UNSERIALIZABLE:
                env[name] = cap
    return env


@dataclass
class MacroFunc:
    """AST-captured `@T.macro` helper."""

    name: str
    source: str
    source_loc: str
    env: dict[str, Any] = field(default_factory=dict)
    noinline: bool = False
    orig_func: Callable[..., Any] | None = field(default=None, repr=False)

    def to_spec(self) -> dict[str, Any]:
        return {
            "__tl_kind__": "macro",
            "name": self.name,
            "source": self.source,
            "source_loc": self.source_loc,
            "env": self.env,
            "noinline": bool(self.noinline),
        }


def macro(fn: Callable[..., Any] | None = None, *, noinline: bool = False):
    caller_locals: dict[str, Any] = {}
    frame = inspect.currentframe()
    if frame is not None and frame.f_back is not None:
        caller_locals = dict(frame.f_back.f_locals)

    def _wrap(f: Callable[..., Any]) -> MacroFunc:
        src = textwrap.dedent(inspect.getsource(f))
        src_file = inspect.getsourcefile(f) or "<tilelang>"
        _, lineno = inspect.getsourcelines(f)
        env = _extract_env(f)
        for k, v in caller_locals.items():
            if k not in env:
                cap = _capture_closure_value(v)
                if cap is not _UNSERIALIZABLE:
                    env[k] = cap
        return MacroFunc(
            name=f.__name__,
            source=src,
            source_loc=f"{src_file}:{lineno}",
            env=env,
            noinline=bool(noinline),
            orig_func=f,
        )

    return _wrap if fn is None else _wrap(fn)


def _call_leaf_name(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        if isinstance(node.value, ast.Attribute) and node.value.attr == "level":
            return f"level.{node.attr}"
        return node.attr
    return None


def _macro_guarantees_return(stmts: list[ast.stmt]) -> bool:
    for st in stmts:
        if isinstance(st, ast.Return):
            return st.value is not None
        if isinstance(st, ast.If):
            if st.orelse and _macro_guarantees_return(st.body) and _macro_guarantees_return(st.orelse):
                return True
        if isinstance(st, ast.With):
            if _macro_guarantees_return(st.body):
                return True
    return False


def _macro_has_any_value_return(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Return) and sub.value is not None:
            return True
    return False


def _validate_macro_returns(m_spec: dict[str, Any]) -> None:
    tree = ast.parse(m_spec["source"])
    fdefs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fdefs:
        return
    fdef = fdefs[0]
    if _macro_has_any_value_return(fdef) and not _macro_guarantees_return(fdef.body):
        raise ValueError(
            f"macro {m_spec['name']!r} has a value return with an implicit fallthrough; "
            f"helper return paths must preserve result count and types across all exits"
        )


def _validate_prim_func_ast(source: str, env: dict[str, Any]) -> None:
    tree = ast.parse(source)
    fdefs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fdefs:
        return
    fdef = fdefs[0]

    # Collect macros in env
    macros: dict[str, dict[str, Any]] = {}
    for k, v in env.items():
        if isinstance(v, dict) and v.get("__tl_kind__") == "macro":
            macros[k] = v
        elif isinstance(v, dict) and v.get("__tl_kind__") == "namespace":
            for nk, nv in v.get("items", {}).items():
                if isinstance(nv, dict) and nv.get("__tl_kind__") == "macro":
                    macros[f"{k}.{nk}"] = nv

    # Validate any macro called in this PrimFunc for complete value-return paths
    for sub in ast.walk(fdef):
        if isinstance(sub, ast.Call):
            if isinstance(sub.func, ast.Name) and sub.func.id in macros:
                _validate_macro_returns(macros[sub.func.id])
            elif (
                isinstance(sub.func, ast.Attribute)
                and isinstance(sub.func.value, ast.Name)
                and f"{sub.func.value.id}.{sub.func.attr}" in macros
            ):
                _validate_macro_returns(macros[f"{sub.func.value.id}.{sub.func.attr}"])

    def check_block(
        stmts: list[ast.stmt],
        outer_snapshots: set[str],
        in_level: bool,
    ) -> None:
        local_snapshots = set(outer_snapshots)
        level_body_defined: set[str] = set()
        for st in stmts:
            if isinstance(st, ast.Assign) and len(st.targets) == 1 and isinstance(st.targets[0], ast.Name):
                tgt = st.targets[0].id
                if tgt in outer_snapshots:
                    raise ValueError(
                        f"staged value {tgt!r} is an immutable snapshot and cannot be rebound in a descendant scope"
                    )
                is_birth = (
                    isinstance(st.value, ast.Call)
                    and _call_leaf_name(st.value.func) in ("state", "stage")
                )
                if in_level and is_birth:
                    used_names = {
                        n.id
                        for n in ast.walk(st.value)
                        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
                    }
                    bad = sorted(used_names & level_body_defined)
                    if bad:
                        raise ValueError(
                            f"Level { _call_leaf_name(st.value.func) } initializer cannot capture {bad[0]!r} defined in the Level body"
                        )
                elif in_level:
                    level_body_defined.add(tgt)

                if isinstance(st.value, ast.Call) and _call_leaf_name(st.value.func) == "stage":
                    local_snapshots.add(tgt)

            if isinstance(st, ast.With):
                is_lvl = any(
                    isinstance(item.context_expr, ast.Call)
                    and (_call_leaf_name(item.context_expr.func) or "").startswith("level.")
                    for item in st.items
                )
                check_block(st.body, local_snapshots, is_lvl)
            elif isinstance(st, ast.For):
                check_block(st.body, local_snapshots, False)
            elif isinstance(st, ast.If):
                check_block(st.body, local_snapshots, False)
                check_block(st.orelse, local_snapshots, False)

    check_block(fdef.body, set(), False)


@dataclass
class PrimFunc:
    """AST-captured `@T.prim_func` entry definition."""

    name: str
    source: str
    source_loc: str
    param_specs: dict[str, Any]
    env: dict[str, Any]
    orig_func: Callable[..., Any] | None = field(default=None, repr=False)

    def to_payload(self) -> dict[str, Any]:
        return {
            "__tl_kind__": "prim_func",
            "name": self.name,
            "source": self.source,
            "source_loc": self.source_loc,
            "param_specs": self.param_specs,
            "env": self.env,
        }

    def to_json_bytes(self) -> bytes:
        return json.dumps(self.to_payload(), sort_keys=True).encode("utf-8")


def prim_func(fn: Callable[..., Any] | None = None):
    caller_locals: dict[str, Any] = {}
    frame = inspect.currentframe()
    if frame is not None and frame.f_back is not None:
        caller_locals = dict(frame.f_back.f_locals)

    def _wrap(f: Callable[..., Any]) -> PrimFunc:
        src = textwrap.dedent(inspect.getsource(f))
        src_file = inspect.getsourcefile(f) or "<tilelang>"
        _, lineno = inspect.getsourcelines(f)
        env = _extract_env(f)
        for k, v in caller_locals.items():
            if k not in env and k != f.__name__:
                cap = _capture_closure_value(v)
                if cap is not _UNSERIALIZABLE:
                    env[k] = cap

        # Capture local imports (`from .activation import sigmoid` inside factory functions)
        eval_ns = dict(getattr(f, "__globals__", {}) or {})
        eval_ns.update(caller_locals)
        code = getattr(f, "__code__", None)
        if code is not None and getattr(f, "__closure__", None):
            for cname, cell in zip(code.co_freevars, f.__closure__):
                try:
                    cval = cell.cell_contents
                    eval_ns[cname] = cval
                    if cname not in env:
                        cap = _capture_closure_value(cval)
                        if cap is not _UNSERIALIZABLE:
                            env[cname] = cap
                except ValueError:
                    pass

        sig = inspect.signature(f)
        param_specs: dict[str, Any] = {}
        for pname, param in sig.parameters.items():
            ann = param.annotation
            if ann is inspect.Parameter.empty:
                continue
            if isinstance(ann, str):
                ann = eval(ann, eval_ns)
            cap = _capture_closure_value(ann)
            if cap is _UNSERIALIZABLE:
                raise TypeError(f"unsupported parameter annotation on {pname}: {ann!r}")
            param_specs[pname] = cap

        _validate_prim_func_ast(src, env)

        return PrimFunc(
            name=f.__name__,
            source=src,
            source_loc=f"{src_file}:{lineno}",
            param_specs=param_specs,
            env=env,
            orig_func=f,
        )

    return _wrap if fn is None else _wrap(fn)


def ceildiv(a: Any, b: Any) -> Any:
    if isinstance(a, (SymbolicDim, DimExpr)) or isinstance(b, (SymbolicDim, DimExpr)):
        return (a + b - 1) // b
    return (int(a) + int(b) - 1) // int(b)


def _dsl_only(name: str) -> Callable[..., Any]:
    def _stub(*args: Any, **kwargs: Any) -> Any:
        raise RuntimeError(f"T.{name}(...) may only be used inside a @T.prim_func or @T.macro kernel")

    _stub.__name__ = name
    return _stub


Kernel = _dsl_only("Kernel")
Pipelined = _dsl_only("Pipelined")
Parallel = _dsl_only("Parallel")
serial = _dsl_only("serial")
unroll = _dsl_only("unroll")
vectorized = _dsl_only("vectorized")
alloc_shared = _dsl_only("alloc_shared")
alloc_fragment = _dsl_only("alloc_fragment")
alloc_local = _dsl_only("alloc_local")
alloc_tile = _dsl_only("alloc_tile")
alloc_var = _dsl_only("alloc_var")
empty = _dsl_only("empty")
make_tensor = _dsl_only("make_tensor")
state = _dsl_only("state")
stage = _dsl_only("stage")
clear = _dsl_only("clear")
fill = _dsl_only("fill")
view = _dsl_only("view")
load = _dsl_only("load")
copy = _dsl_only("copy")
gemm = _dsl_only("gemm")
reduce_dot = _dsl_only("reduce_dot")
dot_scaled = _dsl_only("dot_scaled")
mac_groups = _dsl_only("mac_groups")
reduce = _dsl_only("reduce")
reduce_sum = _dsl_only("reduce_sum")
reduce_max = _dsl_only("reduce_max")
reduce_min = _dsl_only("reduce_min")
reduce_abssum = _dsl_only("reduce_abssum")
reduce_absmax = _dsl_only("reduce_absmax")
scan = _dsl_only("scan")
cumsum = _dsl_only("cumsum")
cummax = _dsl_only("cummax")
sum_pairs = _dsl_only("sum_pairs")
fold2 = _dsl_only("fold2")
narrow = _dsl_only("narrow")
bitcast = _dsl_only("bitcast")
atomic_add = _dsl_only("atomic_add")
atomic_max = _dsl_only("atomic_max")
atomic_min = _dsl_only("atomic_min")
atomic_load = _dsl_only("atomic_load")
atomic_store = _dsl_only("atomic_store")
atomic_cas = _dsl_only("atomic_cas")
atomic_xchg = _dsl_only("atomic_xchg")
atomic_and = _dsl_only("atomic_and")
atomic_or = _dsl_only("atomic_or")
atomic_xor = _dsl_only("atomic_xor")
exp = _dsl_only("exp")
exp2 = _dsl_only("exp2")
log = _dsl_only("log")
log2 = _dsl_only("log2")
sqrt = _dsl_only("sqrt")
rsqrt = _dsl_only("rsqrt")
abs = _dsl_only("abs")  # noqa: A001
ceil = _dsl_only("ceil")
floor = _dsl_only("floor")
rint = _dsl_only("rint")
round = _dsl_only("round")  # noqa: A001
relu = _dsl_only("relu")
sigmoid = _dsl_only("sigmoid")
silu = _dsl_only("silu")
softplus = _dsl_only("softplus")
tanh = _dsl_only("tanh")
max = _dsl_only("max")  # noqa: A001
min = _dsl_only("min")  # noqa: A001
if_then_else = _dsl_only("if_then_else")
cast = _dsl_only("cast")
func_attr = _dsl_only("func_attr")
extent = _dsl_only("extent")
reshape = _dsl_only("reshape")


class _LevelNamespace:
    rows = staticmethod(_dsl_only("level.rows"))
    cols = staticmethod(_dsl_only("level.cols"))
    blocks = staticmethod(_dsl_only("level.blocks"))
    tiles = staticmethod(_dsl_only("level.tiles"))
    subtiles = staticmethod(_dsl_only("level.subtiles"))


level = _LevelNamespace()

__all__ = [
    "AutoTile",
    "Buffer",
    "DerivedEncodingDefinition",
    "DerivedEncodingInstance",
    "DimExpr",
    "EncodingDefinition",
    "Field",
    "Kernel",
    "MacroFunc",
    "Parallel",
    "Pipelined",
    "PrimFunc",
    "ScalarDType",
    "StridedTensor",
    "Symbolic",
    "SymbolicDim",
    "Tensor",
    "TensorAnnotation",
    "View",
    "ViewAnnotation",
    "abs",
    "alloc_fragment",
    "alloc_local",
    "alloc_shared",
    "alloc_tile",
    "alloc_var",
    "atomic_add",
    "atomic_and",
    "atomic_cas",
    "atomic_load",
    "atomic_max",
    "atomic_min",
    "atomic_or",
    "atomic_store",
    "atomic_xchg",
    "atomic_xor",
    "auto_tile",
    "bf16",
    "bfloat16",
    "bit_layers",
    "bitcast",
    "bitorder",
    "bool_",
    "byteorder",
    "cast",
    "ceil",
    "ceildiv",
    "clear",
    "const",
    "copy",
    "cummax",
    "cumsum",
    "derive",
    "dot_scaled",
    "dtype",
    "dynamic",
    "empty",
    "encoding",
    "exp",
    "exp2",
    "extent",
    "f16",
    "f32",
    "f64",
    "fill",
    "float16",
    "float32",
    "float64",
    "floor",
    "fold2",
    "fp16",
    "fp32",
    "fp64",
    "func_attr",
    "gemm",
    "grouped",
    "hi_first",
    "i4",
    "i8",
    "i16",
    "i32",
    "i64",
    "if_then_else",
    "index",
    "int4",
    "int8",
    "int16",
    "int32",
    "int64",
    "interleave",
    "level",
    "lo_first",
    "load",
    "log",
    "log2",
    "mac_groups",
    "macro",
    "make_tensor",
    "max",
    "min",
    "narrow",
    "pack_fields",
    "padding",
    "prim_func",
    "ptr",
    "reduce",
    "reduce_absmax",
    "reduce_abssum",
    "reduce_dot",
    "reduce_max",
    "reduce_min",
    "reduce_sum",
    "relu",
    "reshape",
    "rint",
    "round",
    "rsqrt",
    "scan",
    "serial",
    "sigmoid",
    "silu",
    "softplus",
    "sqrt",
    "state",
    "sum_pairs",
    "tanh",
    "u1",
    "u2",
    "u4",
    "u6",
    "u8",
    "u16",
    "u32",
    "u64",
    "uint1",
    "uint2",
    "uint4",
    "uint6",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "unroll",
    "vectorized",
    "view",
]
