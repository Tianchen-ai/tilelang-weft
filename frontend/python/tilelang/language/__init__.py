"""TileLang-Weft 2.0 native Python authoring DSL (`import tilelang.language as T`).

Zero TVM / TIRx dependency: `@T.prim_func` and `@T.macro` capture Python ASTs
and closure metadata directly for compilation into `tl_tile` Root MLIR.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import inspect
import json
import textwrap
from typing import Any, Callable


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


@dataclass(frozen=True)
class SymbolicDim:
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


@dataclass(frozen=True)
class TensorAnnotation:
    """Parameter buffer annotation (`T.Tensor` / `T.StridedTensor` / `T.Buffer`)."""

    shape: tuple[int | str | SymbolicDim, ...]
    dtype: str = "float32"
    strided: bool = False
    strides: tuple[int | str | SymbolicDim, ...] | None = None
    scope: str = "global"

    def to_spec(self) -> dict[str, Any]:
        norm_shape: list[int | str] = []
        for dim in self.shape:
            if isinstance(dim, SymbolicDim):
                norm_shape.append(dim.name)
            elif isinstance(dim, AutoTile):
                norm_shape.append(int(dim.default))
            elif isinstance(dim, int):
                norm_shape.append(int(dim))
            elif isinstance(dim, str):
                norm_shape.append(dim)
            else:
                raise TypeError(f"unsupported Tensor shape dimension: {dim!r}")
        dt = self.dtype.name if isinstance(self.dtype, ScalarDType) else str(self.dtype)
        return {
            "__tl_kind__": "tensor_annot",
            "shape": norm_shape,
            "dtype": dt,
            "strided": bool(self.strided),
            "scope": self.scope,
        }


def Tensor(shape: tuple[Any, ...] | list[Any], dtype: str | ScalarDType = "float32") -> TensorAnnotation:
    if not isinstance(shape, (tuple, list)):
        shape = (shape,)
    return TensorAnnotation(tuple(shape), dtype.name if isinstance(dtype, ScalarDType) else str(dtype), False)


def StridedTensor(
    shape: tuple[Any, ...] | list[Any],
    dtype: str | ScalarDType = "float32",
    strides: tuple[Any, ...] | list[Any] | None = None,
) -> TensorAnnotation:
    if not isinstance(shape, (tuple, list)):
        shape = (shape,)
    st = tuple(strides) if strides is not None else None
    return TensorAnnotation(tuple(shape), dtype.name if isinstance(dtype, ScalarDType) else str(dtype), True, st)


def Buffer(
    shape: tuple[Any, ...] | list[Any],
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
    if len(names) == 1 and "," in names[0]:
        parts = [p.strip() for p in names[0].split(",") if p.strip()]
    else:
        parts = [str(n).strip() for n in names if str(n).strip()]
    if not parts:
        raise ValueError("T.dynamic requires at least one dimension name")
    dims = tuple(SymbolicDim(p, dtype=dtype) for p in parts)
    return dims[0] if len(dims) == 1 else dims


Symbolic = dynamic


def auto_tile(default: int = 64, choices: tuple[int, ...] = (32, 64, 128)) -> AutoTile:
    return AutoTile(default=int(default), choices=tuple(int(c) for c in choices))


def _capture_closure_value(val: Any) -> Any:
    if isinstance(val, (bool, int, float, str)) or val is None:
        return val
    if isinstance(val, ScalarDType):
        return {"__tl_kind__": "scalar_dtype", "name": val.name, "canonical": val.canonical}
    if isinstance(val, (SymbolicDim, AutoTile, TensorAnnotation, MacroFunc)):
        return val.to_spec()
    if isinstance(val, (tuple, list)):
        out = []
        for item in val:
            cap = _capture_closure_value(item)
            if cap is _UNSERIALIZABLE:
                return _UNSERIALIZABLE
            out.append(cap)
        return out
    if isinstance(val, dict):
        out_d = {}
        for k, v in val.items():
            if not isinstance(k, str):
                return _UNSERIALIZABLE
            cap = _capture_closure_value(v)
            if cap is _UNSERIALIZABLE:
                return _UNSERIALIZABLE
            out_d[k] = cap
        return out_d
    return _UNSERIALIZABLE


_UNSERIALIZABLE = object()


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
    orig_func: Callable[..., Any] | None = field(default=None, repr=False)

    def to_spec(self) -> dict[str, Any]:
        return {
            "__tl_kind__": "macro",
            "name": self.name,
            "source": self.source,
            "source_loc": self.source_loc,
            "env": self.env,
        }


def macro(fn: Callable[..., Any] | None = None):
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
            orig_func=f,
        )

    return _wrap if fn is None else _wrap(fn)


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

        # Evaluate parameter annotations in f's lexical + caller + global scope.
        eval_ns = dict(getattr(f, "__globals__", {}) or {})
        eval_ns.update(caller_locals)
        code = getattr(f, "__code__", None)
        if code is not None and getattr(f, "__closure__", None):
            for cname, cell in zip(code.co_freevars, f.__closure__):
                try:
                    eval_ns[cname] = cell.cell_contents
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

        return PrimFunc(
            name=f.__name__,
            source=src,
            source_loc=f"{src_file}:{lineno}",
            param_specs=param_specs,
            env=env,
            orig_func=f,
        )

    return _wrap if fn is None else _wrap(fn)


def ceildiv(a: int, b: int) -> int:
    return (a + b - 1) // b


# AST-only authoring stubs (never called directly at Python runtime, only inspected via AST).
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
state = _dsl_only("state")
clear = _dsl_only("clear")
fill = _dsl_only("fill")
view = _dsl_only("view")
load = _dsl_only("load")
copy = _dsl_only("copy")
gemm = _dsl_only("gemm")
reduce_dot = _dsl_only("reduce_dot")
reduce = _dsl_only("reduce")
reduce_sum = _dsl_only("reduce_sum")
reduce_max = _dsl_only("reduce_max")
reduce_min = _dsl_only("reduce_min")
reduce_abssum = _dsl_only("reduce_abssum")
reduce_absmax = _dsl_only("reduce_absmax")
exp = _dsl_only("exp")
exp2 = _dsl_only("exp2")
log = _dsl_only("log")
log2 = _dsl_only("log2")
sqrt = _dsl_only("sqrt")
rsqrt = _dsl_only("rsqrt")
abs = _dsl_only("abs")  # noqa: A001
relu = _dsl_only("relu")
sigmoid = _dsl_only("sigmoid")
silu = _dsl_only("silu")
tanh = _dsl_only("tanh")
max = _dsl_only("max")  # noqa: A001
min = _dsl_only("min")  # noqa: A001
if_then_else = _dsl_only("if_then_else")
cast = _dsl_only("cast")
func_attr = _dsl_only("func_attr")
extent = _dsl_only("extent")
reshape = _dsl_only("reshape")


class _LevelNamespace:
    blocks = staticmethod(_dsl_only("level.blocks"))
    rows = staticmethod(_dsl_only("level.rows"))
    cols = staticmethod(_dsl_only("level.cols"))


level = _LevelNamespace()

__all__ = [
    "AutoTile",
    "Buffer",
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
    "abs",
    "alloc_fragment",
    "alloc_local",
    "alloc_shared",
    "alloc_tile",
    "alloc_var",
    "auto_tile",
    "bf16",
    "bfloat16",
    "bool_",
    "cast",
    "ceildiv",
    "clear",
    "copy",
    "dynamic",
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
    "fp16",
    "fp32",
    "fp64",
    "func_attr",
    "gemm",
    "i8",
    "i16",
    "i32",
    "i64",
    "if_then_else",
    "index",
    "int8",
    "int16",
    "int32",
    "int64",
    "level",
    "load",
    "log",
    "log2",
    "macro",
    "max",
    "min",
    "prim_func",
    "reduce",
    "reduce_absmax",
    "reduce_abssum",
    "reduce_dot",
    "reduce_max",
    "reduce_min",
    "reduce_sum",
    "relu",
    "reshape",
    "rsqrt",
    "serial",
    "sigmoid",
    "silu",
    "sqrt",
    "state",
    "tanh",
    "u8",
    "u16",
    "u32",
    "u64",
    "uint8",
    "uint16",
    "uint32",
    "uint64",
    "unroll",
    "vectorized",
    "view",
]
