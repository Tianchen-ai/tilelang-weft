"""Portable tensor & testing shim: uses real PyTorch when installed, or exact NumPy fallback on RISC-V."""

from __future__ import annotations

import math
from types import SimpleNamespace
from typing import Any
import numpy as np

try:
    import torch as torch  # type: ignore[no-redef]
except ImportError:

    class _DType:
        def __init__(self, name: str, np_dtype: Any) -> None:
            self.name = name
            self.np_dtype = np.dtype(np_dtype)

        def __repr__(self) -> str:
            return f"torch.{self.name}"

        def __str__(self) -> str:
            return f"torch.{self.name}"

        def __eq__(self, other: object) -> bool:
            return isinstance(other, _DType) and self.name == other.name

        def __hash__(self) -> int:
            return hash(self.name)

    _FLOAT16 = _DType("float16", np.float16)
    _BFLOAT16 = _DType("bfloat16", np.uint16)
    _FLOAT32 = _DType("float32", np.float32)
    _FLOAT64 = _DType("float64", np.float64)
    _INT8 = _DType("int8", np.int8)
    _UINT8 = _DType("uint8", np.uint8)
    _INT16 = _DType("int16", np.int16)
    _UINT16 = _DType("uint16", np.uint16)
    _INT32 = _DType("int32", np.int32)
    _UINT32 = _DType("uint32", np.uint32)
    _INT64 = _DType("int64", np.int64)
    _BOOL = _DType("bool", np.bool_)

    _NP_TO_DT = {
        np.dtype(np.float16): _FLOAT16,
        np.dtype(np.float32): _FLOAT32,
        np.dtype(np.float64): _FLOAT64,
        np.dtype(np.int8): _INT8,
        np.dtype(np.uint8): _UINT8,
        np.dtype(np.int16): _INT16,
        np.dtype(np.uint16): _UINT16,
        np.dtype(np.int32): _INT32,
        np.dtype(np.uint32): _UINT32,
        np.dtype(np.int64): _INT64,
        np.dtype(np.bool_): _BOOL,
    }

    _RNG = np.random.default_rng(0)

    def _to_dt(dt: Any) -> _DType:
        if isinstance(dt, _DType):
            return dt
        if dt is None:
            return _FLOAT32
        d = np.dtype(dt)
        return _NP_TO_DT[d]

    def _unwrap(x: Any) -> Any:
        return x._np_array if isinstance(x, CompatTensor) else x

    class CompatTensor:
        def __init__(self, arr: np.ndarray, dtype: _DType | None = None) -> None:
            self._np_array = np.asarray(arr)
            self.dtype = dtype or _NP_TO_DT[self._np_array.dtype]
            self._tl_dtype = self.dtype.name

        @property
        def shape(self) -> tuple[int, ...]:
            return self._np_array.shape

        @property
        def ndim(self) -> int:
            return self._np_array.ndim

        @property
        def T(self) -> CompatTensor:
            return CompatTensor(self._np_array.T, self.dtype)

        def __len__(self) -> int:
            return len(self._np_array)

        def __iter__(self):
            for i in range(len(self._np_array)):
                yield self[i]

        def __array__(self, dtype: Any = None) -> np.ndarray:
            return self._np_array if dtype is None else self._np_array.astype(dtype)

        def numpy(self) -> np.ndarray:
            return self._np_array

        def tolist(self) -> Any:
            return self._np_array.tolist()

        def item(self) -> Any:
            return self._np_array.item()

        def clone(self) -> CompatTensor:
            return CompatTensor(self._np_array.copy(), self.dtype)

        def copy_(self, other: Any) -> CompatTensor:
            self._np_array[...] = _unwrap(other)
            return self

        def add_(self, other: Any) -> CompatTensor:
            self._np_array += _unwrap(other)
            return self

        def contiguous(self) -> CompatTensor:
            return CompatTensor(np.ascontiguousarray(self._np_array), self.dtype)

        def to(self, dt: Any) -> CompatTensor:
            td = _to_dt(dt)
            return CompatTensor(self._np_array.astype(td.np_dtype), td)

        def float(self) -> CompatTensor:
            return self.to(_FLOAT32)

        def double(self) -> CompatTensor:
            return self.to(_FLOAT64)

        def long(self) -> CompatTensor:
            return self.to(_INT64)

        def reshape(self, *shape: Any) -> CompatTensor:
            sh = shape[0] if len(shape) == 1 and isinstance(shape[0], (tuple, list)) else shape
            return CompatTensor(self._np_array.reshape(sh), self.dtype)

        def flatten(self, start_dim: int = 0, end_dim: int = -1) -> CompatTensor:
            nd = self.ndim
            s = start_dim % nd
            e = end_dim % nd
            new_sh = self.shape[:s] + (-1,) + self.shape[e + 1 :]
            return CompatTensor(self._np_array.reshape(new_sh), self.dtype)

        def transpose(self, dim0: int, dim1: int) -> CompatTensor:
            axes = list(range(self.ndim))
            axes[dim0], axes[dim1] = axes[dim1], axes[dim0]
            return CompatTensor(np.transpose(self._np_array, axes), self.dtype)

        def expand(self, *sizes: int) -> CompatTensor:
            sh = tuple(self.shape[i] if s == -1 else s for i, s in enumerate(sizes))
            return CompatTensor(np.broadcast_to(self._np_array, sh), self.dtype)

        def flip(self, dim: int) -> CompatTensor:
            return CompatTensor(np.flip(self._np_array, axis=dim).copy(), self.dtype)

        def chunk(self, chunks: int, dim: int = 0) -> tuple[CompatTensor, ...]:
            return tuple(CompatTensor(a, self.dtype) for a in np.array_split(self._np_array, chunks, axis=dim))

        def abs(self) -> CompatTensor:
            return CompatTensor(np.abs(self._np_array), self.dtype)

        def exp(self) -> CompatTensor:
            return CompatTensor(np.exp(self._np_array), self.dtype)

        def square(self) -> CompatTensor:
            return CompatTensor(np.square(self._np_array), self.dtype)

        def sum(self, dim: int | None = None, keepdim: bool = False) -> CompatTensor:
            return CompatTensor(np.sum(self._np_array, axis=dim, keepdims=keepdim), self.dtype)

        def mean(self, dim: int | None = None, keepdim: bool = False) -> CompatTensor:
            return CompatTensor(np.mean(self._np_array, axis=dim, keepdims=keepdim).astype(self._np_array.dtype), self.dtype)

        def var(self, dim: int | None = None, unbiased: bool = True, keepdim: bool = False) -> CompatTensor:
            ddof = 1 if unbiased else 0
            return CompatTensor(np.var(self._np_array, axis=dim, ddof=ddof, keepdims=keepdim).astype(self._np_array.dtype), self.dtype)

        def max(self) -> CompatTensor:
            return CompatTensor(np.array(np.max(self._np_array), dtype=self._np_array.dtype), self.dtype)

        def argmax(self, dim: int | None = None) -> CompatTensor:
            return CompatTensor(np.asarray(np.argmax(self._np_array, axis=dim), dtype=np.int64), _INT64)

        def cumsum(self, dim: int = 0) -> CompatTensor:
            return CompatTensor(np.cumsum(self._np_array, axis=dim), self.dtype)

        def cummax(self, dim: int = 0) -> Any:
            vals = np.maximum.accumulate(self._np_array, axis=dim)
            return SimpleNamespace(values=CompatTensor(vals, self.dtype))

        def softmax(self, dim: int = -1) -> CompatTensor:
            x = self._np_array.astype(np.float32)
            m = np.max(x, axis=dim, keepdims=True)
            e = np.exp(x - m)
            return CompatTensor((e / np.sum(e, axis=dim, keepdims=True)).astype(self._np_array.dtype), self.dtype)

        def sort(self, dim: int = -1, descending: bool = False) -> Any:
            idx = np.argsort(self._np_array, axis=dim, kind="stable")
            if descending:
                idx = np.flip(idx, axis=dim)
            vals = np.take_along_axis(self._np_array, idx, axis=dim)
            return SimpleNamespace(values=CompatTensor(vals, self.dtype), indices=CompatTensor(idx.astype(np.int64), _INT64))

        def argsort(self, dim: int = -1, descending: bool = False, stable: bool = False) -> CompatTensor:
            arr = -self._np_array if descending else self._np_array
            idx = np.argsort(arr, axis=dim, kind="stable" if (stable or descending) else "quicksort")
            return CompatTensor(idx.astype(np.int64), _INT64)

        def topk(self, k: int, dim: int = -1) -> Any:
            idx = np.argsort(-self._np_array, axis=dim, kind="stable")
            slicer = [slice(None)] * self.ndim
            slicer[dim] = slice(0, k)
            top_idx = idx[tuple(slicer)]
            top_vals = np.take_along_axis(self._np_array, top_idx, axis=dim)
            return SimpleNamespace(values=CompatTensor(top_vals, self.dtype), indices=CompatTensor(top_idx.astype(np.int64), _INT64))

        def gather(self, dim: int, index: CompatTensor) -> CompatTensor:
            return CompatTensor(np.take_along_axis(self._np_array, index._np_array, axis=dim), self.dtype)

        def bincount(self, minlength: int = 0) -> CompatTensor:
            return CompatTensor(np.bincount(self._np_array.astype(np.int64), minlength=minlength), _INT64)

        def __getitem__(self, idx: Any) -> CompatTensor:
            if isinstance(idx, CompatTensor):
                idx = idx._np_array
            elif isinstance(idx, tuple):
                idx = tuple(i._np_array if isinstance(i, CompatTensor) else i for i in idx)
            res = self._np_array[idx]
            if not isinstance(res, np.ndarray):
                res = np.array(res, dtype=self._np_array.dtype)
            return CompatTensor(res, self.dtype)

        def __setitem__(self, idx: Any, val: Any) -> None:
            if isinstance(idx, CompatTensor):
                idx = idx._np_array
            self._np_array[idx] = _unwrap(val)

        def __neg__(self) -> CompatTensor:
            return CompatTensor(-self._np_array, self.dtype)

        def __add__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array + _unwrap(o))

        def __radd__(self, o: Any) -> CompatTensor:
            return CompatTensor(_unwrap(o) + self._np_array)

        def __sub__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array - _unwrap(o))

        def __rsub__(self, o: Any) -> CompatTensor:
            return CompatTensor(_unwrap(o) - self._np_array)

        def __mul__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array * _unwrap(o))

        def __rmul__(self, o: Any) -> CompatTensor:
            return CompatTensor(_unwrap(o) * self._np_array)

        def __truediv__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array / _unwrap(o))

        def __floordiv__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array // _unwrap(o))

        def __mod__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array % _unwrap(o))

        def __matmul__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array @ _unwrap(o))

        def __lt__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array < _unwrap(o), _BOOL)

        def __le__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array <= _unwrap(o), _BOOL)

        def __gt__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array > _unwrap(o), _BOOL)

        def __ge__(self, o: Any) -> CompatTensor:
            return CompatTensor(self._np_array >= _unwrap(o), _BOOL)

        def __eq__(self, o: Any) -> CompatTensor:  # type: ignore[override]
            return CompatTensor(self._np_array == _unwrap(o), _BOOL)

        def __int__(self) -> int:
            return int(self._np_array.item())

        def __float__(self) -> float:
            return float(self._np_array.item())

    def _default_tols(dt: _DType) -> tuple[float, float]:
        # Exact PyTorch torch.testing._comparison.default_tolerances
        if dt == _FLOAT16:
            return (1e-3, 1e-5)
        if dt == _BFLOAT16:
            return (0.016, 1e-5)
        if dt == _FLOAT32:
            return (1.3e-6, 1e-5)
        if dt == _FLOAT64:
            return (1e-7, 1e-7)
        return (0.0, 0.0)

    def _assert_close(
        actual: Any,
        expected: Any,
        *,
        rtol: float | None = None,
        atol: float | None = None,
        equal_nan: bool = False,
    ) -> None:
        a = _unwrap(actual)
        b = _unwrap(expected)
        dt = actual.dtype if isinstance(actual, CompatTensor) else _NP_TO_DT.get(np.asarray(a).dtype, _FLOAT32)
        def_rtol, def_atol = _default_tols(dt)
        r = def_rtol if rtol is None else rtol
        at = def_atol if atol is None else atol
        np.testing.assert_allclose(a, b, rtol=r, atol=at, equal_nan=equal_nan)

    class _Functional:
        @staticmethod
        def silu(x: CompatTensor) -> CompatTensor:
            a = x._np_array.astype(np.float32)
            return CompatTensor(a / (1.0 + np.exp(-a)), x.dtype)

        @staticmethod
        def softplus(x: CompatTensor) -> CompatTensor:
            a = x._np_array.astype(np.float32)
            return CompatTensor(np.where(a > 20.0, a, np.log1p(np.exp(a))).astype(np.float32), x.dtype)

        @staticmethod
        def layer_norm(x: CompatTensor, normalized_shape: tuple[int, ...], weight: CompatTensor, bias: CompatTensor, eps: float = 1e-5) -> CompatTensor:
            axes = tuple(range(-len(normalized_shape), 0))
            a = x._np_array.astype(np.float32)
            m = np.mean(a, axis=axes, keepdims=True)
            v = np.var(a, axis=axes, keepdims=True)
            normed = (a - m) / np.sqrt(v + eps)
            return CompatTensor(normed * weight._np_array + bias._np_array, x.dtype)

        @staticmethod
        def pad(x: CompatTensor, pad_spec: tuple[int, ...], value: float = 0) -> CompatTensor:
            widths = [(0, 0)] * x.ndim
            for i in range(0, len(pad_spec), 2):
                widths[-(i // 2 + 1)] = (pad_spec[i], pad_spec[i + 1])
            return CompatTensor(np.pad(x._np_array, widths, mode="constant", constant_values=value), x.dtype)

    class _CompatTorch:
        float16 = _FLOAT16
        bfloat16 = _BFLOAT16
        float32 = _FLOAT32
        float64 = _FLOAT64
        int8 = _INT8
        uint8 = _UINT8
        int16 = _INT16
        uint16 = _UINT16
        int32 = _INT32
        uint32 = _UINT32
        int64 = _INT64
        bool = _BOOL

        testing = SimpleNamespace(assert_close=_assert_close)
        nn = SimpleNamespace(functional=_Functional)

        @staticmethod
        def manual_seed(seed: int) -> None:
            global _RNG
            _RNG = np.random.default_rng(seed)

        @staticmethod
        def tensor(data: Any, dtype: Any = None) -> CompatTensor:
            if dtype is None:
                arr = np.array(data)
                if arr.dtype == np.float64:
                    arr = arr.astype(np.float32)
                elif arr.dtype == np.int64 and not isinstance(data, np.ndarray):
                    pass
                return CompatTensor(arr)
            td = _to_dt(dtype)
            return CompatTensor(np.array(data, dtype=td.np_dtype), td)

        @staticmethod
        def from_numpy(arr: np.ndarray) -> CompatTensor:
            return CompatTensor(arr)

        @staticmethod
        def empty(*size: Any, dtype: Any = _FLOAT32) -> CompatTensor:
            sh = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size
            td = _to_dt(dtype)
            return CompatTensor(np.empty(sh, dtype=td.np_dtype), td)

        @staticmethod
        def empty_like(x: CompatTensor, dtype: Any = None) -> CompatTensor:
            td = x.dtype if dtype is None else _to_dt(dtype)
            return CompatTensor(np.empty(x.shape, dtype=td.np_dtype), td)

        @staticmethod
        def zeros(*size: Any, dtype: Any = _FLOAT32) -> CompatTensor:
            sh = size[0] if len(size) == 1 and isinstance(size[0], (tuple, list)) else size
            td = _to_dt(dtype)
            return CompatTensor(np.zeros(sh, dtype=td.np_dtype), td)

        @staticmethod
        def full(size: tuple[int, ...], fill_value: Any, dtype: Any = None) -> CompatTensor:
            if dtype is None:
                td = _FLOAT32 if isinstance(fill_value, float) else _INT64
            else:
                td = _to_dt(dtype)
            return CompatTensor(np.full(size, fill_value, dtype=td.np_dtype), td)

        @staticmethod
        def full_like(x: CompatTensor, fill_value: Any) -> CompatTensor:
            return CompatTensor(np.full(x.shape, fill_value, dtype=x.dtype.np_dtype), x.dtype)

        @staticmethod
        def arange(*args: Any, dtype: Any = None) -> CompatTensor:
            arr = np.arange(*args)
            td = _INT64 if dtype is None and arr.dtype.kind == "i" else _to_dt(dtype or _FLOAT32)
            return CompatTensor(arr.astype(td.np_dtype), td)

        @staticmethod
        def linspace(start: float, end: float, steps: int, dtype: Any = _FLOAT32) -> CompatTensor:
            td = _to_dt(dtype)
            return CompatTensor(np.linspace(start, end, steps, dtype=td.np_dtype), td)

        @staticmethod
        def randn(*size: int, dtype: Any = _FLOAT32) -> CompatTensor:
            td = _to_dt(dtype)
            return CompatTensor(_RNG.standard_normal(size).astype(td.np_dtype), td)

        @staticmethod
        def randint(low: int, high: int, size: tuple[int, ...], dtype: Any = _INT64) -> CompatTensor:
            td = _to_dt(dtype)
            return CompatTensor(_RNG.integers(low, high, size=size, dtype=td.np_dtype), td)

        @staticmethod
        def exp(x: CompatTensor) -> CompatTensor:
            return CompatTensor(np.exp(x._np_array), x.dtype)

        @staticmethod
        def log(x: CompatTensor) -> CompatTensor:
            return CompatTensor(np.log(x._np_array), x.dtype)

        @staticmethod
        def rsqrt(x: CompatTensor) -> CompatTensor:
            return CompatTensor((1.0 / np.sqrt(x._np_array)).astype(x._np_array.dtype), x.dtype)

        @staticmethod
        def where(cond: CompatTensor, a: Any, b: Any) -> CompatTensor:
            return CompatTensor(np.where(_unwrap(cond), _unwrap(a), _unwrap(b)))

        @staticmethod
        def signbit(x: CompatTensor) -> CompatTensor:
            return CompatTensor(np.signbit(x._np_array), _BOOL)

        @staticmethod
        def equal(a: CompatTensor, b: CompatTensor) -> bool:
            return bool(np.array_equal(a._np_array, b._np_array))

        @staticmethod
        def stack(tensors: tuple[CompatTensor, ...] | list[CompatTensor], dim: int = 0) -> CompatTensor:
            return CompatTensor(np.stack([t._np_array for t in tensors], axis=dim), tensors[0].dtype)

        @staticmethod
        def cat(tensors: tuple[CompatTensor, ...] | list[CompatTensor], dim: int = 0) -> CompatTensor:
            return CompatTensor(np.concatenate([t._np_array for t in tensors], axis=dim), tensors[0].dtype)

        @staticmethod
        def bmm(a: CompatTensor, b: CompatTensor) -> CompatTensor:
            return CompatTensor(np.matmul(a._np_array, b._np_array), a.dtype)

        @staticmethod
        def bincount(x: CompatTensor, minlength: int = 0) -> CompatTensor:
            return x.bincount(minlength=minlength)

    torch = _CompatTorch()  # type: ignore[assignment]
