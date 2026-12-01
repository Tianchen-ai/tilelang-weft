"""Runtime buffer/scalar inspection, alias detection, and output allocation."""

from __future__ import annotations

from dataclasses import dataclass
import math
import struct
from typing import Any

_DTYPE_SPECS: dict[str, tuple[str, int, str]] = {
    "f32": ("float32", 4, "float32"),
    "f64": ("float64", 8, "float64"),
    "f16": ("float16", 2, "float16"),
    "bf16": ("bfloat16", 2, "uint16"),
    "i8": ("int8", 1, "int8"),
    "u8": ("uint8", 1, "uint8"),
    "i16": ("int16", 2, "int16"),
    "u16": ("uint16", 2, "uint16"),
    "i32": ("int32", 4, "int32"),
    "u32": ("uint32", 4, "uint32"),
    "i64": ("int64", 8, "int64"),
    "u64": ("uint64", 8, "uint64"),
    "i1": ("bool", 1, "bool_"),
}

_CANONICAL_DTYPE = {
    "float32": "f32",
    "fp32": "f32",
    "f32": "f32",
    "float": "f32",
    "float64": "f64",
    "fp64": "f64",
    "f64": "f64",
    "double": "f64",
    "float16": "f16",
    "fp16": "f16",
    "f16": "f16",
    "half": "f16",
    "bfloat16": "bf16",
    "bf16": "bf16",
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
}


def canonical_dtype(name: str) -> str:
    key = str(name).removeprefix("torch.").strip()
    if key not in _CANONICAL_DTYPE:
        raise ValueError(f"unsupported tensor/scalar dtype: {name!r}")
    return _CANONICAL_DTYPE[key]


@dataclass
class BoundBuffer:
    owner: Any
    ptr: int
    dtype: str
    itemsize: int
    shape: tuple[int, ...]
    strides: tuple[int, ...]
    nbytes: int
    backend: str  # "torch" | "numpy"


def _is_torch_tensor(obj: Any) -> bool:
    cls_mod = getattr(type(obj), "__module__", "")
    return cls_mod.startswith("torch") and hasattr(obj, "data_ptr") and hasattr(obj, "stride")


def inspect_buffer(obj: Any) -> BoundBuffer:
    if _is_torch_tensor(obj):
        if str(obj.device) != "cpu":
            raise ValueError(f"TileLang-Weft CPU runtime requires CPU tensors, got device={obj.device}")
        dt = canonical_dtype(str(obj.dtype))
        _, itemsize, _ = _DTYPE_SPECS[dt]
        shape = tuple(int(d) for d in obj.shape)
        strides = tuple(int(s) for s in obj.stride())
        ptr = int(obj.data_ptr())
        nbytes = int(obj.numel()) * itemsize
        return BoundBuffer(obj, ptr, dt, itemsize, shape, strides, nbytes, "torch")

    # Support custom TestTensor shim wrapping numpy ndarray (`obj._np_array` + `obj._tl_dtype`)
    if hasattr(obj, "_np_array"):
        arr = obj._np_array
        override_dt = getattr(obj, "_tl_dtype", None)
        dt = canonical_dtype(override_dt or str(arr.dtype))
        _, itemsize, _ = _DTYPE_SPECS[dt]
        shape = tuple(int(d) for d in arr.shape)
        strides = tuple(int(s // itemsize) for s in arr.strides)
        ptr = int(arr.ctypes.data)
        return BoundBuffer(obj, ptr, dt, itemsize, shape, strides, int(arr.nbytes), "numpy")

    import numpy as np

    if isinstance(obj, np.ndarray):
        dt = canonical_dtype(str(obj.dtype))
        _, itemsize, _ = _DTYPE_SPECS[dt]
        shape = tuple(int(d) for d in obj.shape)
        strides = tuple(int(s // itemsize) for s in obj.strides)
        ptr = int(obj.ctypes.data)
        return BoundBuffer(obj, ptr, dt, itemsize, shape, strides, int(obj.nbytes), "numpy")

    raise TypeError(f"expected a CPU torch.Tensor or numpy.ndarray, got {type(obj).__name__}")


def allocate_output(dtype: str, shape: tuple[int, ...], prefer_backend: str) -> Any:
    dt = canonical_dtype(dtype)
    torch_name, _, np_name = _DTYPE_SPECS[dt]
    if prefer_backend == "torch":
        import torch

        return torch.empty(shape, dtype=getattr(torch, torch_name), device="cpu")
    import numpy as np

    return np.empty(shape, dtype=getattr(np, np_name))


def pack_scalar_i64(value: Any, dtype: str) -> int:
    if hasattr(value, "item") and callable(value.item):
        value = value.item()
    dt = canonical_dtype(dtype)
    if dt == "f32":
        raw = struct.pack("<f", float(value)) + b"\x00\x00\x00\x00"
        return struct.unpack("<q", raw)[0]
    if dt == "f64":
        return struct.unpack("<q", struct.pack("<d", float(value)))[0]
    if dt == "f16":
        raw = struct.pack("<e", float(value)) + b"\x00" * 6
        return struct.unpack("<q", raw)[0]
    if dt == "bf16":
        bits32 = struct.unpack("<I", struct.pack("<f", float(value)))[0]
        bf16 = ((bits32 + 0x7FFF + ((bits32 >> 16) & 1)) >> 16) & 0xFFFF
        return int(bf16)
    if dt == "i1":
        return 1 if bool(value) else 0
    if dt.startswith("u"):
        return struct.unpack("<q", struct.pack("<Q", int(value) & 0xFFFFFFFFFFFFFFFF))[0]
    return int(value)


def compute_alias_groups(buffers: list[BoundBuffer | None]) -> list[int]:
    n = len(buffers)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    spans: list[tuple[int, int] | None] = []
    for b in buffers:
        if b is None or b.nbytes <= 0 or b.ptr == 0:
            spans.append(None)
        else:
            spans.append((b.ptr, b.ptr + b.nbytes))

    overlapped = [False] * n
    for i in range(n):
        if spans[i] is None:
            continue
        lo_i, hi_i = spans[i]
        for j in range(i + 1, n):
            if spans[j] is None:
                continue
            lo_j, hi_j = spans[j]
            if lo_i < hi_j and lo_j < hi_i:
                union(i, j)
                overlapped[i] = True
                overlapped[j] = True

    group_ids: dict[int, int] = {}
    out: list[int] = []
    for i, b in enumerate(buffers):
        if b is None:
            out.append(-1)
        elif not overlapped[i]:
            out.append(0)
        else:
            r = find(i)
            if r not in group_ids:
                group_ids[r] = len(group_ids) + 1
            out.append(group_ids[r])
    return out
