"""Pure-Python lightweight `tilelang.tvm` compatibility facade (zero C++ TVM dependency)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

_GLOBAL_FUNCS: dict[str, Callable[..., Any]] = {}


def register_global_func(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    _GLOBAL_FUNCS[name] = fn
    return fn


class _FFINamespace:
    @staticmethod
    def get_global_func(name: str, allow_missing: bool = False) -> Callable[..., Any] | None:
        if name in _GLOBAL_FUNCS:
            return _GLOBAL_FUNCS[name]
        if allow_missing:
            return None
        raise KeyError(f"Global function {name!r} is not registered")

    @staticmethod
    def register_func(name: str, fn: Callable[..., Any] | None = None, override: bool = True):
        def _wrap(f: Callable[..., Any]) -> Callable[..., Any]:
            if not override and name in _GLOBAL_FUNCS:
                return _GLOBAL_FUNCS[name]
            _GLOBAL_FUNCS[name] = f
            return f

        return _wrap if fn is None else _wrap(fn)


@dataclass(frozen=True)
class TargetKind:
    name: str


class Target:
    """Lightweight target descriptor compatible with `tilelang.backend`."""

    def __init__(self, spec: str | dict[str, Any] | Target) -> None:
        if isinstance(spec, Target):
            self.kind = spec.kind
            self.keys = spec.keys
            self.attrs = dict(spec.attrs)
            return
        if isinstance(spec, dict):
            kind_name = str(spec.get("kind", "")).strip()
            raw_keys = spec.get("keys", [kind_name] if kind_name else [])
            self.kind = TargetKind(kind_name)
            self.keys = tuple(str(k) for k in raw_keys)
            self.attrs = {k: v for k, v in spec.items() if k not in ("kind", "keys")}
            return
        if isinstance(spec, str):
            parts = spec.strip().split()
            kind_name = parts[0] if parts else ""
            keys: list[str] = [kind_name] if kind_name else []
            attrs: dict[str, Any] = {}
            for tok in parts[1:]:
                if tok.startswith("-keys="):
                    for k in tok.removeprefix("-keys=").split(","):
                        if k and k not in keys:
                            keys.append(k)
                elif "=" in tok:
                    ak, av = tok.lstrip("-").split("=", 1)
                    attrs[ak] = av
            self.kind = TargetKind(kind_name)
            self.keys = tuple(keys)
            self.attrs = attrs
            return
        raise TypeError(f"Unsupported Target specification: {spec!r}")

    def __repr__(self) -> str:
        return f"Target(kind={self.kind.name!r}, keys={self.keys!r})"


class _TargetModule:
    Target = Target
    TargetKind = TargetKind


class IRModule:
    """Lightweight container mapping global symbols to `@T.prim_func` objects."""

    def __init__(self, functions: dict[str, Any] | None = None) -> None:
        self.functions: dict[str, Any] = dict(functions or {})

    def __getitem__(self, name: str) -> Any:
        return self.functions[name]


ffi = _FFINamespace()
target = _TargetModule()

__all__ = ["IRModule", "Target", "TargetKind", "ffi", "register_global_func", "target"]
