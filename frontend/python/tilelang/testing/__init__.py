"""Lightweight test helpers (`tilelang.testing`) safe for minimal production venvs without `pytest`."""

from __future__ import annotations

from typing import Any, Callable, TypeVar

try:
    import pytest as _pytest
except ImportError:
    _pytest = None  # type: ignore[assignment]

_F = TypeVar("_F", bound=Callable[..., Any])


def _fallback_skip(reason: str) -> Callable[[_F], _F]:
    def _decorator(fn: _F) -> _F:
        setattr(fn, "__tilelang_skip_reason__", reason)
        return fn

    return _decorator


def set_random_seed(seed: int = 0) -> None:
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


_SKIP_CUDA_REASON = "TileLang-Weft 2.0 targets CPU/RISC-V via exits/weft"
requires_cuda = (
    _pytest.mark.skip(reason=_SKIP_CUDA_REASON)
    if _pytest is not None
    else _fallback_skip(_SKIP_CUDA_REASON)
)

__all__ = ["requires_cuda", "set_random_seed"]
