"""Compatibility and CPU/RISC-V binding surface (`import tilelang.weft`)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from .. import formats as formats
from .. import language as language
from . import frontend as frontend
from . import kernels as kernels


class _AffinityGuard:
    """Supports both imperative `bind_cpus(cpus)` and scoped `with bind_cpus(cpus):`."""

    def __init__(self, previous: set[int], active: tuple[int, ...]) -> None:
        self._previous = previous
        self.cpus = active

    def __enter__(self) -> tuple[int, ...]:
        return self.cpus

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        try:
            os.sched_setaffinity(0, self._previous)
        except OSError:
            pass


def bind_cpus(cpus: Iterable[int]) -> _AffinityGuard:
    """Pin the current process to a homogeneous CPU set (with K3 A100 `/proc/set_ai_thread` support)."""
    cpu_tuple = tuple(sorted(int(c) for c in cpus))
    if not cpu_tuple:
        raise ValueError("bind_cpus requires a non-empty CPU list")

    previous = set(os.sched_getaffinity(0))

    ai_proc = Path("/proc/set_ai_thread")
    if set(cpu_tuple) <= set(range(8, 16)) and ai_proc.exists():
        try:
            ai_proc.write_text(f"{os.getpid()}\n", encoding="utf-8")
        except OSError:
            pass

    from weft_core.cpu import bind_cpus as _weft_bind_cpus

    _weft_bind_cpus(cpu_tuple)
    return _AffinityGuard(previous, cpu_tuple)


def target() -> str:
    """Return the canonical CompilerInfra exit target identifier ('weft')."""
    return "weft"


__all__ = ["bind_cpus", "formats", "frontend", "kernels", "language", "target"]
