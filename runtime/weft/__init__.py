"""Runtime package for `exits/weft`, exposing `load_measured_callable` for CIMEAS1 measurement."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from runtime.weft.binding.target import Target, discover_weft_scope
from runtime.weft.launch.native import (
    MeasuredWeftCallable,
    WeftCompiledArtifact,
    build_weft_options,
    create_measured_callable,
    rewrite_riscv_bf16_intrinsic_c,
)


def load_measured_callable(
    *,
    header: Mapping[str, Any],
    payload: bytes,
    case: Any = None,
    profile: str = "",
    threads: int = 1,
    work_dir: Path | str | None = None,
) -> MeasuredWeftCallable:
    """Load a verified CIMEAS1 package into an RTLD_LOCAL `MeasuredWeftCallable`."""
    return create_measured_callable(
        header=header,
        payload=payload,
        case=case,
        profile=str(profile),
        threads=int(threads),
        work_dir=Path(work_dir) if work_dir is not None else Path("."),
        discover_fn=discover_weft_scope,
    )


__all__ = [
    "MeasuredWeftCallable",
    "Target",
    "WeftCompiledArtifact",
    "build_weft_options",
    "discover_weft_scope",
    "load_measured_callable",
    "rewrite_riscv_bf16_intrinsic_c",
]
