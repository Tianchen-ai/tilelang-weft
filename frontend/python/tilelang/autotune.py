"""Candidate configuration search (`@tilelang.autotune`) with aliased-input restoration."""

from __future__ import annotations

import functools
import time
from typing import Any, Callable


def _clone_buffer(buf: Any) -> Any:
    if hasattr(buf, "clone") and callable(buf.clone):
        return buf.clone()
    if hasattr(buf, "copy") and callable(buf.copy):
        return buf.copy()
    return buf


def _copy_buffer_inplace(dst: Any, src: Any) -> None:
    if hasattr(dst, "copy_") and callable(dst.copy_):
        dst.copy_(src)
        return
    try:
        dst[...] = src
    except Exception:
        pass


def _snapshot_args(args: list[Any]) -> tuple[list[tuple[Any, Any]], Callable[[], list[Any]]]:
    """Capture unique storage owners so aliased arguments (`[source, source]`) stay aliased on replay and restore cleanly."""
    seen_ids: dict[int, int] = {}
    owners: list[tuple[Any, Any]] = []
    arg_to_owner: list[int | None] = []

    for item in args:
        if hasattr(item, "clone") or hasattr(item, "copy"):
            oid = id(item)
            if oid not in seen_ids:
                seen_ids[oid] = len(owners)
                owners.append((item, _clone_buffer(item)))
            arg_to_owner.append(seen_ids[oid])
        else:
            arg_to_owner.append(None)

    def make_fresh_aliased_copy() -> list[Any]:
        cloned_owners = [_clone_buffer(saved) for _, saved in owners]
        return [
            args[i] if owner_idx is None else cloned_owners[owner_idx]
            for i, owner_idx in enumerate(arg_to_owner)
        ]

    return owners, make_fresh_aliased_copy


def _verify_close(actual: Any, expected: Any, atol: float, rtol: float, max_mismatched_ratio: float) -> None:
    import numpy as np

    a = actual.detach().cpu().numpy() if hasattr(actual, "detach") else np.asarray(actual)
    b = expected.detach().cpu().numpy() if hasattr(expected, "detach") else np.asarray(expected)
    if a.shape != b.shape:
        raise AssertionError(f"autotune output shape mismatch: {a.shape} vs {b.shape}")
    if a.size == 0:
        return
    diff = np.abs(a.astype(np.float64) - b.astype(np.float64))
    tol = float(atol) + float(rtol) * np.abs(b.astype(np.float64))
    bad = int(np.sum(diff > tol))
    if bad / a.size > float(max_mismatched_ratio):
        raise AssertionError(
            f"autotune reference check failed: {bad}/{a.size} elements exceeded atol={atol}, rtol={rtol}"
        )


def autotune(
    configs: list[dict[str, Any]],
    warmup: int = 5,
    rep: int = 10,
    timeout: int = 100,
    supply_type: Any = None,
    ref_prog: Callable[..., Any] | None = None,
    supply_prog: Callable[..., list[Any]] | None = None,
    rtol: float = 1e-2,
    atol: float = 1e-2,
    max_mismatched_ratio: float = 0.01,
    skip_check: bool = False,
    cache_input_tensors: bool = False,
    **extra_kwargs: Any,
):
    _ = (timeout, supply_type, cache_input_tensors, extra_kwargs)
    if not configs:
        raise ValueError("@tilelang.autotune requires at least one configuration dictionary")

    def _decorator(jit_factory: Callable[..., Any]):
        tuned_cache: dict[tuple[Any, ...], Any] = {}

        @functools.wraps(jit_factory)
        def _wrapped(*args: Any, **kwargs: Any) -> Any:
            cache_key = (args, tuple(sorted(kwargs.items())))
            if cache_key in tuned_cache:
                return tuned_cache[cache_key]

            raw_inputs: list[Any] | None = None
            owners: list[tuple[Any, Any]] = []
            make_fresh: Callable[[], list[Any]] | None = None
            if supply_prog is not None:
                raw_inputs = list(supply_prog(args))
                owners, make_fresh = _snapshot_args(raw_inputs)

            ref_args: list[Any] | None = None
            ref_out: Any = None
            if ref_prog is not None and make_fresh is not None and not skip_check:
                ref_args = make_fresh()
                ref_out = ref_prog(*ref_args)

            best_kernel = None
            best_ns: int | None = None
            try:
                for cfg in configs:
                    merged_kw = {**kwargs, **cfg}
                    cand = jit_factory(*args, **merged_kw)
                    if make_fresh is None:
                        best_kernel = cand
                        break

                    if ref_args is not None and not skip_check:
                        check_args = make_fresh()
                        cand_out = cand(*check_args)
                        if ref_out is not None and cand_out is not None:
                            _verify_close(cand_out, ref_out, atol, rtol, max_mismatched_ratio)
                        else:
                            for ca, ra in zip(check_args, ref_args):
                                if hasattr(ca, "shape"):
                                    _verify_close(ca, ra, atol, rtol, max_mismatched_ratio)

                    for _ in range(max(1, int(warmup))):
                        w_args = make_fresh()
                        cand(*w_args)

                    samples: list[int] = []
                    for _ in range(max(1, int(rep))):
                        r_args = make_fresh()
                        t0 = time.perf_counter_ns()
                        cand(*r_args)
                        samples.append(time.perf_counter_ns() - t0)
                    samples.sort()
                    med = samples[len(samples) // 2]
                    if best_ns is None or med < best_ns:
                        best_ns = med
                        best_kernel = cand
            finally:
                # Always restore caller-supplied aliased/read-write tensors to initial state!
                for orig_buf, saved_clone in owners:
                    _copy_buffer_inplace(orig_buf, saved_clone)

            assert best_kernel is not None
            tuned_cache[cache_key] = best_kernel
            return best_kernel

        return _wrapped

    return _decorator


__all__ = ["autotune"]
