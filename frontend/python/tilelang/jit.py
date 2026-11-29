"""TileLang-Weft 2.0 JIT compilation, execution, and `NativeArtifact` export."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
from pathlib import Path
import sys
import threading
from typing import Any, Callable, Iterable

from .language import PrimFunc, prim_func


def library_path(library: str | Path | None = None) -> Path:
    """Resolve the installed or built `libtilelang_weft.so` shared library."""
    if library is not None:
        return Path(library).resolve(strict=True)
    env_override = os.environ.get("TILELANG_WEFT_LIBRARY", "").strip()
    if env_override:
        return Path(env_override).resolve(strict=True)

    pkg_dir = Path(__file__).resolve().parent
    candidates = [
        pkg_dir / "_bundled" / "lib" / "libtilelang_weft.so",
        pkg_dir.parents[2] / ".install" / "lib" / "libtilelang_weft.so",
        pkg_dir.parents[2] / "libtilelang_weft.so",
        Path(sys.prefix) / "lib" / "libtilelang_weft.so",
    ]
    for cand in candidates:
        if cand.is_file():
            return cand.resolve(strict=True)
    raise FileNotFoundError(
        "libtilelang_weft.so not found in package, .install/lib, or sys.prefix/lib; "
        "build/install tilelang-weft or set TILELANG_WEFT_LIBRARY"
    )


@lru_cache(maxsize=4)
def _shared_compiler(lib_str: str, cfg_json: str):
    from compilerinfra import Compiler

    cfg = json.loads(cfg_json) if cfg_json else None
    return Compiler(Path(lib_str), cfg)


def layout(*, library: str | Path | None = None, configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    """Return the compiled `tilelang_weft` product layout and configuration."""
    from compilerinfra import Compiler

    with Compiler(library_path(library), configuration) as comp:
        return comp.describe()


def doctor(*, library: str | Path | None = None, configuration: dict[str, Any] | None = None) -> dict[str, Any]:
    """Probe the installed `tilelang_weft` product and `exits/weft` target readiness."""
    from compilerinfra import Compiler

    with Compiler(library_path(library), configuration) as comp:
        rt_target = comp.runtime("weft", "binding.target").Target()
        key = rt_target.profile(0)
        opts = rt_target.options(key)
        with comp.derive({"exits": {"weft": {"options": opts}}}) as derived:
            desc = derived.describe()
            probe = derived.doctor()
            return {"exits": desc["exits"], "probes": probe}


class JITKernel:
    """Compiled or lazy-specializing TileLang-Weft 2.0 kernel."""

    def __init__(
        self,
        func: PrimFunc,
        *,
        out_idx: list[int] | int | None = None,
        target: str = "weft",
        execution_backend: str | None = None,
        library: str | Path | None = None,
        configuration: dict[str, Any] | None = None,
        pass_configs: dict[str, Any] | None = None,
        fast_math: bool = False,
        fpmath_mode: str | None = None,
        denormal_fp_math: str | None = None,
    ) -> None:
        if not hasattr(func, "to_payload"):
            func = prim_func(func)
        self.prim_func: PrimFunc = func
        if isinstance(out_idx, int):
            self.out_idx: list[int] = [out_idx]
        elif out_idx is not None:
            self.out_idx = [int(i) for i in out_idx]
        else:
            self.out_idx = []

        if target not in ("weft", "cpu", "auto"):
            raise ValueError(f"unsupported TileLang-Weft target {target!r}; expected 'weft'")
        self.exit_name = "weft"
        self.execution_backend = execution_backend or "weft"
        self._lib_path = str(library_path(library))
        self._cfg_json = json.dumps(configuration, sort_keys=True) if configuration else ""
        self.pass_configs = dict(pass_configs or {})

        self.math_options: dict[str, Any] = {}
        if fast_math:
            self.math_options["fast_math"] = True
        if fpmath_mode is not None:
            self.math_options["fpmath_mode"] = fpmath_mode
        if denormal_fp_math is not None:
            self.math_options["denormal_fp_math"] = denormal_fp_math

        self._compiler = _shared_compiler(self._lib_path, self._cfg_json)
        self._views_mod = self._compiler.runtime("tile", "binding.views")
        self._domain_mod = self._compiler.runtime("tile", "binding.domain")
        self._target_rt = self._compiler.runtime("weft", "binding.target").Target()

        self._lock = threading.RLock()
        self._root_bytes: bytes | None = None
        self._artifacts: dict[tuple[tuple[int, ...], int], Any] = {}
        self._last_artifact: Any = None

    @property
    def root_mlir(self) -> str:
        with self._lock:
            if self._root_bytes is None:
                self._root_bytes = self._compiler.root_ir(self.prim_func.to_json_bytes())
            return self._root_bytes.decode("utf-8")

    def _compile_for_scope(self, requested_threads: int = 0) -> tuple[Any, tuple[tuple[int, ...], int]]:
        with self._lock:
            if self._root_bytes is None:
                self._root_bytes = self._compiler.root_ir(self.prim_func.to_json_bytes())

            # Inspect root_ir header cpu_num_threads if present in package later; query current CPU affinity first.
            key = self._target_rt.profile(requested_threads)
            art = self._artifacts.get(key)
            if art is None:
                opts = dict(self._target_rt.options(key), **self.math_options)
                with self._compiler.derive({"exits": {self.exit_name: {"options": opts}}}) as derived:
                    emitted, receipt = derived.compile_runtime(self._root_bytes, exit=self.exit_name)
                pkg = json.loads(emitted.decode("utf-8"))
                decl_threads = int(pkg.get("cpu_num_threads", 0))
                if decl_threads > 0 and requested_threads == 0:
                    eff_key = self._target_rt.profile(decl_threads)
                else:
                    eff_key = key
                art = self._target_rt.materialize(pkg, eff_key)
                art.emitted = emitted
                art.receipt = receipt
                self._artifacts[key] = art
                self._last_artifact = art
            return art, key

    def get_kernel_source(self, kind: str = "weftir") -> str:
        art, _ = self._compile_for_scope()
        if kind == "host":
            return str(art.data["host"])
        return str(art.data["task"])

    def export_native(self, directory: str | Path) -> Path:
        """Compile (if needed) and export a standalone `weft_core.artifact.NativeArtifact` directory."""
        art, _ = self._compile_for_scope()
        return art.export_native(directory)

    def __call__(self, *args: Any, threads: int = 0) -> Any:
        art, _ = self._compile_for_scope(threads)
        abi: list[dict[str, Any]] = art.data["abi"]
        user_indices = [i for i, s in enumerate(abi) if s["kind"] != "implicit_dim"]
        n_user = len(user_indices)

        norm_user_out = [i if i >= 0 else n_user + i for i in self.out_idx]
        allocate_outs = bool(norm_user_out) and len(args) == n_user - len(norm_user_out)
        if not allocate_outs and len(args) != n_user:
            raise TypeError(
                f"kernel {self.prim_func.name!r} expected {n_user} arguments "
                f"(or {n_user - len(norm_user_out)} inputs with out_idx={self.out_idx}), got {len(args)}"
            )

        out_set = {user_indices[u] for u in norm_user_out} if allocate_outs else set()
        user_abi = [abi[i] for i in user_indices]
        user_out_set = set(norm_user_out) if allocate_outs else set()

        # 1. Inspect provided inputs first to resolve symbolic shapes & preferred backend ("torch" vs "numpy").
        prefer_backend = "numpy"
        bound_inputs: list[Any] = []
        in_cursor = 0
        for u_pos, full_idx in enumerate(user_indices):
            if u_pos in user_out_set:
                continue
            spec = abi[full_idx]
            raw_arg = args[in_cursor]
            in_cursor += 1
            if spec["kind"] in ("view", "pointer"):
                bb = self._views_mod.inspect_buffer(raw_arg)
                if bb.dtype != spec["dtype"]:
                    raise TypeError(
                        f"argument {spec['name']!r} expected dtype {spec['dtype']}, got {bb.dtype}"
                    )
                prefer_backend = bb.backend
                bound_inputs.append(bb)
            else:
                bound_inputs.append(raw_arg)

        symbols = self._domain_mod.resolve_symbols(user_abi, bound_inputs, user_out_set)

        # 2. Build full ordered argument list (allocating outputs and filling implicit_dim scalars).
        full_buffers: list[Any] = []
        buf_ptrs: list[int] = []
        scalar_vals: list[int] = []
        allocated_outputs: list[Any] = []
        strided_set = set(int(s) for s in art.data.get("strided_slots", ()))
        stride_vals: list[int] = []

        in_pos = 0
        for idx, spec in enumerate(abi):
            if spec["kind"] == "implicit_dim":
                dim_val = int(symbols[spec["name"]])
                scalar_vals.append(self._views_mod.pack_scalar_i64(dim_val, spec["dtype"]))
                full_buffers.append(None)
                continue
            if idx in out_set:
                out_shape = self._domain_mod.resolve_shape(spec.get("shape", []), symbols)
                out_arr = self._views_mod.allocate_output(spec["dtype"], out_shape, prefer_backend)
                allocated_outputs.append(out_arr)
                bb = self._views_mod.inspect_buffer(out_arr)
            else:
                item = bound_inputs[in_pos]
                in_pos += 1
                if spec["kind"] in ("view", "pointer"):
                    bb = item
                else:
                    bb = None
                    scalar_vals.append(self._views_mod.pack_scalar_i64(item, spec["dtype"]))

            full_buffers.append(bb)
            if bb is not None:
                if idx not in strided_set and len(bb.shape) >= 2:
                    expected_st = 1
                    for d_sz, actual_st in zip(reversed(bb.shape), reversed(bb.strides)):
                        if d_sz > 1 and actual_st != expected_st:
                            raise ValueError(
                                f"argument {spec['name']!r} is non-contiguous (shape={bb.shape}, strides={bb.strides}); "
                                f"declare T.StridedTensor or pass a contiguous buffer"
                            )
                        expected_st *= max(1, d_sz)
                if idx in strided_set:
                    stride_vals.extend(int(st) for st in bb.strides)
                buf_ptrs.append(bb.ptr)

        shape_vals = [int(symbols[s]) for s in art.data.get("shape_parameters", ())]
        grid = self._domain_mod.evaluate_grid(art.data["domain"]["grid"], symbols)

        art.execute(
            buf_ptrs,
            scalar_vals,
            shape_vals,
            stride_vals,
            grid,
            workers=threads if threads > 0 else None,
        )

        if allocate_outs:
            return allocated_outputs[0] if len(allocated_outputs) == 1 else tuple(allocated_outputs)
        return None


def compile(  # noqa: A001
    func: PrimFunc | Callable[..., Any],
    out_idx: list[int] | int | None = None,
    execution_backend: str | None = None,
    target: str = "weft",
    target_host: str | None = None,
    verbose: bool = False,
    pass_configs: dict[str, Any] | None = None,
    *,
    library: str | Path | None = None,
    configuration: dict[str, Any] | None = None,
    fast_math: bool = False,
    fpmath_mode: str | None = None,
    denormal_fp_math: str | None = None,
) -> JITKernel:
    """Compile a `@T.prim_func` into an executable `JITKernel`."""
    _ = (target_host, verbose)
    pf = func if hasattr(func, "to_payload") else prim_func(func)
    kern = JITKernel(
        pf,
        out_idx=out_idx,
        target=target,
        execution_backend=execution_backend,
        library=library,
        configuration=configuration,
        pass_configs=pass_configs,
        fast_math=fast_math,
        fpmath_mode=fpmath_mode,
        denormal_fp_math=denormal_fp_math,
    )
    # Trigger ahead-of-time compilation for the active CPU affinity immediately.
    kern._compile_for_scope()
    return kern


def par_compile(
    funcs: Iterable[PrimFunc | Callable[..., Any]],
    *,
    num_workers: int | None = None,
    **kwargs: Any,
) -> list[JITKernel]:
    """Compile multiple `@T.prim_func` kernels concurrently."""
    items = list(funcs)
    if len(items) <= 1:
        return [compile(f, **kwargs) for f in items]
    with ThreadPoolExecutor(max_workers=num_workers) as pool:
        return list(pool.map(lambda f: compile(f, **kwargs), items))


def jit(
    func: Callable[..., Any] | PrimFunc | None = None,
    *,
    out_idx: list[int] | int | None = None,
    execution_backend: str | None = None,
    target: str = "weft",
    target_host: str | None = None,
    verbose: bool = False,
    pass_configs: dict[str, Any] | None = None,
    library: str | Path | None = None,
    configuration: dict[str, Any] | None = None,
    fast_math: bool = False,
    fpmath_mode: str | None = None,
    denormal_fp_math: str | None = None,
):
    """Decorator supporting both direct `@T.prim_func` and parameterized kernel factories."""
    _ = (target_host, verbose)
    common_kw = {
        "out_idx": out_idx,
        "execution_backend": execution_backend,
        "target": target,
        "library": library,
        "configuration": configuration,
        "pass_configs": pass_configs,
        "fast_math": fast_math,
        "fpmath_mode": fpmath_mode,
        "denormal_fp_math": denormal_fp_math,
    }

    def _decorator(obj: Any) -> Any:
        if hasattr(obj, "to_payload"):
            return JITKernel(obj, **common_kw)

        # Check if `obj` is a factory function returning a `@T.prim_func` (`def gemm(M, N, K): @T.prim_func def main(...): ... return main`)
        cache: dict[tuple[Any, ...], JITKernel] = {}
        cache_lock = threading.RLock()

        def _factory_wrapper(*f_args: Any, **f_kwargs: Any) -> Any:
            key = (f_args, tuple(sorted(f_kwargs.items())))
            with cache_lock:
                cached = cache.get(key)
            if cached is not None:
                return cached
            produced = obj(*f_args, **f_kwargs)
            if hasattr(produced, "to_payload"):
                kern = JITKernel(produced, **common_kw)
                with cache_lock:
                    cache[key] = kern
                return kern
            raise TypeError(
                f"@tilelang.jit factory {getattr(obj, '__name__', obj)!r} must return a @T.prim_func, "
                f"got {type(produced).__name__}"
            )

        _factory_wrapper.__name__ = getattr(obj, "__name__", "jit_factory")
        _factory_wrapper.__wrapped__ = obj
        return _factory_wrapper

    return _decorator if func is None else _decorator(func)
