"""weft-core 0.2.0 native compilation, Toolchain resolution (ccache-safe), and OpenMP host execution."""

from __future__ import annotations

import copy
import ctypes as ct
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any, Callable, Mapping

from runtime.cpu.binding.profile import IME1_VALID_CORES, K3_A100_AI_CORES
from runtime.cpu.cache.files import build_directory
from runtime.tile.binding.domain import evaluate_grid


def _is_ccache_wrapper(path_str: str) -> bool:
    try:
        resolved = Path(path_str).resolve()
        return "ccache" in resolved.name.lower() or "ccache" in Path(path_str).parts
    except OSError:
        return "ccache" in path_str.lower()


def _find_non_ccache_executable(name: str) -> str | None:
    raw_path = os.environ.get("PATH", "")
    for directory in raw_path.split(os.pathsep):
        if not directory:
            continue
        cand = Path(directory) / name
        if cand.is_file() and os.access(cand, os.X_OK) and not _is_ccache_wrapper(str(cand)):
            return str(cand.resolve())
    return None


def _clang_has_stddef(clang_bin: str) -> bool:
    try:
        res_dir = subprocess.check_output(
            [clang_bin, "-print-resource-dir"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        return bool(res_dir) and (Path(res_dir) / "include" / "stddef.h").is_file()
    except Exception:
        return False


def _discover_clang_resource_dir() -> str | None:
    sys_clang = _find_non_ccache_executable("clang")
    if sys_clang:
        try:
            rdir = subprocess.check_output(
                [sys_clang, "-print-resource-dir"], text=True, stderr=subprocess.DEVNULL
            ).strip()
            if rdir and (Path(rdir) / "include" / "stddef.h").is_file():
                return str(Path(rdir).resolve())
        except Exception:
            pass

    deps_root = Path(sys.prefix).resolve().parent / "deps"
    if deps_root.is_dir():
        for cand in sorted(deps_root.glob("*/lib/clang/*"), reverse=True):
            if (cand / "include" / "stddef.h").is_file():
                return str(cand.resolve())
    return None


def resolve_weft_toolchain(cpu_target: Any):
    """Resolve weft_core.toolchain.Toolchain using bundled clang/libomp while skipping ccache wrappers."""
    import weft_core
    from weft_core.toolchain import Toolchain

    cfg: dict[str, Any] = {}
    cflags: list[str] = []
    ldflags: list[str] = []
    runtime_files: dict[str, str] = {}

    weft_pkg_dir = Path(weft_core.__file__).resolve().parent
    bundled_clang = weft_pkg_dir / "bin" / "clang"
    bundled_inc = weft_pkg_dir / "include"
    bundled_lib = weft_pkg_dir / "lib"

    explicit_cc = os.environ.get("WEFT_CORE_CC") or os.environ.get("TRITON_WEFT_CC")
    if explicit_cc and not _is_ccache_wrapper(explicit_cc):
        cfg["cc"] = explicit_cc
        if bundled_inc.is_dir():
            cflags.append(f"-I{bundled_inc}")
        if bundled_lib.is_dir():
            ldflags.extend([f"-L{bundled_lib}", "-Wl,-rpath,$ORIGIN/lib"])
            for omp in sorted(bundled_lib.glob("libomp*.so*")):
                if omp.name.startswith(("libomp.so", "libomp-")):
                    runtime_files[f"lib/{omp.name}"] = str(omp)
    elif bundled_clang.is_file():
        if not _clang_has_stddef(str(bundled_clang)):
            fallback_res = _discover_clang_resource_dir()
            if fallback_res:
                cflags.append(f"-resource-dir={fallback_res}")
    else:
        sys_clang = _find_non_ccache_executable("clang")
        if sys_clang:
            cfg["cc"] = sys_clang

    if cflags:
        cfg["cflags"] = tuple(cflags)
    if ldflags:
        cfg["ldflags"] = tuple(ldflags)
    if runtime_files:
        cfg["runtime_files"] = runtime_files

    orig_path = os.environ.get("PATH", "")
    clean_dirs = [
        d for d in orig_path.split(os.pathsep) if d and "ccache" not in Path(d).parts
    ]
    env_override = os.pathsep.join(clean_dirs)
    old_val = os.environ.get("PATH")
    try:
        os.environ["PATH"] = env_override
        return Toolchain.resolve(cfg, cpu_target)
    finally:
        if old_val is None:
            os.environ.pop("PATH", None)
        else:
            os.environ["PATH"] = old_val


class WeftCompiledArtifact:
    """Compiled task.weftir + host.c artifact backed by weft-core 0.2.0."""

    def __init__(
        self,
        data: dict[str, Any],
        cpu_target: Any,
        scope: tuple[int, ...],
        workers: int,
        *,
        profile_hint: str = "",
    ) -> None:
        self.data = data
        self.cpu_target = cpu_target
        self.scope = scope
        self.workers = workers
        self.profile_hint = profile_hint
        self._lock = threading.RLock()
        self._host_lib: ct.CDLL | None = None
        self._entry_fn: Any = None
        self._error_fn: Any = None
        self._cache_dir: Path | None = None
        self._native_loaded: Any = None

    @property
    def semantic_ir(self) -> str:
        return str(self.data["task"])

    @property
    def physical_ir(self) -> str:
        cache_dir = self._ensure_built()
        for cand in ("kernel.x86ir", "kernel.riscvir", "diag.x86ir", "diag.riscvir"):
            p = cache_dir / "task_artifact" / cand
            if p.is_file():
                return p.read_text(encoding="utf-8")
        p2 = cache_dir / "lowered_physical.ir"
        if p2.is_file():
            return p2.read_text(encoding="utf-8")
        return ""

    @property
    def target_source(self) -> str:
        cache_dir = self._ensure_built()
        p = cache_dir / "target_emitted.src"
        if p.is_file():
            return p.read_text(encoding="utf-8")
        for cand in ("kernel.llir", "kernel.c"):
            p_cand = cache_dir / "task_artifact" / cand
            if p_cand.is_file():
                return p_cand.read_text(encoding="utf-8")
        return str(self.data["task"])

    @property
    def native_artifact(self) -> Any:
        with self._lock:
            if self._native_loaded is None:
                from weft_core.artifact import NativeArtifact

                cache_dir = self._ensure_built()
                self._native_loaded = NativeArtifact.load(cache_dir / "task_artifact")
            return self._native_loaded

    def _ensure_built(self) -> Path:
        with self._lock:
            if self._cache_dir is not None and self._host_lib is not None:
                return self._cache_dir

            from weft_core import compiler as weft_compiler

            toolchain = resolve_weft_toolchain(self.cpu_target)
            identity = {
                "schema": "tilelang-weft-v2-host-v2",
                "target": asdict(self.cpu_target),
                "weft_compiler": weft_compiler.identity(),
                "toolchain": toolchain.identity,
                "package": self.data,
            }
            cache_dir, _hit = build_directory(
                "weft",
                identity,
                lambda stage: self._build_into(stage, toolchain),
                profile_hint=self.profile_hint,
            )
            host_so = cache_dir / "host.so"
            lib = ct.CDLL(str(host_so), mode=os.RTLD_LOCAL)

            entry = getattr(lib, self.data["host_entry"])
            entry.argtypes = [
                ct.POINTER(ct.c_void_p),
                ct.POINTER(ct.c_int64),
                ct.POINTER(ct.c_int64),
                ct.POINTER(ct.c_int64),
                ct.c_int64,
                ct.c_int64,
                ct.c_int64,
                ct.c_int64,
                ct.c_int64,
            ]
            entry.restype = ct.c_int32

            err_fn = getattr(lib, self.data["host_error"], None)
            if err_fn is not None:
                err_fn.argtypes = []
                err_fn.restype = ct.c_char_p

            self._cache_dir = cache_dir
            self._host_lib = lib
            self._entry_fn = entry
            self._error_fn = err_fn
            return cache_dir

    def _build_into(self, stage: Path, toolchain: Any) -> None:
        from weft_core import compiler as weft_compiler
        from weft_core.artifact import NativeArtifact
        from weft_core.launcher import single_instance_abi
        from weft_core.options import WeftOptions, X86Options

        task_ir = str(self.data["task"])
        (stage / "task.weftir").write_text(task_ir, encoding="utf-8")

        mod = weft_compiler.parse_module(task_ir)
        mod.verify()

        if self.cpu_target.arch == "x86_64":
            opts = X86Options(num_cpu_threads=int(self.data.get("cpu_num_threads", 0)))
        else:
            opts = WeftOptions(
                num_cpu_threads=int(self.data.get("cpu_num_threads", 0)),
                matrix_extension=self.cpu_target.matrix_extension,
                data_cache=self.cpu_target.data_cache,
            )

        bindings = {**asdict(self.cpu_target), **asdict(opts)}
        lowered, report = weft_compiler.lower(mod, bindings)
        emitted = weft_compiler.emit(lowered)
        report["pipeline"].extend(emitted["compilation"]["pipeline"])

        abi = emitted["kernel"] if self.cpu_target.arch == "x86_64" else emitted["kernels"][0]
        src = emitted["llvm_ir"] if self.cpu_target.arch == "x86_64" else emitted["intrinsic_c"]

        (stage / "lowered_physical.ir").write_text(str(lowered), encoding="utf-8")
        (stage / "target_emitted.src").write_text(str(src), encoding="utf-8")

        used_exts = set(abi.get("used_extensions") or ())
        allowed_exts: set[str] = set()
        if self.cpu_target.arch == "riscv64":
            if set(self.scope) <= IME1_VALID_CORES and self.cpu_target.matrix_extension == "spacemit-ime1":
                allowed_exts.add("spacemit-ime1")
            if set(self.scope) <= K3_A100_AI_CORES and self.cpu_target.matrix_extension == "spacemit-ime2":
                allowed_exts.add("spacemit-ime2")
        elif self.cpu_target.arch == "x86_64":
            allowed_exts.update({"amx-tile", "amx-bf16", "amx-int8"})

        disallowed = used_exts - allowed_exts
        if disallowed:
            raise RuntimeError(
                f"compiled task requires hardware extensions {sorted(disallowed)} "
                f"unavailable on pinned CPU scope {self.scope}"
            )

        single_abi = single_instance_abi(abi)
        single_abi.setdefault("bindings", {})

        metadata = {
            **asdict(opts),
            "target": self.cpu_target,
            "producer": "tilelang",
            "kernel_abi": abi,
            "single_instance_abi": single_abi,
            "compilation": report,
            "source_bindings": {},
            "required_extensions": tuple(sorted(used_exts)),
            "launch_args": [
                a["name"] for a in abi["arguments"] if not a["name"].startswith("__triton_")
            ],
        }

        binary = toolchain.compile(src, metadata, self.cpu_target, stage)
        diag_files = {
            "weftir": task_ir,
            "x86ir" if self.cpu_target.arch == "x86_64" else "riscvir": str(lowered),
            "llir" if self.cpu_target.arch == "x86_64" else "c": src,
        }
        native = NativeArtifact.create(binary, SimpleNamespace(**metadata), diag_files)
        native.export(stage / "task_artifact")

        pkg_hash = hashlib.sha256(json.dumps(self.data, sort_keys=True).encode("utf-8")).hexdigest()[:16]
        task_lib_dir = stage / "task"
        task_lib_dir.mkdir()
        task_so_name = f"libtask_{abi['symbol']}_{pkg_hash}.so"
        shutil.copy2(stage / "task_artifact" / "kernel.so", task_lib_dir / task_so_name)
        if (stage / "task_artifact" / "lib").is_dir():
            shutil.copytree(stage / "task_artifact" / "lib", task_lib_dir / "lib")

        (stage / "task_bridge.h").write_text(
            "#pragma once\n"
            "#include <stdbool.h>\n"
            "#include <stddef.h>\n"
            "#include <stdint.h>\n"
            + abi["declaration"]
            + "\nint weft_kernel_take_status(char *error, size_t error_size);\n"
            "void weft_kernel_release_hw_context(void);\n",
            encoding="utf-8",
        )
        (stage / "host.c").write_text(str(self.data["host"]), encoding="utf-8")

        x86 = self.cpu_target.arch == "x86_64"
        target_flags = [] if x86 else [f"-mabi={self.cpu_target.abi}"]
        march = self.cpu_target.march
        if x86:
            from weft_core.compiler import x86_target_capabilities

            xfacts = x86_target_capabilities(
                self.cpu_target.march, self.cpu_target.abi, self.cpu_target.vlen_bits
            )
            march = xfacts["target"]["llvm_cpu"]
            target_flags = [f"-m{feat}" for feat in self.cpu_target.march.split("+")[1:]]

        cflags = tuple(
            f for f in toolchain.cflags if not (x86 and f == f"-march={self.cpu_target.march}")
        )
        ldflags = tuple(
            f for f in toolchain.ldflags if not (x86 and f == f"-march={self.cpu_target.march}")
        )

        host_cmd = [
            toolchain.cc,
            f"--target={toolchain.target}",
            f"-march={march}",
            *target_flags,
            *cflags,
            "-std=gnu11",
            "-O3",
            "-fopenmp",
            "-fPIC",
            "-shared",
            "-Werror=incompatible-pointer-types",
            "host.c",
            "-Ltask",
            f"-l:{task_so_name}",
            *ldflags,
            "-Wl,-rpath,$ORIGIN/task:$ORIGIN/task/lib",
            "-o",
            "host.so",
        ]
        if toolchain.sysroot:
            host_cmd.insert(2, f"--sysroot={toolchain.sysroot}")

        subprocess.run(host_cmd, cwd=stage, check=True)

    def execute(
        self,
        buf_ptrs: list[int],
        scalar_vals: list[int],
        shape_vals: list[int],
        stride_vals: list[int],
        grid: tuple[int, int, int],
        *,
        grain: int | None = None,
        workers: int | None = None,
    ) -> None:
        self._ensure_built()
        n_buf = len(buf_ptrs)
        n_sc = len(scalar_vals)
        n_sh = len(shape_vals)
        n_st = len(stride_vals)

        buf_arr = (ct.c_void_p * max(1, n_buf))(*buf_ptrs) if n_buf else (ct.c_void_p * 1)(0)
        sc_arr = (ct.c_int64 * max(1, n_sc))(*scalar_vals) if n_sc else (ct.c_int64 * 1)(0)
        sh_arr = (ct.c_int64 * max(1, n_sh))(*shape_vals) if n_sh else (ct.c_int64 * 1)(0)
        st_arr = (ct.c_int64 * max(1, n_st))(*stride_vals) if n_st else (ct.c_int64 * 1)(0)

        eff_grain = int(grain if grain is not None else self.data.get("work_grain", 1))
        eff_workers = int(workers if workers is not None else self.workers)

        status = int(
            self._entry_fn(
                buf_arr,
                sc_arr,
                sh_arr,
                st_arr,
                int(grid[0]),
                int(grid[1]),
                int(grid[2]),
                eff_grain,
                eff_workers,
            )
        )
        if status != 0:
            detail = ""
            if self._error_fn is not None:
                raw = self._error_fn()
                if raw:
                    detail = raw.decode("utf-8", errors="replace")
            suffix = f": {detail}" if detail else ""
            raise RuntimeError(f"TileLang-Weft host execution failed with status {status}{suffix}")

    def export_native(self, directory: str | Path) -> Path:
        """Export standard weft_core NativeArtifact (kernel.so, kernel.h, manifest.json, kernel.native.json)."""
        return self.native_artifact.export(directory)


_CANONICAL_PORT_ALIASES: dict[str, str] = {
    "Weights": "W",
    "Activation": "X",
    "Output": "Y",
    "Quantized": "Xq",
    "Half": "Xh",
    "Grid": "grid",
    "Signs": "signs",
    "Codebook": "codebook",
    "Scale": "scale",
    "HalfBits": "f16_bits",
    "Powers": "powers",
    "Query": "Q",
    "Key": "K",
    "Value": "V",
}

_SCALAR_BYTE_SIZE: dict[str, int] = {
    "bool": 1,
    "i1": 1,
    "i8": 1,
    "u8": 1,
    "i16": 2,
    "u16": 2,
    "f16": 2,
    "bf16": 2,
    "i32": 4,
    "u32": 4,
    "f32": 4,
    "i64": 8,
    "u64": 8,
    "f64": 8,
}


class MeasuredWeftCallable:
    """RTLD_LOCAL measured callable satisfying `tilelang_weft_bench.compilerinfra_adapter`."""

    def __init__(
        self,
        *,
        abi: dict[str, Any],
        aliases: dict[str, str],
        row_ids: list[str],
        default_winner_row_id: str | None,
        invoke_fn: Callable[[list[int], str, int], None],
    ) -> None:
        self.abi = abi
        self.aliases = aliases
        self.row_ids = row_ids
        self.default_winner_row_id = default_winner_row_id
        self._invoke_fn = invoke_fn

    def invoke(self, addresses: list[int], row_id: str, threads: int) -> None:
        self._invoke_fn(addresses, row_id, threads)

    def close(self) -> None:
        return None


def create_measured_callable(
    *,
    header: Mapping[str, Any],
    payload: bytes,
    case: Any,
    profile: str,
    threads: int,
    work_dir: Path,
    discover_fn: Callable[[tuple[int, ...]], Any],
) -> MeasuredWeftCallable:
    """Materialize a verified CIMEAS1 package into an executable `MeasuredWeftCallable`."""
    _ = work_dir
    pkg = json.loads(payload.decode("utf-8"))
    if not isinstance(pkg, dict):
        raise ValueError("TileLang-Weft CIMEAS1 payload must be a JSON object")

    scope = tuple(sorted(os.sched_getaffinity(0)))
    cpu_target, rv_profile, *_ = discover_fn(scope)
    eff_threads = max(1, int(threads))
    art = WeftCompiledArtifact(
        pkg,
        cpu_target,
        scope,
        eff_threads,
        profile_hint=str(profile or rv_profile),
    )
    art._ensure_built()

    single_abi: dict[str, Any] = copy.deepcopy(art.native_artifact.metadata.single_instance_abi)
    implicit_dim_names = {
        str(entry["name"])
        for entry in (pkg.get("abi") or [])
        if isinstance(entry, Mapping) and entry.get("kind") == "implicit_dim"
    }
    for arg in single_abi.get("arguments", ()):
        if arg.get("kind") == "scalar" and arg.get("name") in implicit_dim_names:
            arg["shape_parameter"] = True

    declared_port_names: set[str] = set()
    if case is not None:
        try:
            from weft_bench.workloads import ports as wb_ports

            declared_port_names = {str(p.name) for p in wb_ports(case)}
        except Exception:
            declared_port_names = set()

    aliases: dict[str, str] = dict(pkg.get("arguments") or {})
    for arg in single_abi.get("arguments", ()):
        aname = str(arg.get("name", ""))
        if (
            aname
            and aname not in aliases
            and aname not in declared_port_names
            and aname in _CANONICAL_PORT_ALIASES
        ):
            aliases[aname] = _CANONICAL_PORT_ALIASES[aname]

    row_grains: dict[str, int] = {}
    pkg_row_ids: list[str] = []
    for row_entry in pkg.get("rows") or ():
        if isinstance(row_entry, Mapping) and "row_id" in row_entry:
            rid = str(row_entry["row_id"])
            pkg_row_ids.append(rid)
            row_grains[rid] = max(1, int(row_entry.get("grain", pkg.get("work_grain", 1))))

    decisions = header.get("decisions") or ()
    multi = [
        d for d in decisions if isinstance(d, Mapping) and len(d.get("rows") or ()) > 1
    ]
    if multi:
        raw_rows = [str(r) for r in multi[0].get("rows") or ()]
    elif pkg_row_ids:
        raw_rows = pkg_row_ids
    else:
        raw_rows = ["0"]

    seen_rows: set[str] = set()
    row_ids: list[str] = []
    for rid in raw_rows:
        if rid not in seen_rows:
            seen_rows.append if False else seen_rows.add(rid)
            row_ids.append(rid)
    if not row_ids:
        row_ids = ["0"]

    default_winner = row_ids[0] if len(row_ids) == 1 else None
    args_meta = list(single_abi.get("arguments") or ())
    shape_params = [str(s) for s in (single_abi.get("shape_parameters") or ())]
    num_strides = sum(len(a.get("shape", ())) for a in args_meta if a.get("strided"))
    grid_spec = list((pkg.get("domain") or {}).get("grid") or [1, 1, 1])
    base_shape_map: dict[str, int] = {
        str(k): int(v) for k, v in (getattr(case, "shape", None) or {}).items()
    }
    default_grain = max(1, int(pkg.get("work_grain", 1)))

    def _invoke(addresses: list[int], row_id: str, run_threads: int) -> None:
        cursor = 0
        buf_ptrs: list[int] = []
        scalar_vals: list[int] = []
        symbols = dict(base_shape_map)

        for arg in args_meta:
            addr = int(addresses[cursor])
            cursor += 1
            if arg["kind"] in ("view", "pointer"):
                buf_ptrs.append(addr)
            else:
                dt = str(arg.get("dtype", "f32"))
                nbytes = _SCALAR_BYTE_SIZE.get(dt, 4)
                cell = ct.c_int64(0)
                if addr != 0:
                    ct.memmove(ct.byref(cell), addr, nbytes)
                sval = int(cell.value)
                scalar_vals.append(sval)
                if arg.get("shape_parameter"):
                    symbols[str(arg["name"])] = sval

        shape_vals: list[int] = []
        for sym_name in shape_params:
            addr = int(addresses[cursor])
            cursor += 1
            sval = (
                int(ct.c_size_t.from_address(addr).value)
                if addr != 0
                else int(symbols.get(sym_name, 0))
            )
            shape_vals.append(sval)
            symbols[sym_name] = sval

        stride_vals: list[int] = []
        for _ in range(num_strides):
            addr = int(addresses[cursor])
            cursor += 1
            st_val = int(ct.c_size_t.from_address(addr).value) if addr != 0 else 1
            stride_vals.append(st_val)

        grid = evaluate_grid(grid_spec, symbols)
        rid_key = str(row_id)
        if rid_key in row_grains:
            grain = row_grains[rid_key]
        elif rid_key.startswith("g") and rid_key[1:].isdigit():
            grain = max(1, int(rid_key[1:]))
        else:
            grain = default_grain

        workers = int(run_threads) if run_threads > 0 else eff_threads
        art.execute(
            buf_ptrs,
            scalar_vals,
            shape_vals,
            stride_vals,
            grid,
            grain=grain,
            workers=workers,
        )

    return MeasuredWeftCallable(
        abi=single_abi,
        aliases=aliases,
        row_ids=row_ids,
        default_winner_row_id=default_winner,
        invoke_fn=_invoke,
    )
