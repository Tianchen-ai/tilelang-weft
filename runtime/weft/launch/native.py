"""weft-core 0.2.0 native compilation, Toolchain resolution (ccache-safe), and OpenMP host execution."""

from __future__ import annotations

import copy
import ctypes as ct
from dataclasses import asdict, replace as dc_replace
import hashlib
import json
import os
from pathlib import Path
import re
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


def build_weft_options(data: Mapping[str, Any], cpu_target: Any) -> Any:
    """Materialize `WeftOptions` or `X86Options` from serialized package `weft_options`."""
    from weft_core.options import WeftOptions, X86Options

    raw_opts = dict(data.get("weft_options") or {})
    raw_opts.pop("meta", None)
    default_threads = int(data.get("cpu_num_threads", 0))
    if cpu_target.arch == "x86_64":
        valid_fields = set(X86Options.__dataclass_fields__.keys())
        filtered = {k: v for k, v in raw_opts.items() if k in valid_fields}
        filtered.setdefault("num_cpu_threads", default_threads)
        if "pipeline_depth" in filtered:
            filtered["pipeline_depth"] = max(1, min(4, int(filtered["pipeline_depth"])))
        return X86Options(**filtered)

    valid_fields = set(WeftOptions.__dataclass_fields__.keys())
    filtered = {k: v for k, v in raw_opts.items() if k in valid_fields}
    filtered.setdefault("num_cpu_threads", default_threads)
    filtered["matrix_extension"] = cpu_target.matrix_extension
    filtered["data_cache"] = cpu_target.data_cache
    if "lmul_eighths" in filtered:
        lm8 = int(filtered["lmul_eighths"])
        filtered["lmul_eighths"] = lm8 if lm8 in (8, 16, 32, 64) else 8
    if "unroll" in filtered:
        filtered["unroll"] = max(1, min(4, int(filtered["unroll"])))
    if "pipeline_depth" in filtered:
        filtered["pipeline_depth"] = max(1, min(4, int(filtered["pipeline_depth"])))
    return WeftOptions(**filtered)


def lower_and_emit_weft_task(
    task_ir: str,
    data: Mapping[str, Any],
    cpu_target: Any,
) -> tuple[Any, dict[str, Any], dict[str, Any], Any]:
    """Lower and emit `task_ir` with schedule `weft_options` and conservative step-down fallback."""
    from weft_core import compiler as weft_compiler

    opts = build_weft_options(data, cpu_target)
    try:
        mod = weft_compiler.parse_module(task_ir)
        mod.verify()
        bindings = {**asdict(cpu_target), **asdict(opts)}
        lowered, report = weft_compiler.lower(mod, bindings)
        emitted = weft_compiler.emit(lowered)
        return lowered, report, emitted, opts
    except weft_compiler.CompilationError as initial_err:
        if cpu_target.arch == "x86_64":
            if getattr(opts, "pipeline_depth", 1) > 1:
                opts = dc_replace(opts, pipeline_depth=1)
                mod = weft_compiler.parse_module(task_ir)
                mod.verify()
                lowered, report = weft_compiler.lower(
                    mod, {**asdict(cpu_target), **asdict(opts)}
                )
                emitted = weft_compiler.emit(lowered)
                return lowered, report, emitted, opts
            raise

        cand_opts = opts
        last_err: Exception = initial_err
        for next_pd, next_unr, next_lm8 in (
            (1, cand_opts.unroll, cand_opts.lmul_eighths),
            (1, 1, cand_opts.lmul_eighths),
            (1, 1, max(8, cand_opts.lmul_eighths // 2)),
            (1, 1, 8),
        ):
            if (next_pd, next_unr, next_lm8) == (
                cand_opts.pipeline_depth,
                cand_opts.unroll,
                cand_opts.lmul_eighths,
            ):
                continue
            try_opts = dc_replace(
                cand_opts,
                pipeline_depth=next_pd,
                unroll=next_unr,
                lmul_eighths=next_lm8,
                pointwise_issue_copies=1 if next_unr == 1 else min(4, next_unr),
            )
            try:
                mod = weft_compiler.parse_module(task_ir)
                mod.verify()
                lowered, report = weft_compiler.lower(
                    mod, {**asdict(cpu_target), **asdict(try_opts)}
                )
                emitted = weft_compiler.emit(lowered)
                return lowered, report, emitted, try_opts
            except weft_compiler.CompilationError as step_err:
                last_err = step_err
                continue
        raise last_err


def _split_last_top_level_comma(arg_str: str) -> tuple[str, str] | None:
    depth = 0
    last_comma = -1
    for idx, ch in enumerate(arg_str):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            last_comma = idx
    if last_comma < 0:
        return None
    return arg_str[:last_comma].strip(), arg_str[last_comma + 1 :].strip()


def _normalize_ptr_offset_key(ptr_expr: str) -> str:
    """Normalize full pointer-offset expression so multi-row/column sub-vectors never collide."""
    return re.sub(r"\s+", "", ptr_expr.strip())


def rewrite_riscv_bf16_intrinsic_c(intrinsic_c: str, march: str) -> str:
    """Eliminate scalar `weft_bf16_to_f32` tile-spill loops in RISC-V `intrinsic_c`.

    - When `zvfbfwma` is present in `march`, upgrades widened BF16 RVV FMAs directly to
      hardware `__riscv_vfwmaccbf16_vv_f32m*` / `__riscv_vfwmaccbf16_vf_f32m*`.
    - On non-`zvfbfwma` RVV targets, replaces stack-spilled scalar `weft_bf16_to_f32`
      reloads with in-register RVV `vzext_vf2 + vsll_vx + vreinterpret`.
    """
    if "weft_bf16_to_f32(" not in intrinsic_c:
        return intrinsic_c
    marker = "__attribute__((aligned"
    split_pos = intrinsic_c.find(marker)
    if split_pos < 0:
        return intrinsic_c
    header = intrinsic_c[:split_pos]
    body = intrinsic_c[split_pos:]
    if "weft_bf16_to_f32(" not in body:
        return intrinsic_c

    bf16_buf_pairs: dict[str, str] = {}
    conv_loop_re = re.compile(
        r"(?:[ \t]*#pragma GCC unroll \d+\n)?"
        r"[ \t]*for\s*\([^{]+\{\n"
        r"(?:(?:[ \t]*#pragma GCC unroll \d+\n)?[ \t]*for\s*\([^{]+\{\n)?"
        r"[ \t]*uint16_t\s+(\w+)\s*=\s*\*\(\(\(uint16_t \*\)(\w+)\)\s*\+[^\n]+\n"
        r"[ \t]*\*\(\(\(float \*\)(\w+)\)\s*\+[^\n]+=\s*weft_bf16_to_f32\(\1\);\n"
        r"(?:[ \t]*\}\n)?[ \t]*\}\n"
    )
    for m in conv_loop_re.finditer(body):
        u_buf, f_buf = m.group(2), m.group(3)
        bf16_buf_pairs[f_buf] = u_buf

    if not bf16_buf_pairs:
        return intrinsic_c

    vse16_re = re.compile(
        r"__riscv_vse16_v_u16(mf?\d+)\(\(\(uint16_t \*\)(\w+)\)\s*\+\s*(.+)\);"
    )
    vle32_line_re = re.compile(
        r"^([ \t]*)(?:(vfloat32m\d+_t\s+)|if\s*\([^\n]*?\)\s*)?(\w+)\s*=\s*__riscv_vle32_v_f32(m\d+)\(\(\(float \*\)(\w+)\)\s*\+\s*(.+)\);$",
        re.MULTILINE,
    )

    events: list[tuple[int, str, re.Match[str]]] = []
    for m in vse16_re.finditer(body):
        events.append((m.start(), "store", m))
    for m in vle32_line_re.finditer(body):
        events.append((m.start(), "load", m))
    events.sort(key=lambda it: it[0])

    u16_stores: dict[tuple[str, str], tuple[str, str]] = {}
    # Map f32 vector variable -> (u16_var, u16_lmul, f32_lmul, vl_expr, u16_buf, f32_buf, inline_decl)
    f32_origin: dict[str, tuple[str, str, str, str, str, str, str]] = {}
    for _pos, kind, m in events:
        if kind == "store":
            u_lmul, u_buf, rest = m.group(1), m.group(2), m.group(3)
            sp1 = _split_last_top_level_comma(rest)
            if not sp1:
                continue
            before_vl, _vl = sp1
            sp2 = _split_last_top_level_comma(before_vl)
            if not sp2:
                continue
            off_expr, u_var = sp2
            u16_stores[(u_buf, _normalize_ptr_offset_key(off_expr))] = (u_var.strip(), u_lmul)
        else:
            inline_decl = m.group(2) or ""
            f_var, f_lmul, f_buf, rest = m.group(3), m.group(4), m.group(5), m.group(6)
            u_buf = bf16_buf_pairs.get(f_buf)
            if not u_buf:
                continue
            sp = _split_last_top_level_comma(rest)
            if not sp:
                continue
            off_expr, vl_expr = sp
            origin = u16_stores.get((u_buf, _normalize_ptr_offset_key(off_expr)))
            if not origin:
                continue
            u_var, u_lmul = origin
            f32_origin[f_var] = (u_var, u_lmul, f_lmul, vl_expr, u_buf, f_buf, inline_decl)

    if not f32_origin:
        return intrinsic_c

    has_zvfbfwma = "zvfbfwma" in str(march).lower()
    used_vf_helper = False

    if has_zvfbfwma:
        vv_re = re.compile(
            r"__riscv_vfmacc_vv_f32(m\d+)\(\s*(\w+)\s*,\s*(\w+)\s*,\s*(\w+)\s*,\s*([^)]+)\)"
        )

        def _repl_vv(m: re.Match[str]) -> str:
            f_lmul, acc, lhs, rhs, vl = (
                m.group(1),
                m.group(2),
                m.group(3),
                m.group(4),
                m.group(5).strip(),
            )
            lo = f32_origin.get(lhs)
            ro = f32_origin.get(rhs)
            if lo and ro and lo[1] == ro[1] and lo[2] == f_lmul:
                ul = lo[1]
                return (
                    f"__riscv_vfwmaccbf16_vv_f32{f_lmul}({acc}, "
                    f"__riscv_vreinterpret_v_u16{ul}_bf16{ul}({lo[0]}), "
                    f"__riscv_vreinterpret_v_u16{ul}_bf16{ul}({ro[0]}), {vl})"
                )
            return m.group(0)

        body = vv_re.sub(_repl_vv, body)

        vf_re = re.compile(
            r"__riscv_vfmacc_vf_f32(m\d+)\(\s*(\w+)\s*,\s*weft_bf16_to_f32\((\w+)\)\s*,\s*(\w+)\s*,\s*([^)]+)\)"
        )

        def _repl_vf(m: re.Match[str]) -> str:
            nonlocal used_vf_helper
            f_lmul, acc, sc_u16, rhs, vl = (
                m.group(1),
                m.group(2),
                m.group(3),
                m.group(4),
                m.group(5).strip(),
            )
            ro = f32_origin.get(rhs)
            if ro and ro[2] == f_lmul:
                used_vf_helper = True
                ul = ro[1]
                return (
                    f"__riscv_vfwmaccbf16_vf_f32{f_lmul}({acc}, "
                    f"weft_u16_to_bf16({sc_u16}), "
                    f"__riscv_vreinterpret_v_u16{ul}_bf16{ul}({ro[0]}), {vl})"
                )
            return m.group(0)

        body = vf_re.sub(_repl_vf, body)

    # Replace remaining uses of f32_origin vars with in-register RVV widening, or drop dead reloads
    for f_var, (u_var, _u_lmul, f_lmul, vl_expr, _u_buf, _f_buf, inline_decl) in f32_origin.items():
        # Strip reload line first to check if f_var has any downstream consumer uses
        reload_pat = re.compile(
            rf"^([ \t]*)(?:vfloat32{re.escape(f_lmul)}_t\s+|if\s*\([^\n]*?\)\s*)?{re.escape(f_var)}\s*=\s*__riscv_vle32_v_f32{re.escape(f_lmul)}\(\(\(float \*\)[^\n]+;\n",
            re.MULTILINE,
        )
        init_pat = re.compile(
            rf"^([ \t]*)vfloat32{re.escape(f_lmul)}_t\s+{re.escape(f_var)}\s*=\s*__riscv_vfmv_v_f_f32{re.escape(f_lmul)}\([^\n]+;\n",
            re.MULTILINE,
        )
        body_wo_reload = reload_pat.sub("", body)
        body_wo_decl = init_pat.sub("", body_wo_reload)
        if re.search(rf"\b{re.escape(f_var)}\b", body_wo_decl):
            widen_stmt = (
                rf"\1{inline_decl}{f_var} = __riscv_vreinterpret_v_u32{f_lmul}_f32{f_lmul}("
                rf"__riscv_vsll_vx_u32{f_lmul}("
                rf"__riscv_vzext_vf2_u32{f_lmul}({u_var}, {vl_expr}), 16, {vl_expr}));\n"
            )
            body = reload_pat.sub(widen_stmt, body)
        else:
            body = body_wo_decl

    # Remove dead scalar weft_bf16_to_f32 conversion loops and dead u16/f32 stack spill buffers
    def _drop_dead_conv(m: re.Match[str]) -> str:
        f_buf = m.group(3)
        body_without = body.replace(m.group(0), "")
        if not re.search(rf"\b{re.escape(f_buf)}\b", body_without.replace(f"uint8_t {f_buf}[", "")):
            return ""
        return m.group(0)

    body = conv_loop_re.sub(_drop_dead_conv, body)

    for f_buf, u_buf in bf16_buf_pairs.items():
        f_decl_re = re.compile(rf"^[ \t]*_Alignas\(\d+\)\s+uint8_t\s+{re.escape(f_buf)}\[\d+\];\n", re.MULTILINE)
        body_no_fdecl = f_decl_re.sub("", body)
        if not re.search(rf"\b{re.escape(f_buf)}\b", body_no_fdecl):
            body = body_no_fdecl
        u_store_re = re.compile(
            rf"^[ \t]*(?:if\s*\([^\n]*?\)\s*)?__riscv_vse16_v_u16mf?\d+\(\(\(uint16_t \*\){re.escape(u_buf)}\)[^\n]+;\n",
            re.MULTILINE,
        )
        u_decl_re = re.compile(rf"^[ \t]*_Alignas\(\d+\)\s+uint8_t\s+{re.escape(u_buf)}\[\d+\];\n", re.MULTILINE)
        body_no_u = u_decl_re.sub("", u_store_re.sub("", body))
        if not re.search(rf"\b{re.escape(u_buf)}\b", body_no_u):
            body = body_no_u

    if used_vf_helper and "weft_u16_to_bf16" not in header:
        header += (
            "\nstatic inline __attribute__((always_inline, unused)) __bf16 weft_u16_to_bf16(uint16_t x) {\n"
            "  __bf16 y; memcpy(&y, &x, sizeof(y)); return y;\n"
            "}\n\n"
        )
    return header + body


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
        self._batch_entry_fn: Any = None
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
                "schema": "tilelang-weft-v2-host-v3",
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

            batch_sym = str(self.data.get("host_entry_batch") or "tilelang_host_entry_batch")
            batch_entry = getattr(lib, batch_sym, None)
            if batch_entry is not None:
                batch_entry.argtypes = [
                    ct.POINTER(ct.c_void_p),
                    ct.POINTER(ct.c_int64),
                    ct.POINTER(ct.c_int64),
                    ct.POINTER(ct.c_int64),
                    ct.c_int64,
                    ct.c_int64,
                    ct.c_int64,
                    ct.c_int64,
                    ct.c_int64,
                    ct.c_int64,
                ]
                batch_entry.restype = ct.c_int32

            err_fn = getattr(lib, self.data["host_error"], None)
            if err_fn is not None:
                err_fn.argtypes = []
                err_fn.restype = ct.c_char_p

            self._cache_dir = cache_dir
            self._host_lib = lib
            self._entry_fn = entry
            self._batch_entry_fn = batch_entry
            self._error_fn = err_fn
            return cache_dir

    def _build_into(self, stage: Path, toolchain: Any) -> None:
        from weft_core import compiler as weft_compiler
        from weft_core.artifact import NativeArtifact
        from weft_core.launcher import single_instance_abi

        task_ir = str(self.data["task"])
        (stage / "task.weftir").write_text(task_ir, encoding="utf-8")

        lowered, report, emitted, opts = lower_and_emit_weft_task(
            task_ir, self.data, self.cpu_target
        )
        report["pipeline"].extend(emitted["compilation"]["pipeline"])

        abi = emitted["kernel"] if self.cpu_target.arch == "x86_64" else emitted["kernels"][0]
        src = emitted["llvm_ir"] if self.cpu_target.arch == "x86_64" else emitted["intrinsic_c"]
        if self.cpu_target.arch != "x86_64":
            src = rewrite_riscv_bf16_intrinsic_c(str(src), self.cpu_target.march)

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
        repeat: int = 1,
    ) -> None:
        eff_repeat = int(repeat)
        if eff_repeat <= 0:
            return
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

        if self._batch_entry_fn is not None:
            status = int(
                self._batch_entry_fn(
                    buf_arr,
                    sc_arr,
                    sh_arr,
                    st_arr,
                    int(grid[0]),
                    int(grid[1]),
                    int(grid[2]),
                    eff_grain,
                    eff_workers,
                    eff_repeat,
                )
            )
        else:
            status = 0
            for _ in range(eff_repeat):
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
                    break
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
        invoke_batch_fn: Callable[[list[int], str, int, int], None] | None = None,
    ) -> None:
        self.abi = abi
        self.aliases = aliases
        self.row_ids = row_ids
        self.default_winner_row_id = default_winner_row_id
        self._invoke_fn = invoke_fn
        self._invoke_batch_fn = invoke_batch_fn

    def invoke(self, addresses: list[int], row_id: str, threads: int) -> None:
        self._invoke_fn(addresses, row_id, threads)

    def invoke_batch(
        self,
        addresses: list[int],
        row_id: str,
        threads: int,
        repeat_count: int,
    ) -> None:
        count = int(repeat_count)
        if count <= 0:
            return
        if self._invoke_batch_fn is not None:
            self._invoke_batch_fn(addresses, row_id, threads, count)
        else:
            for _ in range(count):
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

    has_dyn_shape = bool(shape_params) or any(a.get("shape_parameter") for a in args_meta)
    static_grid = evaluate_grid(grid_spec, base_shape_map) if not has_dyn_shape else None

    def _invoke_with_repeat(
        addresses: list[int],
        row_id: str,
        run_threads: int,
        repeat_count: int,
    ) -> None:
        cursor = 0
        buf_ptrs: list[int] = []
        scalar_vals: list[int] = []
        symbols = dict(base_shape_map) if has_dyn_shape else base_shape_map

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

        grid = static_grid if static_grid is not None else evaluate_grid(grid_spec, symbols)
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
            repeat=int(repeat_count),
        )

    def _invoke(addresses: list[int], row_id: str, run_threads: int) -> None:
        _invoke_with_repeat(addresses, row_id, run_threads, 1)

    return MeasuredWeftCallable(
        abi=single_abi,
        aliases=aliases,
        row_ids=row_ids,
        default_winner_row_id=default_winner,
        invoke_fn=_invoke,
        invoke_batch_fn=_invoke_with_repeat,
    )
