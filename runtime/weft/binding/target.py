"""Pure weft-core 0.2.0 CPU/RISC-V capability discovery (zero Triton dependency)."""

from __future__ import annotations

from functools import lru_cache
import os
from typing import Any

from runtime.cpu.binding.profile import (
    IME1_VALID_CORES,
    _identify_riscv_profile_from_records,
    calibration_profile,
    cpuinfo_isa_extensions,
    parse_cpuinfo,
    private_cache_bytes,
)
from runtime.weft.launch.native import WeftCompiledArtifact

_RVV_BASE = "rv64gcv_zfh_zvfh_zicbop_zihintpause"
RVV_V100_MARCH = _RVV_BASE + "_zba_zbb_zbc_zbs_zfbfmin_zvfbfmin_zvfbfwma"
_MARCH_APPEND_ORDER = (
    "zfh",
    "zvfh",
    "zba",
    "zbb",
    "zbc",
    "zbs",
    "zfbfmin",
    "zvfbfmin",
    "zvfbfwma",
)


def _discover_weft_scope_from_facts(
    scope: tuple[int, ...],
    facts: dict[str, Any],
    cpuinfo_records: dict[int, dict[str, str]] | None = None,
):
    import weft_core
    from weft_core.cpu import _native_target
    from weft_core.target import CPUTarget, target_capabilities

    observed_cpus = tuple(sorted(int(c) for c in facts.get("cpus", ())))
    if set(observed_cpus) != set(scope):
        raise ValueError(
            f"weft_core native discovery CPUs {observed_cpus} do not match active affinity {scope}"
        )

    base_target = _native_target(facts)
    arch = base_target.arch
    exec_isa = facts.get("execution_isa_extensions") or facts.get("isa_extensions") or {}
    if isinstance(exec_isa, dict):
        raw_isa = {str(k).lower() for k in exec_isa.keys()}
    else:
        raw_isa = {str(x).lower() for x in exec_isa}

    records = parse_cpuinfo() if cpuinfo_records is None else cpuinfo_records
    if arch == "riscv64":
        # Union `/proc/cpuinfo` `isa` tokens for `scope` into `isa_set` BEFORE
        # checking BF16 extensions (`riscv_hwprobe` omits `zfbfmin`/`zvfbfmin`/`zvfbfwma` on V100!).
        raw_isa |= set(cpuinfo_isa_extensions(scope, records=records))
        if base_target.march:
            raw_isa |= {tok.lower() for tok in base_target.march.split("_")[1:] if tok}

    isa_set = frozenset(raw_isa)
    has_zfbfmin = "zfbfmin" in isa_set
    has_zvfbfmin = "zvfbfmin" in isa_set
    has_zvfbfwma = "zvfbfwma" in isa_set

    rv_profile = ""
    if arch == "riscv64":
        rv_profile = _identify_riscv_profile_from_records(scope, has_zvfbfmin, records)
        march = base_target.march
        present = {tok.lower() for tok in march.split("_")[1:] if tok}
        for ext in _MARCH_APPEND_ORDER:
            if ext in isa_set and ext not in present:
                march += "_" + ext
                present.add(ext)

        if rv_profile == "rvv-v100":
            mat_ext = "none"
        elif rv_profile == "k1":
            ime1_ok = set(scope) <= IME1_VALID_CORES and base_target.matrix_extension == "spacemit-ime1"
            mat_ext = "spacemit-ime1" if ime1_ok else "none"
        else:
            mat_ext = base_target.matrix_extension

        if march != base_target.march or mat_ext != base_target.matrix_extension:
            base_target = CPUTarget(
                "weft",
                "riscv64",
                march,
                base_target.abi,
                base_target.vlen_bits,
                mat_ext,
                base_target.data_cache,
            )

    tcaps = target_capabilities(
        base_target,
        matrix_extension="none" if arch == "x86_64" else base_target.matrix_extension,
    )
    caps_obj = dict(tcaps.get("capabilities") or {})
    t_obj = dict(tcaps.get("target") or facts.get("target") or {})
    brg = dict(tcaps.get("onednn_brgemm") or facts.get("onednn_brgemm") or {})

    if arch == "x86_64":
        vec_bits = int(t_obj.get("vector_bits") or t_obj.get("vlen_bits") or 256)
    else:
        vec_bits = int(base_target.vlen_bits or t_obj.get("vlen_bits") or 128)

    vec_regs = int(
        caps_obj.get("vector_registers")
        or (32 if arch == "riscv64" else (32 if vec_bits >= 512 else 16))
    )
    lmul_list = list(caps_obj.get("legal_lmul_eighths") or ())
    max_lmul8 = int(max(lmul_list)) if lmul_list else (64 if arch == "riscv64" else 8)
    priv_stack = int(caps_obj.get("private_stack_bytes") or 65536)
    weft_ver = str(getattr(weft_core, "__version__", "0.2.0"))

    return (
        base_target,
        rv_profile,
        vec_bits,
        vec_regs,
        max_lmul8,
        priv_stack,
        weft_ver,
        isa_set,
        has_zfbfmin,
        has_zvfbfmin,
        has_zvfbfwma,
        brg,
    )


@lru_cache(maxsize=16)
def discover_weft_scope(scope: tuple[int, ...]):
    from weft_core import compiler as weft_compiler

    facts = weft_compiler.native_target()
    return _discover_weft_scope_from_facts(scope, facts)


def build_target_options_from_discovery(
    scope: tuple[int, ...],
    workers: int,
    discovered: tuple[Any, ...],
    *,
    l1_override: int | None = None,
    l2_override: int | None = None,
) -> dict[str, object]:
    (
        cpu_target,
        rv_profile,
        vec_bits,
        vec_regs,
        max_lmul8,
        priv_stack,
        weft_ver,
        isa_set,
        has_zfbfmin,
        has_zvfbfmin,
        has_zvfbfwma,
        brg,
    ) = discovered

    ime1_cores_valid = cpu_target.arch == "riscv64" and (set(scope) <= IME1_VALID_CORES)
    ime1_active = bool(ime1_cores_valid and cpu_target.matrix_extension == "spacemit-ime1")
    ime2_active = bool(cpu_target.matrix_extension == "spacemit-ime2")
    avx_vnni_active = bool(
        cpu_target.arch == "x86_64"
        and (
            "avxvnni" in isa_set
            or "avx-vnni" in isa_set
            or "avx512vnni" in isa_set
            or "+avxvnni" in cpu_target.march
            or "+avx512vnni" in cpu_target.march
            or vec_bits >= 256
        )
    )
    if cpu_target.arch == "x86_64":
        cal = "x86-1t" if (1 <= workers <= len(scope)) else ""
    elif cpu_target.arch == "riscv64":
        cal = rv_profile if (1 <= workers <= len(scope)) else ""
    else:
        cal = calibration_profile(scope, workers, cpu_target.arch, has_zvfbfmin)

    l1_bytes = l1_override if l1_override is not None else (private_cache_bytes(scope, 1) or 32768)
    l2_bytes = l2_override if l2_override is not None else (private_cache_bytes(scope, 2) or 524288)
    return {
        "arch": cpu_target.arch,
        "profile": rv_profile or cal,
        "calibration": cal,
        "vector_bits": vec_bits,
        "vector_registers": vec_regs,
        "max_lmul_eighths": max_lmul8,
        "private_stack_bytes": priv_stack,
        "workers": workers,
        "zfbfmin": bool(has_zfbfmin),
        "zvfbfmin": bool(has_zvfbfmin),
        "zvfbfwma": bool(has_zvfbfwma),
        "spacemit-ime1": ime1_active,
        "spacemit_ime1": ime1_active,
        "ime1_cores_valid": bool(ime1_cores_valid),
        "spacemit-ime2": ime2_active,
        "spacemit_ime2": ime2_active,
        "avx_vnni": avx_vnni_active,
        "amx_bf16": "amx-bf16" in isa_set or "+amx-bf16" in cpu_target.march,
        "amx_int8": "amx-int8" in isa_set or "+amx-int8" in cpu_target.march,
        "weft_version": weft_ver,
        "weft_brgemm_available": bool(brg.get("available")),
        "weft_brgemm_runtime": str(brg.get("runtime", "")),
        "weft_brgemm_f32": bool(brg.get("f32")),
        "l1_cache_bytes": l1_bytes,
        "l2_cache_bytes": l2_bytes,
    }


class Target:
    def profile(self, requested_threads: int = 0) -> tuple[tuple[int, ...], int]:
        scope = tuple(sorted(os.sched_getaffinity(0)))
        env_limit = os.environ.get("TILELANG_CPU_THREADS", os.environ.get("OMP_NUM_THREADS", "")).strip()
        if requested_threads and requested_threads > 0:
            workers = min(len(scope), int(requested_threads))
        elif env_limit:
            workers = min(len(scope), int(env_limit))
        else:
            workers = len(scope)
        if workers < 1:
            raise ValueError("CPU worker count must be >= 1")
        return scope, workers

    def options(self, key: tuple[tuple[int, ...], int]) -> dict[str, object]:
        scope, workers = key
        return build_target_options_from_discovery(scope, workers, discover_weft_scope(scope))

    def materialize(self, package_data: dict[str, object], key: tuple[tuple[int, ...], int]) -> WeftCompiledArtifact:
        scope, workers = key
        cpu_target, rv_profile, *_ = discover_weft_scope(scope)
        return WeftCompiledArtifact(package_data, cpu_target, scope, workers, profile_hint=rv_profile)
