"""Homogeneous CPU scope probing, 5-RISC-V + x86 disambiguation, and cache sizing."""

from __future__ import annotations

from functools import lru_cache
import os
from pathlib import Path
import platform


IME1_VALID_CORES = frozenset({0, 1, 2, 3})
K3_A100_AI_CORES = frozenset(range(8, 16))


def parse_cpuinfo() -> dict[int, dict[str, str]]:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return {}
    records: dict[int, dict[str, str]] = {}
    for block in cpuinfo.read_text(encoding="utf-8", errors="replace").split("\n\n"):
        fields: dict[str, str] = {}
        for line in block.splitlines():
            if ":" not in line:
                continue
            k, v = line.split(":", 1)
            fields[k.strip()] = v.strip()
        if "processor" in fields:
            try:
                records[int(fields["processor"])] = fields
            except ValueError:
                continue
    return records


@lru_cache(maxsize=32)
def private_cache_bytes(scope: tuple[int, ...], level: int = 2) -> int:
    sizes: list[int] = []
    units = {"K": 1 << 10, "M": 1 << 20}
    for cpu_id in scope:
        root = Path(f"/sys/devices/system/cpu/cpu{cpu_id}/cache")
        for entry in root.glob("index*"):
            try:
                if (entry / "level").read_text().strip() != str(level):
                    continue
                if (entry / "type").read_text().strip() not in ("Unified", "Data"):
                    continue
                raw = (entry / "size").read_text().strip()
                if raw and raw[-1] in units:
                    cap = int(raw[:-1]) * units[raw[-1]]
                else:
                    cap = int(raw)
            except (OSError, ValueError):
                continue
            sizes.append(cap)
            break
        else:
            return 0
    return min(sizes, default=0)


def bind_execution_cpus(cpus: list[int] | set[int] | tuple[int, ...]) -> tuple[int, ...]:
    """Pin execution cores, registering /proc/set_ai_thread BEFORE affinity on K3 A100."""
    selected = set(int(c) for c in cpus)
    if not selected or any(c < 0 for c in selected):
        raise ValueError("CPU affinity set must contain non-negative integer core IDs")

    if platform.machine() == "riscv64" and selected <= K3_A100_AI_CORES:
        ai_proc = Path("/proc/set_ai_thread")
        if ai_proc.exists():
            current = set(os.sched_getaffinity(0))
            if not (selected <= current):
                ai_proc.write_text(str(os.getpid()), encoding="utf-8")

    from weft_core.cpu import bind_cpus as weft_bind_cpus

    weft_bind_cpus(selected)
    return tuple(sorted(os.sched_getaffinity(0)))


@lru_cache(maxsize=32)
def identify_riscv_profile(scope: tuple[int, ...], has_zvfbfmin: bool) -> str:
    """Disambiguate sg2044, k1, k3-x100, k3-a100, and rvv-v100 across homogeneous cores."""
    records = parse_cpuinfo()
    models = set()
    core_ids = set()
    isa_zvfbfmin = has_zvfbfmin
    for cpu_id in scope:
        info = records.get(cpu_id, {})
        if info.get("model name"):
            models.add(info["model name"])
        mv = info.get("mvendorid", "")
        ma = info.get("marchid", "")
        if mv or ma:
            core_ids.add(f"{mv}/{ma}")
        if "zvfbfmin" in info.get("isa", ""):
            isa_zvfbfmin = True

    if len(core_ids) > 1 or len(models) > 1:
        raise ValueError(
            f"heterogeneous CPU affinity {scope} detected (models={sorted(models)}, ids={sorted(core_ids)}); "
            "pin a homogeneous core set first"
        )

    model = next(iter(models), "")
    core_id = next(iter(core_ids), "")

    if model == "Spacemit(R) X60" or core_id == "0x710/0x8000000058000001":
        return "k1"
    if model == "Spacemit(R) A100" or core_id == "0x710/0x8000000041000002":
        return "k3-a100"
    if model == "Spacemit(R) X100" and not isa_zvfbfmin:
        return "k3-x100"
    if core_id == "0x5b7/0x80000000090c0d00":
        return "sg2044"
    if core_id == "0x710/0x8000000058000002":
        return "rvv-v100" if isa_zvfbfmin else "k3-x100"
    return "rvv-v100" if isa_zvfbfmin else ""


@lru_cache(maxsize=32)
def calibration_profile(
    scope: tuple[int, ...],
    workers: int,
    arch: str,
    has_zvfbfmin: bool,
) -> str:
    """Resolve the active calibration profile; supports 1 <= workers <= len(scope) on all boards."""
    if not (1 <= workers <= len(scope)):
        return ""
    if arch == "x86_64":
        return "x86-1t" if workers == 1 else "x86"
    if arch == "riscv64":
        return identify_riscv_profile(scope, has_zvfbfmin)
    return ""
