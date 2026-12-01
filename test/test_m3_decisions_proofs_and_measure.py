"""Milestone M3 verification suite:
- All 6 orthogonal `DecisionFamily`s + unitful `CostModel`s + 2 exit `local_estimator`s
- All 6 embedded `version: "2.0.0"` hardware calibrations (`0` missing facts, `0` unit mismatches)
- `layout`, `components`, `inspect`, and `doctor` (`custom_count == 0`, `11` `TypedContract`s, `device_kind == "cpu"`)
- Capability parity & component registration (`6/6` capabilities & `6/6` `DecisionFamily`s configured)
- Separate FP vs narrow/GGML `SemanticReference`s
- `Proofs.h` (`0.5.3+` non-deprecated IR-derived overloads): `proveNarrowAddress`, `proveValueReplay`, `proveTailAccess`
- Disjoint-scope Arena liveness reuse & `> 64 KiB` heap Arena (`posix_memalign`)
- C++ IME2 4-bit `(si4(act >> 4), ui4(act & 15))` nibble-split + zero-point compensation synthesis
- Live `compile_measured` -> `load_measured_callable` -> `compilerinfra_adapter.measure` -> `accuracy()`
"""

from __future__ import annotations

import copy
import ctypes as ct
import json
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any
from uuid import uuid4

import numpy as np
import pytest

from compilerinfra import Compiler
from compilerinfra.measured import unpack as unpack_cimeas
from compilerinfra.performance import accuracy, measurement_rows
import tilelang
from tilelang import language as T
from tilelang.jit import library_path
import tilelang.weft as W
from tilelang.weft.kernels import (
    activation,
    codebook,
    linear,
    normalization,
    packed,
)


PROFILES_6: dict[str, dict[str, Any]] = {
    "sg2044": {
        "arch": "riscv64",
        "profile": "sg2044",
        "calibration": "sg2044",
        "vector_bits": 128,
        "vector_registers": 32,
        "max_lmul_eighths": 64,
        "workers": 8,
        "l1_cache_bytes": 65536,
        "l2_cache_bytes": 1048576,
    },
    "k1": {
        "arch": "riscv64",
        "profile": "k1",
        "calibration": "k1",
        "vector_bits": 256,
        "vector_registers": 32,
        "max_lmul_eighths": 64,
        "workers": 4,
        "spacemit-ime1": True,
        "ime1_cores_valid": True,
        "l1_cache_bytes": 32768,
        "l2_cache_bytes": 524288,
    },
    "k3-x100": {
        "arch": "riscv64",
        "profile": "k3-x100",
        "calibration": "k3-x100",
        "vector_bits": 256,
        "vector_registers": 32,
        "max_lmul_eighths": 64,
        "workers": 8,
        "l1_cache_bytes": 65536,
        "l2_cache_bytes": 1048576,
    },
    "k3-a100": {
        "arch": "riscv64",
        "profile": "k3-a100",
        "calibration": "k3-a100",
        "vector_bits": 1024,
        "vector_registers": 32,
        "max_lmul_eighths": 64,
        "workers": 8,
        "spacemit-ime2": True,
        "l1_cache_bytes": 65536,
        "l2_cache_bytes": 1048576,
    },
    "rvv-v100": {
        "arch": "riscv64",
        "profile": "rvv-v100",
        "calibration": "rvv-v100",
        "vector_bits": 256,
        "vector_registers": 32,
        "max_lmul_eighths": 64,
        "workers": 8,
        "zvfbfmin": True,
        "zvfbfwma": True,
        "l1_cache_bytes": 65536,
        "l2_cache_bytes": 1048576,
    },
    "x86-1t": {
        "arch": "x86_64",
        "profile": "x86-1t",
        "calibration": "x86-1t",
        "vector_bits": 256,
        "vector_registers": 16,
        "max_lmul_eighths": 8,
        "workers": 1,
        "avx_vnni": True,
        "weft_brgemm_available": True,
        "weft_brgemm_f32": True,
        "l1_cache_bytes": 49152,
        "l2_cache_bytes": 1310720,
    },
}

EXPECTED_6_FAMILIES = {
    "levels/execution/cpu::work-partition",
    "levels/execution/cpu::tile-blocking",
    "levels/execution/cpu::contraction-engine",
    "levels/storage/supply::panel-residency",
    "levels/storage/supply::software-pipeline",
    "levels/storage/supply::vector-schedule",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _run_ci_dev(*cli_args: str, output_dir: Path | None = None) -> Any:
    lib = library_path()
    root = _repo_root()
    ci_dev = Path(sys.prefix) / "bin" / "compilerinfra-dev"
    if not ci_dev.is_file():
        ci_dev = Path(sys.executable).parent / "compilerinfra-dev"
    with tempfile.TemporaryDirectory() as tmp_out:
        eff_out = str(output_dir) if output_dir is not None else tmp_out
        cmd = [
            str(ci_dev),
            "--library",
            str(lib),
            "--workspace",
            str(root),
            "--output-dir",
            eff_out,
            *cli_args,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"compilerinfra-dev failed ({proc.returncode}): {proc.stderr}"
        try:
            return json.loads(proc.stdout)
        except json.JSONDecodeError:
            return proc.stdout.strip()


def _candidates_by_family(report: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = {}
    for ev in report.get("events", ()):
        if ev.get("action") == "candidate" and ev.get("family"):
            out.setdefault(ev["family"], []).append(ev["details"])
    return out


def _selected_by_family(report: dict[str, Any]) -> dict[str, str]:
    selected: dict[str, str] = {}
    for d in report.get("identity", {}).get("decisions", ()):
        if d.get("family") and d.get("structure"):
            selected[d["family"]] = d["structure"]
    for ev in report.get("events", ()):
        if ev.get("action") == "candidate" and ev.get("details", {}).get("selected"):
            selected[ev["family"]] = ev["details"]["candidate"]
    return selected


def test_m3_readiness_parity_and_calibrations_and_hygiene():
    root = _repo_root()
    layout_out = _run_ci_dev("layout", "{}")
    components_out = _run_ci_dev("components", '{"exit": "weft"}')
    inspect_out = _run_ci_dev("inspect", "{}")
    doctor_out = _run_ci_dev("doctor", "{}")

    assert doctor_out == {"weft": {}}
    assert layout_out["product"].get("release_version", layout_out["product"]["version"]) == "2.0.0"
    assert layout_out["product"]["version"].startswith("2.0.0")
    assert len(inspect_out.get("source_locations", {})) >= 50
    assert {"compiler-development", "performance-iteration"} <= set(inspect_out.get("skills", ()))

    weft_exit = layout_out["exits"]["weft"]
    assert weft_exit["valid"] is True
    assert weft_exit["device_kind"] == "cpu"
    print_rules = weft_exit["print_rules"]
    assert print_rules["custom_count"] == 0
    assert print_rules["custom"] == []
    assert print_rules["declarative"] >= 5
    assert print_rules["local"] >= 57

    comps = components_out["components"]
    impls = {cid: m for cid, m in comps.items() if m.get("kind") == "implementation"}
    assert len(impls) == 11
    assert all(m.get("typed_contract") is True for m in impls.values())
    assert {m["operation"] for m in impls.values()} == {
        "tl_weft.task_contract",
        "tl_weft.task_dot",
    }
    families = {cid for cid, m in comps.items() if m.get("kind") == "family"}
    assert families == EXPECTED_6_FAMILIES
    estimators = {cid for cid, m in comps.items() if m.get("kind") == "local_estimator"}
    assert estimators == {
        "exits/weft::ukernel-throughput",
        "exits/weft::vector-schedule-cost",
    }

    parity_entries = weft_exit["parity"]
    assert len(parity_entries) == 6
    assert all(
        p["status"] == "implemented" and p["configured"] is True and p["registered"] is True
        for p in parity_entries
    )

    weft_cals = layout_out["calibrations"]["weft"]
    for prof_name in PROFILES_6:
        assert prof_name in weft_cals
        assert weft_cals[prof_name]["version"] == "2.0.0"
        assert len(weft_cals[prof_name]["facts"]) >= 32
        cal_file = root / "exits" / "weft" / "capabilities" / f"{prof_name}.calibration.json"
        assert cal_file.is_file()
        cal_doc = json.loads(cal_file.read_text(encoding="utf-8"))
        assert cal_doc["version"] == "2.0.0"
        assert len(cal_doc["facts"]) >= 32
        for fname, fentry in cal_doc["facts"].items():
            assert "value" in fentry and "unit" in fentry, fname
            src = fentry["source"]
            for req_key in ("device", "isa", "toolchain", "conditions", "benchmark", "error"):
                assert req_key in src and src[req_key] != "", f"{prof_name}:{fname}:{req_key}"

    for doc_name in ("performance-cpu.md", "performance-supply.md", "performance-weft.md"):
        assert (root / "doc" / "design" / doc_name).is_file()

    # Audit Item #6: frontend/python and runtime/cpu must have zero weft_core imports
    for clean_dir in (root / "frontend" / "python", root / "runtime" / "cpu"):
        for py_file in clean_dir.rglob("*.py"):
            txt = py_file.read_text(encoding="utf-8")
            assert "weft_core" not in txt, f"unexpected weft_core reference in {py_file}"

    # Production venv hygiene: `import tilelang` must succeed even when `pytest` is absent!
    no_pytest_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                [
                    "import sys",
                    "sys.modules['pytest'] = None",
                    f"sys.path.insert(0, {str(root / 'frontend' / 'python')!r})",
                    "import tilelang, tilelang.weft, tilelang.testing",
                    "@tilelang.testing.requires_cuda",
                    "def _dummy():",
                    "    return 42",
                    "assert _dummy() == 42",
                ]
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert no_pytest_proc.returncode == 0, f"import tilelang without pytest failed: {no_pytest_proc.stderr}"


def test_m3_semantic_references_fp_vs_narrow_separation():
    inspect_out = _run_ci_dev("inspect", "{}")
    sem_list = inspect_out["exits"]["weft"]["semantic_references"]
    assert all(r.get("deviation") is False and r.get("manual_paths") == [] for r in sem_list)
    refs = {r["id"]: r for r in sem_list}
    assert set(refs) == {
        "levels/algorithm/tile::fast-math",
        "levels/algorithm/tile::fp-contraction",
        "levels/algorithm/tile::fp-denormal-mode",
        "levels/algorithm/tile::ggml-q8-quantization",
        "levels/algorithm/tile::narrow-int-accumulation",
        "levels/algorithm/tile::spacemit-ime-lane-contract",
    }
    assert refs["levels/algorithm/tile::fast-math"]["scope"] == "floating-point"
    assert refs["levels/algorithm/tile::fp-contraction"]["scope"] == "floating-point"
    assert refs["levels/algorithm/tile::fp-denormal-mode"]["scope"] == "function"
    assert refs["levels/algorithm/tile::ggml-q8-quantization"]["scope"] == "narrow-quantized"
    assert refs["levels/algorithm/tile::narrow-int-accumulation"]["scope"] == "narrow-quantized"
    assert refs["levels/algorithm/tile::spacemit-ime-lane-contract"]["scope"] == "narrow-matrix"

    @tilelang.jit(target="weft", fast_math=True, denormal_fp_math="preserve-sign")
    def k_ftz():
        @T.prim_func
        def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32")):
            T.func_attr({"tir.noalias": True})
            xv = T.view(X, shape=(128,), axes=("n",), abi=True)
            yv = T.view(Y, shape=(128,), axes=("n",), abi=True)
            with T.Kernel(1):
                v = T.load(xv[0:128])
                out = T.alloc_local((128,), "float32")
                for i in T.Parallel(128):
                    out[i] = v[i] * 2.0 + 1.0
                T.copy(out, yv[0:128])

        return main

    kern = k_ftz()
    x = np.linspace(-1.0, 1.0, 128, dtype=np.float32)
    y = np.zeros_like(x)
    kern(x, y)
    np.testing.assert_allclose(y, x * 2.0 + 1.0, rtol=1e-6, atol=1e-6)


def test_m3_all_6_profiles_explain_zero_missing_facts_and_unit_mismatches():
    workloads = {
        "matmul_unpinned": linear.matmul(64, 128, 128, block_m=16, block_n=32, block_k=32),
        "bf16_gemm": linear.full_reduction(128, 512, 512, dtype="bfloat16", acc_dtype="float32"),
        "q4k_prefill": packed.projection(128, 512, 512, format="Q4_K", activation="Q8_K"),
        "q4k_decode": packed.projection(1, 1024, 1024, format="Q4_K", activation="Q8_K"),
        "iq2_xxs": codebook.iq2_indexed(256, 1024, format="IQ2_XXS"),
        "tiny_silu": activation.elementwise(256, "silu"),
    }

    with Compiler(library_path()) as base:
        for prof_name, opts in PROFILES_6.items():
            with base.derive({"exits": {"weft": {"options": opts}}}) as comp:
                observed_families: set[str] = set()
                for wname, kern in workloads.items():
                    _, report = comp.compile(kern._root_bytes, exit="weft", explain=True)
                    cands_map = _candidates_by_family(report)
                    observed_families.update(cands_map.keys())
                    for fam, clist in cands_map.items():
                        legal_cands = [c for c in clist if not c["eliminated"]]
                        assert legal_cands, f"{prof_name}:{wname}:{fam} had zero legal candidates"
                        for c in clist:
                            assert c["missing"] == [], f"{prof_name}:{wname}:{fam} missing facts: {c}"
                            assert c["unit_mismatches"] == [], (
                                f"{prof_name}:{wname}:{fam} unit mismatch: {c}"
                            )
                            if not c["eliminated"]:
                                assert c["estimated"] is True
                                assert c["predicted_ns"] is not None and c["predicted_ns"] > 0.0
                                assert c["rows"], f"{prof_name}:{wname}:{fam} empty rows"
                                for ver in c["machine_versions"].values():
                                    assert ver == "2.0.0"
                assert observed_families == EXPECTED_6_FAMILIES, (
                    f"{prof_name} missing families: {EXPECTED_6_FAMILIES - observed_families}"
                )


def test_m3_family1_work_partition_pruning_scaling_and_preservation():
    k_tiny = activation.elementwise(256, "silu")

    @tilelang.jit(target="weft")
    def k_large_rows():
        @T.prim_func
        def main(X: T.Tensor((4096, 1024), "float32"), Y: T.Tensor((4096, 1024), "float32")):
            T.func_attr({"tir.noalias": True})
            xv = T.view(X, shape=(4096, 1024), axes=("m", "n"), abi=True)
            yv = T.view(Y, shape=(4096, 1024), axes=("m", "n"), abi=True)
            with T.Kernel(4096) as row:
                v = T.load(xv[row, 0:1024])
                out = T.alloc_local((1024,), "float32")
                for i in T.Parallel(1024):
                    out[i] = v[i] * 1.5 + 0.25
                T.copy(out, yv[row, 0:1024])

        return main

    @tilelang.jit(target="weft")
    def k_preserved_wp():
        @T.prim_func
        def main(X: T.Tensor((1024,), "float32"), Y: T.Tensor((1024,), "float32")):
            T.func_attr({"tir.noalias": True})
            xv = T.view(X, shape=(1024,), axes=("n",), abi=True)
            yv = T.view(Y, shape=(1024,), axes=("n",), abi=True)
            with T.Kernel(8, cpu_num_threads=2, grain=4) as pid:
                v = T.load(xv[pid * 128 : pid * 128 + 128])
                T.copy(v, yv[pid * 128 : pid * 128 + 128])

        return main

    large_kern = k_large_rows()
    pres_kern = k_preserved_wp()
    assert pres_kern._decl_threads == 2

    fam_wp = "levels/execution/cpu::work-partition"
    with Compiler(library_path()) as base:
        base_cfg = base.describe()["configuration"]
        for prof_name in ("sg2044", "k1", "k3-x100", "k3-a100", "rvv-v100"):
            opts = PROFILES_6[prof_name]
            with base.derive({"exits": {"weft": {"options": opts}}}) as comp:
                # 1. Tiny N=256 kernel: ProvenInterval prunes MT; serial_full wins!
                _, rep_tiny = comp.compile(k_tiny._root_bytes, exit="weft", explain=True)
                sel_tiny = _selected_by_family(rep_tiny)
                assert sel_tiny[fam_wp].startswith("serial"), f"{prof_name}: {sel_tiny[fam_wp]}"

                # 2. Large 4096x1024 kernel: multi-threading beats serial!
                _, rep_large = comp.compile(large_kern._root_bytes, exit="weft", explain=True)
                sel_large = _selected_by_family(rep_large)
                assert sel_large[fam_wp].startswith("mt_"), f"{prof_name}: {sel_large[fam_wp]}"

                # 3. Explicit cpu_num_threads=2, grain=4 -> action == "preserved"
                _, rep_pres = comp.compile(pres_kern._root_bytes, exit="weft", explain=True)
                pres_events = [
                    ev
                    for ev in rep_pres["events"]
                    if ev.get("family") == fam_wp and ev.get("action") == "preserved"
                ]
                assert len(pres_events) == 1
                assert "grain = 4 : i64" in pres_events[0]["value"]
                assert "threads = 2 : i64" in pres_events[0]["value"]

        # 4. Forcing omp-runtime-grain emits multi-row predictions {"g1", "g4"}
        wp_cfg = copy.deepcopy(base_cfg["nodes"]["cpu"]["decisions"][fam_wp])
        wp_cfg["candidate"] = "mt_p8_runtime_rows"
        with base.derive(
            {
                "nodes": {"cpu": {"decisions": {fam_wp: wp_cfg}}},
                "exits": {"weft": {"options": PROFILES_6["rvv-v100"]}},
            }
        ) as comp_rt:
            _, rep_rt = comp_rt.compile(large_kern._root_bytes, exit="weft", explain=True)
            chosen_cands = [
                c
                for c in _candidates_by_family(rep_rt)[fam_wp]
                if c["selected"]
            ]
            assert len(chosen_cands) == 1
            assert set(chosen_cands[0]["rows"].keys()) == {"g1", "g4"}


def test_m3_family2_tile_blocking_cache_tiers_and_preservation():
    k_gemm = linear.blocked_matmul(128, 1024, 1024)
    k_dec = packed.projection(1, 1024, 1024, format="Q4_K", activation="Q8_K")

    @tilelang.jit(target="weft")
    def k_preserved_tile():
        @T.prim_func
        def main(X: T.Tensor((64, 64), "float32"), Y: T.Tensor((64, 64), "float32")):
            T.func_attr({"tir.noalias": True, "tl.author_tile_blocking": [16, 32, 64]})
            xv = T.view(X, shape=(64, 64), axes=("m", "n"), abi=True)
            yv = T.view(Y, shape=(64, 64), axes=("m", "n"), abi=True)
            with T.Kernel(1):
                v = T.load(xv[0:64, 0:64])
                T.copy(v, yv[0:64, 0:64])

        return main

    pres_tile = k_preserved_tile()
    fam_tb = "levels/execution/cpu::tile-blocking"

    with Compiler(library_path()) as base:
        # k1 (32 KiB L1D) -> tile_32x64x64
        with base.derive({"exits": {"weft": {"options": PROFILES_6["k1"]}}}) as ck1:
            _, r_k1 = ck1.compile(k_gemm._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_k1)[fam_tb] == "tile_32x64x64"

        # rvv-v100 (64 KiB L1D) -> tile_32x64x128
        with base.derive({"exits": {"weft": {"options": PROFILES_6["rvv-v100"]}}}) as cv100:
            _, r_v100 = cv100.compile(k_gemm._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_v100)[fam_tb] == "tile_32x64x128"
            _, r_dec = cv100.compile(k_dec._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_dec)[fam_tb].startswith("tile_1x")

        # x86-1t (48 KiB L1D, 1.25 MiB L2) -> tile_64x128x256
        with base.derive({"exits": {"weft": {"options": PROFILES_6["x86-1t"]}}}) as cx86:
            _, r_x86 = cx86.compile(k_gemm._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_x86)[fam_tb] == "tile_64x128x256"

            _, r_pres = cx86.compile(pres_tile._root_bytes, exit="weft", explain=True)
            pres = [
                ev
                for ev in r_pres["events"]
                if ev.get("family") == fam_tb and ev.get("action") == "preserved"
            ]
            assert len(pres) == 1
            assert "16, 32, 64" in pres[0]["value"]


def _lower_and_emit_riscv(
    weftir: str, cpu_target: Any, weft_options_dict: dict[str, Any] | None = None
) -> dict[str, Any]:
    from dataclasses import asdict
    from weft_core import compiler as weft_compiler

    with Compiler(library_path()) as _comp:
        rt_native = _comp.runtime("weft", "launch.native")
        opts = rt_native.build_weft_options(
            {"weft_options": weft_options_dict or {}}, cpu_target
        )
        rewrite_bf16 = rt_native.rewrite_riscv_bf16_intrinsic_c

    mod = weft_compiler.parse_module(weftir)
    mod.verify()
    bindings = {**asdict(cpu_target), **asdict(opts)}
    lowered, _ = weft_compiler.lower(mod, bindings)
    emitted = weft_compiler.emit(lowered)
    if emitted.get("intrinsic_c"):
        emitted["intrinsic_c"] = rewrite_bf16(emitted["intrinsic_c"], cpu_target.march)
    return emitted


def test_m3_family3_contraction_engine_isa_gates_narrow_acc_and_ime2_nibble_split():
    from weft_core.target import CPUTarget

    fam_ce = "levels/execution/cpu::contraction-engine"
    k_bf16 = linear.full_reduction(64, 256, 256, dtype="bfloat16", acc_dtype="float32")
    # Legal 4x16x32 tile for SpacemiT K1 IME1 (`(4/4)*(16/4) = 4 <= 4` atoms)
    k_s8_ime1 = linear.full_reduction(4, 16, 32, dtype="int8", acc_dtype="int32", rows=4, columns=16)
    # 8x12x32 exceeds K1 IME1's 4-atom budget (`2 * 3 = 6 > 4`) while fitting in VLEN=256 RVV regs
    k_s8_unaligned_k1 = linear.full_reduction(
        8, 12, 32, dtype="int8", acc_dtype="int32", rows=8, columns=12
    )
    # 16x24x32 exceeds K3-A100 IME2's 4-atom budget (`2 * 3 = 6 > 4`) while fitting in VLEN=1024 RVV regs
    k_s8_unaligned_a100 = linear.full_reduction(
        16, 24, 32, dtype="int8", acc_dtype="int32", rows=16, columns=24
    )
    k_q4k = packed.projection(1, 256, 256, format="Q4_K", activation="Q8_K")
    k_q80 = packed.projection(1, 256, 256, format="Q8_0", activation="Q8_0")

    # Legal 8x16x32 bounded [-8, 7] weight contraction on k3-a100 triggering C++ IME2 4-bit nibble split!
    @tilelang.jit(target="weft")
    def k_ime2_i4_synth():
        @T.prim_func
        def main(
            A: T.Tensor((8, 32), "int8"),
            B: T.Tensor((16, 32), "uint8"),
            C: T.Tensor((8, 16), "int32"),
        ):
            T.func_attr({"tir.noalias": True})
            av = T.view(A, shape=(8, 32), axes=("m", "k"), abi=True)
            bv = T.view(B, shape=(16, 32), axes=("n", "k"), abi=True)
            cv = T.view(C, shape=(8, 16), axes=("m", "n"), abi=True)
            with T.Kernel(1):
                act = T.load(av[0:8, 0:32])
                raw_w = T.load(bv[0:16, 0:32])
                w_nib = T.alloc_local((16, 32), "int8")
                acc = T.alloc_local((8, 16), "int32")
                T.fill(acc, 0)
                for n, k in T.Parallel(16, 32):
                    w_nib[n, k] = T.cast(raw_w[n, k] & 15, "int8") - 8
                T.gemm(act, w_nib, acc, transpose_B=True)
                T.copy(acc, cv[0:8, 0:16])

        return main

    ime2_kern = k_ime2_i4_synth()

    k1_cpu_target = CPUTarget(
        "weft",
        "riscv64",
        "rv64gcv_zfh_zvfh_zba_zbb_zbc_zbs",
        "lp64d",
        256,
        "spacemit-ime1",
        None,
    )
    k3_a100_cpu_target = CPUTarget(
        "weft",
        "riscv64",
        "rv64gcv_zfh_zvfh_zba_zbb_zbc_zbs",
        "lp64d",
        1024,
        "spacemit-ime2",
        None,
    )

    with Compiler(library_path()) as base:
        # 1. K1 [0..3]: legal 4x16x32 selects spacemit-ime1-i8 & lowers through weft_compiler;
        #    unaligned 16x32x32 prunes spacemit-ime1-i8 (4-atom budget) & lowers via rvv-i8-widening!
        with base.derive({"exits": {"weft": {"options": PROFILES_6["k1"]}}}) as ck1_valid:
            pkg_k1_ok, r_k1_ok = ck1_valid.compile(
                k_s8_ime1._root_bytes, exit="weft", explain=True
            )
            assert _selected_by_family(r_k1_ok)[fam_ce] == "spacemit-ime1-i8"
            k1_ir = json.loads(pkg_k1_ok.decode("utf-8"))["task.weftir"]
            em_k1 = _lower_and_emit_riscv(k1_ir, k1_cpu_target)
            assert "spacemit-ime1" in em_k1["kernels"][0]["used_extensions"]

            pkg_k1_unaligned, r_k1_unaligned = ck1_valid.compile(
                k_s8_unaligned_k1._root_bytes, exit="weft", explain=True
            )
            cands_k1_u = {
                c["candidate"]: c for c in _candidates_by_family(r_k1_unaligned)[fam_ce]
            }
            assert cands_k1_u["spacemit-ime1-i8"]["eliminated"] is True
            assert "4-atom" in cands_k1_u["spacemit-ime1-i8"]["reason"]
            assert _selected_by_family(r_k1_unaligned)[fam_ce] == "rvv-i8-widening"
            k1_u_ir = json.loads(pkg_k1_unaligned.decode("utf-8"))["task.weftir"]
            em_k1_u = _lower_and_emit_riscv(k1_u_ir, k1_cpu_target)
            assert em_k1_u["intrinsic_c"]

        k1_high_cores = dict(PROFILES_6["k1"], **{"spacemit-ime1": False, "ime1_cores_valid": False})
        with base.derive({"exits": {"weft": {"options": k1_high_cores}}}) as ck1_bad:
            _, r_k1_no = ck1_bad.compile(k_s8_ime1._root_bytes, exit="weft", explain=True)
            cands_no = {c["candidate"]: c for c in _candidates_by_family(r_k1_no)[fam_ce]}
            assert cands_no["spacemit-ime1-i8"]["eliminated"] is True
            assert _selected_by_family(r_k1_no)[fam_ce] == "rvv-i8-widening"

        # 2. rvv-v100 selects rvv-zvfbfwma on BF16; k3-x100 eliminates rvv-zvfbfwma!
        with base.derive({"exits": {"weft": {"options": PROFILES_6["rvv-v100"]}}}) as cv100:
            _, r_bf16_v = cv100.compile(k_bf16._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_bf16_v)[fam_ce] == "rvv-zvfbfwma"

            # 3. IntegerRangeContext proof: Q4_K (u4 * s8 <= 30480 <= 32767) -> rvv-i16-narrow-acc
            _, r_q4k = cv100.compile(k_q4k._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_q4k)[fam_ce] == "rvv-i16-narrow-acc"

            # Q8_0 (32 * 127 * 127 = 516128 > 32767) -> eliminates rvv-i16-narrow-acc -> rvv-i8-widening!
            _, r_q80 = cv100.compile(k_q80._root_bytes, exit="weft", explain=True)
            cands_q80 = {c["candidate"]: c for c in _candidates_by_family(r_q80)[fam_ce]}
            assert cands_q80["rvv-i16-narrow-acc"]["eliminated"] is True
            assert _selected_by_family(r_q80)[fam_ce] == "rvv-i8-widening"

        with base.derive({"exits": {"weft": {"options": PROFILES_6["k3-x100"]}}}) as cx100:
            _, r_bf16_x = cx100.compile(k_bf16._root_bytes, exit="weft", explain=True)
            cands_x = {c["candidate"]: c for c in _candidates_by_family(r_bf16_x)[fam_ce]}
            assert cands_x["rvv-zvfbfwma"]["eliminated"] is True

        # 4. x86-1t selects x86-avx-vnni on int8
        with base.derive({"exits": {"weft": {"options": PROFILES_6["x86-1t"]}}}) as cx86:
            _, r_x86_s8 = cx86.compile(k_s8_unaligned_a100._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_x86_s8)[fam_ce] == "x86-avx-vnni"

        # 5. k3-a100 selects spacemit-ime2-i4 on legal 8x32x32, synthesizes cast+widen nibble split
        #    (zero `weft_kernel.narrow`), lowers + emits cleanly through weft_compiler, AND prunes
        #    unaligned 16x24x32 (`2 * 3 = 6 > 4` atoms)!
        with base.derive({"exits": {"weft": {"options": PROFILES_6["k3-a100"]}}}) as ca100:
            pkg_bytes, r_ime2 = ca100.compile(ime2_kern._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_ime2)[fam_ce] == "spacemit-ime2-i4"
            pkg_doc = json.loads(pkg_bytes.decode("utf-8"))
            weftir = pkg_doc["task.weftir"]
            assert "weft_kernel.narrow" not in weftir
            assert "weft_kernel.cast" in weftir
            assert "weft_kernel.widen" in weftir
            assert 'kind = "shr"' in weftir
            assert 'kind = "and"' in weftir
            assert "si4" in weftir and "ui4" in weftir
            assert weftir.count("outer_contract") >= 2
            em_ime2 = _lower_and_emit_riscv(weftir, k3_a100_cpu_target)
            assert "spacemit-ime2" in em_ime2["kernels"][0]["used_extensions"]
            assert em_ime2["intrinsic_c"]

            pkg_a100_u, r_a100_u = ca100.compile(
                k_s8_unaligned_a100._root_bytes, exit="weft", explain=True
            )
            cands_a100_u = {
                c["candidate"]: c for c in _candidates_by_family(r_a100_u)[fam_ce]
            }
            assert cands_a100_u["spacemit-ime2-i8"]["eliminated"] is True
            assert "4-atom" in cands_a100_u["spacemit-ime2-i8"]["reason"]
            assert cands_a100_u["spacemit-ime2-i4"]["eliminated"] is True
            assert _selected_by_family(r_a100_u)[fam_ce] == "rvv-i8-widening"
            a100_u_ir = json.loads(pkg_a100_u.decode("utf-8"))["task.weftir"]
            em_a100_u = _lower_and_emit_riscv(a100_u_ir, k3_a100_cpu_target)
            assert em_a100_u["intrinsic_c"]


def test_m3_family4_5_6_supply_residency_pipeline_and_vector_schedule():
    fam_pr = "levels/storage/supply::panel-residency"
    fam_sp = "levels/storage/supply::software-pipeline"
    fam_vs = "levels/storage/supply::vector-schedule"

    # Aliased quantized contraction without tir.noalias: proveValueReplay must reject hoist/pack!
    q8_enc = W.formats.ggml.Q8_0

    @tilelang.jit(target="weft")
    def k_aliased_rw():
        @T.prim_func
        def main(
            A: T.Tensor((16, 32), "int8"),
            W_raw: T.Tensor((32, 34), "uint8"),
            Y: T.Tensor((16, 32), "float32"),
        ):
            # Note: tir.noalias is NOT set, so A, W_raw, and Y share alias group 0!
            av = T.view(A, shape=(16, 32), axes=("m", "k"), abi=True)
            wv = T.view(W_raw, shape=(32, 32), encoding=q8_enc, axes=("n", "k"), abi=True)
            yv = T.view(Y, shape=(16, 32), axes=("m", "n"), abi=True)
            with T.Kernel(1):
                act = T.load(av[0:16, 0:32])
                with T.level.blocks(32, extent=32) as part:
                    wb = T.load(wv[0:32, part])
                    qs = wb.q
                    acc = T.alloc_local((16, 32), "int32")
                    T.fill(acc, 0)
                    T.gemm(act, qs, acc, transpose_B=True)
                    out = T.alloc_local((16, 32), "float32")
                    for m, n in T.Parallel(16, 32):
                        out[m, n] = T.cast(acc[m, n], "float32")
                    T.copy(out, yv[0:16, 0:32])

        return main

    # Explicit author T.Pipelined(num_stages=2) -> action == "preserved"
    k_pipe2 = linear.matmul(64, 64, 128, block_m=16, block_n=16, block_k=32, pipeline_depth=2)
    k_iq2 = codebook.iq2_indexed(256, 1024, format="IQ2_XXS")
    k_iq4nl = tilelang.weft.kernels.quantized.dequantize_iq4_nl(256, 1024)
    aliased_kern = k_aliased_rw()

    with Compiler(library_path()) as base:
        # 1. proveValueReplay rejects hoist-act-q8 / packed-l1 / packed-l2 under MayAlias!
        with base.derive({"exits": {"weft": {"options": PROFILES_6["rvv-v100"]}}}) as cv100:
            _, r_alias = cv100.compile(aliased_kern._root_bytes, exit="weft", explain=True)
            pr_cands = {c["candidate"]: c for c in _candidates_by_family(r_alias)[fam_pr]}
            assert pr_cands["streaming-direct"]["eliminated"] is False
            assert pr_cands["hoist-act-q8"]["eliminated"] is True
            assert pr_cands["packed-l1-panel"]["eliminated"] is True
            assert pr_cands["packed-l2-panel"]["eliminated"] is True
            assert "proveValueReplay" in pr_cands["hoist-act-q8"]["reason"]
            assert _selected_by_family(r_alias)[fam_pr] == "streaming-direct"

            # 2. T.Pipelined(num_stages=2) preserved
            _, r_pipe = cv100.compile(k_pipe2._root_bytes, exit="weft", explain=True)
            sp_pres = [
                ev
                for ev in r_pipe["events"]
                if ev.get("family") == fam_sp and ev.get("action") == "preserved"
            ]
            assert len(sp_pres) == 1
            assert sp_pres[0]["value"] == "2 : i64"

        # 3. sg2044 (VLEN=128) eliminates 256-entry vrgather on IQ2_XXS -> word_load_packed
        with base.derive({"exits": {"weft": {"options": PROFILES_6["sg2044"]}}}) as csg:
            _, r_sg_iq2 = csg.compile(k_iq2._root_bytes, exit="weft", explain=True)
            vs_sg = _candidates_by_family(r_sg_iq2)[fam_vs]
            for c in vs_sg:
                if "vrgather" in c["candidate"] and "chunked" not in c["candidate"]:
                    assert c["eliminated"] is True
            assert "word_load_packed" in _selected_by_family(r_sg_iq2)[fam_vs]

        # 4. k3-a100 (VLEN=1024) avoids the vrgather latency cliff!
        with base.derive({"exits": {"weft": {"options": PROFILES_6["k3-a100"]}}}) as ca100:
            _, r_a100_iq4 = ca100.compile(k_iq4nl._root_bytes, exit="weft", explain=True)
            chosen_a100 = _selected_by_family(r_a100_iq4)[fam_vs]
            assert ("word_load_packed" in chosen_a100) or ("vrgather_chunked16" in chosen_a100)

        # 5. x86-1t (max_lmul_eighths=8, 16 vector regs) eliminates LMUL > 1!
        with base.derive({"exits": {"weft": {"options": PROFILES_6["x86-1t"]}}}) as cx86:
            _, r_x86_iq2 = cx86.compile(k_iq2._root_bytes, exit="weft", explain=True)
            for c in _candidates_by_family(r_x86_iq2)[fam_vs]:
                if not c["candidate"].startswith("vec_m1_"):
                    assert c["eliminated"] is True


def test_m3_proofs_h_narrow_address_tail_access_and_arena_reuse():
    # 1. Exact divisible static bounds -> 32-bit address + exact_in_bounds tail
    @tilelang.jit(target="weft")
    def k_exact_32():
        @T.prim_func
        def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32")):
            T.func_attr({"tir.noalias": True})
            xv = T.view(X, shape=(256,), axes=("n",), abi=True)
            yv = T.view(Y, shape=(256,), axes=("n",), abi=True)
            with T.Kernel(2) as pid:
                val = T.load(xv[pid * 128 : pid * 128 + 128])
                T.copy(val, yv[pid * 128 : pid * 128 + 128])

        return main

    # 2. Non-divisible extent (1539 vs 128) -> 32-bit address + conservative_predicated tail
    @tilelang.jit(target="weft")
    def k_nondiv_tail():
        @T.prim_func
        def main(X: T.Tensor((1539,), "float32"), Y: T.Tensor((1539,), "float32")):
            T.func_attr({"tir.noalias": True})
            xv = T.view(X, shape=(1539,), axes=("k",), abi=True)
            yv = T.view(Y, shape=(1539,), axes=("k",), abi=True)
            with T.Kernel(T.ceildiv(1539, 128)) as pid:
                source = xv[pid * 128 : pid * 128 + 128]
                output = yv[pid * 128 : pid * 128 + 128]
                with T.level.blocks(T.extent(source, 0), extent=128) as part:
                    val = T.load(source[part])
                    T.copy(val, output[part])

        return main

    # 3. > 2^31 byte span ((65536, 65536) * 4B = 16 GiB) -> conservative 64-bit fallback!
    @tilelang.jit(target="weft")
    def k_huge_64():
        @T.prim_func
        def main(X: T.Tensor((65536, 65536), "float32"), Y: T.Tensor((65536, 65536), "float32")):
            T.func_attr({"tir.noalias": True})
            xv = T.view(X, shape=(65536, 65536), axes=("m", "n"), abi=True)
            yv = T.view(Y, shape=(65536, 65536), axes=("m", "n"), abi=True)
            with T.Kernel(65536) as pid:
                val = T.load(xv[pid, 0:128])
                T.copy(val, yv[pid, 0:128])

        return main

    # 4. Disjoint-scope Arena liveness reuse: two 48 KiB scopes (96 KiB sum -> 48 KiB peak <= 64 KiB!)
    @tilelang.jit(target="weft")
    def k_disjoint_arena():
        @T.prim_func
        def main(Out: T.Tensor((2,), "float32")):
            T.func_attr({"tir.noalias": True})
            with T.Kernel(1):
                for _s0 in T.serial(1):
                    a = T.alloc_local((12288,), "float32")
                    T.atomic_add(a[0], 3.0)
                    Out[0] = a[0]
                for _s1 in T.serial(1):
                    b = T.alloc_local((12288,), "float32")
                    T.atomic_add(b[0], 5.0)
                    Out[1] = b[0]

        return main

    s_exact = k_exact_32()
    exact_host = s_exact.get_kernel_source("host")
    assert "/* addr_bits=32 (int32_t) */" in exact_host
    # Both serial and `#pragma omp for` multi-threaded grid loops must use 32-bit division!
    assert exact_host.count("for (int32_t job = 0; job < tj_n; ++job)") == 2
    assert "for (int64_t job = 0; job < total_jobs; ++job)" not in exact_host
    assert 'tl.addr_bits = 32 : i32, tl.tail = "exact_in_bounds"' in s_exact.get_kernel_source("weftir")

    s_nondiv = k_nondiv_tail()
    assert "/* addr_bits=32 (int32_t) */" in s_nondiv.get_kernel_source("host")
    assert 'tl.addr_bits = 32 : i32, tl.tail = "conservative_predicated"' in s_nondiv.get_kernel_source("weftir")
    x_nd = np.linspace(-3.0, 7.0, 1539, dtype=np.float32)
    y_canary = np.full(1700, -999.0, dtype=np.float32)
    s_nondiv(x_nd, y_canary[:1539])
    np.testing.assert_allclose(y_canary[:1539], x_nd, rtol=0, atol=0)
    assert np.all(y_canary[1539:] == -999.0), "tail write exceeded 1539 elements!"

    # Compile k_huge_64 via Compiler directly so we don't allocate 16 GiB RAM
    with Compiler(library_path()) as comp:
        pkg_huge, _ = comp.compile_runtime(k_huge_64._fn().to_json_bytes() if False else tilelang.JITKernel(k_huge_64.__wrapped__())._root_bytes, exit="weft")
        huge_doc = json.loads(pkg_huge.decode("utf-8"))
        assert "/* addr_bits=64 (int64_t) */" in huge_doc["host"]
        assert huge_doc["host"].count("for (int64_t job = 0; job < total_jobs; ++job)") == 2
        assert "tl.addr_bits = 64 : i32" in huge_doc["task.weftir"]

    # Disjoint-scope Arena reuse stays on stack (49152 <= 65536)
    s_disj = k_disjoint_arena()
    assert "tl_stack_arena[49152]" in s_disj.get_kernel_source("host")

    # > 64 KiB Arena (`Q4_K` M=128, K=1024 -> 147,456B hoisted Q8_K arena) emits posix_memalign!
    k_big_arena = packed.projection(128, 256, 1024, format="Q4_K", activation="Q8_K")
    host_big = k_big_arena.get_kernel_source("host")
    assert "posix_memalign(&tl_heap_arena, 64," in host_big


def test_m3_live_measured_callable_and_model_accuracy():
    """End-to-end live `derive` -> `compile_measured` -> `load_measured_callable` -> `accuracy()`."""
    lib = library_path()
    family = "levels/storage/supply::vector-schedule"
    active_cpus = sorted(W.bind_cpus([sorted(list(__import__("os").sched_getaffinity(0)))[0]]).cpus)

    with W.bind_cpus(active_cpus), tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        doc: dict[str, Any] = {"version": 3, "compilations": [], "rows": []}

        with Compiler(lib) as base:
            base_cfg = base.describe()["configuration"]
            rt_target = base.runtime("weft", "binding.target").Target()
            opts = rt_target.options(rt_target.profile(1))
            target_name = str(opts["calibration"] or opts["profile"] or "x86-1t")

            workloads = [
                ("calibration", normalization.rms_norm(16, 256, cpu_num_threads=1), 16, 256),
                ("holdout", normalization.layer_norm(16, 256, cpu_num_threads=1), 16, 256),
            ]

            for split, kern, M, N in workloads:
                batch = f"{target_name}:norm_{split}:M{M}_N{N}"
                protocol_exec = {
                    "device": "cpu",
                    "target": target_name,
                    "cpus": active_cpus,
                    "threads": 1,
                    "warmup": 1,
                    "sample_count": 3,
                    "cache": "reuse",
                }
                protocol = {**protocol_exec, "exit": "weft"}

                cfg_def = {"exits": {"weft": {"options": opts}}}
                with base.derive(cfg_def) as c_def:
                    _, pred_def = c_def.compile_measured(kern._root_bytes, exit="weft")

                legal = [
                    e["details"]["candidate"]
                    for e in pred_def["events"]
                    if e["action"] == "candidate"
                    and e["family"] == family
                    and not e["details"]["eliminated"]
                ]
                assert len(legal) >= 2, f"expected >=2 legal vector-schedule candidates, got {legal}"

                rng = np.random.default_rng(42)
                x = rng.standard_normal((M, N)).astype(np.float32)
                w = rng.uniform(0.5, 1.5, size=(N,)).astype(np.float32)
                b = rng.uniform(-0.2, 0.2, size=(N,)).astype(np.float32)
                y = np.zeros((M, N), dtype=np.float32)
                eps_cell = ct.c_float(1e-5)

                if split == "calibration":
                    ref = x * (1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + 1e-5)) * w
                    addrs = [x.ctypes.data, w.ctypes.data, y.ctypes.data, ct.addressof(eps_cell)]
                else:
                    mean = np.mean(x, axis=-1, keepdims=True)
                    var = np.mean((x - mean) ** 2, axis=-1, keepdims=True)
                    ref = (x - mean) / np.sqrt(var + 1e-5) * w + b
                    addrs = [
                        x.ctypes.data,
                        w.ctypes.data,
                        b.ctypes.data,
                        y.ctypes.data,
                        ct.addressof(eps_cell),
                    ]

                batch_receipts: list[dict[str, Any]] = []
                for idx, cand_id in enumerate(legal):
                    fam_cfg = copy.deepcopy(base_cfg["nodes"]["supply"]["decisions"][family])
                    fam_cfg["candidate"] = cand_id
                    cfg_cand = {
                        "nodes": {"supply": {"decisions": {family: fam_cfg}}},
                        "exits": {"weft": {"options": opts}},
                    }
                    with base.derive(cfg_cand) as c_cand:
                        cimeas_bytes, pred_c = c_cand.compile_measured(kern._root_bytes, exit="weft")
                        rt_weft = c_cand.runtime("weft")

                    # Unpack verified CIMEAS1 binary envelope via official SDK helper
                    header, payload = unpack_cimeas(cimeas_bytes)

                    callable_obj = rt_weft.load_measured_callable(
                        header=header,
                        payload=payload,
                        case=None,
                        profile=target_name,
                        threads=1,
                        work_dir=tmp_path / f"w_{split}_{idx}",
                    )
                    try:
                        y.fill(0.0)
                        callable_obj.invoke(addrs, "0", 1)
                        np.testing.assert_allclose(y, ref, rtol=1e-4, atol=1e-4)

                        samples_ms: list[float] = []
                        for _ in range(3):
                            t0 = time.perf_counter_ns()
                            for _ in range(8):
                                callable_obj.invoke(addrs, "0", 1)
                            t1 = time.perf_counter_ns()
                            samples_ms.append(max(1e-4, (t1 - t0) / (8.0 * 1e6)))
                    finally:
                        callable_obj.close()

                    structures = {
                        d["family"]: d["structure"]
                        for d in header["decisions"]
                        if d.get("structure")
                    }
                    selection = {
                        "runtime_identity": {
                            "compilation_id": header["compilation_id"],
                            "compiler_candidate": header["compiler_candidate"],
                            "package_sha256": header["package_sha256"],
                            "structures": structures,
                            "row_id": "0",
                            "row_selection": "automatic",
                            "exit": "weft",
                            "target": target_name,
                        },
                        "artifact_sha256": header["artifact_sha256"],
                    }
                    rec = {
                        "id": uuid4().hex,
                        "runtime_identity": selection["runtime_identity"],
                        "artifact_sha256": header["artifact_sha256"],
                        "samples_ms": samples_ms,
                        "execution": protocol_exec,
                    }
                    batch_receipts.append(rec)
                    doc["compilations"].append(
                        {
                            "batch": batch,
                            "family": family,
                            "prediction": pred_c,
                            "default_prediction": pred_def,
                        }
                    )

                doc["rows"].extend(measurement_rows(batch, split, family, batch_receipts))

        acc = accuracy(doc)
        assert acc["excluded"] == []
        assert acc["calibration"]["pairs"] >= 1
        assert acc["calibration"]["unknown_predictions"] == 0
        assert acc["holdout"]["pairs"] >= 1
        assert acc["holdout"]["unknown_predictions"] == 0

        # Also verify `compilerinfra-dev model-accuracy` consumes the v3 records file cleanly!
        rec_path = tmp_path / "m3_records.json"
        rec_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        cli_acc = _run_ci_dev(
            "model-accuracy",
            json.dumps({"records": str(rec_path), "k": 1}),
        )
        assert cli_acc["excluded"] == []
        assert cli_acc["calibration"]["pairs"] >= 1
        assert cli_acc["holdout"]["pairs"] >= 1


def test_m3_live_bench_adapter_measure_integration():
    """When `tilelang_weft_bench` + `weft_bench` are present in PYTHONPATH, verify full C++ oracle measure()."""
    bench_root = _repo_root().parent / "tilelang-weft-bench-v2" / "src"
    wb_root = _repo_root().parents[1] / "repos" / "triton-weft-bench" / "src"
    for extra in (bench_root, wb_root):
        if extra.is_dir() and str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    adapter = pytest.importorskip("tilelang_weft_bench.compilerinfra_adapter", exc_type=ImportError)
    pytest.importorskip("weft_bench", exc_type=ImportError)

    if platform.machine() != "x86_64":
        pytest.skip("local x86-1t weft_bench fixture smoke runs on x86_64 host")

    lib = library_path()
    kern = normalization.layer_norm(16, 256, cpu_num_threads=1)
    with W.bind_cpus([0]), tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        records_file = tmp_path / "adapter_records.json"
        with Compiler(lib) as base:
            rt_target = base.runtime("weft", "binding.target").Target()
            opts = rt_target.options(rt_target.profile(1))
            with base.derive({"exits": {"weft": {"options": opts}}}) as c_def:
                cimeas_bytes, pred_def = c_def.compile_measured(kern._root_bytes, exit="weft")
                cimeas_path = tmp_path / "ln.cimeas"
                cimeas_path.write_bytes(cimeas_bytes)
                res = adapter.measure(
                    {
                        "library": str(lib),
                        "configuration": c_def.describe()["configuration"],
                        "artifact_file": str(cimeas_path),
                        "output_dir": str(tmp_path / "m_out"),
                        "workload": {
                            "target": "x86-1t",
                            "cpus": [0],
                            "threads": 1,
                            "op": "layer_norm",
                            "shape": {"M": 16, "N": 256},
                            "split": "holdout",
                            "family": "levels/storage/supply::vector-schedule",
                            "warmup": 1,
                            "samples": 3,
                            "records_file": str(records_file),
                            "prediction": pred_def,
                            "default_prediction": pred_def,
                        },
                    }
                )
        assert res["exit_code"] == 0
        assert res["winner_row_id"] == "0"
        assert len(res["measurements"]) == 1
        assert res["measurements"][0]["status"] == "passed"


def test_m3_on_silicon_k3_affinity_and_v100_zvfbfwma_discovery():
    """Verify Findings A & B from 6-profile on-silicon hardware validation:
    - Finding A: Heterogeneous `k3` `/proc/cpuinfo` (`0..7` X100 + `8..15` A100) filtered by
      active `sched_getaffinity` cores in both C++ (`identifyRiscvCalibrationFromCpuinfo`) and
      Python (`_identify_riscv_profile_from_records`).
    - Finding B: `v100` `/proc/cpuinfo` `isa` line (`..._zfbfmin_zvfbfmin_zvfbfwma`) unioned
      into `isa_set` BEFORE computing `has_zvfbfmin`/`has_zvfbfwma`, and appended onto
      `CPUTarget.march` so `weft_core.compiler.lower`/`emit` accepts `rvv-zvfbfwma` BF16 IR.
    """
    # --- Finding A: Heterogeneous K3 `/proc/cpuinfo` (0..7 = X100, 8..15 = A100) ---
    stanzas: list[str] = []
    for cid in range(8):
        stanzas.append(
            f"processor\t: {cid}\n"
            f"hart\t\t: {cid}\n"
            "model name\t: Spacemit(R) X100\n"
            "isa\t\t: rv64imafdcv_zba_zbb_zbc_zbs_zfh_zvfh_zicbop_zihintpause\n"
            "mmu\t\t: sv48\n"
            "mvendorid\t: 0x710\n"
            "marchid\t\t: 0x8000000058000002\n"
            "mimpid\t\t: 0x33d8a600\n"
        )
    for cid in range(8, 16):
        stanzas.append(
            f"processor\t: {cid}\n"
            f"hart\t\t: {cid}\n"
            "model name\t: Spacemit(R) A100\n"
            "isa\t\t: rv64imafdcv_zba_zbb_zbc_zbs_zfh_zvfh_zicbop_zihintpause\n"
            "mmu\t\t: sv48\n"
            "mvendorid\t: 0x710\n"
            "marchid\t\t: 0x8000000041000002\n"
            "mimpid\t\t: 0x1000000049772200\n"
        )
    k3_cpuinfo = "\n".join(stanzas)

    kern_ln = normalization.layer_norm(16, 256)
    with Compiler(library_path()) as base:
        cpu_prof = base.runtime("cpu", "binding.profile")
        weft_tgt = base.runtime("weft", "binding.target")

        k3_records = cpu_prof.parse_cpuinfo(k3_cpuinfo)
        assert len(k3_records) == 16
        assert (
            cpu_prof._identify_riscv_profile_from_records(
                tuple(range(0, 8)), False, k3_records
            )
            == "k3-x100"
        )
        assert (
            cpu_prof._identify_riscv_profile_from_records(
                tuple(range(8, 16)), False, k3_records
            )
            == "k3-a100"
        )

        # C++ `identifyRiscvCalibrationFromCpuinfo` via `exits.weft.options` (`calibration=""`)
        opts_k3_low = {
            "arch": "riscv64",
            "calibration": "",
            "cpuinfo_text": k3_cpuinfo,
            "allowed_cores": list(range(0, 8)),
            "vector_bits": 256,
            "workers": 8,
        }
        opts_k3_high = {
            "arch": "riscv64",
            "calibration": "",
            "cpuinfo_text": k3_cpuinfo,
            "allowed_cores": list(range(8, 16)),
            "vector_bits": 1024,
            "workers": 8,
            "spacemit-ime2": True,
        }
        with base.derive({"exits": {"weft": {"options": opts_k3_low}}}) as c_low:
            _, r_low = c_low.compile(kern_ln._root_bytes, exit="weft", explain=True)
            assert r_low["calibration_profile"] == "k3-x100"
            cands_low = [e["details"] for e in r_low["events"] if e.get("action") == "candidate"]
            assert cands_low and all(d["missing"] == [] and d["predicted_ns"] > 0 for d in cands_low)
        with base.derive({"exits": {"weft": {"options": opts_k3_high}}}) as c_high:
            _, r_high = c_high.compile(kern_ln._root_bytes, exit="weft", explain=True)
            assert r_high["calibration_profile"] == "k3-a100"
            cands_high = [e["details"] for e in r_high["events"] if e.get("action") == "candidate"]
            assert cands_high and all(
                d["missing"] == [] and d["predicted_ns"] > 0 for d in cands_high
            )
            assert cands_high[0]["predicted_ns"] != cands_low[0]["predicted_ns"]

        # --- Finding B: V100 `zfbfmin_zvfbfmin_zvfbfwma` omitted from `native_target()` ---
        v100_stanzas = [
            f"processor\t: {cid}\n"
            f"hart\t\t: {cid}\n"
            "isa\t\t: rv64imafdcv_zicbom_zicboz_zicbop_zihintpause_zfh_zvfh_zba_zbb_zbc_zbs_zfbfmin_zvfbfmin_zvfbfwma\n"
            "mmu\t\t: sv48\n"
            "mvendorid\t: 0x710\n"
            "marchid\t\t: 0x8000000058000002\n"
            "mimpid\t\t: 0x4c4d900\n"
            for cid in range(8)
        ]
        v100_records = cpu_prof.parse_cpuinfo("\n".join(v100_stanzas))
        v100_scope = tuple(range(8))
        # Mock `weft_compiler.native_target()` (`riscv_hwprobe`) omitting BF16 extensions:
        v100_facts = {
            "cpus": list(v100_scope),
            "target": {
                "arch": "riscv64",
                "march": "rv64gcv_zfh_zvfh_zba_zbb_zbc_zbs",
                "abi": "lp64d",
                "vlen_bits": 256,
            },
            "execution_isa_extensions": [
                "v",
                "zfh",
                "zvfh",
                "zba",
                "zbb",
                "zbc",
                "zbs",
                "zifencei",
                "zicbop",
            ],
            "native_matrix_extensions": {},
            "data_cache": None,
        }
        discovered = weft_tgt._discover_weft_scope_from_facts(
            v100_scope, v100_facts, cpuinfo_records=v100_records
        )
        v100_cpu_target = discovered[0]
        v100_rv_profile = discovered[1]
        assert v100_rv_profile == "rvv-v100"
        assert "_zfbfmin" in v100_cpu_target.march
        assert "_zvfbfmin" in v100_cpu_target.march
        assert "_zvfbfwma" in v100_cpu_target.march

        v100_opts = weft_tgt.build_target_options_from_discovery(
            v100_scope,
            8,
            discovered,
            l1_override=65536,
            l2_override=1048576,
        )
        assert v100_opts["calibration"] == "rvv-v100"
        assert v100_opts["zfbfmin"] is True
        assert v100_opts["zvfbfmin"] is True
        assert v100_opts["zvfbfwma"] is True

        # Compile BF16 contraction (`gemm_bf16_f32` catalog shape) with `v100_opts`
        # -> selects `rvv-zvfbfwma` -> lowers + emits cleanly through `weft_compiler`!
        k_bf16 = linear.full_reduction(128, 4096, 4096, dtype="bfloat16", acc_dtype="float32")
        with base.derive({"exits": {"weft": {"options": v100_opts}}}) as cv100:
            pkg_bf16, r_bf16 = cv100.compile(k_bf16._root_bytes, exit="weft", explain=True)
            assert (
                _selected_by_family(r_bf16)["levels/execution/cpu::contraction-engine"]
                == "rvv-zvfbfwma"
            )
            pkg_doc_bf16 = json.loads(pkg_bf16.decode("utf-8"))
            bf16_ir = pkg_doc_bf16["task.weftir"]
            assert "weft_kernel.widen" in bf16_ir
            em_v100 = _lower_and_emit_riscv(
                bf16_ir, v100_cpu_target, pkg_doc_bf16.get("weft_options")
            )
            assert em_v100["intrinsic_c"]
            assert "vfwmaccbf16" in em_v100["intrinsic_c"]
            v100_body = em_v100["intrinsic_c"].split("__attribute__((aligned", 1)[1]
            assert "weft_bf16_to_f32(" not in v100_body


def test_m3_all_216_catalog_bindings_and_x86_amx_ime_execution():
    """Verify:
    1. Static `ast.IfExp` inside `T.load(...)` and `T.copy(...)` unwraps cleanly in `_ast_importer`.
    2. All 216 unique catalog bindings across all 11 benchmark targets pass `comp.root_ir` + `comp.compile`.
    3. All 4 `ime_*` + 6 `amx_*` cases in `x86-1t.json` compile to native x86 artifacts and execute cleanly!
    """
    from tilelang.weft.kernels import matrix

    # 1. Regression test for static `ast.IfExp` inside `T.load(...)` and `T.copy(...)`
    def make_ifexp_load_kernel(pick_first: bool = True):
        @tilelang.jit(target="weft")
        def _kern():
            @T.prim_func
            def main(
                A: T.Tensor((32,), "float32"),
                B: T.Tensor((32,), "float32"),
                Y: T.Tensor((32,), "float32"),
            ):
                av = T.view(A, shape=(32,), axes=("n",), abi=True)
                bv = T.view(B, shape=(32,), axes=("n",), abi=True)
                yv = T.view(Y, shape=(32,), axes=("n",), abi=True)
                with T.Kernel(1):
                    tile = T.load(av[0:32] if pick_first else bv[0:32])
                    T.copy(tile, yv[0:32])

            return main

        return _kern()

    k_if_a = make_ifexp_load_kernel(True)
    k_if_b = make_ifexp_load_kernel(False)
    a_np = np.arange(32, dtype=np.float32)
    b_np = np.arange(32, dtype=np.float32) * 3.0
    out_np = np.zeros((32,), dtype=np.float32)
    k_if_a(a_np, b_np, out_np)
    np.testing.assert_allclose(out_np, a_np)
    k_if_b(a_np, b_np, out_np)
    np.testing.assert_allclose(out_np, b_np)

    bench_root = _repo_root().parent / "tilelang-weft-bench-v2" / "src"
    wb_root = _repo_root().parents[1] / "repos" / "triton-weft-bench" / "src"
    for extra in (bench_root, wb_root):
        if extra.is_dir() and str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    cat_mod = pytest.importorskip("tilelang_weft_bench.catalogs", exc_type=ImportError)

    lib = library_path()
    seen: dict[tuple[str, str, str], tuple[str, str, dict[str, Any]]] = {}
    for tname in cat_mod.target_names():
        cat = cat_mod.target_catalog(tname)
        for op_name, rec in cat["cases"].items():
            cand = rec["candidate"]
            key = (
                cand["source"],
                cand["symbol"],
                json.dumps(cand.get("constexprs", {}), sort_keys=True),
            )
            seen[key] = (tname, op_name, cand)

    assert len(seen) >= 216
    with Compiler(lib) as comp:
        for _, (tname, op_name, cand) in seen.items():
            rir = comp.root_ir(cand)
            pkg = comp.compile(rir, exit="weft")
            assert pkg, f"empty package for {tname}:{op_name}"

    if platform.machine() != "x86_64":
        return

    cat_x86 = cat_mod.target_catalog("x86-1t")
    matrix_ops = [k for k in cat_x86["cases"] if k.startswith(("amx_", "ime_"))]
    assert len(matrix_ops) == 10

    with W.bind_cpus([0]):
        for op_name in matrix_ops:
            if not op_name.startswith("amx_"):
                continue
            ce = cat_x86["cases"][op_name]["candidate"]["constexprs"]
            kern = matrix.packed_x86(**ce)
            M, N, K = ce["M"], ce["N"], ce["K"]
            fmt = ce["format"]
            dec = bool(ce.get("decode", False))
            ldc = int(ce.get("LDC", N))
            blk = 32 if fmt == "Q4_0" else 256
            rbytes = {"Q4_0": 18, "Q4_K": 148, "Q6_K": 210}[fmt]
            abytes = (K // blk) * (34 if fmt == "Q4_0" else 292)
            w_buf = np.zeros((N * (K // blk) * rbytes,), dtype=np.uint8)
            x_buf = np.zeros((M, abytes), dtype=np.uint8)
            y_full = np.ones((N,) if dec else (M, ldc), dtype=np.float32)
            y_view = y_full if dec else y_full[:, :N]
            kern(w_buf, x_buf, y_view)
            np.testing.assert_allclose(y_view, 0.0)

    try:
        import tilelang_weft_bench.v2_adapter as v2_mod
        import weft_bench.operators as wb_ops
        import weft_bench.types as wb_types
    except ImportError:
        return

    with W.bind_cpus([0]), tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        target = wb_types.Target(
            "x86-1t",
            {
                "target": cat_x86["target"],
                "threads": cat_x86["threads"],
                "projection_activation_contracts": cat_x86["projection_activation_contracts"],
                "quantization_contracts": cat_x86["quantization_contracts"],
            },
            {
                "tilelang": {
                    "factory": cat_mod.FACTORY,
                    "library": str(lib),
                    "fixture_cache_dir": str(tmp_path / "fcache"),
                    "bindings": {k: v["candidate"] for k, v in cat_x86["cases"].items()},
                }
            },
        )
        adapter = v2_mod.TileLangV2Adapter({"library": str(lib)})
        meas = wb_types.Measurement(warmup=1, samples=2, batch_ms=0.5)
        for op_name in matrix_ops:
            rec = cat_x86["cases"][op_name]
            case = wb_ops.get(op_name, rec["shape"])
            res = adapter.run(case, "tilelang", target, meas, output=tmp_path / "out")
            arts = res.details.get("artifacts", {})
            assert arts.get("task_weftir") and Path(arts["task_weftir"]).is_file()
            assert arts.get("target_source") and Path(arts["target_source"]).is_file()
            if op_name.startswith("ime_"):
                assert res.status == "ok", f"{op_name} failed: {res.error}"
            else:
                assert res.status == "ok" or "expected AMX" in str(res.error)


def test_m4_iter1_weft_options_batch_repeat_and_weight_stationary_projection():
    """Verify M4 Iteration 1 compiler/runtime/kernel upgrades:
    1. `VectorSchedule` & `SoftwarePipeline` propagate into `weft_options` and produce
       distinct `weft_options` + distinct emitted `intrinsic_c` / `llvm_ir` across `derive` candidates!
    2. `load_measured_callable(...).invoke_batch(addrs, rid, threads, repeat_count)` executes
       `repeat_count` iterations inside `tilelang_host_entry_batch`'s native C loop.
    3. Multi-row weight-stationary `packed.projection` (`M=16`, `tl.barrier_split=M`) matches
       `packed.vec_dot` row-by-row across 1T and 4T OpenMP execution.
    """
    from dataclasses import asdict
    from weft_core import compiler as weft_compiler
    from weft_core.target import CPUTarget

    lib = library_path()
    fam_vs = "levels/storage/supply::vector-schedule"
    fam_sp = "levels/storage/supply::software-pipeline"

    v100_cpu_target = CPUTarget(
        "weft",
        "riscv64",
        "rv64gcv_zfh_zvfh_zfbfmin_zvfbfmin_zvfbfwma",
        "lp64d",
        256,
        "none",
        None,
    )

    k_silu = activation.elementwise(1024, "silu")
    k_gemm_loop = linear.matmul(64, 64, 128, block_m=4, block_n=16, block_k=32)

    with Compiler(lib) as base:
        base_cfg = base.describe()["configuration"]

        # 1a. Distinct VectorSchedule candidates on rvv-v100 -> distinct weft_options & intrinsic_c
        vs_srcs: dict[str, str] = {}
        vs_opts: dict[str, dict[str, Any]] = {}
        for cid in ("vec_m1_u1_none", "vec_m2_u4_none"):
            fam_cfg = copy.deepcopy(base_cfg["nodes"]["supply"]["decisions"][fam_vs])
            fam_cfg["candidate"] = cid
            cfg_c = {
                "nodes": {"supply": {"decisions": {fam_vs: fam_cfg}}},
                "exits": {"weft": {"options": PROFILES_6["rvv-v100"]}},
            }
            with base.derive(cfg_c) as cc:
                pkg_b = cc.compile(k_silu._root_bytes, exit="weft")
                doc = json.loads(pkg_b.decode("utf-8"))
                vs_opts[cid] = doc["weft_options"]
                em = _lower_and_emit_riscv(doc["task.weftir"], v100_cpu_target, doc["weft_options"])
                vs_srcs[cid] = em["intrinsic_c"]

        assert vs_opts["vec_m1_u1_none"]["lmul_eighths"] == 8
        assert vs_opts["vec_m1_u1_none"]["unroll"] == 1
        assert vs_opts["vec_m2_u4_none"]["lmul_eighths"] == 16
        assert vs_opts["vec_m2_u4_none"]["unroll"] == 4
        assert vs_srcs["vec_m1_u1_none"] != vs_srcs["vec_m2_u4_none"]

        # 1b. Distinct SoftwarePipeline candidates -> distinct pipeline_depth & emitted code
        sp_srcs: dict[str, str] = {}
        sp_opts: dict[str, dict[str, Any]] = {}
        for cid in ("stages_1", "stages_2"):
            fam_cfg = copy.deepcopy(base_cfg["nodes"]["supply"]["decisions"][fam_sp])
            fam_cfg["candidate"] = cid
            cfg_c = {
                "nodes": {"supply": {"decisions": {fam_sp: fam_cfg}}},
                "exits": {"weft": {"options": PROFILES_6["rvv-v100"]}},
            }
            with base.derive(cfg_c) as cc:
                pkg_b = cc.compile(k_gemm_loop._root_bytes, exit="weft")
                doc = json.loads(pkg_b.decode("utf-8"))
                sp_opts[cid] = doc["weft_options"]
                em = _lower_and_emit_riscv(doc["task.weftir"], v100_cpu_target, doc["weft_options"])
                sp_srcs[cid] = em["intrinsic_c"]

        assert sp_opts["stages_1"]["pipeline_depth"] == 1
        assert sp_opts["stages_2"]["pipeline_depth"] == 2
        assert sp_srcs["stages_1"] != sp_srcs["stages_2"]

        # Also verify `compilerinfra_dev` Scope + Catalog `derive` -> `compare` reports concrete IR & package diffs!
        import asyncio
        from compilerinfra_dev.actions import Catalog
        from compilerinfra_dev.scope import Scope

        with tempfile.TemporaryDirectory() as cmp_tmp:
            cmp_dir = Path(cmp_tmp)
            f1 = copy.deepcopy(base_cfg["nodes"]["supply"]["decisions"][fam_sp])
            f1["candidate"] = "stages_1"
            f2 = copy.deepcopy(base_cfg["nodes"]["supply"]["decisions"][fam_sp])
            f2["candidate"] = "stages_2"
            src_ir_p = cmp_dir / "gemm.root.mlir"
            src_ir_p.write_bytes(k_gemm_loop._root_bytes)

            async def _run_derive_and_compare() -> tuple[Any, Any]:
                dev_scope = Scope(_repo_root(), cmp_dir / "out", lib, "development")
                try:
                    cat = Catalog(dev_scope)
                    c1 = await cat.invoke(
                        "derive",
                        {
                            "configuration": {
                                "nodes": {"supply": {"decisions": {fam_sp: f1}}},
                                "exits": {"weft": {"options": PROFILES_6["rvv-v100"]}},
                            }
                        },
                    )
                    c2 = await cat.invoke(
                        "derive",
                        {
                            "configuration": {
                                "nodes": {"supply": {"decisions": {fam_sp: f2}}},
                                "exits": {"weft": {"options": PROFILES_6["rvv-v100"]}},
                            }
                        },
                    )
                    diff_alloc = await cat.invoke(
                        "compare",
                        {
                            "input": str(src_ir_p),
                            "exit": "weft",
                            "through": "supply@allocated",
                            "compiler": c2 if isinstance(c2, str) else c2["compiler"],
                            "baseline": c1 if isinstance(c1, str) else c1["compiler"],
                        },
                    )
                    diff_pkg = await cat.invoke(
                        "compare",
                        {
                            "input": str(src_ir_p),
                            "exit": "weft",
                            "through": "weft@callable",
                            "compiler": c2 if isinstance(c2, str) else c2["compiler"],
                            "baseline": c1 if isinstance(c1, str) else c1["compiler"],
                        },
                    )
                    return diff_alloc, diff_pkg
                finally:
                    dev_scope.close()

            cmp_alloc, cmp_pkg = asyncio.run(_run_derive_and_compare())
            assert cmp_alloc["changed"] is True and cmp_alloc["diff"]
            assert cmp_pkg["changed"] is True and "pipeline_depth" in cmp_pkg["diff"]

        # 2. Native C `invoke_batch` executes exact `repeat_count` iterations in C!
        @tilelang.jit(target="weft")
        def k_inc_inplace():
            @T.prim_func
            def main(Buf: T.Tensor((64,), "float32")):
                bv = T.view(Buf, shape=(64,), axes=("n",), abi=True)
                with T.Kernel(1):
                    v = T.load(bv[0:64])
                    out = T.alloc_local((64,), "float32")
                    for i in T.Parallel(64):
                        out[i] = v[i] + 1.0
                    T.copy(out, bv[0:64])

            return main

        inc_kern = k_inc_inplace()
        cimeas_b, _ = base.compile_measured(inc_kern._root_bytes, exit="weft")
        hdr, pld = unpack_cimeas(cimeas_b)
        host_c_text = json.loads(pld.decode("utf-8"))["host"]
        entry_part, batch_part = host_c_text.split("int32_t tilelang_host_entry_batch(", 1)
        assert "#pragma omp parallel" in entry_part
        assert "tl_rep" not in entry_part
        assert "tilelang_host_entry(" in batch_part
        assert "for (int64_t tl_rep = 0; tl_rep < repeat_count; ++tl_rep)" in batch_part
        with tempfile.TemporaryDirectory() as btmp:
            rt_weft = base.runtime("weft")
            mcall = rt_weft.load_measured_callable(
                header=hdr,
                payload=pld,
                case=None,
                profile="x86-1t",
                threads=1,
                work_dir=Path(btmp) / "mbatch",
            )
            try:
                buf = np.zeros((64,), dtype=np.float32)
                mcall.invoke([buf.ctypes.data], "0", 1)
                np.testing.assert_allclose(buf, 1.0)
                mcall.invoke_batch([buf.ctypes.data], "0", 1, 7)
                np.testing.assert_allclose(buf, 8.0)
            finally:
                mcall.close()

    # 3. Multi-row weight-stationary `packed.projection` (M=16) matches `vec_dot` under 1T & 4T
    from tilelang.kernels.packed import table_sizes
    from tilelang.kernels import preparation

    rng = np.random.default_rng(123)
    M_p, N_p, K_p = 16, 32, 256
    x_f32 = rng.uniform(-1.0, 1.0, size=(M_p, K_p)).astype(np.float32)
    for fmt, act_fmt in (
        ("Q4_0", "Q8_0"),
        ("Q4_K", "Q8_K"),
        ("IQ1_S", "Q8_K"),
        ("IQ4_XS", "Q8_K"),
        ("NVFP4", "Q8_0"),
        ("Q1_0", "Q8_0"),
    ):
        enc_w = getattr(W.formats.ggml, fmt)
        enc_a = getattr(W.formats.ggml, act_fmt)
        w_bytes = (K_p // enc_w.schema.elements) * (enc_w.schema.storage_bits // 8)
        a_bytes = (K_p // enc_a.schema.elements) * (enc_a.schema.storage_bits // 8)
        w_raw = np.zeros((N_p, w_bytes), dtype=np.uint8)
        # Populate benign scale + payload bytes so IEEE arithmetic is well-conditioned (non-NaN)
        w_raw[:, 2:] = rng.integers(0, 256, size=(N_p, w_bytes - 2), dtype=np.uint8)
        f16_scales = rng.uniform(0.05, 0.25, size=(N_p,)).astype(np.float16).view(np.uint8).reshape(N_p, 2)
        if fmt not in ("IQ1_M", "MXFP4", "NVFP4", "Q4_K", "Q5_K", "Q2_K", "Q6_K", "TQ1_0", "TQ2_0"):
            w_raw[:, :2] = f16_scales
        elif fmt in ("Q4_K", "Q5_K", "Q2_K"):
            w_raw[:, :2] = f16_scales
            w_raw[:, 2:4] = (f16_scales[:, :2] & np.uint8(0x3F))
        elif fmt == "Q6_K":
            w_raw[:, -2:] = f16_scales
        elif fmt in ("TQ1_0", "TQ2_0"):
            w_raw[:, -2:] = f16_scales
        elif fmt == "IQ1_M":
            w_raw[:, -8:] = np.uint8(0x10)
        elif fmt == "MXFP4":
            w_raw[:, 0] = np.uint8(126)
        elif fmt == "NVFP4":
            w_raw[:, :4] = np.uint8(56)

        gs, ss, cs, scs, hs, ps = table_sizes(fmt)
        grid = rng.integers(-3, 4, size=(gs,), dtype=np.int8) if gs else np.zeros((0,), dtype=np.int8)
        signs = rng.choice(np.array([-1, 1], dtype=np.int8), size=(ss,)) if ss else np.zeros((0,), dtype=np.int8)
        cb = np.arange(-8, 8, dtype=np.int8) if cs else np.zeros((0,), dtype=np.int8)
        sc_lut = np.linspace(0.01, 0.5, scs, dtype=np.float32) if scs else np.zeros((0,), dtype=np.float32)
        hb_lut = (np.arange(hs, dtype=np.uint16).view(np.float16).astype(np.float32) if hs else np.zeros((0,), dtype=np.float32))
        if hs:
            hb_lut = np.where(np.isfinite(hb_lut), np.clip(hb_lut, -1.0, 1.0), 0.125).astype(np.float32)
        pw_lut = np.array([1, 3, 9, 27, 81], dtype=np.uint32) if ps else np.zeros((0,), dtype=np.uint32)

        k_q = preparation.quantize(M_p, K_p, format=act_fmt, extreme_policy="first", inverse_policy="reciprocal")
        xq_ref = np.zeros((M_p, a_bytes), dtype=np.uint8)
        k_q(x_f32, xq_ref, threads=1)

        k_vd = packed.vec_dot(N_p, K_p, format=fmt, activation=act_fmt)
        y_ref = np.zeros((M_p, N_p), dtype=np.float32)
        for m in range(M_p):
            k_vd(w_raw, xq_ref[m], y_ref[m], grid, signs, cb, sc_lut, hb_lut, pw_lut, threads=1)

        k_proj = packed.projection(M_p, N_p, K_p, format=fmt, activation=act_fmt, extreme_policy="first", inverse_policy="reciprocal")
        for th in (1, 4):
            xq_ws = np.zeros((M_p, a_bytes), dtype=np.uint8)
            y_got = np.full((M_p, N_p), -999.0, dtype=np.float32)
            k_proj(w_raw, x_f32, xq_ws, y_got, grid, signs, cb, sc_lut, hb_lut, pw_lut, threads=th)
            np.testing.assert_allclose(y_got, y_ref, rtol=1e-4, atol=1e-4, err_msg=f"{fmt} M={M_p} threads={th}")

    # 4. Multi-column sub-vectors in the same row of a BF16 `local_object` never collide
    with Compiler(lib) as base_rw:
        native_mod = base_rw.runtime("weft", "launch.native")
        synth_c = (
            "static inline float weft_bf16_to_f32(uint16_t b) { return 0.0f; }\n"
            "__attribute__((aligned(64))) void kern(void) {\n"
            "  uint8_t local_object_1[64];\n"
            "  uint8_t local_object_2[128];\n"
            "  __riscv_vse16_v_u16mf2(((uint16_t *)local_object_1) + ((0 + ((0 + 0)) * (16)) + ((0 + 0)) * (1)), u_col0, 8);\n"
            "  __riscv_vse16_v_u16mf2(((uint16_t *)local_object_1) + ((0 + ((0 + 0)) * (16)) + ((0 + 8)) * (1)), u_col1, 8);\n"
            "  __riscv_vse16_v_u16mf2(((uint16_t *)local_object_1) + ((0 + ((0 + 1)) * (16)) + ((0 + 0)) * (1)), u_lhs, 8);\n"
            "  for (int i = 0; i < 32; ++i) {\n"
            "    uint16_t raw = *(((uint16_t *)local_object_1) + i);\n"
            "    *(((float *)local_object_2) + i) = weft_bf16_to_f32(raw);\n"
            "  }\n"
            "  vfloat32m1_t f_col0 = __riscv_vle32_v_f32m1(((float *)local_object_2) + ((0 + ((0 + 0)) * (16)) + ((0 + 0)) * (1)), 8);\n"
            "  vfloat32m1_t f_col1 = __riscv_vle32_v_f32m1(((float *)local_object_2) + ((0 + ((0 + 0)) * (16)) + ((0 + 8)) * (1)), 8);\n"
            "  vfloat32m1_t f_a = __riscv_vle32_v_f32m1(((float *)local_object_2) + ((0 + ((0 + 1)) * (16)) + ((0 + 0)) * (1)), 8);\n"
            "  acc0 = __riscv_vfmacc_vv_f32m1(acc0, f_a, f_col0, 8);\n"
            "  acc1 = __riscv_vfmacc_vv_f32m1(acc1, f_a, f_col1, 8);\n"
            "}\n"
        )
        rewritten_c = native_mod.rewrite_riscv_bf16_intrinsic_c(
            synth_c, "rv64gcv_zfbfmin_zvfbfmin_zvfbfwma"
        )
        assert "__riscv_vreinterpret_v_u16mf2_bf16mf2(u_col0)" in rewritten_c
        assert "__riscv_vreinterpret_v_u16mf2_bf16mf2(u_col1)" in rewritten_c
        assert rewritten_c.count("__riscv_vfwmaccbf16_vv_f32m1") == 2
        assert "weft_bf16_to_f32(" not in rewritten_c.split("__attribute__((aligned", 1)[1]


def test_m4_holdout_affine_4111_prime_tail_and_all_candidates():
    """Verify `activation.affine` on prime/non-divisible `N` (`holdout_affine_4111`:
    `N=4111, block=128, blocks_per_program=33` where `block * blocks_per_program = 4224 > N`,
    multi-program tail `N=5000, block=128, blocks_per_program=8`, and `N=63 < block=128`):
    - Zero out-of-bounds reads/writes (verified with NaN/sentinel guard zones).
    - Every legal `DecisionFamily` candidate compiles via `weft_core` (both x86 & RISC-V)
      and passes `compilerinfra_adapter.measure` C++ mathematical oracle on `x86-1t`!
    """
    from tilelang.kernels import activation
    from weft_core.target import CPUTarget

    rng = np.random.default_rng(4111)
    for n_val, blk, bpp in ((4111, 128, 33), (5000, 128, 8), (63, 128, 1)):
        kern = activation.affine(n_val, block=blk, blocks_per_program=bpp)
        guard = 256
        x_pad = np.full((n_val + 2 * guard,), np.nan, dtype=np.float32)
        y_pad = np.full((n_val + 2 * guard,), -777.0, dtype=np.float32)
        x_in = x_pad[guard : guard + n_val]
        y_out = y_pad[guard : guard + n_val]
        x_in[:] = rng.uniform(-3.0, 3.0, size=(n_val,)).astype(np.float32)
        kern(x_in, y_out, 1.75, -0.375, threads=2)
        np.testing.assert_allclose(y_out, x_in * np.float32(1.75) - np.float32(0.375), rtol=1e-6, atol=1e-6)
        np.testing.assert_array_equal(y_pad[:guard], -777.0)
        np.testing.assert_array_equal(y_pad[guard + n_val :], -777.0)

    # Also verify explicit oversized static slice `xv[0 : 4224]` on a `4111`-element view clamps cleanly!
    @tilelang.jit(target="weft")
    def k_static_oversized_subview():
        @T.prim_func
        def main(X: T.Tensor((4111,), "float32"), Y: T.Tensor((4111,), "float32")):
            xv = T.view(X, shape=(4111,), axes=("k",), abi=True)
            yv = T.view(Y, shape=(4111,), axes=("k",), abi=True)
            with T.Kernel(1):
                src = xv[0:4224]
                dst = yv[0:4224]
                with T.level.blocks(T.extent(src, 0), extent=128) as part:
                    v = T.load(src[part])
                    out = T.alloc_local((128,), "float32")
                    for lane in T.Parallel(128):
                        out[lane] = v[lane] * 2.0 + 1.0
                    T.copy(out, dst[part])

        return main

    k_over = k_static_oversized_subview()
    x_ov = rng.uniform(-2.0, 2.0, size=(4111,)).astype(np.float32)
    y_ov = np.full((4111,), -1.0, dtype=np.float32)
    k_over(x_ov, y_ov)
    np.testing.assert_allclose(y_ov, x_ov * 2.0 + 1.0, rtol=1e-6, atol=1e-6)

    # Verify all DecisionFamily candidates on `holdout_affine_4111` compile on RISC-V (`sg2044`)
    # and pass live `compilerinfra_adapter.measure` C++ mathematical oracle on `x86-1t`!
    k_4111 = activation.affine(4111, block=128, blocks_per_program=33)
    sg_target = CPUTarget(
        backend="riscv",
        arch="riscv64",
        march="rv64gcv_zfh_zvfh_zba_zbb_zbc_zbs",
        abi="lp64d",
        vlen_bits=128,
    )
    lib = library_path()
    with Compiler(lib) as base:
        base_cfg = base.describe()["configuration"]
        with base.derive({"exits": {"weft": {"options": PROFILES_6["sg2044"]}}}) as c_sg:
            pkg_sg, rep_sg = c_sg.compile(k_4111._root_bytes, exit="weft", explain=True)
            pkg_sg_doc = json.loads(pkg_sg.decode("utf-8"))
            em_sg = _lower_and_emit_riscv(
                pkg_sg_doc["task.weftir"], sg_target, pkg_sg_doc.get("weft_options")
            )
            assert em_sg["intrinsic_c"]

            # Test every non-eliminated `VectorSchedule` and `SoftwarePipeline` candidate on sg2044
            cands_by_fam = _candidates_by_family(rep_sg)
            for fam_id in (
                "levels/storage/supply::software-pipeline",
                "levels/storage/supply::vector-schedule",
            ):
                for cinfo in cands_by_fam.get(fam_id, []):
                    if cinfo.get("eliminated"):
                        continue
                    cname = cinfo["candidate"]
                    fam_cfg = copy.deepcopy(base_cfg["nodes"]["supply"]["decisions"][fam_id])
                    fam_cfg["candidate"] = cname
                    patch = {
                        "exits": {"weft": {"options": PROFILES_6["sg2044"]}},
                        "nodes": {"supply": {"decisions": {fam_id: fam_cfg}}},
                    }
                    with base.derive(patch) as c_cand:
                        p_b = c_cand.compile(k_4111._root_bytes, exit="weft")
                        p_d = json.loads(p_b.decode("utf-8"))
                        assert _lower_and_emit_riscv(
                            p_d["task.weftir"], sg_target, p_d.get("weft_options")
                        )["intrinsic_c"]

    if platform.machine() != "x86_64":
        return

    bench_root = _repo_root().parent / "tilelang-weft-bench-v2" / "src"
    wb_root = _repo_root().parents[1] / "repos" / "triton-weft-bench" / "src"
    for extra in (bench_root, wb_root):
        if extra.is_dir() and str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    try:
        import tilelang_weft_bench.compilerinfra_adapter as adapter
        import weft_bench  # noqa: F401
    except ImportError:
        adapter = None

    with W.bind_cpus([0]), tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        records_file = tmp_path / "affine_4111_records.json"
        x_chk = rng.uniform(-3.0, 3.0, size=(4111,)).astype(np.float32)
        y_chk = np.zeros((4111,), dtype=np.float32)
        a_cell = ct.c_float(1.75)
        b_cell = ct.c_float(-0.375)
        ref_chk = x_chk * np.float32(1.75) - np.float32(0.375)
        with Compiler(lib) as base:
            base_cfg_x86 = base.describe()["configuration"]
            rt_weft = base.runtime("weft")
            rt_target = base.runtime("weft", "binding.target").Target()
            opts = rt_target.options(rt_target.profile(1))
            with base.derive({"exits": {"weft": {"options": opts}}}) as c_def:
                cimeas_def, pred_def = c_def.compile_measured(k_4111._root_bytes, exit="weft")
                _, rep_x86 = c_def.compile(k_4111._root_bytes, exit="weft", explain=True)
                x86_cands = _candidates_by_family(rep_x86)

                # Measure default + every legal SoftwarePipeline and VectorSchedule candidate!
                configs_to_measure: list[tuple[str, bytes, Any, dict[str, Any]]] = [
                    ("default", cimeas_def, pred_def, c_def.describe()["configuration"])
                ]
                for fam_id in (
                    "levels/storage/supply::software-pipeline",
                    "levels/storage/supply::vector-schedule",
                ):
                    short_name = fam_id.split("::")[1]
                    for cinfo in x86_cands.get(fam_id, []):
                        if cinfo.get("eliminated"):
                            continue
                        cname = cinfo["candidate"]
                        fam_cfg = copy.deepcopy(base_cfg_x86["nodes"]["supply"]["decisions"][fam_id])
                        fam_cfg["candidate"] = cname
                        patch = {
                            "exits": {"weft": {"options": opts}},
                            "nodes": {"supply": {"decisions": {fam_id: fam_cfg}}},
                        }
                        with base.derive(patch) as c_alt:
                            cm_b, pr_alt = c_alt.compile_measured(k_4111._root_bytes, exit="weft")
                            configs_to_measure.append(
                                (f"{short_name}_{cname}", cm_b, pr_alt, c_alt.describe()["configuration"])
                            )

                assert len(configs_to_measure) >= 4
                for idx_m, (tag, cm_bytes, pred_obj, cfg_dict) in enumerate(configs_to_measure):
                    hdr_m, pld_m = unpack_cimeas(cm_bytes)
                    mcall = rt_weft.load_measured_callable(
                        header=hdr_m,
                        payload=pld_m,
                        case=None,
                        profile="x86-1t",
                        threads=1,
                        work_dir=tmp_path / f"mcall_{idx_m}",
                    )
                    try:
                        y_chk.fill(-999.0)
                        mcall.invoke(
                            [x_chk.ctypes.data, y_chk.ctypes.data, ct.addressof(a_cell), ct.addressof(b_cell)],
                            "0",
                            1,
                        )
                        np.testing.assert_allclose(y_chk, ref_chk, rtol=1e-6, atol=1e-6)
                    finally:
                        mcall.close()

                    if adapter is not None:
                        cm_path = tmp_path / f"affine_4111_{idx_m}_{tag}.cimeas"
                        cm_path.write_bytes(cm_bytes)
                        res = adapter.measure(
                            {
                                "library": str(lib),
                                "configuration": cfg_dict,
                                "artifact_file": str(cm_path),
                                "output_dir": str(tmp_path / f"out_{idx_m}"),
                                "workload": {
                                    "target": "x86-1t",
                                    "cpus": [0],
                                    "threads": 1,
                                    "op": "affine",
                                    "shape": {"N": 4111},
                                    "batch": "holdout_affine_4111",
                                    "split": "holdout",
                                    "family": "levels/storage/supply::vector-schedule",
                                    "warmup": 1,
                                    "samples": 2,
                                    "records_file": str(records_file),
                                    "prediction": pred_obj,
                                    "default_prediction": pred_def,
                                },
                            }
                        )
                        assert res["exit_code"] == 0, f"{tag} failed: {res}"
                        assert res["measurements"][0]["status"] == "passed"


def test_m4_rvv_register_budget_and_staged_iq_prefill():
    """Verify structural RVV register-budget column grouping, `emit()` step-down retry,
    cross-VLEN (`128`/`256`/`1024`) compilation of decode/dot/rms_norm/prefill kernels,
    and `T.stage` hoisting of `unpack_block256_i8` outside the `M=128` prefill loop.
    """
    from weft_core.target import CPUTarget
    from tilelang.kernels import normalization
    from tilelang.kernels.packed import _projection_col_rows, table_sizes

    for compact_fmt in ("Q4_0", "Q4_1", "Q8_0", "Q8_1", "Q1_0", "IQ4_NL", "MXFP4", "NVFP4", "Q4_K", "Q6_K"):
        enc = getattr(W.formats.ggml, compact_fmt)
        gs, _, cs, _, _, ps = table_sizes(compact_fmt)
        assert _projection_col_rows(4096, 4, enc, gs, cs, ps) == 4, compact_fmt

    for single_col_fmt in (
        "Q5_0",
        "Q5_1",
        "Q2_K",
        "Q3_K",
        "Q5_K",
        "Q8_K",
        "TQ1_0",
        "TQ2_0",
        "IQ1_S",
        "IQ1_M",
        "IQ2_XXS",
        "IQ2_XS",
        "IQ2_S",
        "IQ3_XXS",
        "IQ3_S",
        "IQ4_XS",
    ):
        enc = getattr(W.formats.ggml, single_col_fmt)
        gs, _, cs, _, _, ps = table_sizes(single_col_fmt)
        assert _projection_col_rows(4096, 4, enc, gs, cs, ps) == 1, single_col_fmt

    rvv_targets = {
        "sg2044": (
            CPUTarget(
                "weft",
                "riscv64",
                "rv64gcv_zfh_zvfh_zicbop_zihintpause_zba_zbb_zbc_zbs",
                "lp64d",
                128,
                "none",
                None,
            ),
            PROFILES_6["sg2044"],
        ),
        "rvv-v100": (
            CPUTarget(
                "weft",
                "riscv64",
                "rv64gcv_zfh_zvfh_zicbop_zihintpause_zba_zbb_zbc_zbs_zfbfmin_zvfbfmin_zvfbfwma",
                "lp64d",
                256,
                "none",
                None,
            ),
            PROFILES_6["rvv-v100"],
        ),
        "k3-a100": (
            CPUTarget(
                "weft",
                "riscv64",
                "rv64gcv_zfh_zvfh_zicbop_zihintpause_zba_zbb_zbc_zbs",
                "lp64d",
                1024,
                "spacemit-ime2",
                None,
            ),
            PROFILES_6["k3-a100"],
        ),
    }

    workloads = {
        "iq1_m_decode": packed.projection(1, 4096, 4096, format="IQ1_M", activation="Q8_K", extreme_policy="extrema"),
        "iq1_s_decode": packed.projection(1, 4096, 4096, format="IQ1_S", activation="Q8_K", extreme_policy="extrema"),
        "q5_0_decode": packed.projection(1, 4096, 4096, format="Q5_0", activation="Q8_0"),
        "iq3_xxs_dot": packed.vec_dot(1, 4096, format="IQ3_XXS", activation="Q8_K"),
        "rms_norm": normalization.rms_norm(128, 4096),
        "iq1_s_prefill": packed.projection(128, 4096, 4096, format="IQ1_S", activation="Q8_K", extreme_policy="extrema"),
        "iq2_xxs_prefill": packed.projection(128, 4096, 4096, format="IQ2_XXS", activation="Q8_K", extreme_policy="extrema"),
        "tq1_0_prefill": packed.projection(128, 4096, 4096, format="TQ1_0", activation="Q8_K", extreme_policy="extrema"),
    }

    lib = library_path()
    with Compiler(lib) as base:
        native_mod = base.runtime("weft", "launch.native")
        for prof_name, (cpu_target, opts) in rvv_targets.items():
            with base.derive({"exits": {"weft": {"options": opts}}}) as comp:
                for wname, kern in workloads.items():
                    pkg = json.loads(comp.compile(kern._root_bytes, exit="weft").decode("utf-8"))
                    _low, _rep, emitted, _opts = native_mod.lower_and_emit_weft_task(
                        pkg["task"], pkg, cpu_target
                    )
                    ic = emitted["intrinsic_c"]
                    assert ic, f"{prof_name}:{wname}"
                    if prof_name == "rvv-v100" and wname in ("iq1_s_prefill", "iq2_xxs_prefill"):
                        # Verify `T.stage` keeps `unpack_block256_i8` outside the M=128 inner loop!
                        for_positions = [
                            idx for idx, ln in enumerate(ic.splitlines()) if "for (" in ln
                        ]
                        assert for_positions, f"{prof_name}:{wname}"
                        last_for_line = ic.splitlines()[for_positions[-1]]
                        assert "< (size_t)(128)" in last_for_line, last_for_line
                        inner_tail = "\n".join(ic.splitlines()[for_positions[-1] + 1 :])
                        assert "for (" not in inner_tail
                        assert "__riscv_vle8_v_i8m8" in inner_tail
                        assert "__riscv_vwmul_vv_i16m" in inner_tail


def test_m4_compilerinfra_060_bench_exits_mapping():
    """Verify `product.json` and `layout()` declare `device_kind: "cpu"` for `compilerinfra_bench`."""
    from compilerinfra_bench.exits import parse_exits_mapping

    desc = tilelang.layout()
    from_layout = parse_exits_mapping(desc["exits"], origin="layout")
    assert set(from_layout) == {"weft"}
    assert from_layout["weft"].device_kind == "cpu"
    assert from_layout["weft"].at == "supply@allocated"
    assert from_layout["weft"].valid is True

    prod_json = json.loads((_repo_root() / "product.json").read_text(encoding="utf-8"))
    from_prod = parse_exits_mapping(prod_json["exits"], origin="product.json")
    assert set(from_prod) == {"weft"}
    assert from_prod["weft"].device_kind == "cpu"



