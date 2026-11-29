"""Milestone M3 verification suite:
- All 6 orthogonal `DecisionFamily`s + unitful `CostModel`s + 2 exit `local_estimator`s
- All 6 embedded `version: "2.0.0"` hardware calibrations (`0` missing facts, `0` unit mismatches)
- `inspect readiness` (`custom_print_rules_count == 0`, `legacy_string_contracts_count == 0`, `11` `TypedContract`s)
- `inspect parity` (`6/6` capabilities & `6/6` `DecisionFamily`s configured)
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
from compilerinfra.performance import (
    accuracy,
    check_protocol,
    measurement_rows,
    timed_receipt,
)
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


def _run_ci_dev(*cli_args: str) -> dict[str, Any]:
    lib = library_path()
    root = _repo_root()
    ci_dev = Path(sys.prefix) / "bin" / "compilerinfra-dev"
    if not ci_dev.is_file():
        ci_dev = Path(sys.executable).parent / "compilerinfra-dev"
    with tempfile.TemporaryDirectory() as out_dir:
        cmd = [
            str(ci_dev),
            "--library",
            str(lib),
            "--workspace",
            str(root),
            "--output-dir",
            out_dir,
            *cli_args,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"compilerinfra-dev failed ({proc.returncode}): {proc.stderr}"
        return json.loads(proc.stdout)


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
    readiness = _run_ci_dev("inspect", "readiness", '{"exit": "weft"}')
    parity = _run_ci_dev("inspect", "parity", '{"exit": "weft"}')
    doctor_out = _run_ci_dev("doctor", "{}")

    assert doctor_out == {"weft": {}}

    weft_ready = readiness["exits"]["weft"]
    assert weft_ready["valid"] is True
    v05 = weft_ready["v05_coverage"]
    assert v05["custom_print_rules_count"] == 0
    assert v05["custom_print_rules"] == []
    assert v05["legacy_string_contracts_count"] == 0
    assert v05["legacy_string_contracts"] == []
    assert v05["typed_contracts_count"] == 11
    assert v05["parity_todo"] == []

    cal = weft_ready["calibration"]
    assert cal["version"] == "2.0.0"
    assert cal["fact_count"] >= 32
    for prof_name in PROFILES_6:
        assert prof_name in cal["available_profiles"]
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

    assert parity["summary_by_exit"]["weft"]["implemented"] == 6
    assert parity["summary_by_exit"]["weft"]["configured"] == 6
    assert parity["summary_by_exit"]["weft"]["todo"] == 0
    align = parity["sibling_groups"]["supply"]["alignment"]["weft"]
    assert set(align["families_configured"]) == EXPECTED_6_FAMILIES
    assert set(align["implementation_operations"]) == {
        "tl_weft.task_contract",
        "tl_weft.task_dot",
    }
    assert set(align["local_estimators"]) == {
        "exits/weft::ukernel-throughput",
        "exits/weft::vector-schedule-cost",
    }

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
    readiness = _run_ci_dev("inspect", "readiness", '{"exit": "weft"}')
    sem = readiness["exits"]["weft"]["semantics"]
    assert sem["missing_reference"] == []
    assert sem["unmapped"] == []
    assert sem["missing_reason"] == []
    refs = {r["id"]: r for r in sem["references"]}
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


def test_m3_family3_contraction_engine_isa_gates_narrow_acc_and_ime2_nibble_split():
    fam_ce = "levels/execution/cpu::contraction-engine"
    k_bf16 = linear.full_reduction(64, 256, 256, dtype="bfloat16", acc_dtype="float32")
    k_s8_gemm = linear.full_reduction(16, 32, 32, dtype="int8", acc_dtype="int32")
    k_q4k = packed.projection(1, 256, 256, format="Q4_K", activation="Q8_K")
    k_q80 = packed.projection(1, 256, 256, format="Q8_0", activation="Q8_0")

    # Bounded [-8, 7] weight contraction on k3-a100 triggering C++ IME2 4-bit nibble split!
    @tilelang.jit(target="weft")
    def k_ime2_i4_synth():
        @T.prim_func
        def main(
            A: T.Tensor((16, 32), "int8"),
            B: T.Tensor((32, 32), "uint8"),
            C: T.Tensor((16, 32), "int32"),
        ):
            T.func_attr({"tir.noalias": True})
            av = T.view(A, shape=(16, 32), axes=("m", "k"), abi=True)
            bv = T.view(B, shape=(32, 32), axes=("n", "k"), abi=True)
            cv = T.view(C, shape=(16, 32), axes=("m", "n"), abi=True)
            with T.Kernel(1):
                act = T.load(av[0:16, 0:32])
                raw_w = T.load(bv[0:32, 0:32])
                w_nib = T.alloc_local((32, 32), "int8")
                acc = T.alloc_local((16, 32), "int32")
                T.fill(acc, 0)
                for n, k in T.Parallel(32, 32):
                    w_nib[n, k] = T.cast(raw_w[n, k] & 15, "int8") - 8
                T.gemm(act, w_nib, acc, transpose_B=True)
                T.copy(acc, cv[0:16, 0:32])

        return main

    ime2_kern = k_ime2_i4_synth()

    with Compiler(library_path()) as base:
        # 1. K1 [0..3] selects spacemit-ime1-i8; K1 [4..7] (ime1_cores_valid=False) eliminates it!
        with base.derive({"exits": {"weft": {"options": PROFILES_6["k1"]}}}) as ck1_valid:
            _, r_k1_ok = ck1_valid.compile(k_s8_gemm._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_k1_ok)[fam_ce] == "spacemit-ime1-i8"

        k1_high_cores = dict(PROFILES_6["k1"], **{"spacemit-ime1": False, "ime1_cores_valid": False})
        with base.derive({"exits": {"weft": {"options": k1_high_cores}}}) as ck1_bad:
            _, r_k1_no = ck1_bad.compile(k_s8_gemm._root_bytes, exit="weft", explain=True)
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
            _, r_x86_s8 = cx86.compile(k_s8_gemm._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_x86_s8)[fam_ce] == "x86-avx-vnni"

        # 5. k3-a100 selects spacemit-ime2-i4 and synthesizes nibble split + zero-point compensation in C++!
        with base.derive({"exits": {"weft": {"options": PROFILES_6["k3-a100"]}}}) as ca100:
            pkg_bytes, r_ime2 = ca100.compile(ime2_kern._root_bytes, exit="weft", explain=True)
            assert _selected_by_family(r_ime2)[fam_ce] == "spacemit-ime2-i4"
            pkg_doc = json.loads(pkg_bytes.decode("utf-8"))
            weftir = pkg_doc["task.weftir"]
            assert 'kind = "shr"' in weftir
            assert 'kind = "and"' in weftir
            assert "si4" in weftir and "ui4" in weftir
            assert weftir.count("outer_contract") >= 2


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
                    rec = timed_receipt(uuid4().hex, selection, samples_ms, execution=protocol_exec)
                    assert check_protocol(protocol, rec)["comparable"] is True
                    batch_receipts.append(rec)
                    doc["compilations"].append(
                        {
                            "batch": batch,
                            "family": family,
                            "prediction": pred_c,
                            "default_prediction": pred_def,
                        }
                    )

                doc["rows"].extend(
                    measurement_rows(batch, split, family, batch_receipts, protocol=protocol)
                )

        acc = accuracy(doc)
        assert acc["excluded"] == []
        assert acc["calibration"]["pairs"] >= 1
        assert acc["calibration"]["unknown_predictions"] == 0
        assert acc["holdout"]["pairs"] >= 1
        assert acc["holdout"]["unknown_predictions"] == 0

        # Also verify `compilerinfra-dev inspect readiness` consumes the v3 records file cleanly!
        rec_path = tmp_path / "m3_records.json"
        rec_path.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        ready_with_records = _run_ci_dev(
            "inspect",
            "readiness",
            json.dumps({"exit": "weft", "records": str(rec_path)}),
        )
        assert ready_with_records["exits"]["weft"]["model_accuracy"]["status"] == "measured"


def test_m3_live_bench_adapter_measure_integration():
    """When `tilelang_weft_bench` + `weft_bench` are present in PYTHONPATH, verify full C++ oracle measure()."""
    bench_root = _repo_root().parent / "tilelang-weft-bench-v2" / "src"
    wb_root = _repo_root().parents[1] / "repos" / "triton-weft-bench" / "src"
    for extra in (bench_root, wb_root):
        if extra.is_dir() and str(extra) not in sys.path:
            sys.path.insert(0, str(extra))

    adapter = pytest.importorskip("tilelang_weft_bench.compilerinfra_adapter")
    pytest.importorskip("weft_bench")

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
