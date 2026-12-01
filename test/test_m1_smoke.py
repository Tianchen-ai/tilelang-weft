"""Milestone M1 end-to-end smoke tests for TileLang-Weft 2.0 (`compilerinfra 0.6.0` + `weft-core 0.2.0`).

Covers:
1. Product inspection (`tilelang.layout`, `tilelang.doctor`) & surface imports.
2. Pointwise / fused activations (`relu` + `swiglu` with `@T.macro`, `1T` & multi-thread).
3. Rowwise reductions (`softmax` + `rms_norm`, including non-multiple row lengths, `1T` & multi-thread).
4. Tiled dense contractions (`gemm_f32` with `T.Pipelined`, aligned & non-multiple tail shapes, `transpose_B`, `1T` & multi-thread).
5. Standalone `kernel.export_native(dir)` + `weft_core.artifact.NativeArtifact.load(dir)` execution.
"""

from __future__ import annotations

import os
from pathlib import Path
import numpy as np
import pytest

import tilelang
import tilelang.language as T
from tilelang.weft import bind_cpus


def _available_homogeneous_scope() -> list[int]:
    avail = sorted(os.sched_getaffinity(0))
    # Respect up to 8 homogeneous cores (e.g. [0..7] on v100/sg2044/k3-x100 or x86).
    return avail[: min(len(avail), 8)]


def _mt_workers() -> int:
    scope = _available_homogeneous_scope()
    if len(scope) >= 8:
        return 8
    if len(scope) >= 4:
        return 4
    return max(1, len(scope))


# ---------------------------------------------------------------------------
# 0. Product Surface & Readiness Smoke
# ---------------------------------------------------------------------------
def test_product_layout_and_doctor():
    assert tilelang.__version__ == "2.0.0"
    assert tilelang.weft.target() == "weft"

    desc = tilelang.layout()
    assert desc["product"]["name"] == "tilelang_weft"
    assert desc["product"].get("release_version", desc["product"]["version"]) == "2.0.0"
    assert desc["product"]["version"].startswith("2.0.0")
    assert [lv["name"] for lv in desc["levels"]] == ["algorithm", "execution", "storage"]
    assert "weft" in desc["exits"]
    assert desc["exits"]["weft"]["device_kind"] == "cpu"

    doc = tilelang.doctor()
    assert doc["exits"]["weft"]["valid"] is True
    assert doc["probes"]["weft"] == {}


# ---------------------------------------------------------------------------
# 1. Pointwise & Fused Activation (`relu` + `swiglu`)
# ---------------------------------------------------------------------------
@tilelang.jit(out_idx=[-1], target="weft")
def relu_kernel(block: int = 128):
    N = T.dynamic("N")

    @T.prim_func
    def main(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.Kernel(T.ceildiv(N, block)) as pid:
            for lane in T.Parallel(block):
                idx = pid * block + lane
                if idx < N:
                    Y[idx] = T.relu(X[idx])

    return main


@T.macro
def stable_sigmoid(val):
    e = T.exp(-T.abs(val))
    return T.if_then_else(val >= 0.0, 1.0 / (1.0 + e), e / (1.0 + e))


@tilelang.jit(out_idx=[-1], target="weft")
def swiglu_kernel(block: int = 128):
    N = T.dynamic("N")

    @T.prim_func
    def main(
        Gate: T.Tensor((N,), "float32"),
        Up: T.Tensor((N,), "float32"),
        Y: T.Tensor((N,), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, block)) as pid:
            for lane in T.Parallel(block):
                idx = pid * block + lane
                if idx < N:
                    g = Gate[idx]
                    Y[idx] = (g * stable_sigmoid(g)) * Up[idx]

    return main


@pytest.mark.parametrize("n", [256, 1539])
@pytest.mark.parametrize("mode", ["1T", "MT"])
def test_pointwise_relu_and_swiglu(n: int, mode: str):
    rng = np.random.default_rng(42 + n)
    x = rng.uniform(-5.0, 5.0, size=(n,)).astype(np.float32)
    gate = rng.uniform(-4.0, 4.0, size=(n,)).astype(np.float32)
    up = rng.uniform(-2.0, 2.0, size=(n,)).astype(np.float32)

    scope = _available_homogeneous_scope()
    pin = [scope[0]] if mode == "1T" else scope[: _mt_workers()]

    with bind_cpus(pin):
        k_relu = relu_kernel(128)
        y_relu = k_relu(x, threads=len(pin))
        ref_relu = np.maximum(x, np.float32(0.0))
        np.testing.assert_allclose(y_relu, ref_relu, rtol=1e-6, atol=1e-6)

        k_swiglu = swiglu_kernel(128)
        y_swiglu = k_swiglu(gate, up, threads=len(pin))
        ref_sig = 1.0 / (1.0 + np.exp(-gate.astype(np.float64)))
        ref_swiglu = ((gate.astype(np.float64) * ref_sig) * up.astype(np.float64)).astype(np.float32)
        np.testing.assert_allclose(y_swiglu, ref_swiglu, rtol=1e-5, atol=1e-5)


def test_torch_tensor_interop():
    torch = pytest.importorskip("torch")
    x = torch.linspace(-3.0, 3.0, 517, dtype=torch.float32)
    scope = _available_homogeneous_scope()
    with bind_cpus([scope[0]]):
        y = relu_kernel(128)(x, threads=1)
    assert isinstance(y, torch.Tensor)
    assert y.shape == x.shape
    torch.testing.assert_close(y, torch.relu(x), rtol=1e-6, atol=1e-6)


# ---------------------------------------------------------------------------
# 2. Rowwise Reduction (`softmax` + `rms_norm`)
# ---------------------------------------------------------------------------
@tilelang.jit(out_idx=[-1], target="weft")
def softmax_kernel(block: int = 128):
    M = T.dynamic("M")
    N = T.dynamic("N")

    @T.prim_func
    def main(X: T.Tensor((M, N), "float32"), Y: T.Tensor((M, N), "float32")):
        with T.Kernel(M) as row:
            row_max = T.alloc_var("float32", init=-3.40282347e38)
            for ko in T.serial(T.ceildiv(N, block)):
                x_blk = T.load(X[row, ko * block : (ko + 1) * block])
                blk_max = T.alloc_var("float32", init=-3.40282347e38)
                T.reduce_max(x_blk, blk_max, dim=0)
                row_max = T.max(row_max, blk_max)

            row_sum = T.alloc_var("float32", init=0.0)
            for ko in T.serial(T.ceildiv(N, block)):
                x_blk = T.load(X[row, ko * block : (ko + 1) * block])
                e_blk = T.alloc_local((block,), "float32")
                for j in T.Parallel(block):
                    e_blk[j] = T.exp(x_blk[j] - row_max)
                blk_sum = T.alloc_var("float32", init=0.0)
                T.reduce_sum(e_blk, blk_sum, dim=0)
                row_sum += blk_sum

            for ko in T.serial(T.ceildiv(N, block)):
                x_blk = T.load(X[row, ko * block : (ko + 1) * block])
                out_blk = T.alloc_local((block,), "float32")
                for j in T.Parallel(block):
                    out_blk[j] = T.exp(x_blk[j] - row_max) / row_sum
                T.copy(out_blk, Y[row, ko * block : (ko + 1) * block])

    return main


@tilelang.jit(out_idx=[2], target="weft")
def rms_norm_kernel(block: int = 128):
    M = T.dynamic("M")
    N = T.dynamic("N")

    @T.prim_func
    def main(
        X: T.Tensor((M, N), "float32"),
        Weight: T.Tensor((N,), "float32"),
        Y: T.Tensor((M, N), "float32"),
        eps: T.float32,
    ):
        with T.Kernel(M) as row:
            sq_total = T.alloc_var("float32", init=0.0)
            for ko in T.serial(T.ceildiv(N, block)):
                x_blk = T.load(X[row, ko * block : (ko + 1) * block])
                sq_blk = T.alloc_local((block,), "float32")
                for j in T.Parallel(block):
                    sq_blk[j] = x_blk[j] * x_blk[j]
                blk_sum = T.alloc_var("float32", init=0.0)
                T.reduce_sum(sq_blk, blk_sum, dim=0)
                sq_total += blk_sum

            inv_rms = T.alloc_var("float32", init=T.rsqrt(sq_total / T.cast(N, "float32") + eps))
            for ko in T.serial(T.ceildiv(N, block)):
                x_blk = T.load(X[row, ko * block : (ko + 1) * block])
                w_blk = T.load(Weight[ko * block : (ko + 1) * block])
                out_blk = T.alloc_local((block,), "float32")
                for j in T.Parallel(block):
                    out_blk[j] = (x_blk[j] * inv_rms) * w_blk[j]
                T.copy(out_blk, Y[row, ko * block : (ko + 1) * block])

    return main


@pytest.mark.parametrize("shape", [(16, 256), (19, 300)])
@pytest.mark.parametrize("mode", ["1T", "MT"])
def test_rowwise_softmax_and_rms_norm(shape: tuple[int, int], mode: str):
    m, n = shape
    rng = np.random.default_rng(100 + m * n)
    # Include all-negative rows to verify tail masking in max & exp reductions!
    x = rng.uniform(-9.0, -1.5, size=(m, n)).astype(np.float32)
    w = rng.uniform(0.5, 1.5, size=(n,)).astype(np.float32)
    eps = 1e-5

    scope = _available_homogeneous_scope()
    pin = [scope[0]] if mode == "1T" else scope[: _mt_workers()]

    with bind_cpus(pin):
        y_sm = softmax_kernel(128)(x, threads=len(pin))
        x64 = x.astype(np.float64)
        ex = np.exp(x64 - x64.max(axis=1, keepdims=True))
        ref_sm = (ex / ex.sum(axis=1, keepdims=True)).astype(np.float32)
        np.testing.assert_allclose(y_sm, ref_sm, rtol=1e-5, atol=1e-5)

        y_rn = rms_norm_kernel(128)(x, w, eps, threads=len(pin))
        rms = np.sqrt(np.mean(x64 * x64, axis=1, keepdims=True) + eps)
        ref_rn = ((x64 / rms) * w.astype(np.float64)).astype(np.float32)
        np.testing.assert_allclose(y_rn, ref_rn, rtol=1e-5, atol=1e-5)


# ---------------------------------------------------------------------------
# 3. Tiled Dense Contraction (`gemm_f32` + `export_native`)
# ---------------------------------------------------------------------------
@tilelang.jit(out_idx=[-1], target="weft")
def gemm_f32_kernel(
    block_M: int = 32,
    block_N: int = 32,
    block_K: int = 32,
    transpose_B: bool = False,
):
    M = T.dynamic("M")
    N = T.dynamic("N")
    K = T.dynamic("K")
    b_shape = (N, K) if transpose_B else (K, N)

    @T.prim_func
    def main(
        A: T.Tensor((M, K), "float32"),
        B: T.Tensor(b_shape, "float32"),
        C: T.Tensor((M, N), "float32"),
    ):
        with T.Kernel(T.ceildiv(N, block_N), T.ceildiv(M, block_M)) as (bx, by):
            A_s = T.alloc_shared((block_M, block_K), "float32")
            B_s = T.alloc_shared(
                (block_N, block_K) if transpose_B else (block_K, block_N),
                "float32",
            )
            C_loc = T.alloc_fragment((block_M, block_N), "float32")
            T.clear(C_loc)
            for ko in T.Pipelined(T.ceildiv(K, block_K), num_stages=2):
                T.copy(A[by * block_M : (by + 1) * block_M, ko * block_K : (ko + 1) * block_K], A_s)
                if transpose_B:
                    T.copy(B[bx * block_N : (bx + 1) * block_N, ko * block_K : (ko + 1) * block_K], B_s)
                else:
                    T.copy(B[ko * block_K : (ko + 1) * block_K, bx * block_N : (bx + 1) * block_N], B_s)
                T.gemm(A_s, B_s, C_loc, transpose_B=transpose_B)
            T.copy(C_loc, C[by * block_M : (by + 1) * block_M, bx * block_N : (bx + 1) * block_N])

    return main


@pytest.mark.parametrize("mnk", [(64, 64, 64), (37, 53, 71)])
@pytest.mark.parametrize("trans_b", [False, True])
@pytest.mark.parametrize("mode", ["1T", "MT"])
def test_tiled_gemm_f32(mnk: tuple[int, int, int], trans_b: bool, mode: str):
    m, n, k = mnk
    rng = np.random.default_rng(777 + m + n + k + int(trans_b))
    a = rng.standard_normal(size=(m, k)).astype(np.float32)
    b = rng.standard_normal(size=(n, k) if trans_b else (k, n)).astype(np.float32)
    ref = (a.astype(np.float64) @ (b.T if trans_b else b).astype(np.float64)).astype(np.float32)

    scope = _available_homogeneous_scope()
    pin = [scope[0]] if mode == "1T" else scope[: _mt_workers()]

    with bind_cpus(pin):
        kern = gemm_f32_kernel(32, 32, 32, transpose_B=trans_b)
        c = kern(a, b, threads=len(pin))
        np.testing.assert_allclose(c, ref, rtol=1e-4, atol=1e-4)


def test_export_native_artifact(tmp_path: Path):
    from weft_core.artifact import NativeArtifact

    scope = _available_homogeneous_scope()
    with bind_cpus([scope[0]]):
        kern = gemm_f32_kernel(32, 32, 32, transpose_B=False)
        export_dir = tmp_path / "gemm_native"
        out_path = kern.export_native(export_dir)
        assert out_path == export_dir
        assert (export_dir / "manifest.json").is_file()
        assert (export_dir / "kernel.so").is_file()
        assert (export_dir / "kernel.h").is_file()
        assert (export_dir / "kernel.native.json").is_file()

        loaded = NativeArtifact.load(export_dir)
        rng = np.random.default_rng(999)
        a = rng.standard_normal(size=(37, 71)).astype(np.float32)
        b = rng.standard_normal(size=(71, 53)).astype(np.float32)
        c = np.zeros((37, 53), dtype=np.float32)
        grid = ((53 + 31) // 32, (37 + 31) // 32, 1)
        # Pointer-backed dynamic-shape NativeArtifact takes (A, B, C, M, K, N)
        loaded.launch(grid, (a, b, c, 37, 71, 53))
        ref = (a.astype(np.float64) @ b.astype(np.float64)).astype(np.float32)
        np.testing.assert_allclose(c, ref, rtol=1e-4, atol=1e-4)
