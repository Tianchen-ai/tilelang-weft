"""Dense and mixed-precision matrix multiplication and batched projection kernels."""

from __future__ import annotations

import tilelang
from .. import language as T
from .activation import sigmoid


def _pick_chunks(tiles: int) -> int:
    for nc in (32, 16, 8, 4, 2, 1):
        if tiles % nc == 0:
            return nc
    return 1


@tilelang.jit(target="weft")
def matmul(
    M,
    N,
    K,
    block_m=2,
    block_n=4,
    block_k=8,
    dtype="float32",
    acc_dtype="float32",
    engine="auto",
    pipeline_depth=0,
    cpu_num_threads=0,
    transpose_weight=False,
    output_dtype=None,
    operand_dtype=None,
):
    output_dtype = acc_dtype if output_dtype is None else output_dtype
    operand_dtype = dtype if operand_dtype is None else operand_dtype

    @T.prim_func
    def main(
        A: T.Tensor((M, K), dtype),
        B: T.Tensor((N, K) if transpose_weight else (K, N), dtype),
        C: T.Tensor((M, N), output_dtype),
    ):
        with T.Kernel(T.ceildiv(M, block_m), T.ceildiv(N, block_n), cpu_num_threads=cpu_num_threads) as (row, column):
            accumulator = T.alloc_local((block_m, block_n), acc_dtype)
            T.fill(accumulator, 0)
            for k in T.Pipelined(T.ceildiv(K, block_k), num_stages=pipeline_depth):
                left = T.alloc_local((block_m, block_k), operand_dtype)
                right = T.alloc_local((block_n, block_k) if transpose_weight else (block_k, block_n), operand_dtype)
                T.copy(A[row * block_m, k * block_k], left)
                if transpose_weight:
                    T.copy(B[column * block_n, k * block_k], right)
                else:
                    T.copy(B[k * block_k, column * block_n], right)
                T.gemm(left, right, accumulator, transpose_B=transpose_weight, engine=engine)
            T.copy(accumulator, C[row * block_m, column * block_n])

    return main


@tilelang.jit(target="weft")
def blocked_matmul(M, N, K, tile_m=64, tile_n=16, rows=2, columns=2, engine="auto", dynamic_k=False, cpu_num_threads=0):
    assert min(M, N, K, tile_m, tile_n, rows, columns) > 0
    depth = T.dynamic("K") if dynamic_k else K
    parallel_cols = (not dynamic_k) and (N % tile_n == 0)
    num_chunks = _pick_chunks(N // tile_n) if parallel_cols else 1
    chunk_n = N // num_chunks if parallel_cols else N
    eff_threads = cpu_num_threads if parallel_cols else 1

    @T.prim_func
    def main(X: T.Tensor((M, depth), "float32"), W: T.Tensor((N, depth), "float32"), Y: T.Tensor((M, N), "float32")):
        T.func_attr({"tir.noalias": True})
        inputs = T.view(X, shape=(M, depth), axes=("m", "k"), abi=True)
        weights = T.view(W, shape=(N, depth), axes=("n", "k"), abi=True)
        output = T.view(Y, shape=(M, N), axes=("m", "n"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=eff_threads) as pid:
            if parallel_cols and num_chunks > 1:
                for chunk_iv in T.serial(num_chunks):
                    if chunk_iv == pid:
                        weights_tile = weights[chunk_iv * chunk_n : (chunk_iv + 1) * chunk_n, :]
                        output_tile = output[:, chunk_iv * chunk_n : (chunk_iv + 1) * chunk_n]
                        with T.level.tiles(chunk_n, extent=tile_n, axis="n") as column_tile:
                            with T.level.tiles(M, extent=tile_m, axis="m") as row_tile:
                                with T.level.cols(column_tile, group=columns) as column:
                                    with T.level.rows(row_tile, group=rows) as row:
                                        left = T.load(inputs[row, :])
                                        right = T.load(weights_tile[column, :])
                                        result = T.alloc_local((rows, columns), "float32")
                                        T.gemm(left, right, result, transpose_B=True, clear_accum=True, engine=engine)
                                        T.copy(result, output_tile[row, column])
            else:
                with T.level.tiles(N, extent=tile_n, axis="n") as column_tile:
                    with T.level.tiles(M, extent=tile_m, axis="m") as row_tile:
                        with T.level.cols(column_tile, group=columns) as column:
                            with T.level.rows(row_tile, group=rows) as row:
                                left = T.load(inputs[row, :])
                                right = T.load(weights[column, :])
                                result = T.alloc_local((rows, columns), "float32")
                                if dynamic_k:
                                    T.reduce_dot(left, right, result, over="k", engine=engine)
                                else:
                                    T.gemm(left, right, result, transpose_B=True, clear_accum=True, engine=engine)
                                T.copy(result, output[row, column])

    return main


@tilelang.jit(target="weft")
def full_reduction(M, N, K, dtype="bfloat16", acc_dtype="float32", rows=None, columns=None, engine="auto", cpu_num_threads=0):
    rows = next(r for r in (4, 2, 1) if M % r == 0) if rows is None else (rows if M % rows == 0 else 1)
    columns = next(c for c in (16, 8, 4, 2, 1) if N % c == 0) if columns is None else (columns if N % columns == 0 else 1)
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(X: T.Tensor((M, K), dtype), W: T.Tensor((N, K), dtype), Y: T.Tensor((M, N), acc_dtype)):
        T.func_attr({"tir.noalias": True})
        xv = T.view(X, shape=(M, K), axes=("m", "k"), abi=True)
        wv = T.view(W, shape=(N, K), axes=("n", "k"), abi=True)
        yv = T.view(Y, shape=(M, N), axes=("m", "n"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    x_sub = xv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else xv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        activation = T.load(x_sub[row, :])
                        with T.level.cols(N, group=columns) as col:
                            weights = T.load(wv[col, :])
                            result = T.alloc_local((rows, columns), acc_dtype)
                            T.reduce_dot(activation, weights, result, over="k", acc_dtype=acc_dtype, engine=engine)
                            T.copy(result, y_sub[row, col])

    return main


@tilelang.jit(target="weft")
def projection(Batch, M, N, K, block_m=4, block_n=16, block_k=32, transpose_weight=True, bias=True, activation="none", engine="auto", cpu_num_threads=0):
    assert activation in ("none", "silu")

    @T.prim_func
    def main(
        X: T.Tensor((Batch, M, K), "float32"),
        Weight: T.Tensor((Batch, N, K) if transpose_weight else (Batch, K, N), "float32"),
        Bias: T.Tensor((N,), "float32"),
        Y: T.Tensor((Batch, M, N), "float32"),
    ):
        with T.Kernel(Batch, T.ceildiv(M, block_m), T.ceildiv(N, block_n), cpu_num_threads=cpu_num_threads) as (batch, row, column):
            accumulator = T.alloc_local((block_m, block_n), "float32")
            T.fill(accumulator, 0)
            for chunk in T.serial(T.ceildiv(K, block_k)):
                left = T.alloc_local((block_m, block_k), "float32")
                right = T.alloc_local((block_k, block_n), "float32")
                for m, k in T.Parallel(block_m, block_k):
                    left[m, k] = X[batch, row * block_m + m, chunk * block_k + k]
                for k, n in T.Parallel(block_k, block_n):
                    if transpose_weight:
                        right[k, n] = Weight[batch, column * block_n + n, chunk * block_k + k]
                    else:
                        right[k, n] = Weight[batch, chunk * block_k + k, column * block_n + n]
                T.gemm(left, right, accumulator, engine=engine)
            for m, n in T.Parallel(block_m, block_n):
                value = accumulator[m, n]
                if bias:
                    value += Bias[column * block_n + n]
                if activation == "silu":
                    value = value * sigmoid(value)
                Y[batch, row * block_m + m, column * block_n + n] = value

    return main
