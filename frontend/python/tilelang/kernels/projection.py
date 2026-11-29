"""Half-precision and mixed F16/F32 linear projection kernels."""

import tilelang
from tilelang import language as T


def _pick_chunks(tiles: int) -> int:
    for nc in (32, 16, 8, 4, 2, 1):
        if tiles % nc == 0:
            return nc
    return 1


@T.macro
def prepare_half_row(source, half, row_id, K, chunk):
    with T.level.blocks(K, extent=chunk) as part:
        value = T.load(source[row_id, part])
        converted = T.alloc_local((chunk,), "float16")
        for k in T.Parallel(chunk):
            converted[k] = T.cast(value[k], "float16")
        T.copy(converted, half[row_id, part])


@T.macro
def project_chunk(w_sub, activation, o_sub, M, chunk_cols, K, rows, block_k, batch_rows):
    with T.level.rows(M, group=batch_rows) as row:
        if block_k is None:
            value = T.stage(T.load(activation[row, :]))
            with T.level.cols(chunk_cols, group=rows) as col:
                weight = T.load(w_sub[col, :])
                result = T.alloc_local((batch_rows, rows), "float32")
                T.gemm(value, weight, result, transpose_B=True, clear_accum=True, engine="vector")
                T.copy(result, o_sub[row, col])
        else:
            with T.level.cols(chunk_cols, group=rows) as col:
                total = T.state((batch_rows, rows), "float32", init=0)
                with T.level.blocks(K, extent=block_k) as part:
                    value = T.stage(T.load(activation[row, part]))
                    weight = T.load(w_sub[col, part])
                    T.gemm(value, weight, total, transpose_B=True, engine="vector")
                T.copy(total, o_sub[row, col])


@tilelang.jit(target="weft")
def f16_projection(M, N, K, rows=4, block_k=None, batch_rows=1, cpu_num_threads=0):
    rows = rows if N % rows == 0 else 1
    batch_rows = next(b for b in (batch_rows, 8, 4, 2, 1) if b > 0 and M % b == 0) if M > 1 and batch_rows == 1 else (batch_rows if M % batch_rows == 0 else 1)
    half_chunk = next(c for c in (128, 64, 32, 16, 8, 4, 1) if K % c == 0)
    num_chunks = _pick_chunks(N // rows)
    chunk_cols = N // num_chunks

    @T.prim_func
    def main(
        Weights: T.Tensor((N, K), "float16"),
        Activation: T.Tensor((M, K), "float32"),
        Half: T.Tensor((M, K), "float16"),
        Output: T.Tensor((M, N), "float32"),
    ):
        T.func_attr(
            {
                "weft.alias_groups": {"Weights": "input", "Activation": "input", "Half": "workspace", "Output": "output"},
                "tl.barrier_split": M,
            }
        )
        weights = T.view(Weights, shape=(N, K), axes=("n", "k"), abi=True)
        source = T.view(Activation, shape=(M, K), axes=("m", "k"), abi=True)
        half = T.view(Half, shape=(M, K), axes=("m", "k"), abi=True)
        output = T.view(Output, shape=(M, N), axes=("m", "n"), abi=True)
        with T.Kernel(M + num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            if pid < M:
                prepare_half_row(source, half, pid, K, half_chunk)
            else:
                target_chunk = pid - M
                for chunk_iv in T.serial(num_chunks):
                    if chunk_iv == target_chunk:
                        w_sub = weights[chunk_iv * chunk_cols : (chunk_iv + 1) * chunk_cols, :] if num_chunks > 1 else weights
                        o_sub = output[:, chunk_iv * chunk_cols : (chunk_iv + 1) * chunk_cols] if num_chunks > 1 else output
                        project_chunk(w_sub, half, o_sub, M, chunk_cols, K, rows, block_k, batch_rows)

    return main


@tilelang.jit(target="weft")
def f16_f32_projection(M, N, K, rows=4, block_k=None, batch_rows=1, cpu_num_threads=0):
    rows = rows if N % rows == 0 else 1
    batch_rows = next(b for b in (batch_rows, 8, 4, 2, 1) if b > 0 and M % b == 0) if M > 1 and batch_rows == 1 else (batch_rows if M % batch_rows == 0 else 1)
    num_chunks = _pick_chunks(N // rows)
    chunk_cols = N // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((N, K), "float16"), Activation: T.Tensor((M, K), "float32"), Output: T.Tensor((M, N), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Activation": "input", "Output": "output"}})
        weights = T.view(Weights, shape=(N, K), axes=("n", "k"), abi=True)
        source = T.view(Activation, shape=(M, K), axes=("m", "k"), abi=True)
        output = T.view(Output, shape=(M, N), axes=("m", "n"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = weights[chunk_iv * chunk_cols : (chunk_iv + 1) * chunk_cols, :] if num_chunks > 1 else weights
                    o_sub = output[:, chunk_iv * chunk_cols : (chunk_iv + 1) * chunk_cols] if num_chunks > 1 else output
                    project_chunk(w_sub, source, o_sub, M, chunk_cols, K, rows, block_k, batch_rows)

    return main
