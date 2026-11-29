"""Half-precision and mixed F16/F32 linear projection kernels."""

import tilelang
from tilelang import language as T


@T.macro
def prepare_half(source, half, M, K):
    for row in T.serial(M):
        with T.level.blocks(K, extent=128) as part:
            value = T.load(source[row, part])
            converted = T.alloc_local((128,), "float16")
            for k in T.Parallel(128):
                converted[k] = T.cast(value[k], "float16")
            T.copy(converted, half[row, part])


@T.macro
def project(weights, activation, output, M, N, K, rows, block_k=None, batch_rows=1):
    with T.level.rows(M, group=batch_rows) as row:
        if block_k is None:
            value = T.stage(T.load(activation[row, :]))
            with T.level.cols(N, group=rows) as col:
                weight = T.load(weights[col, :])
                result = T.alloc_local((batch_rows, rows), "float32")
                T.gemm(value, weight, result, transpose_B=True, clear_accum=True, engine="vector")
                T.copy(result, output[row, col])
        else:
            with T.level.cols(N, group=rows) as col:
                total = T.state((batch_rows, rows), "float32", init=0)
                with T.level.blocks(K, extent=block_k) as part:
                    value = T.stage(T.load(activation[row, part]))
                    weight = T.load(weights[col, part])
                    T.gemm(value, weight, total, transpose_B=True, engine="vector")
                T.copy(total, output[row, col])


@tilelang.jit(target="weft")
def f16_projection(M, N, K, rows=4, block_k=None, batch_rows=1):
    rows = rows if N % rows == 0 else 1

    @T.prim_func
    def main(
        Weights: T.Tensor((N, K), "float16"),
        Activation: T.Tensor((M, K), "float32"),
        Half: T.Tensor((M, K), "float16"),
        Output: T.Tensor((M, N), "float32"),
    ):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Activation": "input", "Half": "workspace", "Output": "output"}})
        weights = T.view(Weights, shape=(N, K), axes=("n", "k"), abi=True)
        source = T.view(Activation, shape=(M, K), axes=("m", "k"), abi=True)
        half = T.view(Half, shape=(M, K), axes=("m", "k"), abi=True)
        output = T.view(Output, shape=(M, N), axes=("m", "n"), abi=True)
        with T.Kernel(1, cpu_num_threads=1):
            prepare_half(source, half, M, K)
            project(weights, half, output, M, N, K, rows, block_k, batch_rows)

    return main


@tilelang.jit(target="weft")
def f16_f32_projection(M, N, K, rows=4, block_k=None, batch_rows=1):
    rows = rows if N % rows == 0 else 1

    @T.prim_func
    def main(Weights: T.Tensor((N, K), "float16"), Activation: T.Tensor((M, K), "float32"), Output: T.Tensor((M, N), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Activation": "input", "Output": "output"}})
        weights = T.view(Weights, shape=(N, K), axes=("n", "k"), abi=True)
        source = T.view(Activation, shape=(M, K), axes=("m", "k"), abi=True)
        output = T.view(Output, shape=(M, N), axes=("m", "n"), abi=True)
        with T.Kernel(1, cpu_num_threads=1):
            project(weights, source, output, M, N, K, rows, block_k, batch_rows)

    return main
