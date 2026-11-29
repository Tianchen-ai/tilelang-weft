"""Encoded GGML dequantization and block-partial dot kernels."""

import tilelang
from tilelang import language as T
from . import ggml_formats as F
from ._ggml_ops import decode_codebook, decode_dequantize, q4_k, q6_k


def _pick_chunks(tiles: int) -> int:
    for nc in (32, 16, 8, 4, 2, 1):
        if tiles % nc == 0:
            return nc
    return 1


@tilelang.jit(target="weft")
def q4_k_q8_k(M, K, rows=1, cpu_num_threads=0):
    assert K > 0 and K % 256 == 0 and M % rows == 0
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((M, K // 256 * 144), "uint8"), Activation: T.Tensor((K // 256 * 292,), "uint8"), Output: T.Tensor((M,), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Activation": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.Q4_K, axes=("m", "k"), abi=True)
        xv = T.view(Activation, shape=(K,), encoding=F.Q8_K, axes=("k",))
        yv = T.view(Output, shape=(M,), axes=("m",), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        total = T.state((rows,), "float32", init=0)
                        with T.level.blocks(K, extent=256) as block:
                            weight = T.stage(T.load(w_sub[row, block]))
                            activation = T.stage(T.load(xv[block]))
                            q4_k(weight, activation, total, rows)
                        T.copy(total, y_sub[row])

    return main


@tilelang.jit(target="weft")
def q6_k_q8_k(M, K, rows=1, cpu_num_threads=0):
    assert K > 0 and K % 256 == 0 and M % rows == 0
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((M, K // 256 * 210), "uint8"), Activation: T.Tensor((K // 256 * 292,), "uint8"), Output: T.Tensor((M,), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Activation": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.Q6_K, axes=("m", "k"), abi=True)
        xv = T.view(Activation, shape=(K,), encoding=F.Q8_K, axes=("k",))
        yv = T.view(Output, shape=(M,), axes=("m",), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        total = T.state((rows,), "float32", init=0)
                        with T.level.blocks(K, extent=256) as block:
                            weight = T.stage(T.load(w_sub[row, block]))
                            activation = T.stage(T.load(xv[block]))
                            q6_k(weight, activation, total, rows)
                        T.copy(total, y_sub[row])

    return main


@tilelang.jit(target="weft")
def dequantize(M, K, format="Q4_0", rows=1, chunk=32, records=1, cache_hint="normal", cpu_num_threads=0):
    if format not in ("Q1_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "TQ2_0"):
        raise ValueError(f"no integer-field author dequantizer for {format}")
    encoding = getattr(F, format)
    block, record_bytes = encoding.schema.elements, encoding.schema.storage_bits // 8
    rows = rows if M % rows == 0 else 1
    assert K > 0 and K % block == 0 and block % chunk == 0
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((M, K // block * record_bytes), "uint8"), Output: T.Tensor((M, K), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=encoding, axes=("m", "k"), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=block) as part:
                            loaded = T.load(w_sub[row, part])
                            for seg in T.unroll(block // chunk):
                                values = T.alloc_local((rows, chunk), "float32")
                                decode_dequantize(loaded, values, rows, format, block, offset=seg * chunk, width=chunk)
                                T.copy(values, y_sub[row, part][:, seg * chunk : (seg + 1) * chunk], annotations={"cache_hint": cache_hint})

    return main


@tilelang.jit(target="weft")
def dequantize_iq4_nl(M, K, rows=1, cpu_num_threads=0):
    assert K > 0 and K % 32 == 0
    rows = rows if M % rows == 0 else 1
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((M, K // 32 * 18), "uint8"), Codebook: T.Tensor((16,), "int8"), Output: T.Tensor((M, K), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Codebook": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.IQ4_NL, axes=("m", "k"), abi=True)
        codebook = T.view(Codebook, shape=(16,), axes=("code",), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            table = T.load(codebook)
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=32) as block:
                            record = T.load(w_sub[row, block])
                            result = T.alloc_local((rows, 32), "float32")
                            decode_codebook(record, result, rows, "IQ4_NL", 32, 0, 0, table, 0, 0)
                            T.copy(result, y_sub[row, block])

    return main
