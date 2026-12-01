"""Codebook, sign-table, FP4, and radix-3 dequantization kernels."""

import tilelang
from tilelang import language as T
from . import ggml_formats as F
from ._ggml_ops import decode_codebook


def _pick_chunks(tiles: int) -> int:
    for nc in (32, 16, 8, 4, 2, 1):
        if tiles % nc == 0:
            return nc
    return 1


@tilelang.jit(target="weft")
def iq1_s(M, K, rows=1, chunk=32, cpu_num_threads=0):
    assert K % 256 == 0
    rows = rows if M % rows == 0 else 1
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((M, K // 256 * 50), "uint8"), Grid: T.Tensor((16384,), "int8"), Output: T.Tensor((M, K), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Grid": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.IQ1_S, axes=("m", "k"), abi=True)
        grid = T.view(Grid, shape=(2048, 8), encoding=F.I8X8, axes=("code", "code_payload"), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=256) as block:
                            record = T.load(w_sub[row, block])
                            for seg in T.unroll(256 // chunk):
                                values = T.alloc_local((rows, chunk), "float32")
                                decode_codebook(record, values, rows, "IQ1_S", 256, grid.values, 0, 0, 0, 0, offset=seg * chunk, width=chunk)
                                T.copy(values, y_sub[row, block][:, seg * chunk : (seg + 1) * chunk])

    return main


@tilelang.jit(target="weft")
def iq1_m(M, K, rows=1, cpu_num_threads=0):
    assert K % 256 == 0
    rows = rows if M % rows == 0 else 1
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(
        Weights: T.Tensor((M, K // 256 * 56), "uint8"),
        Grid: T.Tensor((16384,), "int8"),
        HalfBits: T.Tensor((65536,), "float32"),
        Output: T.Tensor((M, K), "float32"),
    ):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Grid": "input", "HalfBits": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.IQ1_M, axes=("m", "k"), abi=True)
        grid = T.view(Grid, shape=(2048, 8), encoding=F.I8X8, axes=("code", "code_payload"), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=256) as block:
                            record = T.load(w_sub[row, block])
                            for seg in T.unroll(8):
                                values = T.alloc_local((rows, 32), "float32")
                                decode_codebook(record, values, rows, "IQ1_M", 256, grid.values, 0, 0, 0, HalfBits, offset=seg * 32, width=32)
                                T.copy(values, y_sub[row, block][:, seg * 32 : (seg + 1) * 32])

    return main


@tilelang.jit(target="weft")
def iq2_s(M, K, rows=1, cpu_num_threads=0):
    assert K % 256 == 0
    rows = rows if M % rows == 0 else 1
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((M, K // 256 * 82), "uint8"), Grid: T.Tensor((8192,), "int8"), Output: T.Tensor((M, K), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Grid": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.IQ2_S, axes=("m", "k"), abi=True)
        grid = T.view(Grid, shape=(1024, 8), encoding=F.I8X8, axes=("code", "code_payload"), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=256) as block:
                            record = T.load(w_sub[row, block])
                            for seg in T.unroll(8):
                                values = T.alloc_local((rows, 32), "float32")
                                decode_codebook(record, values, rows, "IQ2_S", 256, grid.values, 0, 0, 0, 0, offset=seg * 32, width=32)
                                T.copy(values, y_sub[row, block][:, seg * 32 : (seg + 1) * 32])

    return main


@tilelang.jit(target="weft")
def iq2_indexed(M, K, format="IQ2_XS", rows=1, chunk=32, cache_hint="normal", cpu_num_threads=0):
    assert format in ("IQ2_XS", "IQ2_XXS") and K % 256 == 0
    rows = rows if M % rows == 0 else 1
    encoding = getattr(F, format)
    size = encoding.schema.storage_bits // 8
    entries = 4096 if format == "IQ2_XS" else 2048
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(
        Weights: T.Tensor((M, K // 256 * size), "uint8"),
        Grid: T.Tensor((entries,), "int8"),
        Signs: T.Tensor((1024,), "int8"),
        Output: T.Tensor((M, K), "float32"),
    ):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Grid": "input", "Signs": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=encoding, axes=("m", "k"), abi=True)
        grid = T.view(Grid, shape=(entries // 8, 8), encoding=F.I8X8, axes=("entry", "payload"), abi=True)
        signs = T.view(Signs, shape=(128, 8), encoding=F.I8X8, axes=("sign_entry", "sign_payload"), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=256) as block:
                            record = T.load(w_sub[row, block])
                            for seg in T.unroll(256 // chunk):
                                values = T.alloc_local((rows, chunk), "float32")
                                decode_codebook(record, values, rows, format, 256, grid.values, signs.values, 0, 0, 0, offset=seg * chunk, width=chunk)
                                T.copy(values, y_sub[row, block][:, seg * chunk : (seg + 1) * chunk], annotations={"cache_hint": cache_hint})

    return main


@tilelang.jit(target="weft")
def iq3_s(M, K, rows=1, cpu_num_threads=0):
    assert K % 256 == 0
    rows = rows if M % rows == 0 else 1
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((M, K // 256 * 110), "uint8"), Grid: T.Tensor((2048,), "int8"), Output: T.Tensor((M, K), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Grid": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.IQ3_S, axes=("m", "k"), abi=True)
        grid = T.view(Grid, shape=(512, 4), encoding=F.I8X4, axes=("code", "code_payload"), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=256) as block:
                            record = T.load(w_sub[row, block])
                            for seg in T.unroll(8):
                                values = T.alloc_local((rows, 32), "float32")
                                decode_codebook(record, values, rows, "IQ3_S", 256, grid.values, 0, 0, 0, 0, offset=seg * 32, width=32)
                                T.copy(values, y_sub[row, block][:, seg * 32 : (seg + 1) * 32])

    return main


@tilelang.jit(target="weft")
def iq3_xxs(M, K, rows=1, chunk=32, cache_hint="normal", cpu_num_threads=0):
    assert K % 256 == 0
    rows = rows if M % rows == 0 else 1
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(
        Weights: T.Tensor((M, K // 256 * 98), "uint8"),
        Grid: T.Tensor((1024,), "int8"),
        Signs: T.Tensor((1024,), "int8"),
        Output: T.Tensor((M, K), "float32"),
    ):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Grid": "input", "Signs": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.IQ3_XXS, axes=("m", "k"), abi=True)
        grid = T.view(Grid, shape=(256, 4), encoding=F.I8X4, axes=("entry", "payload"), abi=True)
        signs = T.view(Signs, shape=(128, 8), encoding=F.I8X8, axes=("sign_entry", "sign_payload"), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=256) as block:
                            record = T.load(w_sub[row, block])
                            for seg in T.unroll(256 // chunk):
                                values = T.alloc_local((rows, chunk), "float32")
                                decode_codebook(record, values, rows, "IQ3_XXS", 256, grid.values, signs.values, 0, 0, 0, offset=seg * chunk, width=chunk)
                                T.copy(values, y_sub[row, block][:, seg * chunk : (seg + 1) * chunk], annotations={"cache_hint": cache_hint})

    return main


@tilelang.jit(target="weft")
def iq4_xs(M, K, rows=1, chunk=32, cache_hint="normal", cpu_num_threads=0):
    assert K % 256 == 0
    rows = rows if M % rows == 0 else 1
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((M, K // 256 * 136), "uint8"), Codebook: T.Tensor((16,), "int8"), Output: T.Tensor((M, K), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Codebook": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.IQ4_XS, axes=("m", "k"), abi=True)
        codebook = T.view(Codebook, shape=(16,), axes=("code",), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            table = T.load(codebook)
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=256) as block:
                            record = T.load(w_sub[row, block])
                            for seg in T.unroll(256 // chunk):
                                values = T.alloc_local((rows, chunk), "float32")
                                decode_codebook(record, values, rows, "IQ4_XS", 256, 0, 0, table, 0, 0, offset=seg * chunk, width=chunk)
                                T.copy(values, y_sub[row, block][:, seg * chunk : (seg + 1) * chunk], annotations={"cache_hint": cache_hint})

    return main


@tilelang.jit(target="weft")
def fp4(M, K, format="MXFP4", rows=1, chunk=32, cache_hint="normal", cpu_num_threads=0):
    assert format in ("MXFP4", "NVFP4")
    rows = rows if M % rows == 0 else 1
    encoding = getattr(F, format)
    elements, size = encoding.schema.elements, encoding.schema.storage_bits // 8
    assert K % elements == 0 and elements % chunk == 0
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(
        Weights: T.Tensor((M, K // elements * size), "uint8"),
        Codebook: T.Tensor((16,), "int8"),
        Scale: T.Tensor((256,), "float32"),
        Output: T.Tensor((M, K), "float32"),
    ):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Codebook": "input", "Scale": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=encoding, axes=("m", "k"), abi=True)
        codebook = T.view(Codebook, shape=(16,), axes=("code",), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            table = T.load(codebook)
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=elements) as block:
                            record = T.load(w_sub[row, block])
                            for seg in T.unroll(elements // chunk):
                                values = T.alloc_local((rows, chunk), "float32")
                                decode_codebook(record, values, rows, format, elements, 0, 0, table, Scale, 0, offset=seg * chunk, width=chunk)
                                T.copy(values, y_sub[row, block][:, seg * chunk : (seg + 1) * chunk], annotations={"cache_hint": cache_hint})

    return main


@tilelang.jit(target="weft")
def tq1_0(M, K, rows=1, chunk=32, cache_hint="normal", cpu_num_threads=0):
    assert K % 256 == 0
    rows = rows if M % rows == 0 else 1
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(Weights: T.Tensor((M, K // 256 * 54), "uint8"), Powers: T.Tensor((5,), "uint32"), Output: T.Tensor((M, K), "float32")):
        T.func_attr({"weft.alias_groups": {"Weights": "input", "Powers": "input", "Output": "output"}})
        wv = T.view(Weights, shape=(M, K), encoding=F.TQ1_0, axes=("m", "k"), abi=True)
        yv = T.view(Output, shape=(M, K), axes=("m", "k"), abi=True)
        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            for chunk_iv in T.serial(num_chunks):
                if chunk_iv == pid:
                    w_sub = wv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else wv
                    y_sub = yv[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :] if num_chunks > 1 else yv
                    with T.level.rows(chunk_m, group=rows) as row:
                        with T.level.blocks(K, extent=256) as block:
                            record = T.load(w_sub[row, block])
                            for seg in T.unroll(256 // chunk):
                                values = T.alloc_local((rows, chunk), "float32")
                                decode_codebook(record, values, rows, "TQ1_0", 256, 0, 0, 0, 0, 0, offset=seg * chunk, width=chunk)
                                T.copy(values, y_sub[row, block][:, seg * chunk : (seg + 1) * chunk], annotations={"cache_hint": cache_hint})

    return main
