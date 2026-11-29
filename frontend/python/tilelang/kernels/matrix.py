"""SpacemiT IME1/IME2 and x86 AMX interleaved packed-tile matrix kernels."""

import tilelang
from tilelang import language as T
from . import ggml_formats as F
from . import layouts as L


@T.macro
def k_layout_row(weights, activation, output, N, K, format, columns, cohort=32, groups_per_step=16):
    width = 32 if format == "Q4_K" else 16
    cohort_size = min(columns, cohort)
    with T.level.cols(N, group=columns) as col:
        total = T.state((columns,), "float32", init=0)
        with T.level.blocks(K, extent=256) as block:
            x = T.load(activation[block])
            sums, ds = x.bsum, x.ds
            activation_codes = activation[block].q
            if format == "Q4_K":
                pairs = T.alloc_local((8,), "int16")
                for g in T.Parallel(8):
                    pairs[g] = T.cast(T.cast(sums[g * 2], "int32") + T.cast(sums[g * 2 + 1], "int32"), "int16")
            for c_idx in T.unroll(columns // cohort_size):
                record = weights[col, block][c_idx * cohort_size : (c_idx + 1) * cohort_size, :]
                integer = T.alloc_local((cohort_size,), "int32")
                T.fill(integer, 0)
                if format == "Q4_K":
                    scales = T.load(record.scales)
                for first in T.serial((256 // width + groups_per_step - 1) // groups_per_step):
                    for offset in T.unroll(min(groups_per_step, 256 // width)):
                        group = first * groups_per_step + offset
                        if format == "Q4_K":
                            low = T.load(record.q[:, group * width : (group + 1) * width])
                        else:
                            low = T.load(record.low[:, group * width : (group + 1) * width])
                        inputs = T.load(activation_codes[group * width : (group + 1) * width])
                        codes = T.alloc_local((cohort_size, width), "uint4" if format == "Q4_K" else "uint6")
                        products = T.alloc_local((cohort_size,), "int32")
                        if format == "Q6_K":
                            high = T.load(record.high[:, group * width : (group + 1) * width])
                            scale_col = T.load(record.scales[:, group])
                        for c, k in T.Parallel(cohort_size, width):
                            codes[c, k] = low[c, k] if format == "Q4_K" else T.cast(low[c, k], "uint8") | (T.cast(high[c, k], "uint8") << T.uint8(4))
                        T.reduce_dot(codes, inputs, products, over="k", acc_dtype="int32", engine="vector")
                        for c in T.Parallel(cohort_size):
                            if format == "Q4_K":
                                integer[c] += products[c] * T.cast(scales[c, group], "int32")
                            else:
                                integer[c] += (products[c] - T.int32(32) * T.cast(sums[group], "int32")) * T.cast(scale_col[c], "int32")
                d = T.load(record.d)
                if format == "Q4_K":
                    dmin, minimum = T.load(record.dmin), T.load(record.mins)
                    minima = T.alloc_local((cohort_size, 8), "int16")
                    correction = T.alloc_local((cohort_size,), "int32")
                    for c, g in T.Parallel(cohort_size, 8):
                        minima[c, g] = T.cast(minimum[c, g], "int16")
                    T.reduce_dot(minima, pairs, correction, over="k", acc_dtype="int32", engine="vector")
                for c in T.Parallel(cohort_size):
                    pos = c_idx * cohort_size + c
                    total[pos] += (T.cast(d[c], "float32") * ds[()]) * T.cast(integer[c], "float32")
                    if format == "Q4_K":
                        total[pos] += (T.cast(dmin[c], "float32") * ds[()]) * -T.cast(correction[c], "float32")
        T.copy(total, output[col])


@tilelang.jit(target="weft")
def ime(M, N, K, generation=1, affine=False, tile_rows=4, columns=16, engine="matrix", dot_width=None):
    assert generation in (1, 2)
    dot_width = (8 if generation == 1 else 16) if dot_width is None else dot_width
    if generation == 1:
        weight = L.IMEQ4Affine_I[16] if affine else L.IMEQ4Centered_I[16]
        activation = L.IMEQ8_I[tile_rows]
        weight_bytes, activation_bytes = 19 if affine else 18, 36
    else:
        weight = L.IME2Weight4AffineRows[32] if affine else L.IME2Weight8Rows[32]
        activation = L.IME2Activation8Rows[1 if tile_rows == 1 else 4]
        weight_bytes, activation_bytes = 19 if affine else 34, 38

    @T.prim_func
    def main(
        W: T.Tensor((N * (K // 32) * weight_bytes,), "uint8"),
        Xq: T.Tensor((M * (K // 32) * activation_bytes,), "uint8"),
        Y: T.Tensor((M, N), "float32"),
    ):
        T.func_attr({"weft.alias_groups": {"W": "input", "Xq": "input", "Y": "output"}})
        wv = T.view(W, shape=(N, K), encoding=weight, axes=("n", "k"), abi=True)
        xv = T.view(Xq, shape=(M, K), encoding=activation, axes=("m", "k"), abi=True)
        yv = T.view(Y, shape=(M, N), axes=("m", "n"), abi=True)
        with T.Kernel(1, cpu_num_threads=1):
            with T.level.rows(M, group=tile_rows) as row:
                with T.level.cols(N, group=columns) as col:
                    total = T.state((tile_rows, columns), "float32", init=0)
                    with T.level.blocks(K, extent=32) as part:
                        w = T.load(wv[col, part])
                        x = T.load(xv[row, part])
                        q = w.q
                        if affine:
                            zero = w.zp
                        if (generation == 2 and (affine or dot_width == 32)) or (generation == 1 and dot_width == 32):
                            integer = T.alloc_local((tile_rows, columns), "int32")
                        else:
                            integer = T.state((tile_rows, columns), "int32", init=0)
                        if generation == 2 and affine:
                            xq, negative = x.q, x.neg_sum
                            high = T.alloc_local((tile_rows, 32), "int4")
                            low = T.alloc_local((tile_rows, 32), "uint4")
                            high_prod = T.alloc_local((tile_rows, columns), "int32")
                            low_prod = T.alloc_local((tile_rows, columns), "int32")
                            for m, k in T.Parallel(tile_rows, 32):
                                high[m, k] = T.cast(xq[m, k] >> 4, "int4")
                                low[m, k] = T.cast(xq[m, k], "uint4")
                            T.reduce_dot(high, q, high_prod, over="k", acc_dtype="int32", engine=engine)
                            T.reduce_dot(low, q, low_prod, over="k", acc_dtype="int32", engine=engine)
                            for m, n in T.Parallel(tile_rows, columns):
                                integer[m, n] = high_prod[m, n] * 16 + low_prod[m, n] + T.cast(negative[m], "int32") * T.cast(zero[n], "int32")
                        elif generation == 1:
                            if dot_width == 32:
                                values = T.alloc_local((columns, 32), "int8")
                                for n, k in T.Parallel(columns, 32):
                                    values[n, k] = T.cast(q[n, k], "int8") - T.cast(zero[n] if affine else 8, "int8")
                                T.gemm(x.q, values, integer, transpose_B=True, clear_accum=True, engine=engine)
                            else:
                                xq = x.q
                                with T.level.subtiles(part, extent=dot_width) as sub:
                                    left, right = T.load(xq, at=sub), T.load(q, at=sub)
                                    values = T.alloc_local((columns, dot_width), "int8")
                                    for n, k in T.Parallel(columns, dot_width):
                                        values[n, k] = T.cast(right[n, k], "int8") - T.cast(zero[n] if affine else 8, "int8")
                                    T.gemm(left, values, integer, transpose_B=True, engine=engine)
                        elif dot_width == 32:
                            T.gemm(x.q, q, integer, transpose_B=True, clear_accum=True, engine=engine)
                        else:
                            xq = x.q
                            with T.level.subtiles(part, extent=16) as sub:
                                left, right = T.load(xq, at=sub), T.load(q, at=sub)
                                partial = T.alloc_local((tile_rows, columns), "int32")
                                T.reduce_dot(left, right, partial, over="k", acc_dtype="int32", engine=engine)
                                for m, n in T.Parallel(tile_rows, columns):
                                    integer[m, n] += partial[m, n]
                        xd, wd = x.d, w.d
                        for m, n in T.Parallel(tile_rows, columns):
                            total[m, n] += (xd[m] * T.cast(wd[n], "float32")) * T.cast(integer[m, n], "float32")
                    T.copy(total, yv[row, col])

    return main


@T.macro
def q4_0_decode_tiles(wv, xv, yv, N, K, columns):
    with T.level.cols(N, group=columns) as col:
        total = T.state((columns,), "float32", init=0)
        with T.level.blocks(K, extent=32) as part:
            weight, activation = T.load(wv[col, part].q), T.load(xv[part].q)
            wd, xd = T.load(wv[col, part].d), T.load(xv[part].d)
            products = T.alloc_local((columns,), "int32")
            T.reduce_dot(weight, activation, products, over="k", acc_dtype="int32", engine="vector")
            widened = T.alloc_local((32,), "int32")
            act_sum = T.alloc_local((), "int32")
            for k in T.Parallel(32):
                widened[k] = T.cast(activation[k], "int32")
            T.reduce_sum(widened, act_sum, dim=0)
            for c in T.Parallel(columns):
                total[c] += T.cast(products[c] - 8 * act_sum[()], "float32") * (T.cast(wd[c], "float32") * T.cast(xd[()], "float32"))
        T.copy(total, yv[col])


@T.macro
def q4_0_prefill_tiles(wv, xv, yv, M, N, K, rows, columns, engine="auto"):
    with T.level.cols(N, group=columns) as col:
        with T.level.rows(M, group=rows) as row:
            total = T.state((rows, columns), "float32", init=0)
            with T.level.blocks(K, extent=32) as part:
                weight, activation = T.load(wv[col, part].q), T.load(xv[row, part].q)
                wd, xd = T.load(wv[col, part].d), T.load(xv[row, part].d)
                centered = T.alloc_local((columns, 32), "int8")
                products = T.alloc_local((rows, columns), "int32")
                for c, k in T.Parallel(columns, 32):
                    centered[c, k] = T.cast(weight[c, k], "int8") - T.int8(8)
                T.reduce_dot(activation, centered, products, over="k", acc_dtype="int32", engine=engine)
                for r, c in T.Parallel(rows, columns):
                    total[r, c] += T.cast(products[r, c], "float32") * (T.cast(wd[c], "float32") * T.cast(xd[r], "float32"))
            T.copy(total, yv[row, col])


@tilelang.jit(target="weft")
def packed_x86(M, N, K, format="Q4_K", LDC=None, decode=False, rows=16, columns=32, reduction_window=64, groups_per_step=16, engine="auto"):
    LDC = N if LDC is None else LDC
    block = 32 if format == "Q4_0" else 256
    record_bytes = {"Q4_0": 18, "Q4_K": 148, "Q6_K": 210}[format]
    weight_encoding = {"Q4_0": L.AMXQ4_0Rows[16], "Q4_K": L.AMXQ4_KRows[16], "Q6_K": L.AMXQ6_KRows[16]}[format]
    activation_encoding = F.Q8_0 if format == "Q4_0" else F.Q8_K
    activation_bytes = K // block * (34 if format == "Q4_0" else 292)
    rows = 1 if decode else (rows if M % rows == 0 else M)
    columns = columns if N % columns == 0 else 16

    @T.prim_func
    def main(
        W: T.Tensor((N * (K // block) * record_bytes,), "uint8"),
        Xq: T.Tensor((M, activation_bytes), "uint8"),
        Y: T.StridedTensor((M, N) if not decode else (N,), (LDC, 1) if not decode else (1,), "float32"),
    ):
        T.func_attr({"weft.alias_groups": {"W": "input", "Xq": "input", "Y": "output"}})
        wv = T.view(W, shape=(N, K), encoding=weight_encoding, axes=("n", "k"), abi=True)
        xv = T.view(Xq, shape=(M, K) if not decode else (K,), encoding=activation_encoding, axes=("m", "k") if not decode else ("k",), abi=True)
        yv = T.view(
            Y, shape=(M, N) if not decode else (N,), axes=("m", "n") if not decode else ("n",), strides=(LDC, 1) if not decode else (1,), abi=True
        )
        with T.Kernel(1, cpu_num_threads=1):
            if format == "Q4_0":
                if decode:
                    q4_0_decode_tiles(wv, xv, yv, N, K, columns)
                else:
                    q4_0_prefill_tiles(wv, xv, yv, M, N, K, rows, columns, engine)
            elif decode:
                k_layout_row(wv, xv, yv, N, K, format, columns, columns, groups_per_step)
            elif format == "Q6_K":
                with T.level.cols(N, group=columns) as col:
                    with T.level.rows(M, group=rows) as row:
                        total = T.state((rows, columns), "float32", init=0)
                        with T.level.blocks(K, extent=256) as part:
                            weight, inputs = wv[col, part], xv[row, part]
                            scales = T.load(weight.scales)
                            products = T.alloc_local((rows, columns), "int32")
                            T.fill(products, 0)
                            for win in T.unroll(256 // reduction_window):
                                start = win * reduction_window
                                low = T.load(weight.low[:, start : start + reduction_window])
                                high = T.load(weight.high[:, start : start + reduction_window])
                                left = T.load(inputs.q[:, start : start + reduction_window])
                                right = T.alloc_local((columns, reduction_window), "int16")
                                partial = T.alloc_local((rows, columns), "int32")
                                for c, k in T.Parallel(columns, reduction_window):
                                    code = T.cast(T.cast(low[c, k], "uint8") | (T.cast(high[c, k], "uint8") << T.uint8(4)), "int16") - T.int16(32)
                                    grp = T.cast(k, "uint32") // T.uint32(16) + T.uint32(win * reduction_window // 16)
                                    right[c, k] = code * T.cast(scales[c, grp], "int16")
                                T.reduce_dot(left, right, partial, over="k", acc_dtype="int32", engine="auto")
                                for r, c in T.Parallel(rows, columns):
                                    products[r, c] += partial[r, c]
                            wd, xd = T.load(weight.d), T.load(inputs.ds)
                            for r, c in T.Parallel(rows, columns):
                                total[r, c] += T.cast(products[r, c], "float32") * (T.cast(wd[c], "float32") * xd[r])
                        T.copy(total, yv[row, col])
            else:
                with T.level.cols(N, group=columns) as col:
                    with T.level.rows(M, group=rows) as row:
                        total = T.state((rows, columns), "float32", init=0)
                        with T.level.blocks(K, extent=256) as part:
                            weight, activation = wv[col, part], xv[row, part]
                            scales = T.load(weight.scales)
                            scaled = T.alloc_local((rows, columns), "int32")
                            T.fill(scaled, 0)
                            for g in T.unroll(8):
                                left = T.load(activation.q[:, g * 32 : (g + 1) * 32])
                                low = T.load(weight.q[:, g * 32 : (g + 1) * 32])
                                right = T.alloc_local((columns, 32), "int8")
                                integer = T.alloc_local((rows, columns), "int32")
                                for c, k in T.Parallel(columns, 32):
                                    right[c, k] = T.cast(low[c, k], "int8")
                                T.reduce_dot(left, right, integer, over="k", acc_dtype="int32", engine="auto")
                                for r, c in T.Parallel(rows, columns):
                                    scaled[r, c] += integer[r, c] * T.cast(scales[c, g], "int32")
                            wd, xd = T.load(weight.d), T.load(activation.ds)
                            sums = T.load(activation.bsum)
                            dmin, minima = T.load(weight.dmin), T.load(weight.mins)
                            pairs = T.alloc_local((rows, 8), "int16")
                            minimum = T.alloc_local((columns, 8), "int16")
                            correction = T.alloc_local((rows, columns), "int32")
                            paired_sums = T.sum_pairs(sums)
                            for r, g in T.Parallel(rows, 8):
                                pairs[r, g] = T.cast(paired_sums[r, g], "int16")
                            for c, g in T.Parallel(columns, 8):
                                minimum[c, g] = T.cast(minima[c, g], "int16")
                            T.reduce_dot(pairs, minimum, correction, over="k", acc_dtype="int32", engine="vector")
                            for r, c in T.Parallel(rows, columns):
                                total[r, c] += T.cast(scaled[r, c], "float32") * (T.cast(wd[c], "float32") * xd[r])
                                total[r, c] -= T.cast(correction[r, c], "float32") * (T.cast(dmin[c], "float32") * xd[r])
                        T.copy(total, yv[row, col])

    return main
