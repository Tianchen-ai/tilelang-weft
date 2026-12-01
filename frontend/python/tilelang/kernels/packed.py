"""Block-local packed GGML `vec_dot` and weight-stationary multi-core `projection` across all 24 weight schemas."""

import tilelang
from tilelang import language as T
from . import ggml_formats as F
from ._ggml_ops import (
    dot_block32,
    dot_block256,
    dot_iq1,
    dot_iq2_indexed,
    dot_scaled_lookup,
    dot_ternary,
    q4_k,
    q4_k_single,
    q6_k,
    q6_k_single,
    unpack_block256_i8,
)
from .preparation import quantize_single_row


def table_sizes(format):
    return (
        {"IQ1_S": 16384, "IQ1_M": 16384, "IQ2_S": 8192, "IQ2_XS": 4096, "IQ2_XXS": 2048, "IQ3_S": 2048, "IQ3_XXS": 1024}.get(format, 0),
        1024 if format in ("IQ2_XS", "IQ2_XXS", "IQ3_XXS") else 0,
        16 if format in ("IQ4_NL", "IQ4_XS", "MXFP4", "NVFP4") else 0,
        256 if format in ("MXFP4", "NVFP4") else 0,
        65536 if format == "IQ1_M" else 0,
        5 if format == "TQ1_0" else 0,
    )


def _pick_chunks(tiles: int, max_chunks: int = 32) -> int:
    for nc in (32, 16, 8, 4, 2, 1):
        if nc <= max_chunks and tiles % nc == 0:
            return nc
    return 1


def _projection_col_rows(
    N: int,
    requested_rows: int,
    encoding,
    grid_size: int,
    codebook_size: int,
    powers_size: int,
) -> int:
    """Derive register-safe column grouping from structural schema field/LUT properties.

    Schemas with auxiliary 1-bit bit-planes (`qh`/`hmask`/`signs`), 2-bit sub-byte `q`
    streams, 256-byte raw `q` superblocks, or 256-element superblock codebook/radix-3
    expansions expand each row across 16..32 vector register groups on 32-register RVV
    targets, so they use single-column grouping (`1`), while compact single-plane/short-block
    schemas (`Q4_0`, `Q4_1`, `Q8_0`, `Q8_1`, `Q1_0`, `IQ4_NL`, `MXFP4`, `NVFP4`, `Q4_K`,
    `Q6_K`) use `requested_rows`.
    """
    schema = encoding.schema
    has_u1_aux_plane = any(f.dtype == "u1" and f.name != "q" for f in schema.fields)
    has_sub4bit_q = any(f.name == "q" and f.dtype == "u2" for f in schema.fields)
    has_superblock_lut = schema.elements >= 256 and (
        grid_size > 0 or codebook_size > 0 or powers_size > 0
    )
    has_wide_superblock_q = schema.storage_bits >= 2048
    if has_u1_aux_plane or has_sub4bit_q or has_superblock_lut or has_wide_superblock_q:
        return 1
    return requested_rows if N % requested_rows == 0 else 1


@T.macro
def accumulate(weight, activation_view, part, total, rows, format, partner, Grid, Signs, Codebook, Scale, HalfBits, Powers, single=False):
    if format == "Q4_K":
        act_blk = T.stage(T.load(activation_view[part]))
        if single:
            q4_k_single(weight, act_blk, total)
        else:
            q4_k(weight, act_blk, total, rows)
    elif format == "Q6_K":
        act_blk = T.stage(T.load(activation_view[part]))
        if single:
            q6_k_single(weight, act_blk, total)
        else:
            q6_k(weight, act_blk, total, rows)
    elif format in ("Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "IQ4_NL", "MXFP4"):
        act_blk = T.stage(T.load(activation_view[part]))
        dot_block32(weight, act_blk, total, rows, format, Codebook, Scale)
    elif format in ("Q2_K", "Q3_K", "Q5_K", "Q8_K", "TQ2_0"):
        act_blk = T.stage(T.load(activation_view[part]))
        dot_block256(weight, act_blk, total, rows, format)
    elif format in ("IQ2_XS", "IQ2_XXS"):
        act_blk = T.stage(T.load(activation_view[part]))
        dot_iq2_indexed(weight, act_blk, total, rows, format, Grid, Signs)
    elif format in ("IQ1_S", "IQ1_M"):
        act_blk = T.stage(T.load(activation_view[part]))
        dot_iq1(weight, act_blk, total, rows, format, Grid, HalfBits)
    elif format in ("IQ2_S", "IQ3_S", "IQ3_XXS", "IQ4_XS"):
        act_blk = T.stage(T.load(activation_view[part]))
        dot_scaled_lookup(weight, act_blk, total, rows, format, Grid, Signs, Codebook)
    elif format == "TQ1_0":
        act_blk = T.stage(T.load(activation_view[part]))
        dot_ternary(weight, act_blk, total, rows)
    elif format == "Q1_0":
        codes, weight_scale = weight.q, weight.d
        with T.level.subtiles(part, extent=partner.schema.elements) as sub:
            act_sub = T.stage(T.load(activation_view[sub]))
            q = T.load(codes, at=sub)
            centered = T.alloc_local((rows, 32), "int8")
            partial = T.alloc_local((rows,), "int32")
            for r, k in T.Parallel(rows, 32):
                centered[r, k] = T.cast(q[r, k], "int8") * T.int8(2) - T.int8(1)
            T.reduce_dot(centered, act_sub.q, partial, over="k", acc_dtype="int32", engine="vector")
            for r in T.Parallel(rows):
                total[r] += T.cast(weight_scale[r], "float32") * T.cast(act_sub.d[()], "float32") * T.cast(partial[r], "float32")
    elif format == "NVFP4":
        codes = weight.q
        w_sc4 = T.alloc_local((rows, 4), "float32")
        for r, g in T.Parallel(rows, 4):
            w_sc4[r, g] = Scale[T.cast(weight.d[r, g], "int32")]
        is_second = T.alloc_local((1,), "int32")
        is_second[0] = 0
        with T.level.subtiles(part, extent=partner.schema.elements) as sub:
            act_sub = T.stage(T.load(activation_view[sub]))
            q_sub = T.load(codes, at=sub)
            dec_32 = T.load(Codebook, at=q_sub, bounds="in_bounds")
            w_sub2 = T.reshape(dec_32, (rows, 2, 16))
            x_sub = T.reshape(act_sub.q, (2, 16))
            prods = T.alloc_local((rows, 2), "int32")
            T.reduce_dot(w_sub2, x_sub, prods, over="k", acc_dtype="int32", engine="vector")
            for r in T.Parallel(rows):
                sc0 = T.if_then_else(is_second[0] == 0, w_sc4[r, 0], w_sc4[r, 2])
                sc1 = T.if_then_else(is_second[0] == 0, w_sc4[r, 1], w_sc4[r, 3])
                total[r] += T.cast(act_sub.d[()], "float32") * (
                    sc0 * T.cast(prods[r, 0], "float32") + sc1 * T.cast(prods[r, 1], "float32")
                )
            is_second[0] = 1


@tilelang.jit(target="weft")
def vec_dot(M, K, format="Q4_0", activation="Q8_0", rows=1, scale_groups=1, cpu_num_threads=0):
    encoding, partner = getattr(F, format), getattr(F, activation)
    block = encoding.schema.elements
    rows = rows if M % rows == 0 else 1
    weight_bytes = K // block * (encoding.schema.storage_bits // 8)
    activation_bytes = K // partner.schema.elements * (partner.schema.storage_bits // 8)
    assert K > 0 and K % block == 0 and K % partner.schema.elements == 0
    grid_size, signs_size, codebook_size, scale_size, half_size, powers_size = table_sizes(format)
    single = M == 1 and format in ("Q4_K", "Q6_K")
    num_chunks = _pick_chunks(M // rows)
    chunk_m = M // num_chunks

    @T.prim_func
    def main(
        Weights: T.Tensor((M, weight_bytes), "uint8"),
        Activation: T.Tensor((activation_bytes,), "uint8"),
        Output: T.Tensor((M,), "float32"),
        Grid: T.Tensor((grid_size,), "int8"),
        Signs: T.Tensor((signs_size,), "int8"),
        Codebook: T.Tensor((codebook_size,), "int8"),
        Scale: T.Tensor((scale_size,), "float32"),
        HalfBits: T.Tensor((half_size,), "float32"),
        Powers: T.Tensor((powers_size,), "uint32"),
    ):
        T.func_attr({"tir.noalias": True})
        weights = T.view(Weights, shape=(M, K), encoding=encoding, axes=("m", "k"), abi=True)
        activation_view = T.view(Activation, shape=(K,), encoding=partner, axes=("k",), abi=True)
        if format in ("IQ1_S", "IQ1_M", "IQ2_S", "IQ2_XS", "IQ2_XXS"):
            gt = T.view(Grid, shape=(grid_size // 8, 8), encoding=F.I8X8, axes=("grid_entry", "grid_payload"), abi=True)
        elif format in ("IQ3_S", "IQ3_XXS"):
            gt = T.view(Grid, shape=(grid_size // 4, 4), encoding=F.I8X4, axes=("grid_entry", "grid_payload"), abi=True)
        if format in ("IQ2_XS", "IQ2_XXS", "IQ3_XXS"):
            st = T.view(Signs, shape=(128, 8), encoding=F.I8X8, axes=("sign_entry", "sign_payload"), abi=True)
        if codebook_size:
            cbv = T.view(Codebook, shape=(codebook_size,), axes=("code",), abi=True)
        output = T.view(Output, shape=(M,), axes=("m",), abi=True)

        with T.Kernel(num_chunks, cpu_num_threads=cpu_num_threads) as pid:
            grid = gt.values if format in ("IQ1_S", "IQ1_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S", "IQ3_XXS") else Grid
            signs = st.values if format in ("IQ2_XS", "IQ2_XXS", "IQ3_XXS") else Signs
            codebook = T.load(cbv) if codebook_size else Codebook
            if num_chunks == 1:
                with T.level.rows(M, group=rows) as row:
                    total = T.state(() if single else (rows,), "float32", init=0)
                    with T.level.blocks(K, extent=block) as part:
                        weight = T.load(weights[0, part]) if single else T.load(weights[row, part])
                        accumulate(
                            weight, activation_view, part, total, rows, format, partner, grid, signs, codebook, Scale, HalfBits, Powers, single=single
                        )
                    T.copy(total, output[0] if single else output[row])
            else:
                for chunk_iv in T.serial(num_chunks):
                    if chunk_iv == pid:
                        w_sub = weights[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m, :]
                        o_sub = output[chunk_iv * chunk_m : (chunk_iv + 1) * chunk_m]
                        with T.level.rows(chunk_m, group=rows) as row:
                            total = T.state((rows,), "float32", init=0)
                            with T.level.blocks(K, extent=block) as part:
                                weight = T.load(w_sub[row, part])
                                accumulate(
                                    weight,
                                    activation_view,
                                    part,
                                    total,
                                    rows,
                                    format,
                                    partner,
                                    grid,
                                    signs,
                                    codebook,
                                    Scale,
                                    HalfBits,
                                    Powers,
                                    single=False,
                                )
                            T.copy(total, o_sub[row])

    return main


@tilelang.jit(target="weft")
def projection(
    M,
    N,
    K,
    format="Q4_0",
    activation="Q8_0",
    rows=4,
    extreme_policy="first",
    inverse_policy="reciprocal",
    scale_groups=1,
    cpu_num_threads=0,
):
    encoding, partner = getattr(F, format), getattr(F, activation)
    block = encoding.schema.elements
    act_elements = partner.schema.elements
    quant_chunk = 256 if act_elements == 256 else 32
    grid_size, signs_size, codebook_size, scale_size, half_size, powers_size = table_sizes(format)
    col_rows = _projection_col_rows(N, rows, encoding, grid_size, codebook_size, powers_size)
    num_chunks = _pick_chunks(N // col_rows)
    chunk_cols = N // num_chunks
    weight_bytes = K // block * (encoding.schema.storage_bits // 8)
    activation_bytes = K // act_elements * (partner.schema.storage_bits // 8)
    short_affine = format in ("Q4_1", "Q5_1")
    k_affine = format in ("Q2_K", "Q4_K", "Q5_K")
    corr_grps = 16 if format == "Q2_K" else 8
    grp_size_256 = 16 if format in ("Q2_K", "Q3_K", "IQ1_M", "IQ2_XS", "IQ2_S") else 32
    grps_256 = 256 // grp_size_256

    @T.prim_func
    def main(
        Weights: T.Tensor((N, weight_bytes), "uint8"),
        Activation: T.Tensor((M, K), "float32"),
        Quantized: T.Tensor((M, activation_bytes), "uint8"),
        Output: T.Tensor((M, N), "float32"),
        Grid: T.Tensor((grid_size,), "int8"),
        Signs: T.Tensor((signs_size,), "int8"),
        Codebook: T.Tensor((codebook_size,), "int8"),
        Scale: T.Tensor((scale_size,), "float32"),
        HalfBits: T.Tensor((half_size,), "float32"),
        Powers: T.Tensor((powers_size,), "uint32"),
    ):
        T.func_attr({"tir.noalias": True, "tl.barrier_split": M})
        weights = T.view(Weights, shape=(N, K), encoding=encoding, axes=("n", "k"), abi=True)
        source = T.view(Activation, shape=(M, K), axes=("m", "k"), abi=True)
        quantized = T.view(Quantized, shape=(M, K), encoding=partner, axes=("m", "k"), abi=True)
        if format in ("IQ1_S", "IQ1_M", "IQ2_S", "IQ2_XS", "IQ2_XXS"):
            gt = T.view(Grid, shape=(grid_size // 8, 8), encoding=F.I8X8, axes=("grid_entry", "grid_payload"), abi=True)
        elif format in ("IQ3_S", "IQ3_XXS"):
            gt = T.view(Grid, shape=(grid_size // 4, 4), encoding=F.I8X4, axes=("grid_entry", "grid_payload"), abi=True)
        if format in ("IQ2_XS", "IQ2_XXS", "IQ3_XXS"):
            st = T.view(Signs, shape=(128, 8), encoding=F.I8X8, axes=("sign_entry", "sign_payload"), abi=True)
        if codebook_size:
            cbv = T.view(Codebook, shape=(codebook_size,), axes=("code",), abi=True)
        output = T.view(Output, shape=(M, N), axes=("m", "n"), abi=True)

        with T.Kernel(M + num_chunks, cpu_num_threads=cpu_num_threads, grain=1) as pid:
            if pid < M:
                quantize_single_row(
                    source, quantized, pid, K, activation, act_elements, extreme_policy, inverse_policy, "rne", quant_chunk
                )
            else:
                target_chunk = pid - M
                grid = gt.values if format in ("IQ1_S", "IQ1_M", "IQ2_S", "IQ2_XS", "IQ2_XXS", "IQ3_S", "IQ3_XXS") else Grid
                signs = st.values if format in ("IQ2_XS", "IQ2_XXS", "IQ3_XXS") else Signs
                codebook = T.load(cbv) if codebook_size else Codebook
                for chunk_iv in T.serial(num_chunks):
                    if chunk_iv == target_chunk:
                        w_sub = weights[chunk_iv * chunk_cols : (chunk_iv + 1) * chunk_cols, :] if num_chunks > 1 else weights
                        o_sub = output[:, chunk_iv * chunk_cols : (chunk_iv + 1) * chunk_cols] if num_chunks > 1 else output
                        with T.level.cols(chunk_cols, group=col_rows) as col:
                            if M == 1:
                                total = T.state((col_rows,), "float32", init=0)
                                with T.level.blocks(K, extent=block) as part:
                                    weight = T.load(w_sub[col, part])
                                    accumulate(
                                        weight,
                                        quantized[0, :],
                                        part,
                                        total,
                                        col_rows,
                                        format,
                                        partner,
                                        grid,
                                        signs,
                                        codebook,
                                        Scale,
                                        HalfBits,
                                        Powers,
                                        single=False,
                                    )
                                T.copy(total, o_sub[0, col])
                            elif format == "Q6_K":
                                with T.level.rows(M, group=1) as r_zero:
                                    z = T.alloc_local((1, col_rows), "float32")
                                    T.fill(z, 0)
                                    T.copy(z, o_sub[r_zero, col])
                                with T.level.blocks(K, extent=256) as part:
                                    w = T.load(w_sub[col, part])
                                    decoded = T.alloc_local((col_rows, 256), "int8")
                                    w_sc16 = T.alloc_local((col_rows, 16), "int32")
                                    wd = T.alloc_local((col_rows,), "float32")
                                    for r, k in T.Parallel(col_rows, 256):
                                        decoded[r, k] = (T.cast(w.ql[r, k], "int8") | (T.cast(w.qh[r, k], "int8") << 4)) - 32
                                    for r, g in T.Parallel(col_rows, 16):
                                        w_sc16[r, g] = T.cast(w.scales[r, g], "int32")
                                    for r in T.Parallel(col_rows):
                                        wd[r] = T.cast(w.d[r], "float32")
                                    with T.level.rows(M, group=1) as r_pt:
                                        act_blk = T.load(quantized[r_pt, part][0, :])
                                        partial = T.alloc_local((col_rows, 16), "int32")
                                        weighted = T.alloc_local((col_rows, 16), "int32")
                                        subtotal = T.alloc_local((col_rows,), "int32")
                                        T.mac_groups(decoded, act_blk.q, partial, n=16, into="int32", over="k")
                                        for r, g in T.Parallel(col_rows, 16):
                                            weighted[r, g] = partial[r, g] * w_sc16[r, g]
                                        T.reduce_sum(weighted, subtotal, dim=1)
                                        prev_2d = T.load(o_sub[r_pt, col])
                                        out_2d = T.alloc_local((1, col_rows), "float32")
                                        for r in T.Parallel(col_rows):
                                            out_2d[0, r] = prev_2d[0, r] + (wd[r] * act_blk.ds[()]) * T.cast(subtotal[r], "float32")
                                        T.copy(out_2d, o_sub[r_pt, col])
                            elif block == 32:
                                with T.level.rows(M, group=1) as r_zero:
                                    z = T.alloc_local((1, col_rows), "float32")
                                    T.fill(z, 0)
                                    T.copy(z, o_sub[r_zero, col])
                                with T.level.blocks(K, extent=32) as part:
                                    w = T.load(w_sub[col, part])
                                    wd = T.alloc_local((col_rows,), "float32")
                                    if short_affine:
                                        wm = T.alloc_local((col_rows,), "float32")
                                    for r in T.Parallel(col_rows):
                                        wd[r] = Scale[T.cast(w.e[r], "int32")] if format == "MXFP4" else T.cast(w.d[r], "float32")
                                        if short_affine:
                                            wm[r] = T.cast(w.m[r], "float32")
                                    if format in ("IQ4_NL", "MXFP4"):
                                        codes = T.load(codebook, at=w.q, bounds="in_bounds")
                                    else:
                                        codes = T.alloc_local((col_rows, 32), "int8")
                                        for r, k in T.Parallel(col_rows, 32):
                                            if format in ("Q5_0", "Q5_1"):
                                                val = T.cast(w.q[r, k], "int8") | (T.cast(w.qh[r, k], "int8") << 4)
                                                codes[r, k] = val - (16 if format == "Q5_0" else 0)
                                            else:
                                                codes[r, k] = T.cast(w.q[r, k], "int8") - (8 if format == "Q4_0" else 0)
                                    with T.level.rows(M, group=1) as r_pt:
                                        act_blk = T.load(quantized[r_pt, part][0, :])
                                        product = T.alloc_local((col_rows,), "int32")
                                        T.reduce_dot(codes, act_blk.q, product, over="k", acc_dtype="int32", engine="vector")
                                        prev_2d = T.load(o_sub[r_pt, col])
                                        out_2d = T.alloc_local((1, col_rows), "float32")
                                        for r in T.Parallel(col_rows):
                                            v = prev_2d[0, r] + (wd[r] * T.cast(act_blk.d[()], "float32")) * T.cast(product[r], "float32")
                                            if short_affine:
                                                v += wm[r] * T.cast(act_blk.s[()], "float32")
                                            out_2d[0, r] = v
                                        T.copy(out_2d, o_sub[r_pt, col])
                            elif block == 256:
                                with T.level.rows(M, group=1) as r_zero:
                                    z = T.alloc_local((1, col_rows), "float32")
                                    T.fill(z, 0)
                                    T.copy(z, o_sub[r_zero, col])
                                with T.level.blocks(K, extent=256) as part:
                                    w = T.load(w_sub[col, part])
                                    codes_raw = T.alloc_local((col_rows, grps_256, grp_size_256), "int8")
                                    w_sc_raw = T.alloc_local((col_rows, grps_256), "int32")
                                    wd_raw = T.alloc_local((col_rows,), "float32")
                                    dmin_raw = T.alloc_local((col_rows,), "float32")
                                    w_min_raw = T.alloc_local((col_rows, corr_grps), "int32")
                                    unpack_block256_i8(
                                        w,
                                        col_rows,
                                        format,
                                        grid,
                                        signs,
                                        codebook,
                                        HalfBits,
                                        codes_raw,
                                        w_sc_raw,
                                        wd_raw,
                                        dmin_raw,
                                        w_min_raw,
                                    )
                                    with T.level.rows(M, group=1) as r_pt:
                                        if col_rows * 256 <= 256:
                                            codes = T.stage(codes_raw)
                                            w_sc = T.stage(w_sc_raw)
                                            wd = T.stage(wd_raw)
                                            if k_affine:
                                                dmin = T.stage(dmin_raw)
                                                w_min = T.stage(w_min_raw)
                                        else:
                                            codes = codes_raw
                                            w_sc = w_sc_raw
                                            wd = wd_raw
                                            if k_affine:
                                                dmin = dmin_raw
                                                w_min = w_min_raw
                                        act_blk = T.load(quantized[r_pt, part][0, :])
                                        subtotal = T.alloc_local((col_rows,), "int32")
                                        values = T.reshape(act_blk.q, (grps_256, grp_size_256))
                                        products = T.alloc_local((col_rows, grps_256), "int32")
                                        weighted = T.alloc_local((col_rows, grps_256), "int32")
                                        T.reduce_dot(codes, values, products, over="lane", acc_dtype="int32", engine="vector")
                                        for r, g in T.Parallel(col_rows, grps_256):
                                            weighted[r, g] = products[r, g] * w_sc[r, g]
                                        T.reduce_sum(weighted, subtotal, dim=1)
                                        if k_affine:
                                            corrs = T.alloc_local((col_rows, corr_grps), "int32")
                                            corr_sum = T.alloc_local((col_rows,), "int32")
                                            for r, g in T.Parallel(col_rows, corr_grps):
                                                if corr_grps == 16:
                                                    corrs[r, g] = w_min[r, g] * T.cast(act_blk.bsum[g], "int32")
                                                else:
                                                    corrs[r, g] = w_min[r, g] * (
                                                        T.cast(act_blk.bsum[2 * g], "int32") + T.cast(act_blk.bsum[2 * g + 1], "int32")
                                                    )
                                            T.reduce_sum(corrs, corr_sum, dim=1)
                                        prev_2d = T.load(o_sub[r_pt, col])
                                        out_2d = T.alloc_local((1, col_rows), "float32")
                                        for r in T.Parallel(col_rows):
                                            v = prev_2d[0, r]
                                            if k_affine:
                                                v -= (dmin[r] * act_blk.ds[()]) * T.cast(corr_sum[r], "float32")
                                            v += (wd[r] * act_blk.ds[()]) * T.cast(subtotal[r], "float32")
                                            out_2d[0, r] = v
                                        T.copy(out_2d, o_sub[r_pt, col])
                            else:
                                # Q1_0 (block=128) and NVFP4 (block=64) weight-stationary over M
                                with T.level.rows(M, group=1) as r_zero:
                                    z = T.alloc_local((1, col_rows), "float32")
                                    T.fill(z, 0)
                                    T.copy(z, o_sub[r_zero, col])
                                with T.level.blocks(K, extent=block) as part:
                                    w = T.load(w_sub[col, part])
                                    if format == "Q1_0":
                                        w_q0 = T.alloc_local((col_rows, 32), "int8")
                                        w_q1 = T.alloc_local((col_rows, 32), "int8")
                                        w_q2 = T.alloc_local((col_rows, 32), "int8")
                                        w_q3 = T.alloc_local((col_rows, 32), "int8")
                                        wd = T.alloc_local((col_rows,), "float32")
                                        for r in T.Parallel(col_rows):
                                            wd[r] = T.cast(w.d[r], "float32")
                                        for r, k in T.Parallel(col_rows, 32):
                                            w_q0[r, k] = T.cast(w.q[r, T.cast(k, "uint8")], "int8") * T.int8(2) - T.int8(1)
                                            w_q1[r, k] = T.cast(w.q[r, T.cast(32 + k, "uint8")], "int8") * T.int8(2) - T.int8(1)
                                            w_q2[r, k] = T.cast(w.q[r, T.cast(64 + k, "uint8")], "int8") * T.int8(2) - T.int8(1)
                                            w_q3[r, k] = T.cast(w.q[r, T.cast(96 + k, "uint8")], "int8") * T.int8(2) - T.int8(1)
                                    else:
                                        dec_64 = T.load(codebook, at=w.q, bounds="in_bounds")
                                        dec_4d = T.reshape(dec_64, (col_rows, 2, 2, 16))
                                        w_h0 = T.alloc_local((col_rows, 2, 16), "int8")
                                        w_h1 = T.alloc_local((col_rows, 2, 16), "int8")
                                        w_sc4 = T.alloc_local((col_rows, 4), "float32")
                                        for r, h, k in T.Parallel(col_rows, 2, 16):
                                            w_h0[r, h, k] = dec_4d[r, 0, h, k]
                                            w_h1[r, h, k] = dec_4d[r, 1, h, k]
                                        for r, g in T.Parallel(col_rows, 4):
                                            w_sc4[r, g] = Scale[T.cast(w.d[r, g], "int32")]
                                    with T.level.rows(M, group=1) as r_pt:
                                        acc_row = T.load(o_sub[r_pt, col])
                                        s_idx = T.alloc_local((1,), "int32")
                                        s_idx[0] = 0
                                        with T.level.subtiles(part, extent=32) as sub:
                                            act_sub = T.load(quantized[r_pt, sub][0, :])
                                            if format == "Q1_0":
                                                w_s = T.alloc_local((col_rows, 32), "int8")
                                                for r, k in T.Parallel(col_rows, 32):
                                                    w_s[r, k] = T.if_then_else(
                                                        s_idx[0] < 2,
                                                        T.if_then_else(s_idx[0] == 0, w_q0[r, k], w_q1[r, k]),
                                                        T.if_then_else(s_idx[0] == 2, w_q2[r, k], w_q3[r, k]),
                                                    )
                                                partial = T.alloc_local((col_rows,), "int32")
                                                T.reduce_dot(w_s, act_sub.q, partial, over="k", acc_dtype="int32", engine="vector")
                                                for r in T.Parallel(col_rows):
                                                    acc_row[0, r] += wd[r] * T.cast(act_sub.d[()], "float32") * T.cast(partial[r], "float32")
                                            else:
                                                x_sub = T.reshape(act_sub.q, (2, 16))
                                                w_sub2 = T.alloc_local((col_rows, 2, 16), "int8")
                                                for r, h, k in T.Parallel(col_rows, 2, 16):
                                                    w_sub2[r, h, k] = T.if_then_else(s_idx[0] == 0, w_h0[r, h, k], w_h1[r, h, k])
                                                prods = T.alloc_local((col_rows, 2), "int32")
                                                T.reduce_dot(w_sub2, x_sub, prods, over="k", acc_dtype="int32", engine="vector")
                                                for r in T.Parallel(col_rows):
                                                    sc0 = T.if_then_else(s_idx[0] == 0, w_sc4[r, 0], w_sc4[r, 2])
                                                    sc1 = T.if_then_else(s_idx[0] == 0, w_sc4[r, 1], w_sc4[r, 3])
                                                    acc_row[0, r] += T.cast(act_sub.d[()], "float32") * (
                                                        sc0 * T.cast(prods[r, 0], "float32")
                                                        + sc1 * T.cast(prods[r, 1], "float32")
                                                    )
                                            s_idx[0] = s_idx[0] + 1
                                        T.copy(acc_row, o_sub[r_pt, col])

    return main
