"""Unified declarative GGML block decode and quantized partial-sum macros."""

from tilelang import language as T


@T.macro
def ternary_digits(record, result, rows, width=256, offset=0):
    q, high = record.q, record.qh
    for r, lane in T.Parallel(rows, width):
        k = T.uint16(offset) + T.cast(lane, "uint16")
        idx = T.if_then_else(k < T.uint16(160), k % T.uint16(32), T.uint16(32) + k % T.uint16(16))
        packed = T.if_then_else(k < T.uint16(240), q[r, idx], high[r, k % T.uint16(4)])
        digit = T.if_then_else(
            k < T.uint16(160),
            k // T.uint16(32),
            T.if_then_else(k < T.uint16(240), (k - T.uint16(160)) // T.uint16(16), (k - T.uint16(240)) // T.uint16(4)),
        )
        power = T.if_then_else(
            digit == 0,
            T.uint8(1),
            T.if_then_else(
                digit == 1,
                T.uint8(3),
                T.if_then_else(digit == 2, T.uint8(9), T.if_then_else(digit == 3, T.uint8(27), T.uint8(81))),
            ),
        )
        wrapped = T.cast(power * packed, "uint8")
        result[r, lane] = T.cast(T.cast(wrapped, "uint16") * T.uint16(3) >> T.uint16(8), "uint2")


@T.macro
def decode_dequantize(record, result, rows, format, elements, offset=0, width=None, code_dtype="int32"):
    width = elements if width is None else width
    if format == "Q6_K":
        q, high, scales, d = record.ql, record.qh, record.scales, record.d
    elif format == "Q8_K":
        q, d = record.q, record.ds
    else:
        q, d = record.q, record.d
    if format in ("Q5_0", "Q5_1", "Q5_K"):
        high = record.qh
    if format in ("Q4_1", "Q5_1"):
        minimum = record.m
    if format == "Q2_K":
        scales, dmin = record.scales, record.dmin
    if format == "Q3_K":
        high, scale_low, scale_high = record.hmask, record.scale_low, record.scale_high
    if format in ("Q4_K", "Q5_K"):
        scales, minimum, dmin = record.sc, record.m, record.dmin
    idx_dt = "uint8" if elements <= 256 else "uint16"
    for r, lane in T.Parallel(rows, width):
        k = T.cast(offset, idx_dt) + T.cast(lane, idx_dt)
        if format == "Q1_0":
            value = T.cast(q[r, k], "int8") * T.int8(2) - T.int8(1)
        elif format == "TQ2_0":
            value = T.cast(q[r, k], "int8") - T.int8(1)
        elif format in ("Q5_0", "Q5_1"):
            packed = T.cast(q[r, k], "uint8") | (T.cast(high[r, k], "uint8") << T.uint8(4))
            value = T.cast(packed, code_dtype) - (T.cast(16, code_dtype) if format == "Q5_0" else T.cast(0, code_dtype))
        elif format == "Q3_K":
            value = T.cast(q[r, k], code_dtype) - (T.cast(1, code_dtype) - T.cast(high[r, k], code_dtype)) * T.cast(4, code_dtype)
        elif format == "Q5_K":
            value = T.cast(q[r, k], code_dtype) | (T.cast(high[r, k], code_dtype) << T.cast(4, code_dtype))
        elif format == "Q6_K":
            value = (T.cast(q[r, k], code_dtype) | (T.cast(high[r, k], code_dtype) << T.cast(4, code_dtype))) - T.cast(32, code_dtype)
        else:
            value = T.cast(q[r, k], code_dtype) - (T.cast(8, code_dtype) if format == "Q4_0" else T.cast(0, code_dtype))
        if format == "Q2_K":
            meta = T.cast(scales[r, k // 16], "int32")
            result[r, lane] = T.cast(d[r], "float32") * T.cast((meta & 15) * value, "float32") - T.cast(dmin[r], "float32") * T.cast(
                meta >> 4, "float32"
            )
        elif format == "Q3_K":
            sc = (T.cast(scale_low[r, k // 16], "int32") | (T.cast(scale_high[r, k // 16], "int32") << 4)) - 32
            result[r, lane] = T.cast(d[r], "float32") * T.cast(sc * value, "float32")
        elif format in ("Q4_K", "Q5_K"):
            result[r, lane] = T.cast(d[r], "float32") * T.cast(scales[r, k // 32], "float32") * T.cast(value, "float32") - T.cast(
                dmin[r], "float32"
            ) * T.cast(minimum[r, k // 32], "float32")
        elif format == "Q6_K":
            sc = T.cast(scales[r, k // 16], "int32")
            result[r, lane] = T.cast(d[r], "float32") * T.cast(sc * value, "float32")
        elif format in ("Q4_1", "Q5_1"):
            result[r, lane] = T.cast(d[r], "float32") * T.cast(value, "float32") + T.cast(minimum[r], "float32")
        else:
            result[r, lane] = T.cast(d[r], "float32") * T.cast(value, "float32")


@T.macro
def decode_codebook(record, result, rows, format, elements, Grid, Signs, Codebook, Scale, HalfBits, offset=0, width=None):
    width = elements if width is None else width
    if format == "IQ4_NL":
        q, d = record.q, record.d
        for r, lane in T.Parallel(rows, width):
            k = T.uint8(offset) + T.cast(lane, "uint8")
            result[r, lane] = T.cast(d[r], "float32") * T.cast(Codebook[T.cast(q[r, k], "int32")], "float32")
    elif format == "IQ1_S":
        q, high, d = record.q, record.qh, record.d
        entries = width // 8
        indices = T.alloc_local((rows, entries, 8), "uint16")
        factors = T.alloc_local((rows, entries), "float32")
        deltas = T.alloc_local((rows, entries), "float32")
        for r, entry in T.Parallel(rows, entries):
            e = T.uint16(offset // 8) + T.cast(entry, "uint16")
            meta = T.cast(high[r, e // T.uint16(4)], "uint16")
            deltas[r, entry] = T.if_then_else(meta & T.uint16(32768) != T.uint16(0), -0.125, 0.125)
            factors[r, entry] = T.cast(d[r], "float32") * T.cast(((meta >> T.uint16(12)) & T.uint16(7)) * T.uint16(2) + T.uint16(1), "float32")
        for r, entry, payload in T.Parallel(rows, entries, 8):
            e = T.uint16(offset // 8) + T.cast(entry, "uint16")
            meta = T.cast(high[r, e // T.uint16(4)], "uint16")
            idx = T.cast(q[r, e], "uint16") | (((meta >> ((e % T.uint16(4)) * T.uint16(3))) & T.uint16(7)) << T.uint16(8))
            indices[r, entry, payload] = idx * T.uint16(8) + T.cast(payload, "uint16")
        selected = T.load(Grid, at=indices, bounds="in_bounds")
        decoded = T.alloc_local((rows, entries, 8), "float32")
        for r, entry, payload in T.Parallel(rows, entries, 8):
            decoded[r, entry, payload] = factors[r, entry] * (T.cast(selected[r, entry, payload], "float32") + deltas[r, entry])
        flat = T.reshape(decoded, (rows, width))
        T.copy(flat, result)
    elif format == "IQ1_M":
        q, high, scales = record.q, record.qh, record.scales
        for r, lane in T.Parallel(rows, width):
            k = T.uint8(offset) + T.cast(lane, "uint8")
            entry, payload = k // 8, k % 8
            sc0 = T.cast(scales[r, 0], "uint32") | (T.cast(scales[r, 1], "uint32") << 8)
            sc1 = T.cast(scales[r, 2], "uint32") | (T.cast(scales[r, 3], "uint32") << 8)
            sc2 = T.cast(scales[r, 4], "uint32") | (T.cast(scales[r, 5], "uint32") << 8)
            sc3 = T.cast(scales[r, 6], "uint32") | (T.cast(scales[r, 7], "uint32") << 8)
            bits = (sc0 >> 12) | ((sc1 >> 8) & 240) | ((sc2 >> 4) & 3840) | (sc3 & 61440)
            meta = T.cast(high[r, entry // 2], "uint32") >> (entry % 2 * 4)
            idx = T.cast(q[r, entry], "uint32") | ((meta & 7) << 8)
            grp = entry // 4
            sc = T.cast(scales[r, grp // 2 * 2], "uint32") | (T.cast(scales[r, grp // 2 * 2 + 1], "uint32") << 8)
            shift = grp % 2 * 6 + entry % 4 // 2 * 3
            scale = HalfBits[bits] * T.cast(((sc >> shift) & 7) * 2 + 1, "float32")
            delta = T.if_then_else(meta & 8 != 0, -0.125, 0.125)
            result[r, lane] = scale * (T.cast(Grid[idx * 8 + payload], "float32") + delta)
    elif format == "IQ2_S":
        q, high, signs, scales, d = record.q, record.qh, record.signs, record.scales, record.d
        for r, lane in T.Parallel(rows, width):
            k = T.uint8(offset) + T.cast(lane, "uint8")
            entry, payload = k // 8, k % 8
            idx = T.cast(q[r, entry], "uint32") | (((T.cast(high[r, entry // 4], "uint32") >> (entry % 4 * 2)) & 3) << 8)
            sign = 1 - T.cast(signs[r, k], "int32") * 2
            sc = (T.cast(scales[r, entry // 4], "uint32") >> (entry % 4 // 2 * 4)) & 15
            scale = T.cast(d[r], "float32") * (0.5 + T.cast(sc, "float32")) * 0.25
            result[r, lane] = scale * T.cast(T.cast(Grid[idx * 8 + payload], "int32") * sign, "float32")
    elif format in ("IQ2_XS", "IQ2_XXS"):
        q, d = record.q, record.d
        if format == "IQ2_XS":
            scales = record.scales
        entries = width // 8
        grid_entries = T.alloc_local((rows, entries), "uint16")
        sign_entries = T.alloc_local((rows, entries), "uint16")
        grid_indices = T.alloc_local((rows, entries, 8), "uint16")
        sign_indices = T.alloc_local((rows, entries, 8), "uint16")
        factors = T.alloc_local((rows, entries), "float32")
        for r, local in T.Parallel(rows, entries):
            entry = T.uint32(offset // 8) + T.cast(local, "uint32")
            if format == "IQ2_XS":
                word = T.cast(q[r, entry], "uint32")
                idx, sidx = word & 511, word >> 9
                sc = (T.cast(scales[r, entry // 4], "uint32") >> (entry % 4 // 2 * 4)) & 15
            else:
                grp = entry // 4
                meta = T.cast(q[r, grp * 4 + 2], "uint32") | (T.cast(q[r, grp * 4 + 3], "uint32") << 16)
                word = T.cast(q[r, grp * 4 + entry % 4 // 2], "uint32")
                idx = (word >> (entry % 2 * 8)) & 255
                sidx = (meta >> (entry % 4 * 7)) & 127
                sc = meta >> 28
            grid_entries[r, local], sign_entries[r, local] = T.cast(idx, "uint16"), T.cast(sidx, "uint16")
            factors[r, local] = T.cast(d[r], "float32") * (0.5 + T.cast(sc, "float32")) * 0.25
        for r, entry, payload in T.Parallel(rows, entries, 8):
            grid_indices[r, entry, payload] = grid_entries[r, entry] * T.uint16(8) + T.cast(payload, "uint16")
            sign_indices[r, entry, payload] = sign_entries[r, entry] * T.uint16(8) + T.cast(payload, "uint16")
        values = T.load(Grid, at=grid_indices, bounds="in_bounds")
        signs = T.load(Signs, at=sign_indices, bounds="in_bounds")
        decoded = T.alloc_local((rows, entries, 8), "float32")
        for r, entry, payload in T.Parallel(rows, entries, 8):
            decoded[r, entry, payload] = factors[r, entry] * T.cast(
                T.cast(values[r, entry, payload], "int32") * T.cast(signs[r, entry, payload], "int32"), "float32"
            )
        flat = T.reshape(decoded, (rows, width))
        T.copy(flat, result)
    elif format == "IQ3_S":
        q, high, signs, scales, d = record.q, record.qh, record.signs, record.scales, record.d
        for r, lane in T.Parallel(rows, width):
            k = T.uint8(offset) + T.cast(lane, "uint8")
            entry, payload = k // 4, k % 4
            idx = T.cast(q[r, entry], "uint32") | (T.cast(high[r, entry], "uint32") << 8)
            sign = 1 - T.cast(signs[r, k], "int32") * 2
            scale = T.cast(d[r], "float32") * T.cast(T.cast(scales[r, entry // 8], "int32") * 2 + 1, "float32")
            result[r, lane] = scale * T.cast(T.cast(Grid[idx * 4 + payload], "int32") * sign, "float32")
    elif format == "IQ3_XXS":
        q, meta, d = record.q, record.metadata, record.d
        entries = width // 4
        grid_entries = T.alloc_local((rows, entries), "uint32")
        sign_entries = T.alloc_local((rows, entries), "uint32")
        factors = T.alloc_local((rows, entries), "float32")
        grid_indices = T.alloc_local((rows, entries, 4), "uint32")
        sign_indices = T.alloc_local((rows, entries, 4), "uint32")
        for r, local in T.Parallel(rows, entries):
            entry = T.uint32(offset // 4) + T.cast(local, "uint32")
            mword = T.cast(meta[r, entry // T.uint32(8)], "uint32")
            grid_entries[r, local] = T.cast(q[r, entry], "uint32")
            sidx = (mword >> (entry % T.uint32(8) // T.uint32(2) * T.uint32(7))) & T.uint32(127)
            sign_entries[r, local] = sidx * T.uint32(8) + entry % T.uint32(2) * T.uint32(4)
            factors[r, local] = T.cast(d[r], "float32") * (0.5 + T.cast(mword >> T.uint32(28), "float32")) * 0.5
        for r, entry, payload in T.Parallel(rows, entries, 4):
            grid_indices[r, entry, payload] = grid_entries[r, entry] * T.uint32(4) + T.cast(payload, "uint32")
            sign_indices[r, entry, payload] = sign_entries[r, entry] + T.cast(payload, "uint32")
        values = T.load(Grid, at=grid_indices, bounds="in_bounds")
        signs = T.load(Signs, at=sign_indices, bounds="in_bounds")
        decoded = T.alloc_local((rows, entries, 4), "float32")
        for r, entry, payload in T.Parallel(rows, entries, 4):
            decoded[r, entry, payload] = factors[r, entry] * T.cast(
                T.cast(values[r, entry, payload], "int32") * T.cast(signs[r, entry, payload], "int32"), "float32"
            )
        flat = T.reshape(decoded, (rows, width))
        T.copy(flat, result)
    elif format == "IQ4_XS":
        q, low, high, d = record.q, record.scales_l, record.scales_h, record.d
        for r, lane in T.Parallel(rows, width):
            k = T.uint8(offset) + T.cast(lane, "uint8")
            grp = k // 32
            sc = ((T.cast(low[r, grp // 2], "int32") >> (grp % 2 * 4)) & 15) | (((T.cast(high[r], "int32") >> (grp * 2)) & 3) << 4)
            result[r, lane] = T.cast(d[r], "float32") * T.cast(sc - 32, "float32") * T.cast(Codebook[T.cast(q[r, k], "int32")], "float32")
    elif format in ("MXFP4", "NVFP4"):
        q = record.q
        exponent = record.e if format == "MXFP4" else record.d
        for r, lane in T.Parallel(rows, width):
            k = T.uint8(offset) + T.cast(lane, "uint8")
            raw = exponent[r] if format == "MXFP4" else exponent[r, k // 16]
            result[r, lane] = Scale[T.cast(raw, "int32")] * T.cast(Codebook[T.cast(q[r, k], "int32")], "float32")
    elif format == "TQ1_0":
        codes = T.alloc_local((rows, width), "uint2")
        ternary_digits(record, codes, rows, width, offset)
        d = record.d
        for r, lane in T.Parallel(rows, width):
            result[r, lane] = T.cast(d[r], "float32") * T.cast(T.cast(codes[r, lane], "int32") - 1, "float32")


@T.macro
def q4_k_single(weight, activation, total):
    q, x, scale, minimum = weight.q, activation.q, weight.sc, weight.m
    d, dmin, ds, bsum = weight.d, weight.dmin, activation.ds, activation.bsum
    partial = T.alloc_local((64,), "int16")
    weighted = T.alloc_local((64,), "int32")
    correction = T.alloc_local((8,), "int32")
    product_sum = T.alloc_local((1,), "int32")
    correction_sum = T.alloc_local((1,), "int32")
    T.mac_groups(q, x, partial, n=4, into="int16", over="k")
    for group in T.Parallel(64):
        weighted[group] = T.cast(partial[group], "int32") * T.cast(scale[group // 8], "int32")
    for group in T.Parallel(8):
        correction[group] = T.cast(minimum[group], "int32") * (T.cast(bsum[2 * group], "int32") + T.cast(bsum[2 * group + 1], "int32"))
    T.reduce_sum(weighted, product_sum, dim=0)
    T.reduce_sum(correction, correction_sum, dim=0)
    total[()] -= (ds[()] * T.cast(dmin[()], "float32")) * T.cast(correction_sum[0], "float32")
    total[()] += (ds[()] * T.cast(d[()], "float32")) * T.cast(product_sum[0], "float32")


@T.macro
def q4_k(weight, activation, total, rows, acc_dtype="float32"):
    q, x, scale, minimum = weight.q, activation.q, weight.sc, weight.m
    d, dmin, ds, bsum = weight.d, weight.dmin, activation.ds, activation.bsum
    partial = T.alloc_local((rows, 64), "int16")
    weighted = T.alloc_local((rows, 64), "int32")
    corrections = T.alloc_local((rows, 8), "int32")
    product_sum = T.alloc_local((rows,), "int32")
    correction_sum = T.alloc_local((rows,), "int32")
    T.mac_groups(q, x, partial, n=4, into="int16", over="k")
    for r, group in T.Parallel(rows, 64):
        weighted[r, group] = T.cast(partial[r, group], "int32") * T.cast(scale[r, group // 8], "int32")
    for r, group in T.Parallel(rows, 8):
        corrections[r, group] = T.cast(minimum[r, group], "int32") * (T.cast(bsum[2 * group], "int32") + T.cast(bsum[2 * group + 1], "int32"))
    T.reduce_sum(weighted, product_sum, dim=1)
    T.reduce_sum(corrections, correction_sum, dim=1)
    for r in T.Parallel(rows):
        total[r] -= (ds[()] * T.cast(dmin[r], acc_dtype)) * T.cast(correction_sum[r], acc_dtype)
        total[r] += (ds[()] * T.cast(d[r], acc_dtype)) * T.cast(product_sum[r], acc_dtype)


@T.macro
def q6_k_single(weight, activation, total):
    low, high, scales, d = weight.ql, weight.qh, weight.scales, weight.d
    x, ds = activation.q, activation.ds
    decoded = T.alloc_local((256,), "int8")
    partial = T.alloc_local((16,), "int32")
    weighted = T.alloc_local((16,), "int32")
    subtotal = T.alloc_local((1,), "int32")
    for k in T.Parallel(256):
        decoded[k] = (T.cast(low[k], "int8") | (T.cast(high[k], "int8") << 4)) - 32
    T.mac_groups(decoded, x, partial, n=16, into="int32", over="k")
    for group in T.Parallel(16):
        weighted[group] = partial[group] * T.cast(scales[group], "int32")
    T.reduce_sum(weighted, subtotal, dim=0)
    total[()] += (T.cast(d[()], "float32") * ds[()]) * T.cast(subtotal[0], "float32")


@T.macro
def q6_k(weight, activation, total, rows, acc_dtype="float32"):
    low, high, scales, d = weight.ql, weight.qh, weight.scales, weight.d
    x, ds = activation.q, activation.ds
    decoded = T.alloc_local((rows, 256), "int8")
    partial = T.alloc_local((rows, 16), "int32")
    weighted = T.alloc_local((rows, 16), "int32")
    subtotal = T.alloc_local((rows,), "int32")
    for r, k in T.Parallel(rows, 256):
        decoded[r, k] = (T.cast(low[r, k], "int8") | (T.cast(high[r, k], "int8") << 4)) - 32
    T.mac_groups(decoded, x, partial, n=16, into="int32", over="k")
    for r, group in T.Parallel(rows, 16):
        weighted[r, group] = partial[r, group] * T.cast(scales[r, group], "int32")
    T.reduce_sum(weighted, subtotal, dim=1)
    for r in T.Parallel(rows):
        total[r] += (T.cast(d[r], acc_dtype) * ds[()]) * T.cast(subtotal[r], acc_dtype)


@T.macro
def dot_block32(weight, activation, total, rows, format, Codebook, Scale):
    q, x, xd = weight.q, activation.q, activation.d
    d = weight.e if format == "MXFP4" else weight.d
    if format in ("Q5_0", "Q5_1"):
        high = weight.qh
    if format in ("Q4_1", "Q5_1"):
        minimum, activation_sum = weight.m, activation.s
    product = T.alloc_local((rows,), "int32")
    if format in ("IQ4_NL", "MXFP4"):
        codes = T.load(Codebook, at=q, bounds="in_bounds")
    else:
        codes = T.alloc_local((rows, 32), "int8")
        for r, k in T.Parallel(rows, 32):
            if format in ("Q5_0", "Q5_1"):
                value = T.cast(q[r, k], "int8") | (T.cast(high[r, k], "int8") << 4)
                codes[r, k] = value - (16 if format == "Q5_0" else 0)
            else:
                codes[r, k] = T.cast(q[r, k], "int8") - (8 if format == "Q4_0" else 0)
    T.reduce_dot(codes, x, product, over="k", acc_dtype="int32", engine="vector")
    for r in T.Parallel(rows):
        scale = Scale[T.cast(d[r], "int32")] if format == "MXFP4" else T.cast(d[r], "float32")
        total[r] += (scale * T.cast(xd[()], "float32")) * T.cast(product[r], "float32")
        if format in ("Q4_1", "Q5_1"):
            total[r] += T.cast(minimum[r], "float32") * T.cast(activation_sum[()], "float32")


@T.macro
def dot_block256(weight, activation, total, rows, format):
    q, x, xd = weight.q, activation.q, activation.ds
    d = weight.ds if format == "Q8_K" else weight.d
    if format == "Q2_K":
        scales, dmin, sums = weight.scales, weight.dmin, activation.bsum
    elif format == "Q3_K":
        high, low_scale, high_scale = weight.hmask, weight.scale_low, weight.scale_high
    elif format == "Q5_K":
        high, scales, minimum, dmin, sums = weight.qh, weight.sc, weight.m, weight.dmin, activation.bsum
    group = 16 if format in ("Q2_K", "Q3_K") else 32 if format == "Q5_K" else 256
    codes = T.alloc_local((rows, 256 // group, group), "int8")
    values = T.alloc_local((256 // group, group), "int8")
    products = T.alloc_local((rows, 256 // group), "int32")
    weighted = T.alloc_local((rows, 256 // group), "int32")
    subtotal = T.alloc_local((rows,), "int32")
    for g, k in T.Parallel(256 // group, group):
        coord = T.cast(k, "uint8") if group == 256 else T.cast(g, "uint8") * T.uint8(group) + T.cast(k, "uint8")
        values[g, k] = x[coord]
    for r, g, k in T.Parallel(rows, 256 // group, group):
        coord = T.cast(k, "uint8") if group == 256 else T.cast(g, "uint8") * T.uint8(group) + T.cast(k, "uint8")
        if format == "Q3_K":
            codes[r, g, k] = T.cast(q[r, coord], "int8") - (1 - T.cast(high[r, coord], "int8")) * 4
        elif format == "Q5_K":
            codes[r, g, k] = T.cast(q[r, coord], "int8") | (T.cast(high[r, coord], "int8") << 4)
        else:
            codes[r, g, k] = T.cast(q[r, coord], "int8") - (1 if format == "TQ2_0" else 0)
    T.reduce_dot(codes, values, products, over="k", acc_dtype="int32", engine="vector")
    for r, g in T.Parallel(rows, 256 // group):
        if format == "Q2_K":
            weighted[r, g] = products[r, g] * (T.cast(scales[r, g], "int32") & 15)
        elif format == "Q3_K":
            sc = (T.cast(low_scale[r, g], "int32") | (T.cast(high_scale[r, g], "int32") << 4)) - 32
            weighted[r, g] = products[r, g] * sc
        elif format == "Q5_K":
            weighted[r, g] = products[r, g] * T.cast(scales[r, g], "int32")
        else:
            weighted[r, g] = products[r, g]
    T.reduce_sum(weighted, subtotal, dim=1)
    if format in ("Q2_K", "Q5_K"):
        corrections = T.alloc_local((rows, 256 // group), "int32")
        correction_sum = T.alloc_local((rows,), "int32")
        for r, g in T.Parallel(rows, 256 // group):
            if format == "Q2_K":
                corrections[r, g] = (T.cast(scales[r, g], "int32") >> 4) * T.cast(sums[g], "int32")
            else:
                corrections[r, g] = T.cast(minimum[r, g], "int32") * (T.cast(sums[2 * g], "int32") + T.cast(sums[2 * g + 1], "int32"))
        T.reduce_sum(corrections, correction_sum, dim=1)
        for r in T.Parallel(rows):
            total[r] -= (T.cast(xd[()], "float32") * T.cast(dmin[r], "float32")) * T.cast(correction_sum[r], "float32")
    for r in T.Parallel(rows):
        total[r] += (T.cast(xd[()], "float32") * T.cast(d[r], "float32")) * T.cast(subtotal[r], "float32")


@T.macro
def dot_iq2_indexed(weight, activation, total, rows, format, Grid, Signs):
    q, d, x, xd = weight.q, weight.d, activation.q, activation.ds
    if format == "IQ2_XS":
        scales = weight.scales
    for r in T.unroll(rows):
        integer = T.alloc_var("int32", init=0)
        for group in T.unroll(16 if format == "IQ2_XS" else 8):
            subtotal = T.alloc_var("int32", init=0)
            for pair in T.unroll(1 if format == "IQ2_XS" else 2):
                values = T.alloc_local((16,), "int8")
                grid_indices = T.alloc_local((16,), "uint16")
                sign_indices = T.alloc_local((16,), "uint16")
                codes = T.alloc_local((16,), "int8")
                products = T.alloc_local((1,), "int32")
                if format == "IQ2_XS":
                    first, second = q[r, group * 2], q[r, group * 2 + 1]
                else:
                    meta = T.cast(q[r, group * 4 + 2], "uint32") | (T.cast(q[r, group * 4 + 3], "uint32") << T.uint32(16))
                    word = q[r, group * 4 + pair]
                    first = T.cast(meta >> T.uint32(pair * 14), "uint16") & T.uint16(127)
                    second = T.cast(meta >> T.uint32(pair * 14 + 7), "uint16") & T.uint16(127)
                for k in T.Parallel(16):
                    coord = T.uint16(group * (16 if format == "IQ2_XS" else 32) + pair * 16) + T.cast(k, "uint16")
                    values[k] = x[coord]
                    half = T.cast(k, "uint16") // T.uint16(8)
                    if format == "IQ2_XS":
                        idx = (first & T.uint16(511)) * (T.uint16(1) - half) + (second & T.uint16(511)) * half
                        sidx = (first >> T.uint16(9)) * (T.uint16(1) - half) + (second >> T.uint16(9)) * half
                    else:
                        idx = (word & T.uint16(255)) * (T.uint16(1) - half) + (word >> T.uint16(8)) * half
                        sidx = first * (T.uint16(1) - half) + second * half
                    grid_indices[k] = idx * T.uint16(8) + T.cast(k, "uint16") % T.uint16(8)
                    sign_indices[k] = sidx * T.uint16(8) + T.cast(k, "uint16") % T.uint16(8)
                positive = T.load(Grid, at=grid_indices, bounds="in_bounds")
                sign = T.load(Signs, at=sign_indices, bounds="in_bounds")
                for k in T.Parallel(16):
                    codes[k] = positive[k] * sign[k]
                T.reduce_dot(codes, values, products, over="payload", acc_dtype="int32", engine="vector")
                subtotal += products[0]
            if format == "IQ2_XS":
                sc = (T.cast(scales[r, group // 2], "uint32") >> T.uint32(group % 2 * 4)) & T.uint32(15)
            else:
                meta = T.cast(q[r, group * 4 + 2], "uint32") | (T.cast(q[r, group * 4 + 3], "uint32") << T.uint32(16))
                sc = meta >> T.uint32(28)
            integer += subtotal * T.cast(sc * T.uint32(2) + T.uint32(1), "int32")
        total[r] += T.cast(integer, "float32") * (T.cast(d[r], "float32") * xd[()]) * 0.125


@T.macro
def dot_iq1(weight, activation, total, rows, format, Grid, HalfBits):
    q, high, x, xd = weight.q, weight.qh, activation.q, activation.ds
    if format == "IQ1_M":
        scales = weight.scales
    else:
        d = weight.d
    group_size = 16 if format == "IQ1_M" else 32
    groups = 256 // group_size
    codes = T.alloc_local((rows, groups, group_size), "int8")
    values = T.alloc_local((groups, group_size), "int8")
    products = T.alloc_local((rows, groups), "int32")
    weighted = T.alloc_local((rows, groups), "int32")
    subtotal = T.alloc_local((rows,), "int32")
    for group, k in T.Parallel(groups, group_size):
        values[group, k] = x[T.cast(group, "uint8") * T.uint8(group_size) + T.cast(k, "uint8")]
    for r, group, k in T.Parallel(rows, groups, group_size):
        entry, payload = group * (group_size // 8) + k // 8, k % 8
        if format == "IQ1_M":
            meta = T.cast(high[r, entry // 2], "uint32") >> (entry % 2 * 4)
            delta = 1 - T.cast((meta >> 3) & 1, "int32") * 2
        else:
            meta = T.cast(high[r, group], "uint32")
            delta = 1 - T.cast(meta >> 15, "int32") * 2
        idx = T.cast(q[r, entry], "uint32") | (((meta >> (0 if format == "IQ1_M" else entry % 4 * 3)) & 7) << 8)
        codes[r, group, k] = T.cast(T.cast(Grid[idx * 8 + payload], "int32") * 8 + delta, "int8")
    T.reduce_dot(codes, values, products, over="lane", acc_dtype="int32", engine="vector")
    for r, group in T.Parallel(rows, groups):
        if format == "IQ1_M":
            sc = T.cast(scales[r, group // 4 * 2], "uint32") | (T.cast(scales[r, group // 4 * 2 + 1], "uint32") << 8)
            scale = (sc >> (group % 4 * 3)) & 7
        else:
            scale = (T.cast(high[r, group], "uint32") >> 12) & 7
        weighted[r, group] = products[r, group] * T.cast(scale * 2 + 1, "int32")
    T.reduce_sum(weighted, subtotal, dim=1)
    for r in T.Parallel(rows):
        if format == "IQ1_M":
            sc0 = T.cast(scales[r, 0], "uint32") | (T.cast(scales[r, 1], "uint32") << 8)
            sc1 = T.cast(scales[r, 2], "uint32") | (T.cast(scales[r, 3], "uint32") << 8)
            sc2 = T.cast(scales[r, 4], "uint32") | (T.cast(scales[r, 5], "uint32") << 8)
            sc3 = T.cast(scales[r, 6], "uint32") | (T.cast(scales[r, 7], "uint32") << 8)
            bits = (sc0 >> 12) | ((sc1 >> 8) & 240) | ((sc2 >> 4) & 3840) | (sc3 & 61440)
            total[r] += T.cast(subtotal[r], "float32") * (HalfBits[bits] * xd[()]) * 0.125
        else:
            total[r] += T.cast(subtotal[r], "float32") * (T.cast(d[r], "float32") * xd[()]) * 0.125


@T.macro
def dot_scaled_lookup(weight, activation, total, rows, format, Grid, Signs, Codebook):
    q, d, x, xd = weight.q, weight.d, activation.q, activation.ds
    if format in ("IQ2_S", "IQ3_S"):
        high, signs, scales = weight.qh, weight.signs, weight.scales
    elif format == "IQ3_XXS":
        metadata = weight.metadata
    else:
        low, high = weight.scales_l, weight.scales_h
    group = 16 if format == "IQ2_S" else 32
    codes = T.alloc_local((rows, 256 // group, group), "int8")
    values = T.alloc_local((256 // group, group), "int8")
    products = T.alloc_local((rows, 256 // group), "int32")
    weighted = T.alloc_local((rows, 256 // group), "int32")
    subtotal = T.alloc_local((rows,), "int32")
    for g, lane in T.Parallel(256 // group, group):
        values[g, lane] = x[T.cast(g, "uint8") * T.uint8(group) + T.cast(lane, "uint8")]
    for r, g, lane in T.Parallel(rows, 256 // group, group):
        k = g * group + lane
        if format == "IQ2_S":
            entry, payload = k // 8, k % 8
            idx = T.cast(q[r, entry], "uint32") | (((T.cast(high[r, entry // 4], "uint32") >> (entry % 4 * 2)) & 3) << 8)
            val = T.cast(Grid[idx * 8 + payload], "int32") * (1 - T.cast(signs[r, k], "int32") * 2)
        elif format == "IQ3_S":
            entry, payload = k // 4, k % 4
            idx = T.cast(q[r, entry], "uint32") | (T.cast(high[r, entry], "uint32") << 8)
            val = T.cast(Grid[idx * 4 + payload], "int32") * (1 - T.cast(signs[r, k], "int32") * 2)
        elif format == "IQ3_XXS":
            entry, payload = k // 4, k % 4
            meta = metadata[r, entry // 8]
            sidx = (meta >> (entry % 8 // 2 * 7)) & 127
            val = T.cast(Grid[T.cast(q[r, entry], "uint32") * 4 + payload], "int32") * T.cast(Signs[sidx * 8 + entry % 2 * 4 + payload], "int32")
        else:
            val = T.cast(Codebook[T.cast(q[r, k], "int32")], "int32")
        codes[r, g, lane] = T.cast(val, "int8")
    T.reduce_dot(codes, values, products, over="lane", acc_dtype="int32", engine="vector")
    for r, g in T.Parallel(rows, 256 // group):
        if format == "IQ2_S":
            sc = ((T.cast(scales[r, g // 2], "uint32") >> (g % 2 * 4)) & 15) * 2 + 1
        elif format == "IQ3_S":
            sc = T.cast(scales[r, g], "uint32") * 2 + 1
        elif format == "IQ3_XXS":
            sc = (metadata[r, g] >> 28) * 2 + 1
        else:
            sc = ((T.cast(low[r, g // 2], "uint32") >> (g % 2 * 4)) & 15) | (((T.cast(high[r], "uint32") >> (g * 2)) & 3) << 4)
        weighted[r, g] = products[r, g] * (T.cast(sc, "int32") - (32 if format == "IQ4_XS" else 0))
    T.reduce_sum(weighted, subtotal, dim=1)
    factor = 0.125 if format == "IQ2_S" else 0.25 if format == "IQ3_XXS" else 1.0
    for r in T.Parallel(rows):
        total[r] += T.cast(subtotal[r], "float32") * (T.cast(d[r], "float32") * xd[()]) * factor


@T.macro
def dot_ternary(weight, activation, total, rows):
    d, x, xd = weight.d, activation.q, activation.ds
    digits = T.alloc_local((rows, 256), "uint2")
    ternary_digits(weight, digits, rows)
    codes = T.alloc_local((rows, 256), "int8")
    products = T.alloc_local((rows,), "int32")
    for r, k in T.Parallel(rows, 256):
        codes[r, k] = T.cast(digits[r, k], "int8") - T.int8(1)
    T.reduce_dot(codes, x, products, over="k", acc_dtype="int32", engine="vector")
    for r in T.Parallel(rows):
        total[r] += T.cast(products[r], "float32") * (T.cast(d[r], "float32") * xd[()])
