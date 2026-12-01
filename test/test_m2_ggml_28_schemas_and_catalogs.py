"""Comprehensive M2 verification across all 28 GGML schemas and all 26 benchmark catalog entrypoints."""

from __future__ import annotations

import json
import math
import struct
import numpy as np
import pytest

import tilelang
from tilelang.formats import ggml as G
from tilelang.kernels import codebook as cb_mod
from tilelang.kernels import packed as pk_mod
from tilelang.kernels import preparation as prep_mod
from tilelang.kernels import quantized as q_mod


WEIGHT_24_PARTNERS: list[tuple[str, str]] = [
    ("Q1_0", "Q8_0"),
    ("Q4_0", "Q8_0"),
    ("Q4_1", "Q8_1"),
    ("Q5_0", "Q8_0"),
    ("Q5_1", "Q8_1"),
    ("Q8_0", "Q8_0"),
    ("Q2_K", "Q8_K"),
    ("Q3_K", "Q8_K"),
    ("Q4_K", "Q8_K"),
    ("Q5_K", "Q8_K"),
    ("Q6_K", "Q8_K"),
    ("IQ1_S", "Q8_K"),
    ("IQ1_M", "Q8_K"),
    ("IQ2_XXS", "Q8_K"),
    ("IQ2_XS", "Q8_K"),
    ("IQ2_S", "Q8_K"),
    ("IQ3_XXS", "Q8_K"),
    ("IQ3_S", "Q8_K"),
    ("IQ4_NL", "Q8_0"),
    ("IQ4_XS", "Q8_K"),
    ("TQ1_0", "Q8_K"),
    ("TQ2_0", "Q8_K"),
    ("MXFP4", "Q8_0"),
    ("NVFP4", "Q8_0"),
]

AUX_4_SCHEMAS = ("Q8_1", "Q8_K", "I8X8", "I8X4")


def _extract_field_values(raw: bytes, schema, field_name: str) -> np.ndarray:
    fld = next(f for f in schema.fields if f.name == field_name)
    dt_str = str(fld.dtype)
    bits = int(dt_str[1:])
    is_signed = dt_str.startswith("i")
    base = fld.bit_offset // 8
    count = math.prod(fld.shape) if fld.shape else 1
    layouts = fld.layouts

    if len(layouts) == 1 and layouts[0]["kind"] == "natural":
        if bits == 4:
            b = np.frombuffer(raw[base : base + count // 2], dtype=np.uint8)
            out = np.empty(count, dtype=np.uint8)
            out[0::2] = b & 0xF
            out[1::2] = b >> 4
            return out.reshape(fld.shape) if fld.shape else out[0]
        np_dt = {"f16": "<f2", "f32": "<f4", "i8": "i1", "u8": "u1", "i16": "<i2", "u16": "<u2", "u32": "<u4"}[dt_str]
        arr = np.frombuffer(raw[base : base + count * (bits // 8)], dtype=np_dt).copy()
        return arr.reshape(fld.shape) if fld.shape else arr[0]

    if len(layouts) == 2 and layouts[0]["kind"] == "grouped" and layouts[1]["kind"] == "layered":
        G_sz, L_sz = int(layouts[0]["size"]), int(layouts[1]["size"])
        k = np.arange(count, dtype=np.int64)
        byte_idx = base + (k // G_sz) * L_sz + (k % L_sz)
        shift = ((k % G_sz) // L_sz) * bits
        mask = (1 << bits) - 1
        raw_u8 = np.frombuffer(raw, dtype=np.uint8)
        vals = ((raw_u8[byte_idx] >> shift) & mask).astype(np.int8 if is_signed else np.uint8)
        if is_signed and bits < 8:
            sign_bit = 1 << (bits - 1)
            vals = ((vals ^ sign_bit) - sign_bit).astype(np.int8)
        return vals.reshape(fld.shape)

    if len(layouts) == 1 and layouts[0]["kind"] == "joined":
        b = np.frombuffer(raw[base : base + 12], dtype=np.uint8)
        out = np.empty(8, dtype=np.uint8)
        if int(layouts[0]["role"]) == 0:
            out[:4] = b[:4] & 0x3F
            out[4:] = (b[8:12] & 0x0F) | ((b[:4] >> 6) << 4)
        else:
            out[:4] = b[4:8] & 0x3F
            out[4:] = (b[8:12] >> 4) | ((b[4:8] >> 6) << 4)
        return out

    raise ValueError(f"unknown field layouts: {layouts}")


def _build_tables(fmt: str, rng: np.random.Generator) -> dict[str, np.ndarray]:
    g_sz, s_sz, cb_sz, sc_sz, hb_sz, pw_sz = pk_mod.table_sizes(fmt)
    if fmt in ("IQ1_S", "IQ1_M"):
        grid = rng.choice(np.array([-1, 0, 1], dtype=np.int8), size=g_sz)
    elif g_sz:
        grid = rng.integers(1, 8, size=g_sz, dtype=np.int8)
    else:
        grid = np.zeros(0, dtype=np.int8)

    if s_sz:
        signs = np.empty((128, 8), dtype=np.int8)
        for s in range(128):
            p = bin(s).count("1") & 1
            full = s | (p << 7)
            for j in range(8):
                signs[s, j] = -1 if ((full >> j) & 1) else 1
        signs = signs.reshape(-1)
    else:
        signs = np.zeros(0, dtype=np.int8)

    if cb_sz:
        if fmt in ("MXFP4", "NVFP4"):
            codebook = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype=np.int8)
        else:
            codebook = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113], dtype=np.int8)
    else:
        codebook = np.zeros(0, dtype=np.int8)

    if sc_sz:
        scale = np.empty(256, dtype=np.float32)
        for i in range(256):
            if fmt == "NVFP4":
                e, m = (i >> 3) & 15, i & 7
                scale[i] = 0.0 if (i == 0 or i == 127) else (math.ldexp(float(m), -9) if e == 0 else math.ldexp(1.0 + m / 8.0, e - 7)) * 0.5
            else:
                bits = (0x00200000 << i) if i < 2 else ((i - 1) << 23)
                scale[i] = struct.unpack("<f", struct.pack("<I", bits & 0xFFFFFFFF))[0]
    else:
        scale = np.zeros(0, dtype=np.float32)

    half_bits = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float32) if hb_sz else np.zeros(0, dtype=np.float32)
    powers = np.array([1, 3, 9, 27, 81], dtype=np.uint32) if pw_sz else np.zeros(0, dtype=np.uint32)
    return {"Grid": grid, "Signs": signs, "Codebook": codebook, "Scale": scale, "HalfBits": half_bits, "Powers": powers}


def _make_safe_record_bytes(fmt: str, schema, rng: np.random.Generator) -> bytes:
    nbytes = schema.storage_bits // 8
    buf = bytearray(rng.integers(0, 256, size=nbytes, dtype=np.uint8).tobytes())
    # Replace f16/f32 scale fields with well-behaved finite scales (avoid random Inf/NaN)
    finite_f16 = [0.0625, 0.125, 0.25, 0.5, -0.125, -0.25]
    for fld in schema.fields:
        base = fld.bit_offset // 8
        if fld.dtype == "f16" and not fld.shape:
            buf[base : base + 2] = struct.pack("<e", float(rng.choice(finite_f16)))
        elif fld.dtype == "f32" and not fld.shape:
            buf[base : base + 4] = struct.pack("<f", float(rng.choice(finite_f16)))
    if fmt == "IQ1_M":
        # Top nibbles of scales[0..7] form a 16-bit fp16 scale; force exponent bits into finite range (0.25 = 0x3400)
        bits = struct.unpack("<H", struct.pack("<e", 0.25))[0]
        for w_idx in range(4):
            nib = (bits >> (4 * w_idx)) & 0xF
            buf[48 + 2 * w_idx + 1] = (buf[48 + 2 * w_idx + 1] & 0x0F) | (nib << 4)
    elif fmt == "MXFP4":
        buf[0] = int(rng.integers(124, 131))  # 2^-4 .. 2^2
    elif fmt == "NVFP4":
        for i in range(4):
            buf[i] = int(rng.integers(40, 72))  # finite UE4M3 range
    return bytes(buf)


def _ref_dequantize_block(fmt: str, raw: bytes, schema, tables: dict[str, np.ndarray]) -> np.ndarray:
    f = {fld.name: _extract_field_values(raw, schema, fld.name) for fld in schema.fields}
    if fmt == "Q1_0":
        return np.float32(f["d"]) * (f["q"].astype(np.float32) * 2.0 - 1.0)
    if fmt == "Q4_0":
        return np.float32(f["d"]) * (f["q"].astype(np.float32) - 8.0)
    if fmt == "Q4_1":
        return np.float32(f["d"]) * f["q"].astype(np.float32) + np.float32(f["m"])
    if fmt == "Q5_0":
        c = (f["q"] | (f["qh"] << 4)).astype(np.int32) - 16
        return np.float32(f["d"]) * c.astype(np.float32)
    if fmt == "Q5_1":
        u = (f["q"] | (f["qh"] << 4)).astype(np.float32)
        return np.float32(f["d"]) * u + np.float32(f["m"])
    if fmt in ("Q8_0", "Q8_1"):
        return np.float32(f["d"]) * f["q"].astype(np.float32)
    if fmt == "Q8_K":
        return np.float32(f["ds"]) * f["q"].astype(np.float32)
    if fmt == "Q2_K":
        sc = (f["scales"] & 0xF).repeat(16).astype(np.float32)
        m = (f["scales"] >> 4).repeat(16).astype(np.float32)
        return np.float32(f["d"]) * sc * f["q"].astype(np.float32) - np.float32(f["dmin"]) * m
    if fmt == "Q3_K":
        sc = ((f["scale_low"].astype(np.int32) | (f["scale_high"].astype(np.int32) << 4)) - 32).repeat(16)
        c = f["q"].astype(np.int32) - (1 - f["hmask"].astype(np.int32)) * 4
        return np.float32(f["d"]) * (sc * c).astype(np.float32)
    if fmt in ("Q4_K", "Q5_K"):
        u = f["q"].astype(np.int32) | ((f["qh"].astype(np.int32) << 4) if fmt == "Q5_K" else 0)
        sc = f["sc"].repeat(32).astype(np.float32)
        m = f["m"].repeat(32).astype(np.float32)
        return np.float32(f["d"]) * sc * u.astype(np.float32) - np.float32(f["dmin"]) * m
    if fmt == "Q6_K":
        c = (f["ql"].astype(np.int32) | (f["qh"].astype(np.int32) << 4)) - 32
        sc = f["scales"].astype(np.int32).repeat(16)
        return np.float32(f["d"]) * (sc * c).astype(np.float32)
    if fmt == "IQ1_S":
        out = np.empty(256, dtype=np.float32)
        for e in range(32):
            meta = int(f["qh"][e // 4])
            idx = int(f["q"][e]) | (((meta >> ((e % 4) * 3)) & 7) << 8)
            ls = ((meta >> 12) & 7) * 2 + 1
            delta = -0.125 if (meta & 0x8000) else 0.125
            out[8 * e : 8 * e + 8] = np.float32(f["d"]) * ls * (tables["Grid"][8 * idx : 8 * idx + 8].astype(np.float32) + delta)
        return out
    if fmt == "IQ1_M":
        sc_b = f["scales"].astype(np.uint32)
        w = [int(sc_b[2 * j] | (sc_b[2 * j + 1] << 8)) for j in range(4)]
        bits = (w[0] >> 12) | ((w[1] >> 8) & 0xF0) | ((w[2] >> 4) & 0xF00) | (w[3] & 0xF000)
        d_f32 = float(tables["HalfBits"][bits])
        out = np.empty(256, dtype=np.float32)
        for e in range(32):
            meta = int(f["qh"][e // 2]) >> ((e % 2) * 4)
            idx = int(f["q"][e]) | ((meta & 7) << 8)
            g = e // 2
            ls = ((w[g // 4] >> ((g % 4) * 3)) & 7) * 2 + 1
            delta = -0.125 if (meta & 8) else 0.125
            out[8 * e : 8 * e + 8] = d_f32 * ls * (tables["Grid"][8 * idx : 8 * idx + 8].astype(np.float32) + delta)
        return out
    if fmt == "IQ2_XXS":
        out = np.empty(256, dtype=np.float32)
        q = f["q"].astype(np.uint32)
        for g in range(8):
            meta = int(q[4 * g + 2] | (q[4 * g + 3] << 16))
            sc = meta >> 28
            fac = float(np.float32(f["d"])) * (0.5 + sc) * 0.25
            for ep in range(4):
                idx = (int(q[4 * g + ep // 2]) >> ((ep % 2) * 8)) & 0xFF
                sidx = (meta >> (7 * ep)) & 0x7F
                c = tables["Grid"][8 * idx : 8 * idx + 8].astype(np.int32) * tables["Signs"][8 * sidx : 8 * sidx + 8].astype(np.int32)
                out[32 * g + 8 * ep : 32 * g + 8 * ep + 8] = fac * c.astype(np.float32)
        return out
    if fmt == "IQ2_XS":
        out = np.empty(256, dtype=np.float32)
        for e in range(32):
            word = int(f["q"][e])
            idx, sidx = word & 0x1FF, word >> 9
            g = e // 2
            sc = (int(f["scales"][g // 2]) >> ((g % 2) * 4)) & 0xF
            fac = float(np.float32(f["d"])) * (0.5 + sc) * 0.25
            c = tables["Grid"][8 * idx : 8 * idx + 8].astype(np.int32) * tables["Signs"][8 * sidx : 8 * sidx + 8].astype(np.int32)
            out[8 * e : 8 * e + 8] = fac * c.astype(np.float32)
        return out
    if fmt == "IQ2_S":
        out = np.empty(256, dtype=np.float32)
        sgn = 1 - 2 * f["signs"].astype(np.int32)
        for e in range(32):
            idx = int(f["q"][e]) | (((int(f["qh"][e // 4]) >> ((e % 4) * 2)) & 3) << 8)
            g = e // 2
            sc = (int(f["scales"][g // 2]) >> ((g % 2) * 4)) & 0xF
            fac = float(np.float32(f["d"])) * (0.5 + sc) * 0.25
            c = tables["Grid"][8 * idx : 8 * idx + 8].astype(np.int32) * sgn[8 * e : 8 * e + 8]
            out[8 * e : 8 * e + 8] = fac * c.astype(np.float32)
        return out
    if fmt == "IQ3_XXS":
        out = np.empty(256, dtype=np.float32)
        for e in range(64):
            g = e // 8
            meta = int(f["metadata"][g])
            sc = meta >> 28
            fac = float(np.float32(f["d"])) * (0.5 + sc) * 0.5
            sidx = (meta >> (((e % 8) // 2) * 7)) & 0x7F
            idx = int(f["q"][e])
            s_off = 8 * sidx + (e % 2) * 4
            c = tables["Grid"][4 * idx : 4 * idx + 4].astype(np.int32) * tables["Signs"][s_off : s_off + 4].astype(np.int32)
            out[4 * e : 4 * e + 4] = fac * c.astype(np.float32)
        return out
    if fmt == "IQ3_S":
        out = np.empty(256, dtype=np.float32)
        sgn = 1 - 2 * f["signs"].astype(np.int32)
        for e in range(64):
            idx = int(f["q"][e]) | (int(f["qh"][e]) << 8)
            ls = 2 * int(f["scales"][e // 8]) + 1
            fac = float(np.float32(f["d"])) * ls
            c = tables["Grid"][4 * idx : 4 * idx + 4].astype(np.int32) * sgn[4 * e : 4 * e + 4]
            out[4 * e : 4 * e + 4] = fac * c.astype(np.float32)
        return out
    if fmt == "IQ4_NL":
        return np.float32(f["d"]) * tables["Codebook"][f["q"]].astype(np.float32)
    if fmt == "IQ4_XS":
        out = np.empty(256, dtype=np.float32)
        sh = int(f["scales_h"])
        for g in range(8):
            sl = (int(f["scales_l"][g // 2]) >> ((g % 2) * 4)) & 0xF
            sc = (sl | (((sh >> (2 * g)) & 3) << 4)) - 32
            out[32 * g : 32 * g + 32] = np.float32(f["d"]) * sc * tables["Codebook"][f["q"][32 * g : 32 * g + 32]].astype(np.float32)
        return out
    if fmt == "TQ1_0":
        pows = [1, 3, 9, 27, 81]
        out = np.empty(256, dtype=np.float32)
        for k in range(256):
            if k < 160:
                packed, m = int(f["q"][k % 32]), k // 32
            elif k < 240:
                packed, m = int(f["q"][32 + (k - 160) % 16]), (k - 160) // 16
            else:
                packed, m = int(f["qh"][(k - 240) % 4]), (k - 240) // 4
            wrapped = (pows[m] * packed) & 0xFF
            trit = (wrapped * 3) >> 8
            out[k] = float(np.float32(f["d"])) * float(trit - 1)
        return out
    if fmt == "TQ2_0":
        return np.float32(f["d"]) * (f["q"].astype(np.float32) - 1.0)
    if fmt == "MXFP4":
        return tables["Scale"][int(f["e"])] * tables["Codebook"][f["q"]].astype(np.float32)
    if fmt == "NVFP4":
        sc = tables["Scale"][f["d"]].repeat(16)
        return sc * tables["Codebook"][f["q"]].astype(np.float32)
    raise ValueError(fmt)


def test_all_28_ggml_schemas_match_weft_core_catalog():
    from weft_core.formats.ggml import CATALOG

    expected_names = {name for name, _ in WEIGHT_24_PARTNERS} | set(AUX_4_SCHEMAS)
    assert len(expected_names) == 28
    assert set(CATALOG.keys()) == expected_names
    for name in sorted(expected_names):
        enc = getattr(G, name)
        assert enc.schema == CATALOG[name]


@pytest.mark.parametrize(("fmt", "partner"), WEIGHT_24_PARTNERS + [("Q8_1", "Q8_1"), ("Q8_K", "Q8_K")])
def test_all_ggml_schemas_dequantize_vecdot_and_projection(fmt: str, partner: str):
    rng = np.random.default_rng(abs(hash(fmt)) % 10000 + 7)
    w_schema = getattr(G, fmt).schema
    p_schema = getattr(G, partner).schema
    K = 256
    M_rows = 2
    w_blocks = K // w_schema.elements
    w_bytes = w_schema.storage_bits // 8
    tables = _build_tables(fmt, rng)

    w_raw_rows = []
    w_ref_f32 = np.empty((M_rows, K), dtype=np.float32)
    for r in range(M_rows):
        row_chunks = [_make_safe_record_bytes(fmt, w_schema, rng) for _ in range(w_blocks)]
        w_raw_rows.append(b"".join(row_chunks))
        w_ref_f32[r] = np.concatenate([_ref_dequantize_block(fmt, ch, w_schema, tables) for ch in row_chunks])

    w_arr = np.frombuffer(b"".join(w_raw_rows), dtype=np.uint8).copy().reshape(M_rows, w_blocks * w_bytes)

    # 1. Verify Dequantization
    out_deq = np.empty((M_rows, K), dtype=np.float32)
    if fmt == "IQ4_NL":
        q_mod.dequantize_iq4_nl(M_rows, K)(w_arr, tables["Codebook"], out_deq)
    elif fmt in ("Q1_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "TQ2_0"):
        q_mod.dequantize(M_rows, K, format=fmt)(w_arr, out_deq)
    elif fmt in ("MXFP4", "NVFP4"):
        cb_mod.fp4(M_rows, K, format=fmt)(w_arr, tables["Codebook"], tables["Scale"], out_deq)
    elif fmt in ("IQ2_XS", "IQ2_XXS"):
        cb_mod.iq2_indexed(M_rows, K, format=fmt)(w_arr, tables["Grid"], tables["Signs"], out_deq)
    elif fmt == "IQ1_S":
        cb_mod.iq1_s(M_rows, K)(w_arr, tables["Grid"], out_deq)
    elif fmt == "IQ1_M":
        cb_mod.iq1_m(M_rows, K)(w_arr, tables["Grid"], tables["HalfBits"], out_deq)
    elif fmt == "IQ2_S":
        cb_mod.iq2_s(M_rows, K)(w_arr, tables["Grid"], out_deq)
    elif fmt == "IQ3_S":
        cb_mod.iq3_s(M_rows, K)(w_arr, tables["Grid"], out_deq)
    elif fmt == "IQ3_XXS":
        cb_mod.iq3_xxs(M_rows, K)(w_arr, tables["Grid"], tables["Signs"], out_deq)
    elif fmt == "IQ4_XS":
        cb_mod.iq4_xs(M_rows, K)(w_arr, tables["Codebook"], out_deq)
    elif fmt == "TQ1_0":
        cb_mod.tq1_0(M_rows, K)(w_arr, tables["Powers"], out_deq)
    np.testing.assert_allclose(out_deq, w_ref_f32, rtol=1.3e-6, atol=1e-5)

    # 2. Quantize activation & verify vec_dot + projection
    x_f32 = rng.uniform(-1.0, 1.0, size=(2, K)).astype(np.float32)
    p_bytes = K // p_schema.elements * (p_schema.storage_bits // 8)
    xq = np.empty((2, p_bytes), dtype=np.uint8)
    prep_mod.quantize(2, K, format=partner, rounding="rne")(x_f32, xq)

    # Dequantize quantized activation row 0 for exact dot reference (with Q4_1/Q5_1 stored `x.s` adjustment)
    xq0_f32 = np.empty((1, K), dtype=np.float32)
    q_mod.dequantize(1, K, format=partner)(xq[:1], xq0_f32)
    if fmt in ("Q4_1", "Q5_1") and partner == "Q8_1":
        ref_dot = np.zeros(M_rows, dtype=np.float32)
        for r in range(M_rows):
            acc = 0.0
            for b in range(K // 32):
                wb = w_raw_rows[r][b * w_bytes : (b + 1) * w_bytes]
                xb = bytes(xq[0, b * 36 : (b + 1) * 36])
                wd, wm = struct.unpack("<ee", wb[:4])
                xd, xs = struct.unpack("<ee", xb[:4])
                wq = _extract_field_values(wb, w_schema, "q").astype(np.int32)
                if fmt == "Q5_1":
                    wq |= _extract_field_values(wb, w_schema, "qh").astype(np.int32) << 4
                x_codes = np.frombuffer(xb[4:], dtype=np.int8).astype(np.int32)
                acc += float(np.float32(wd) * np.float32(xd)) * float(np.sum(wq * x_codes)) + float(np.float32(wm) * np.float32(xs))
            ref_dot[r] = np.float32(acc)
    else:
        ref_dot = (w_ref_f32.astype(np.float64) @ xq0_f32[0].astype(np.float64)).astype(np.float32)

    out_dot = np.empty(M_rows, dtype=np.float32)
    pk_mod.vec_dot(M_rows, K, format=fmt, activation=partner, rows=1)(
        w_arr, xq[0], out_dot, tables["Grid"], tables["Signs"], tables["Codebook"], tables["Scale"], tables["HalfBits"], tables["Powers"]
    )
    np.testing.assert_allclose(out_dot, ref_dot, rtol=2e-3, atol=1e-4)

    out_proj = np.empty((2, M_rows), dtype=np.float32)
    xq_ws = np.empty((2, p_bytes), dtype=np.uint8)
    pk_mod.projection(2, M_rows, K, format=fmt, activation=partner, rows=1)(
        w_arr, x_f32, xq_ws, out_proj, tables["Grid"], tables["Signs"], tables["Codebook"], tables["Scale"], tables["HalfBits"], tables["Powers"]
    )
    np.testing.assert_allclose(out_proj[0], ref_dot, rtol=2e-3, atol=1e-4)


CATALOG_26_DESCRIPTORS: list[dict[str, object]] = [
    {"source": "module:tilelang.weft.kernels.activation", "symbol": "affine", "constexprs": {"N": 256, "block": 64, "blocks_per_program": 2, "cpu_num_threads": 1}},
    {"source": "module:tilelang.weft.kernels.attention", "symbol": "causal_attention", "constexprs": {"B": 1, "Tokens": 2, "Heads": 4, "Groups": 2, "D": 16, "Capacity": 8, "tokens_per_program": 1, "heads_per_program": 1}},
    {"source": "module:tilelang.weft.kernels.attention", "symbol": "rope", "constexprs": {"M": 16, "H": 4, "P": 16, "cpu_num_threads": 1, "rows_per_program": 4, "heads_per_program": 4}},
    {"source": "module:tilelang.weft.kernels.attention", "symbol": "softmax", "constexprs": {"M": 16, "N": 64, "cpu_num_threads": 1, "rows_per_program": 4}},
    {"source": "module:tilelang.weft.kernels.codebook", "symbol": "fp4", "constexprs": {"M": 4, "K": 256, "format": "MXFP4"}},
    {"source": "module:tilelang.weft.kernels.codebook", "symbol": "iq1_m", "constexprs": {"M": 4, "K": 256}},
    {"source": "module:tilelang.weft.kernels.codebook", "symbol": "iq1_s", "constexprs": {"M": 4, "K": 256}},
    {"source": "module:tilelang.weft.kernels.codebook", "symbol": "iq2_indexed", "constexprs": {"M": 4, "K": 256, "format": "IQ2_XS"}},
    {"source": "module:tilelang.weft.kernels.codebook", "symbol": "iq2_s", "constexprs": {"M": 4, "K": 256}},
    {"source": "module:tilelang.weft.kernels.codebook", "symbol": "iq3_s", "constexprs": {"M": 4, "K": 256}},
    {"source": "module:tilelang.weft.kernels.codebook", "symbol": "iq3_xxs", "constexprs": {"M": 4, "K": 256}},
    {"source": "module:tilelang.weft.kernels.codebook", "symbol": "iq4_xs", "constexprs": {"M": 4, "K": 256}},
    {"source": "module:tilelang.weft.kernels.codebook", "symbol": "tq1_0", "constexprs": {"M": 4, "K": 256}},
    {"source": "module:tilelang.weft.kernels.linear", "symbol": "blocked_matmul", "constexprs": {"M": 32, "N": 64, "K": 64, "engine": "auto"}},
    {"source": "module:tilelang.weft.kernels.linear", "symbol": "full_reduction", "constexprs": {"M": 16, "N": 64, "K": 64, "dtype": "bfloat16", "acc_dtype": "float32", "engine": "auto"}},
    {"source": "module:tilelang.weft.kernels.matrix", "symbol": "ime", "constexprs": {"M": 4, "N": 16, "K": 256, "generation": 1, "affine": False, "tile_rows": 4, "columns": 16, "engine": "matrix"}},
    {"source": "module:tilelang.weft.kernels.matrix", "symbol": "packed_x86", "constexprs": {"M": 1, "N": 64, "K": 256, "format": "Q4_0", "decode": True}},
    {"source": "module:tilelang.weft.kernels.normalization", "symbol": "layer_norm", "constexprs": {"M": 16, "N": 64, "cpu_num_threads": 1, "rows_per_program": 4}},
    {"source": "module:tilelang.weft.kernels.normalization", "symbol": "rms_norm", "constexprs": {"M": 16, "N": 64, "cpu_num_threads": 1, "rows_per_program": 4}},
    {"source": "module:tilelang.weft.kernels.packed", "symbol": "projection", "constexprs": {"M": 1, "N": 16, "K": 256, "format": "Q4_K", "activation": "Q8_K", "extreme_policy": "extrema", "inverse_policy": "reciprocal"}},
    {"source": "module:tilelang.weft.kernels.packed", "symbol": "vec_dot", "constexprs": {"M": 1, "K": 256, "format": "IQ1_M", "activation": "Q8_K"}},
    {"source": "module:tilelang.weft.kernels.preparation", "symbol": "quantize", "constexprs": {"M": 1, "K": 256, "format": "Q8_0", "inverse_policy": "reciprocal"}},
    {"source": "module:tilelang.weft.kernels.projection", "symbol": "f16_f32_projection", "constexprs": {"M": 1, "N": 16, "K": 256}},
    {"source": "module:tilelang.weft.kernels.projection", "symbol": "f16_projection", "constexprs": {"M": 1, "N": 16, "K": 256}},
    {"source": "module:tilelang.weft.kernels.quantized", "symbol": "dequantize", "constexprs": {"M": 4, "K": 256, "format": "Q1_0"}},
    {"source": "module:tilelang.weft.kernels.quantized", "symbol": "dequantize_iq4_nl", "constexprs": {"M": 4, "K": 256}},
]


@pytest.mark.parametrize("desc", CATALOG_26_DESCRIPTORS, ids=[f"{d['source'].split('.')[-1]}.{d['symbol']}" for d in CATALOG_26_DESCRIPTORS])
def test_all_26_bench_catalog_entrypoints_compile_and_verify(desc: dict[str, object]):
    from compilerinfra import Compiler
    from weft_core import compiler as weft_compiler

    with Compiler(tilelang.library_path()) as comp:
        rt_target = comp.runtime("weft", "binding.target").Target()
        opts = rt_target.options(rt_target.profile(0))
        root = comp.root_ir(json.dumps(desc).encode("utf-8"))
        with comp.derive({"exits": {"weft": {"options": opts}}}) as derived:
            emitted, _receipt = derived.compile_runtime(root, exit="weft")
        pkg = json.loads(emitted.decode("utf-8"))
        mod = weft_compiler.parse_module(pkg["task"])
        mod.verify()
