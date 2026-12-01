"""Explicit host composition of GGML dequantize + dense matmul."""

from dataclasses import dataclass
from . import codebook
from .linear import matmul
from .quantized import dequantize, dequantize_iq4_nl


@dataclass(frozen=True)
class PackedProjection:
    preparation: object
    projection: object

    def prepare(self, weights, workspace, **tables):
        if tables:
            self.preparation(Weights=weights, Output=workspace, **tables)
        else:
            self.preparation(weights, workspace)

    def compute(self, activation, workspace, output):
        self.projection(activation, workspace, output)

    def __call__(self, weights, activation, workspace, output, **tables):
        self.prepare(weights, workspace, **tables)
        self.compute(activation, workspace, output)


def _compile_dequantize(N: int, K: int, fmt: str, rows: int):
    if fmt == "IQ4_NL":
        return dequantize_iq4_nl(N, K, rows=rows)
    if fmt in ("Q1_0", "Q4_0", "Q4_1", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K", "Q4_K", "Q5_K", "Q6_K", "Q8_K", "TQ2_0"):
        return dequantize(N, K, format=fmt, rows=rows)
    if fmt in ("MXFP4", "NVFP4"):
        return codebook.fp4(N, K, format=fmt, rows=rows)
    if fmt in ("IQ2_XS", "IQ2_XXS"):
        return codebook.iq2_indexed(N, K, format=fmt, rows=rows)
    return getattr(codebook, fmt.lower())(N, K, rows=rows)


def packed_projection(M, N, K, *, format="Q4_K", rows=1, block_m=2, block_n=4, block_k=32, engine="auto", acc_dtype="float64"):
    return PackedProjection(
        _compile_dequantize(N, K, format, rows),
        matmul(
            M,
            N,
            K,
            block_m=block_m,
            block_n=block_n,
            block_k=block_k,
            acc_dtype=acc_dtype,
            operand_dtype=acc_dtype,
            output_dtype="float32",
            engine=engine,
            transpose_weight=True,
        ),
    )
