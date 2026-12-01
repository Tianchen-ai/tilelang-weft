"""Elementwise, affine, and gated activation kernels."""

from __future__ import annotations

import tilelang
from .. import language as T


@T.macro
def sigmoid(value):
    exponential = T.exp(-T.abs(value))
    return T.if_then_else(value >= 0, 1 / (1 + exponential), exponential / (1 + exponential))


@T.macro
def softplus_value(value):
    return T.max(value, 0) + T.log(1 + T.exp(-T.abs(value)))


@tilelang.jit(target="weft")
def elementwise(N, operation="silu", block=128, cpu_num_threads=0):
    if operation not in ("silu", "softplus", "exp", "log", "copy"):
        raise ValueError(f"unknown activation program {operation!r}")

    @T.prim_func
    def main(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.Kernel(T.ceildiv(N, block), cpu_num_threads=cpu_num_threads) as tile:
            for lane in T.Parallel(block):
                i = tile * block + lane
                if i < N:
                    v = X[i]
                    if operation == "silu":
                        Y[i] = v * sigmoid(v)
                    elif operation == "softplus":
                        Y[i] = softplus_value(v)
                    elif operation == "exp":
                        Y[i] = T.exp(v)
                    elif operation == "log":
                        Y[i] = T.log(v)
                    else:
                        Y[i] = v

    return main


@tilelang.jit(target="weft")
def swiglu(N, block=128, cpu_num_threads=0):
    @T.prim_func
    def main(Gate: T.Tensor((N,), "float32"), Up: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32")):
        with T.Kernel(T.ceildiv(N, block), cpu_num_threads=cpu_num_threads) as tile:
            for lane in T.Parallel(block):
                i = tile * block + lane
                if i < N:
                    Y[i] = Gate[i] * sigmoid(Gate[i]) * Up[i]

    return main


@tilelang.jit(target="weft")
def affine(N, block=128, cpu_num_threads=0, blocks_per_program=1):
    assert block > 0 and blocks_per_program > 0
    span = min(N, block * blocks_per_program)

    @T.prim_func
    def main(X: T.Tensor((N,), "float32"), Y: T.Tensor((N,), "float32"), scale: T.float32, bias: T.float32):
        xv = T.view(X, shape=(N,), axes=("k",), abi=True)
        yv = T.view(Y, shape=(N,), axes=("k",), abi=True)
        with T.Kernel(T.ceildiv(N, block * blocks_per_program), cpu_num_threads=cpu_num_threads) as tile:
            if span >= N:
                source = xv
                output = yv
            else:
                begin = tile * span
                source = xv[begin : begin + span]
                output = yv[begin : begin + span]
            with T.level.blocks(T.extent(source, 0), extent=block) as part:
                value = T.load(source[part])
                result = T.alloc_local((block,), "float32")
                for lane in T.Parallel(block):
                    result[lane] = value[lane] * scale + bias
                T.copy(result, output[part])

    return main


@tilelang.jit(target="weft")
def affine_eager(X, Y, scale: T.float32, bias: T.float32, block=128, cpu_num_threads=0):
    N = T.dynamic("N")
    X: T.Tensor((N,), "float32")
    Y: T.Tensor((N,), "float32")
    with T.Kernel(T.ceildiv(N, block), cpu_num_threads=cpu_num_threads) as tile:
        for lane in T.Parallel(block):
            i = tile * block + lane
            if i < N:
                Y[i] = X[i] * scale + bias
