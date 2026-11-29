"""Symbolic shape binding and grid evaluation for TileLang-Weft launches."""

from __future__ import annotations

from typing import Any


def resolve_symbols(
    abi: list[dict[str, Any]],
    bound_inputs: list[Any],
    out_indices: set[int],
) -> dict[str, int]:
    """Bind symbolic shape dimensions from runtime input buffers."""
    symbols: dict[str, int] = {}
    in_pos = 0
    for idx, spec in enumerate(abi):
        if idx in out_indices:
            continue
        val = bound_inputs[in_pos]
        in_pos += 1
        if spec["kind"] not in ("view", "pointer"):
            continue
        decl_shape = spec.get("shape", [])
        if len(val.shape) != len(decl_shape):
            raise ValueError(
                f"argument {spec['name']} expected rank {len(decl_shape)}, got shape {val.shape}"
            )
        for actual_dim, decl_dim in zip(val.shape, decl_shape):
            if isinstance(decl_dim, int):
                if actual_dim != decl_dim:
                    raise ValueError(
                        f"argument {spec['name']} expected extent {decl_dim}, got {actual_dim}"
                    )
            elif isinstance(decl_dim, str):
                prev = symbols.get(decl_dim)
                if prev is not None and prev != actual_dim:
                    raise ValueError(
                        f"conflicting runtime dimension {decl_dim}: {prev} vs {actual_dim}"
                    )
                symbols[decl_dim] = int(actual_dim)
    return symbols


def resolve_shape(decl_shape: list[int | str], symbols: dict[str, int]) -> tuple[int, ...]:
    out: list[int] = []
    for d in decl_shape:
        if isinstance(d, int):
            out.append(d)
        elif isinstance(d, str):
            if d not in symbols:
                raise ValueError(f"unresolved symbolic output dimension {d!r}")
            out.append(symbols[d])
        else:
            raise TypeError(f"invalid shape dimension descriptor: {d!r}")
    return tuple(out)


def evaluate_expr(expr: Any, symbols: dict[str, int]) -> int:
    if isinstance(expr, int):
        return expr
    if isinstance(expr, str):
        if expr not in symbols:
            raise ValueError(f"unresolved grid symbol {expr!r}")
        return int(symbols[expr])
    if isinstance(expr, dict):
        op = expr["op"]
        lhs = evaluate_expr(expr["lhs"], symbols)
        rhs = evaluate_expr(expr["rhs"], symbols)
        if op == "ceildiv":
            return (lhs + rhs - 1) // rhs
        if op == "add":
            return lhs + rhs
        if op == "sub":
            return lhs - rhs
        if op == "mul":
            return lhs * rhs
        if op == "floordiv":
            return lhs // rhs
    raise ValueError(f"unsupported grid expression: {expr!r}")


def evaluate_grid(grid_spec: list[Any], symbols: dict[str, int]) -> tuple[int, int, int]:
    dims = [max(0, int(evaluate_expr(g, symbols))) for g in grid_spec]
    while len(dims) < 3:
        dims.append(1)
    return dims[0], dims[1], dims[2]
