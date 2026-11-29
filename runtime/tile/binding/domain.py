"""Symbolic shape binding and grid evaluation for TileLang-Weft launches."""

from __future__ import annotations

from typing import Any


def _try_solve_dim_expr(expr: Any, target: int) -> tuple[str, int] | None:
    """Solve single-variable affine/block expressions such as `2 * P == target` or `K // 256 * 144 == target`."""
    if isinstance(expr, str):
        return (expr, int(target))
    if not isinstance(expr, dict) or "op" not in expr:
        return None
    op = expr["op"]
    lhs, rhs = expr["lhs"], expr["rhs"]
    if op == "mul":
        if isinstance(lhs, int) and lhs != 0 and target % lhs == 0:
            return _try_solve_dim_expr(rhs, target // lhs)
        if isinstance(rhs, int) and rhs != 0 and target % rhs == 0:
            return _try_solve_dim_expr(lhs, target // rhs)
    elif op == "floordiv":
        if isinstance(rhs, int) and rhs > 0:
            return _try_solve_dim_expr(lhs, target * rhs)
    elif op == "add":
        if isinstance(lhs, int):
            return _try_solve_dim_expr(rhs, target - lhs)
        if isinstance(rhs, int):
            return _try_solve_dim_expr(lhs, target - rhs)
    elif op == "sub":
        if isinstance(rhs, int):
            return _try_solve_dim_expr(lhs, target + rhs)
    return None


def resolve_symbols(
    abi: list[dict[str, Any]],
    bound_inputs: list[Any],
    out_indices: set[int],
) -> dict[str, int]:
    """Bind symbolic shape dimensions from explicit shape_param scalars and runtime input buffers."""
    symbols: dict[str, int] = {}
    deferred_expr_checks: list[tuple[str, Any, int]] = []

    # Pass 1: bind explicit `shape_param` scalars (`K: T.int64`) and direct string dimensions
    in_pos = 0
    for idx, spec in enumerate(abi):
        if idx in out_indices:
            continue
        val = bound_inputs[in_pos]
        in_pos += 1
        if spec["kind"] == "shape_param":
            sval = int(val.item()) if hasattr(val, "item") and callable(val.item) else int(val)
            symbols[spec["name"]] = sval
            continue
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
            elif isinstance(decl_dim, dict):
                deferred_expr_checks.append((spec["name"], decl_dim, int(actual_dim)))

    # Pass 2: solve any remaining unbound symbols from `DimExpr` shapes, then verify!
    for arg_name, dexpr, actual_dim in deferred_expr_checks:
        solved = _try_solve_dim_expr(dexpr, actual_dim)
        if solved is not None and solved[0] not in symbols:
            symbols[solved[0]] = solved[1]
        expected_dim = evaluate_expr(dexpr, symbols)
        if expected_dim != actual_dim:
            raise ValueError(
                f"argument {arg_name} expected extent {expected_dim}, got {actual_dim}"
            )

    return symbols


def resolve_shape(decl_shape: list[Any], symbols: dict[str, int]) -> tuple[int, ...]:
    return tuple(int(evaluate_expr(d, symbols)) for d in decl_shape)


def evaluate_expr(expr: Any, symbols: dict[str, int]) -> int:
    if isinstance(expr, int):
        return expr
    if isinstance(expr, str):
        if expr not in symbols:
            raise ValueError(f"unresolved grid/shape symbol {expr!r}")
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
    raise ValueError(f"unsupported grid/shape expression: {expr!r}")


def evaluate_grid(grid_spec: list[Any], symbols: dict[str, int]) -> tuple[int, int, int]:
    dims = [max(0, int(evaluate_expr(g, symbols))) for g in grid_spec]
    while len(dims) < 3:
        dims.append(1)
    return dims[0], dims[1], dims[2]
