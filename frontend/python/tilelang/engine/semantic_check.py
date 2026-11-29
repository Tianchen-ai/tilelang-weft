"""Pre-lowering storage ownership validation (`PreLowerSemanticCheck`)."""

from __future__ import annotations

import ast
from typing import Any

from ..backend import BackendContext
from ..tvm import IRModule


def _call_leaf(node: ast.expr) -> str | None:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return node.attr
    return None


def _names_in_expr(node: ast.AST) -> set[str]:
    return {sub.id for sub in ast.walk(node) if isinstance(sub, ast.Name)}


def _check_func_ownership(fn_source: str, parallel_model: str) -> None:
    if parallel_model == "independent_values":
        return
    tree = ast.parse(fn_source)
    fn_defs = [n for n in tree.body if isinstance(n, ast.FunctionDef)]
    if not fn_defs:
        return
    fdef = fn_defs[0]

    def visit_block(stmts: list[ast.stmt], outer_locals: set[str], parallel_vars: set[str]) -> None:
        cur_locals = set(outer_locals)
        for st in stmts:
            if (
                isinstance(st, ast.Assign)
                and len(st.targets) == 1
                and isinstance(st.targets[0], ast.Name)
                and isinstance(st.value, ast.Call)
                and _call_leaf(st.value.func) in ("alloc_local", "alloc_tile", "alloc_fragment")
            ):
                if not parallel_vars:
                    cur_locals.add(st.targets[0].id)

            if parallel_vars:
                for sub in ast.walk(st):
                    if isinstance(sub, ast.Subscript) and isinstance(sub.value, ast.Name):
                        buf_name = sub.value.id
                        if buf_name in outer_locals and (_names_in_expr(sub.slice) & parallel_vars):
                            raise ValueError(
                                f"Buffer {buf_name!r} allocated via alloc_local is thread-private "
                                f"and cannot be indexed by Parallel loop induction variables under "
                                f"{parallel_model!r} execution"
                            )

            if isinstance(st, ast.For):
                new_pvars = set(parallel_vars)
                if isinstance(st.iter, ast.Call) and _call_leaf(st.iter.func) == "Parallel":
                    new_pvars |= _names_in_expr(st.target)
                visit_block(st.body, cur_locals, new_pvars)
            elif isinstance(st, ast.With):
                visit_block(st.body, cur_locals, parallel_vars)
            elif isinstance(st, ast.If):
                visit_block(st.body, cur_locals, parallel_vars)
                visit_block(st.orelse, cur_locals, parallel_vars)

    visit_block(fdef.body, set(), set())


def PreLowerSemanticCheck(mod: IRModule | Any, context: BackendContext) -> IRModule | Any:
    model = context.module.parallel_iteration_model
    funcs = mod.functions.values() if isinstance(mod, IRModule) else [mod]
    for fn in funcs:
        src = getattr(fn, "source", None)
        if isinstance(src, str):
            _check_func_ownership(src, model)
    return mod


__all__ = ["PreLowerSemanticCheck"]
