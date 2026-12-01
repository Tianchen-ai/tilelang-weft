"""Compatibility `tilelang.weft.frontend` module."""

from __future__ import annotations

from typing import Any

from ..._ast_importer import import_prim_func_payload
from ...tvm import IRModule


def import_module(mod: IRModule | Any) -> str:
    """Translate an `IRModule` or `@T.prim_func` into `tl_tile` Root MLIR text."""
    if isinstance(mod, IRModule):
        funcs = list(mod.functions.values())
        if len(funcs) != 1:
            raise NotImplementedError("one TileLang IRModule must contain one entry PrimFunc")
        pf = funcs[0]
    else:
        pf = mod
    return import_prim_func_payload(pf.to_payload()).decode("utf-8")


__all__ = ["import_module"]
