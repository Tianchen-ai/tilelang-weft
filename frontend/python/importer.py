"""CompilerInfra 0.6.0 frontend entry (`"entry": "importer:root_ir"` in `product.json`)."""

from __future__ import annotations

import json
from typing import Any

from tilelang._ast_importer import import_prim_func_payload
from tilelang.language import prim_func


def root_ir(source: Any) -> bytes:
    """Convert a TileLang `@T.prim_func` (payload, object, or source text) into `tl_tile` Root MLIR bytes."""
    if isinstance(source, bytes):
        stripped = source.lstrip()
        if stripped.startswith(b"module"):
            return source
        if stripped.startswith(b"{"):
            payload = json.loads(source.decode("utf-8"))
            return import_prim_func_payload(payload)
        source = source.decode("utf-8")

    if isinstance(source, str):
        stripped_s = source.lstrip()
        if stripped_s.startswith("module"):
            return source.encode("utf-8")
        if stripped_s.startswith("{"):
            return import_prim_func_payload(json.loads(source))
        # Parse raw Python source containing a `def ...` function
        import tilelang.language as T

        ns: dict[str, Any] = {"T": T}
        exec(compile(source, "<tilelang_source>", "exec"), ns)
        for val in ns.values():
            if hasattr(val, "to_payload"):
                return import_prim_func_payload(val.to_payload())
            if callable(val) and val is not T and getattr(val, "__name__", "") != "<lambda>":
                pf = prim_func(val)
                return import_prim_func_payload(pf.to_payload())
        raise ValueError("no @T.prim_func or kernel function found in provided Python source")

    if isinstance(source, dict) and source.get("__tl_kind__") == "prim_func":
        return import_prim_func_payload(source)

    if hasattr(source, "to_payload"):
        return import_prim_func_payload(source.to_payload())

    if callable(source):
        pf = prim_func(source)
        return import_prim_func_payload(pf.to_payload())

    raise TypeError(f"unsupported TileLang frontend input type: {type(source).__name__}")
