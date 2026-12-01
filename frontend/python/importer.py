"""CompilerInfra 0.6.0 frontend entry (`"entry": "importer:root_ir"` in `product.json`)."""

from __future__ import annotations

import importlib
import inspect
import json
from typing import Any

from tilelang._ast_importer import import_prim_func_payload
from tilelang.language import prim_func


def _import_catalog_descriptor(desc: dict[str, Any]) -> bytes:
    src_spec = str(desc["source"])
    symbol = str(desc["symbol"])
    constexprs = dict(desc.get("constexprs") or {})
    if src_spec.startswith("module:"):
        mod_name = src_spec.removeprefix("module:")
        mod = importlib.import_module(mod_name)
        target_fn = getattr(mod, symbol)
    else:
        raise ValueError(f"unsupported catalog source specification: {src_spec!r}")

    # Support factories decorated with @tilelang.jit by calling underlying __wrapped__ first if present
    raw_factory = getattr(target_fn, "__wrapped__", target_fn)
    desc_threads = int(desc.get("num_cpu_threads") or 0)
    if desc_threads > 1 and "cpu_num_threads" not in constexprs:
        try:
            sig = inspect.signature(raw_factory)
            if "cpu_num_threads" in sig.parameters:
                constexprs["cpu_num_threads"] = desc_threads
        except (TypeError, ValueError):
            pass
    produced = raw_factory(**constexprs)
    if hasattr(produced, "prim_func") and hasattr(produced.prim_func, "to_payload"):
        return import_prim_func_payload(produced.prim_func.to_payload())
    if hasattr(produced, "to_payload"):
        return import_prim_func_payload(produced.to_payload())
    if callable(produced):
        pf = prim_func(produced)
        return import_prim_func_payload(pf.to_payload())
    raise TypeError(f"catalog factory {src_spec}:{symbol} returned unsupported object {type(produced).__name__}")


def root_ir(source: Any) -> bytes:
    """Convert a TileLang `@T.prim_func`, catalog descriptor, or Python source into `tl_tile` Root MLIR bytes."""
    if isinstance(source, bytes):
        stripped = source.lstrip()
        if stripped.startswith(b"module"):
            return source
        if stripped.startswith(b"{"):
            payload = json.loads(source.decode("utf-8"))
            if payload.get("__tl_kind__") == "prim_func":
                return import_prim_func_payload(payload)
            if "source" in payload and "symbol" in payload:
                return _import_catalog_descriptor(payload)
        source = source.decode("utf-8")

    if isinstance(source, str):
        stripped_s = source.lstrip()
        if stripped_s.startswith("module"):
            return source.encode("utf-8")
        if stripped_s.startswith("{"):
            payload = json.loads(source)
            if payload.get("__tl_kind__") == "prim_func":
                return import_prim_func_payload(payload)
            if "source" in payload and "symbol" in payload:
                return _import_catalog_descriptor(payload)
        import tilelang.language as T

        ns: dict[str, Any] = {"T": T, "W": T}
        exec(compile(source, "<tilelang_source>", "exec"), ns)
        for val in ns.values():
            if hasattr(val, "to_payload"):
                return import_prim_func_payload(val.to_payload())
            if callable(val) and val is not T and getattr(val, "__name__", "") != "<lambda>":
                pf = prim_func(val)
                return import_prim_func_payload(pf.to_payload())
        raise ValueError("no @T.prim_func or kernel function found in provided Python source")

    if isinstance(source, dict):
        if source.get("__tl_kind__") == "prim_func":
            return import_prim_func_payload(source)
        if "source" in source and "symbol" in source:
            return _import_catalog_descriptor(source)

    if hasattr(source, "prim_func") and hasattr(source.prim_func, "to_payload"):
        return import_prim_func_payload(source.prim_func.to_payload())

    if hasattr(source, "to_payload"):
        return import_prim_func_payload(source.to_payload())

    if callable(source):
        pf = prim_func(source)
        return import_prim_func_payload(pf.to_payload())

    raise TypeError(f"unsupported TileLang frontend input type: {type(source).__name__}")
