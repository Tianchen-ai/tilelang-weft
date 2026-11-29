"""Declarative bit/byte storage encodings and derived interleaved layouts."""

from __future__ import annotations

import ast
from dataclasses import dataclass
import inspect
import textwrap
from typing import Any

from weft_core import dtypes as _weft_dtypes
from weft_core.encoding import Encoding, storage_declaration
from weft_core.schema import (
    ArraySpec,
    PaddingSpec,
    bit_layers,
    bitorder,
    byteorder,
    grouped,
    hi_first,
    lo_first,
    pack_fields,
    padding,
)

_DTYPE_LOOKUP: dict[str, str] = {
    "bool": "bool_",
    "i1": "bool_",
    "uint1": "u1",
    "u1": "u1",
    "ui1": "u1",
    "uint2": "u2",
    "u2": "u2",
    "ui2": "u2",
    "int4": "i4",
    "i4": "i4",
    "si4": "i4",
    "uint4": "u4",
    "u4": "u4",
    "ui4": "u4",
    "uint6": "u6",
    "u6": "u6",
    "ui6": "u6",
    "int8": "i8",
    "i8": "i8",
    "si8": "i8",
    "uint8": "u8",
    "u8": "u8",
    "ui8": "u8",
    "int16": "i16",
    "i16": "i16",
    "si16": "i16",
    "uint16": "u16",
    "u16": "u16",
    "ui16": "u16",
    "int32": "i32",
    "i32": "i32",
    "si32": "i32",
    "uint32": "u32",
    "u32": "u32",
    "ui32": "u32",
    "int64": "i64",
    "i64": "i64",
    "si64": "i64",
    "uint64": "u64",
    "u64": "u64",
    "ui64": "u64",
    "float16": "f16",
    "fp16": "f16",
    "f16": "f16",
    "bfloat16": "bf16",
    "bf16": "bf16",
    "float32": "f32",
    "fp32": "f32",
    "f32": "f32",
    "float64": "f64",
    "fp64": "f64",
    "f64": "f64",
    "index": "index",
}


def resolve_weft_dtype(dtype: Any):
    name = getattr(dtype, "name", dtype)
    key = str(name).strip()
    attr_name = _DTYPE_LOOKUP.get(key, key)
    if not hasattr(_weft_dtypes, attr_name):
        raise ValueError(f"unsupported Encoding field dtype: {dtype!r}")
    return getattr(_weft_dtypes, attr_name)


def Field(dtype: Any, shape: tuple[int, ...] = ()) -> ArraySpec:
    if isinstance(shape, int):
        shape = (shape,)
    return ArraySpec(resolve_weft_dtype(dtype), tuple(shape))


class EncodingDefinition:
    """Declarative base storage encoding wrapping `weft_core.encoding.Encoding`."""

    schema: Encoding
    __name__: str

    @classmethod
    def from_schema(cls, schema: Encoding) -> EncodingDefinition:
        result = cls.__new__(cls)
        result.schema = schema
        result.__name__ = schema.name
        return result

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> EncodingDefinition:
        return cls.from_schema(Encoding.from_dict(spec["schema"]))

    def __init__(self, declaration: type, bindings: dict[str, Any]) -> None:
        annotations = inspect.get_annotations(
            declaration, globals=bindings, locals=bindings, eval_str=True
        )
        tree = ast.parse(textwrap.dedent(inspect.getsource(declaration)))
        body = next(node.body for node in tree.body if isinstance(node, ast.ClassDef))
        items: list[tuple[str, Any]] = []
        for statement in body:
            if isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name):
                items.append((statement.target.id, annotations[statement.target.id]))
            elif (
                isinstance(statement, ast.Assign)
                and len(statement.targets) == 1
                and isinstance(statement.targets[0], ast.Name)
            ):
                name = statement.targets[0].id
                value = vars(declaration).get(name)
                if isinstance(value, PaddingSpec):
                    items.append((name, value))
        self.schema = storage_declaration(
            declaration.__name__,
            layout=declaration.layout,
            alignment=declaration.alignment,
            elements=declaration.elements,
            items=items,
        )
        self.__name__ = declaration.__name__

    def to_spec(self) -> dict[str, Any]:
        return {
            "__tl_kind__": "encoding_def",
            "name": self.__name__,
            "schema": self.schema.to_dict(),
        }

    def __repr__(self) -> str:
        return f"<Encoding {self.__name__}>"


def encoding(declaration: type) -> EncodingDefinition:
    frame = inspect.currentframe()
    try:
        caller = frame.f_back
        bindings = {**(caller.f_globals if caller else {}), **(caller.f_locals if caller else {})}
        return EncodingDefinition(declaration, bindings)
    finally:
        del frame


@dataclass(frozen=True)
class ViewAnnotation:
    encoding: EncodingDefinition


class View:
    @classmethod
    def __class_getitem__(cls, enc: EncodingDefinition) -> ViewAnnotation:
        return ViewAnnotation(enc)


@dataclass(frozen=True)
class _DeriveSourceToken:
    encoding: EncodingDefinition


@dataclass(frozen=True)
class _DerivedInterleaveResult:
    encoding: EncodingDefinition
    rows: int
    field_chunks: tuple[int, ...]


def interleave(
    view: Any,
    *,
    rows: int,
    field_chunks: dict[str, int] | None = None,
) -> _DerivedInterleaveResult:
    if not isinstance(view, _DeriveSourceToken):
        raise TypeError("T.interleave is a persistent layout declaration used inside @tilelang.derive")
    if type(rows) is not int or rows <= 0:
        raise TypeError("interleave rows must be a positive static integer")
    fields = view.encoding.schema.fields
    if field_chunks is not None and set(field_chunks) != {f.name for f in fields}:
        raise ValueError("interleave field_chunks must name every Encoding field")
    chunks = tuple(1 if field_chunks is None else field_chunks[f.name] for f in fields)
    if any(type(c) is not int or c <= 0 for c in chunks):
        raise ValueError("interleave field chunks must be positive byte counts")
    return _DerivedInterleaveResult(view.encoding, rows, chunks)


class DerivedEncodingDefinition:
    """Parameterized derived layout family (`@tilelang.derive`)."""

    def __init__(self, function: Any, bindings: dict[str, Any]) -> None:
        self._function = function
        self.__name__ = function.__name__
        annotations = inspect.get_annotations(
            function, globals=bindings, locals=bindings, eval_str=True
        )
        parameters = tuple(inspect.signature(function).parameters.values())
        if not parameters or not isinstance(annotations.get(parameters[0].name), ViewAnnotation):
            raise TypeError("derive requires a source View[BaseEncoding] annotation")
        self.base = annotations[parameters[0].name].encoding
        if not isinstance(self.base, EncodingDefinition):
            raise TypeError("derive source must identify a base Encoding")
        if any(p.kind != inspect.Parameter.KEYWORD_ONLY for p in parameters[1:]):
            raise TypeError("derive layout parameters must be keyword-only static integers")
        self.parameters = tuple(p.name for p in parameters[1:])

    def __getitem__(self, values: int | tuple[int, ...]) -> DerivedEncodingInstance:
        vals = values if isinstance(values, tuple) else (values,)
        if len(vals) != len(self.parameters) or any(type(v) is not int for v in vals):
            raise TypeError("derived Encoding instance must bind every static integer parameter")
        token = _DeriveSourceToken(self.base)
        built = self._function(token, **dict(zip(self.parameters, vals)))
        if not isinstance(built, _DerivedInterleaveResult):
            raise TypeError("derive builder must return a logical T.interleave(...) View")
        return DerivedEncodingInstance(
            family=self.__name__,
            base=self.base,
            parameter_names=self.parameters,
            parameters=vals,
            rows=built.rows,
            field_chunks=built.field_chunks,
        )


@dataclass(frozen=True)
class DerivedEncodingInstance:
    """Concrete bound derived layout (`AMXQ4_0Rows[16]`, `IMEQ4Centered_I[16]`, ...)."""

    family: str
    base: EncodingDefinition
    parameter_names: tuple[str, ...]
    parameters: tuple[int, ...]
    rows: int
    field_chunks: tuple[int, ...]

    @property
    def schema(self) -> Encoding:
        return self.base.schema

    @property
    def identity(self) -> str:
        return f"{self.family}[{','.join(map(str, self.parameters))}]"

    @property
    def sym_name(self) -> str:
        return f"{self.family}${'$'.join(map(str, self.parameters))}"

    def to_spec(self) -> dict[str, Any]:
        return {
            "__tl_kind__": "derived_encoding",
            "family": self.family,
            "identity": self.identity,
            "sym_name": self.sym_name,
            "parameter_names": list(self.parameter_names),
            "parameters": list(self.parameters),
            "rows": int(self.rows),
            "field_chunks": list(self.field_chunks),
            "source": self.base.schema.to_dict(),
        }

    @classmethod
    def from_spec(cls, spec: dict[str, Any]) -> DerivedEncodingInstance:
        base = EncodingDefinition.from_schema(Encoding.from_dict(spec["source"]))
        return cls(
            family=str(spec["family"]),
            base=base,
            parameter_names=tuple(str(p) for p in spec["parameter_names"]),
            parameters=tuple(int(v) for v in spec["parameters"]),
            rows=int(spec["rows"]),
            field_chunks=tuple(int(c) for c in spec["field_chunks"]),
        )


def derive(function: Any) -> DerivedEncodingDefinition:
    frame = inspect.currentframe()
    try:
        caller = frame.f_back
        bindings = {**(caller.f_globals if caller else {}), **(caller.f_locals if caller else {})}
        return DerivedEncodingDefinition(function, bindings)
    finally:
        del frame


__all__ = [
    "DerivedEncodingDefinition",
    "DerivedEncodingInstance",
    "EncodingDefinition",
    "Field",
    "View",
    "ViewAnnotation",
    "bit_layers",
    "bitorder",
    "byteorder",
    "derive",
    "encoding",
    "grouped",
    "hi_first",
    "interleave",
    "lo_first",
    "pack_fields",
    "padding",
    "resolve_weft_dtype",
]
