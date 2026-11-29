"""Pure-Python declarative storage schema types and bit/byte packing specifications."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from types import MappingProxyType
from typing import Any


@dataclass(frozen=True)
class SchemaDType:
    name: str
    bits: int | None
    mlir: str

    def __getitem__(self, shape: int | tuple[int, ...]) -> ArraySpec:
        dims = (shape,) if isinstance(shape, int) else tuple(shape)
        return ArraySpec(self, dims)


SCHEMA_DTYPES: dict[str, SchemaDType] = {
    "i1": SchemaDType("i1", 1, "i1"),
    "i4": SchemaDType("i4", 4, "si4"),
    "i8": SchemaDType("i8", 8, "si8"),
    "i16": SchemaDType("i16", 16, "si16"),
    "i32": SchemaDType("i32", 32, "si32"),
    "i64": SchemaDType("i64", 64, "si64"),
    "u1": SchemaDType("u1", 1, "ui1"),
    "u2": SchemaDType("u2", 2, "ui2"),
    "u4": SchemaDType("u4", 4, "ui4"),
    "u6": SchemaDType("u6", 6, "ui6"),
    "u8": SchemaDType("u8", 8, "ui8"),
    "u16": SchemaDType("u16", 16, "ui16"),
    "u32": SchemaDType("u32", 32, "ui32"),
    "u64": SchemaDType("u64", 64, "ui64"),
    "f16": SchemaDType("f16", 16, "f16"),
    "bf16": SchemaDType("bf16", 16, "bf16"),
    "f32": SchemaDType("f32", 32, "f32"),
    "f64": SchemaDType("f64", 64, "f64"),
    "index": SchemaDType("index", None, "index"),
}


def integer_array(values: tuple[int, ...] | list[int]) -> str:
    return "array<i64: " + ", ".join(map(str, values)) + ">" if values else "array<i64>"


def emit_scalar_type(dtype_name: str) -> str:
    return SCHEMA_DTYPES[dtype_name].mlir


@dataclass(frozen=True)
class LayoutAtom:
    category: str
    value: str


class _BitOrder:
    lsb_first = LayoutAtom("bit_order", "lsb_first")
    msb_first = LayoutAtom("bit_order", "msb_first")


class _ByteOrder:
    little = LayoutAtom("byte_order", "little")
    big = LayoutAtom("byte_order", "big")


bitorder = _BitOrder()
byteorder = _ByteOrder()
lo_first = "lo_first"
hi_first = "hi_first"


@dataclass(frozen=True)
class FieldLayoutSpec:
    kind: str
    size: int
    order: str = ""
    fields: int = 0
    low_bits: int = 0


def grouped(*, elements: int) -> FieldLayoutSpec:
    if isinstance(elements, bool) or not isinstance(elements, int) or elements <= 0:
        raise TypeError("grouped expects a positive logical element count")
    return FieldLayoutSpec("grouped", elements)


def bit_layers(*, elements: int, order: str) -> FieldLayoutSpec:
    if isinstance(elements, bool) or not isinstance(elements, int) or elements <= 0:
        raise TypeError("bit_layers expects a positive logical layer extent")
    if order not in {lo_first, hi_first}:
        raise TypeError("bit_layers order must be lo_first or hi_first")
    return FieldLayoutSpec("layered", elements, order)


def pack_fields(*, group: int, fields: int, low_bits: int, order: str) -> FieldLayoutSpec:
    for name, value in {"group": group, "fields": fields, "low_bits": low_bits}.items():
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            raise TypeError(f"pack_fields {name} must be a positive integer")
    if order not in {lo_first, hi_first}:
        raise TypeError("pack_fields order must be lo_first or hi_first")
    return FieldLayoutSpec("joined", group, order, fields, low_bits)


@dataclass(frozen=True)
class PaddingSpec:
    bytes: int
    value: int = 0


def padding(bytes: int, value: int = 0) -> PaddingSpec:
    if isinstance(bytes, bool) or not isinstance(bytes, int) or bytes <= 0:
        raise TypeError("padding expects a positive byte count")
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 255:
        raise TypeError("padding fill must be a byte")
    return PaddingSpec(bytes, value)


@dataclass(frozen=True)
class ArraySpec:
    dtype: SchemaDType
    shape: tuple[object, ...]
    layouts: tuple[FieldLayoutSpec, ...] = ()

    def __matmul__(self, layout: object) -> ArraySpec:
        if not isinstance(layout, FieldLayoutSpec):
            raise TypeError("encoding field @ annotation must be a field layout")
        return ArraySpec(self.dtype, self.shape, self.layouts + (layout,))


@dataclass(frozen=True)
class Field:
    name: str
    dtype: str
    shape: tuple[int, ...]
    layouts: tuple[dict[str, Any], ...]
    bit_offset: int
    storage_bits: int


@dataclass(frozen=True)
class Encoding:
    name: str
    bit_order: str
    byte_order: str
    alignment: int
    elements: int
    fields: tuple[Field, ...]
    padding: tuple[tuple[int, int, int], ...]
    storage_bits: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def __eq__(self, other: object) -> bool:
        if hasattr(other, "to_dict") and callable(other.to_dict):
            return self.to_dict() == other.to_dict()
        return NotImplemented

    def __hash__(self) -> int:
        return hash((self.name, self.bit_order, self.byte_order, self.alignment, self.elements, self.storage_bits))

    @classmethod
    def from_dict(cls, values: dict[str, Any]) -> Encoding:
        values = dict(values)
        values["fields"] = tuple(
            Field(
                **{
                    **field,
                    "shape": tuple(field["shape"]),
                    "layouts": tuple(field["layouts"]),
                }
            )
            for field in values["fields"]
        )
        values["padding"] = tuple(tuple(pad) for pad in values["padding"])
        return cls(**values)

    def attributes(self) -> dict[str, str]:
        layouts: list[str] = []
        for field in self.fields:
            atoms: list[str] = []
            for atom in field.layouts:
                vals = ["kind = " + json.dumps(atom["kind"])]
                for key in ("size", "fields", "low_bits"):
                    if atom.get(key):
                        vals.append(f"{key} = {atom[key]} : i64")
                if atom.get("order"):
                    vals.append("order = " + json.dumps(atom["order"]))
                if atom.get("role", -1) >= 0:
                    vals.append(f"role = {atom['role']} : i64")
                atoms.append("{" + ", ".join(vals) + "}")
            layouts.append("[" + ", ".join(atoms) + "]")
        return {
            "sym_name": json.dumps(self.name),
            "kind": json.dumps("base"),
            "layout_identity": json.dumps(self.name),
            "bit_order": json.dumps(self.bit_order),
            "byte_order": json.dumps(self.byte_order),
            "alignment": str(self.alignment),
            "elements": str(self.elements),
            "storage_bits": str(self.storage_bits),
            "field_names": json.dumps([f.name for f in self.fields]),
            "field_types": "[" + ", ".join(emit_scalar_type(f.dtype) for f in self.fields) + "]",
            "field_shapes": "[" + ", ".join(integer_array(f.shape) for f in self.fields) + "]",
            "field_layouts": "[" + ", ".join(layouts) + "]",
            "field_bit_offsets": integer_array([f.bit_offset for f in self.fields]),
            "field_storage_bits": integer_array([f.storage_bits for f in self.fields]),
            "padding": integer_array([component for pad in self.padding for component in pad]),
        }


def storage_declaration(
    name: str,
    *,
    layout: tuple[LayoutAtom, ...],
    alignment: int,
    elements: int,
    items: list[tuple[str, Any]],
) -> Encoding:
    orders = {atom.category: atom.value for atom in layout}
    if len(layout) != 2 or set(orders) != {"bit_order", "byte_order"}:
        raise ValueError("Encoding layout needs exactly one bit order and byte order")
    if type(elements) is not int or elements <= 0 or type(alignment) is not int or alignment <= 0:
        raise ValueError("Encoding elements and byte alignment must be positive integers")
    fields: list[Field] = []
    pad_list: list[tuple[int, int, int]] = []
    offset = 0
    cursor = 0
    while cursor < len(items):
        field_name, spec = items[cursor]
        if not isinstance(spec, ArraySpec):
            if offset % 8:
                raise ValueError("byte padding must start at a byte boundary")
            pad_list.append((offset, spec.bytes * 8, spec.value))
            offset += spec.bytes * 8
            cursor += 1
            continue
        if spec.dtype.bits is None or any(type(n) is not int or n <= 0 for n in spec.shape):
            raise ValueError("Encoding fields require a fixed-width dtype and positive static shape")
        layouts = spec.layouts or (FieldLayoutSpec("natural", 0),)
        if layouts[0].kind == "joined":
            group = layouts[0]
            if (
                len(layouts) != 1
                or group.fields < 2
                or len(spec.shape) != 1
                or spec.shape[0] != 2 * group.size
            ):
                raise ValueError("joined fields require one complete consecutive field group")
            width = group.size * (group.fields + 1) * 8
            for role in range(group.fields):
                if cursor + role >= len(items) or items[cursor + role][1] != spec:
                    raise ValueError("pack_fields members must have identical dtype, shape and layout")
                atom = {**asdict(group), "role": role}
                fields.append(
                    Field(items[cursor + role][0], spec.dtype.name, spec.shape, (atom,), offset, width)
                )
            cursor += group.fields
        else:
            width = spec.dtype.bits * math.prod(spec.shape)
            fields.append(
                Field(
                    field_name,
                    spec.dtype.name,
                    spec.shape,
                    tuple(asdict(atom) for atom in layouts),
                    offset,
                    width,
                )
            )
            cursor += 1
        offset += width
    return Encoding(
        name,
        orders["bit_order"],
        orders["byte_order"],
        alignment,
        elements,
        tuple(fields),
        tuple(pad_list),
        offset,
    )


def _build_ggml_catalog() -> MappingProxyType[str, Encoding]:
    f16 = SCHEMA_DTYPES["f16"]
    f32 = SCHEMA_DTYPES["f32"]
    i8 = SCHEMA_DTYPES["i8"]
    i16 = SCHEMA_DTYPES["i16"]
    u1 = SCHEMA_DTYPES["u1"]
    u2 = SCHEMA_DTYPES["u2"]
    u4 = SCHEMA_DTYPES["u4"]
    u6 = SCHEMA_DTYPES["u6"]
    u8 = SCHEMA_DTYPES["u8"]
    u16 = SCHEMA_DTYPES["u16"]
    u32 = SCHEMA_DTYPES["u32"]

    def _s(name: str, elements: int, fields: list[tuple[str, Any]], alignment: int = 1) -> Encoding:
        return storage_declaration(
            name,
            layout=(bitorder.lsb_first, byteorder.little),
            elements=elements,
            alignment=alignment,
            items=fields,
        )

    def _sc(dt: SchemaDType) -> ArraySpec:
        return ArraySpec(dt, ())

    def _ly(dt: SchemaDType, count: int, group: int, layer: int) -> ArraySpec:
        return dt[count] @ grouped(elements=group) @ bit_layers(elements=layer, order=lo_first)

    scale_min = u6[8] @ pack_fields(group=4, fields=2, low_bits=4, order=lo_first)
    schemas = (
        _s("Q1_0", 128, [("d", _sc(f16)), ("q", _ly(u1, 128, 8, 1))], 2),
        _s("Q4_0", 32, [("d", _sc(f16)), ("q", _ly(u4, 32, 32, 16))], 2),
        _s("Q4_1", 32, [("d", _sc(f16)), ("m", _sc(f16)), ("q", _ly(u4, 32, 32, 16))], 2),
        _s("Q5_0", 32, [("d", _sc(f16)), ("qh", _ly(u1, 32, 8, 1)), ("q", _ly(u4, 32, 32, 16))], 2),
        _s("Q5_1", 32, [("d", _sc(f16)), ("m", _sc(f16)), ("qh", _ly(u1, 32, 8, 1)), ("q", _ly(u4, 32, 32, 16))], 2),
        _s("Q8_0", 32, [("d", _sc(f16)), ("q", i8[32])], 2),
        _s("Q8_1", 32, [("d", _sc(f16)), ("s", _sc(f16)), ("q", i8[32])], 2),
        _s("Q2_K", 256, [("scales", u8[16]), ("q", _ly(u2, 256, 128, 32)), ("d", _sc(f16)), ("dmin", _sc(f16))], 2),
        _s("Q3_K", 256, [("hmask", _ly(u1, 256, 256, 32)), ("q", _ly(u2, 256, 128, 32)), ("scale_low", _ly(u4, 16, 16, 8)), ("scale_high", _ly(u2, 16, 16, 4)), ("d", _sc(f16))], 2),
        _s("Q4_K", 256, [("d", _sc(f16)), ("dmin", _sc(f16)), ("sc", scale_min), ("m", scale_min), ("q", _ly(u4, 256, 64, 32))], 2),
        _s("Q5_K", 256, [("d", _sc(f16)), ("dmin", _sc(f16)), ("sc", scale_min), ("m", scale_min), ("qh", _ly(u1, 256, 256, 32)), ("q", _ly(u4, 256, 64, 32))], 2),
        _s("Q6_K", 256, [("ql", _ly(u4, 256, 128, 64)), ("qh", _ly(u2, 256, 128, 32)), ("scales", _ly(i8, 16, 16, 16)), ("d", _sc(f16))]),
        _s("Q8_K", 256, [("ds", _sc(f32)), ("q", i8[256]), ("bsum", i16[16])], 4),
        _s("IQ1_S", 256, [("d", _sc(f16)), ("q", u8[32]), ("qh", u16[8])], 2),
        _s("IQ1_M", 256, [("q", u8[32]), ("qh", u8[16]), ("scales", u8[8])]),
        _s("IQ2_S", 256, [("d", _sc(f16)), ("q", u8[32]), ("signs", _ly(u1, 256, 8, 1)), ("qh", u8[8]), ("scales", u8[8])], 2),
        _s("IQ2_XS", 256, [("d", _sc(f16)), ("q", u16[32]), ("scales", u8[8])], 2),
        _s("IQ2_XXS", 256, [("d", _sc(f16)), ("q", u16[32])], 2),
        _s("I8X8", 8, [("values", i8[8])], 8),
        _s("I8X4", 4, [("values", i8[4])], 4),
        _s("IQ3_S", 256, [("d", _sc(f16)), ("q", u8[64]), ("qh", _ly(u1, 64, 8, 1)), ("signs", _ly(u1, 256, 8, 1)), ("scales", _ly(u4, 8, 2, 1))], 2),
        _s("IQ3_XXS", 256, [("d", _sc(f16)), ("q", u8[64]), ("metadata", u32[8])], 2),
        _s("IQ4_NL", 32, [("d", _sc(f16)), ("q", _ly(u4, 32, 32, 16))], 2),
        _s("IQ4_XS", 256, [("d", _sc(f16)), ("scales_h", _sc(u16)), ("scales_l", u8[4]), ("q", _ly(u4, 256, 32, 16))], 2),
        _s("TQ1_0", 256, [("q", u8[48]), ("qh", u8[4]), ("d", _sc(f16))], 2),
        _s("TQ2_0", 256, [("q", _ly(u2, 256, 128, 32)), ("d", _sc(f16))], 2),
        _s("MXFP4", 32, [("e", _sc(u8)), ("q", _ly(u4, 32, 32, 16))]),
        _s("NVFP4", 64, [("d", u8[4]), ("q", _ly(u4, 64, 16, 8))]),
    )
    return MappingProxyType({s.name: s for s in schemas})


GGML_CATALOG = _build_ggml_catalog()
