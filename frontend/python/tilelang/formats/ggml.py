"""All 28 GGML storage schemas (24 weight + 4 auxiliary) from `weft_core.formats.ggml`."""

from __future__ import annotations

from weft_core.formats.ggml import CATALOG

from ..encoding import EncodingDefinition

ENCODINGS: dict[str, EncodingDefinition] = {
    name: EncodingDefinition.from_schema(schema) for name, schema in CATALOG.items()
}

globals().update(ENCODINGS)

WEIGHT_SCHEMAS: tuple[str, ...] = (
    "Q1_0",
    "Q4_0",
    "Q4_1",
    "Q5_0",
    "Q5_1",
    "Q8_0",
    "Q2_K",
    "Q3_K",
    "Q4_K",
    "Q5_K",
    "Q6_K",
    "IQ1_S",
    "IQ1_M",
    "IQ2_XXS",
    "IQ2_XS",
    "IQ2_S",
    "IQ3_XXS",
    "IQ3_S",
    "IQ4_NL",
    "IQ4_XS",
    "TQ1_0",
    "TQ2_0",
    "MXFP4",
    "NVFP4",
)

AUX_SCHEMAS: tuple[str, ...] = ("Q8_1", "Q8_K", "I8X8", "I8X4")

__all__ = (*tuple(CATALOG.keys()), "AUX_SCHEMAS", "ENCODINGS", "WEIGHT_SCHEMAS")
