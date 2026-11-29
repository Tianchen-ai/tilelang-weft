"""TileLang-Weft 2.0 (`compiler-infra 0.6.0` + `weft-core 0.2.0`)."""

from __future__ import annotations

from . import formats as formats
from . import language as language
from . import weft as weft
from .jit import JITKernel, compile, doctor, jit, layout, library_path, par_compile
from .language import PrimFunc, Symbolic

__version__ = "2.0.0"

__all__ = [
    "JITKernel",
    "PrimFunc",
    "Symbolic",
    "__version__",
    "compile",
    "doctor",
    "formats",
    "jit",
    "language",
    "layout",
    "library_path",
    "par_compile",
    "weft",
]
