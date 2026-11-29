"""TileLang-Weft 2.0 (`compiler-infra 0.6.0` + `weft-core 0.2.0`)."""

from __future__ import annotations

from .autotune import autotune
from .encoding import derive, encoding
from .jit import EagerJITFunction, JITKernel, compile, doctor, jit, layout, library_path, par_compile
from .language import PrimFunc, Symbolic
from . import backend as backend
from . import engine as engine
from . import formats as formats
from . import language as language
from . import testing as testing
from . import tvm as tvm
from . import kernels as kernels
from . import weft as weft

__version__ = "2.0.0"

__all__ = [
    "EagerJITFunction",
    "JITKernel",
    "PrimFunc",
    "Symbolic",
    "__version__",
    "autotune",
    "backend",
    "compile",
    "derive",
    "doctor",
    "encoding",
    "engine",
    "formats",
    "jit",
    "kernels",
    "language",
    "layout",
    "library_path",
    "par_compile",
    "testing",
    "tvm",
    "weft",
]
