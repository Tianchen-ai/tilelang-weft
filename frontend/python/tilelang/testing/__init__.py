"""Lightweight test helpers (`tilelang.testing`)."""

from __future__ import annotations

import pytest


def set_random_seed(seed: int = 0) -> None:
    try:
        import numpy as np

        np.random.seed(seed)
    except Exception:
        pass
    try:
        import torch

        torch.manual_seed(seed)
    except Exception:
        pass


requires_cuda = pytest.mark.skip(reason="TileLang-Weft 2.0 targets CPU/RISC-V via exits/weft")

__all__ = ["requires_cuda", "set_random_seed"]
