"""Shared test helpers for highpairformer."""

from __future__ import annotations

import pytest


def has_mlx_metal() -> bool:
    try:
        import mlx.core as mx

        return bool(mx.metal.is_available())
    except Exception:
        return False


def has_torch_mps() -> bool:
    try:
        import torch

        return bool(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"))
    except Exception:
        return False


requires_mlx_metal = pytest.mark.skipif(not has_mlx_metal(), reason="MLX Metal GPU not available")
requires_torch_mps = pytest.mark.skipif(not has_torch_mps(), reason="PyTorch MPS Metal shader compiler not available")
