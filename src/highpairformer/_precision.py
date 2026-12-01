"""Framework-independent precision enum mirroring ``cuequivariance_jax.Precision``."""

import enum
from typing import Any

__all__ = ["Precision"]


class Precision(enum.IntEnum):
    """Precision modes for matrix multiplication operations."""

    DEFAULT = 0
    TF32 = 1
    TF32x3 = 2
    IEEE = 3

    def to_jax(self) -> Any:
        """Convert to a JAX ``PrecisionLike`` value."""
        import jax

        if self == Precision.DEFAULT:
            return jax.lax.Precision.DEFAULT
        if self == Precision.TF32:
            return jax.lax.DotAlgorithmPreset.TF32_TF32_F32
        if self == Precision.TF32x3:
            return jax.lax.DotAlgorithmPreset.TF32_TF32_F32_X3
        return jax.lax.DotAlgorithmPreset.F32_F32_F32
