"""Drop-in ``cuequivariance_jax``-compatible triangle and SwiGLU ops for JAX.

When traced inside :func:`highpairformer.jax.jit`, ``filter_jit``, or
``compile_stage`` on Apple Silicon, compatible shapes automatically lower to
fused Metal kernels in :mod:`highpairformer.mlx`. Outside the MLX runtime
(CPU, autodiff backward passes, or explicit ``fallback=True``), they execute
with exact pure-JAX semantics matching ``cuequivariance_jax``.
"""

from __future__ import annotations

from highpairformer._precision import Precision
from highpairformer.jax import _runtime  # noqa: F401
from highpairformer.jax._ops_core import (  # noqa: F401
    _MLX_FLOAT_DTYPES,
    _TRUNCNORM_STD,
    _biased_attention_reference,
    _layer_norm,
    _lecun_normal,
    _linear,
    _mlx_supports_triattn,
    _mlx_supports_trimul,
    _swiglu_reference,
    _triattn_reference,
    _trimul_reference,
    biased_attention,
    gpu_capabilities,
    supports_biased_attention,
    supports_swiglu,
    supports_swiglu_transition,
    supports_triangle_attention,
    supports_triangle_multiplicative_update,
    supports_trimul,
    supports_unbiased_attention,
    swiglu_transition,
    triangle_attention,
    triangle_multiplicative_update,
)
from highpairformer.jax._ops_extra import (  # noqa: F401
    _factored_swiglu_gather_reference,
    _weighted_rigid_align_reference,
    _windowed_attention_reference,
    factored_swiglu_gather,
    supports_factored_swiglu_gather,
    supports_windowed_biased_attention,
    weighted_rigid_align,
    windowed_biased_attention,
)

__all__ = [
    "Precision",
    "biased_attention",
    "factored_swiglu_gather",
    "gpu_capabilities",
    "supports_biased_attention",
    "supports_factored_swiglu_gather",
    "supports_swiglu",
    "supports_swiglu_transition",
    "supports_triangle_attention",
    "supports_triangle_multiplicative_update",
    "supports_trimul",
    "supports_unbiased_attention",
    "supports_windowed_biased_attention",
    "swiglu_transition",
    "triangle_attention",
    "triangle_multiplicative_update",
    "weighted_rigid_align",
    "windowed_biased_attention",
]
