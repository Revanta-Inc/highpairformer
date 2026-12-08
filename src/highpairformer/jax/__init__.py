"""JAX frontend and backend-agnostic dispatch for highpairformer.

Drop-in replacement for ``cuequivariance_jax`` triangle ops plus ``jit``,
``filter_jit``, ``grad``, and ``value_and_grad``.
"""

from highpairformer._precision import Precision
from highpairformer.jax._ops import (
    biased_attention,
    factored_swiglu_gather,
    gpu_capabilities,
    supports_swiglu,
    supports_triangle_attention,
    supports_trimul,
    swiglu_transition,
    triangle_attention,
    triangle_multiplicative_update,
    weighted_rigid_align,
    windowed_biased_attention,
)
from highpairformer.jax._runtime import (
    active_backend,
    available,
    filter_jit,
    grad,
    is_mlx_array,
    jit,
    to_abstract,
    value_and_grad,
)

__all__ = [
    "Precision",
    "active_backend",
    "available",
    "biased_attention",
    "factored_swiglu_gather",
    "filter_jit",
    "gpu_capabilities",
    "grad",
    "is_mlx_array",
    "jit",
    "supports_swiglu",
    "supports_triangle_attention",
    "supports_trimul",
    "swiglu_transition",
    "to_abstract",
    "triangle_attention",
    "triangle_multiplicative_update",
    "value_and_grad",
    "weighted_rigid_align",
    "windowed_biased_attention",
]
