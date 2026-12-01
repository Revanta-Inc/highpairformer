"""JAX frontend and zero-patch Jaxpr-to-MLX runtime for Apple Silicon.

Drop-in replacement for ``cuequivariance_jax`` triangle ops plus ``jit``,
``filter_jit``, ``grad``, ``value_and_grad``, and ``compile_stage`` backed by
MLX and fused Metal kernels.
"""

from highpairformer._precision import Precision
from highpairformer.jax._ops import (
    biased_attention,
    swiglu_transition,
    triangle_attention,
    triangle_multiplicative_update,
)
from highpairformer.jax._runtime import (
    MlxStageExecutable,
    available,
    compile_stage,
    filter_jit,
    grad,
    is_m1_gpu,
    is_tracing,
    jit,
    mark,
    mark_attention,
    mark_layer_norm,
    mark_swiglu,
    mark_triattn,
    mark_trimul,
    register_custom,
    supports_swiglu,
    tracing,
    use_fp16_compute,
    value_and_grad,
)

__all__ = [
    "MlxStageExecutable",
    "Precision",
    "available",
    "biased_attention",
    "compile_stage",
    "filter_jit",
    "grad",
    "is_m1_gpu",
    "is_tracing",
    "jit",
    "mark",
    "mark_attention",
    "mark_layer_norm",
    "mark_swiglu",
    "mark_triattn",
    "mark_trimul",
    "register_custom",
    "supports_swiglu",
    "swiglu_transition",
    "tracing",
    "triangle_attention",
    "triangle_multiplicative_update",
    "use_fp16_compute",
    "value_and_grad",
]
