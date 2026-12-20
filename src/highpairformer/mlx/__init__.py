"""Native MLX Metal kernels for Apple Silicon (zero JAX or PyTorch dependency)."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from highpairformer.mlx._metal import Unavailable, available, gpu_capabilities
    from highpairformer.mlx._normalize import adaptive_layer_norm
    from highpairformer.mlx.attention import biased_attention
    from highpairformer.mlx.folding_ops import outer_product_mean, token_atom_mean
    from highpairformer.mlx.kabsch import weighted_rigid_align
    from highpairformer.mlx.swiglu import factored_swiglu_gather, swiglu_transition
    from highpairformer.mlx.triattn import triangle_attention
    from highpairformer.mlx.trimul import triangle_multiplicative_update
    from highpairformer.mlx.window_attention import windowed_biased_attention

__all__ = [
    "Unavailable",
    "adaptive_layer_norm",
    "available",
    "biased_attention",
    "factored_swiglu_gather",
    "gpu_capabilities",
    "outer_product_mean",
    "swiglu_transition",
    "token_atom_mean",
    "triangle_attention",
    "triangle_multiplicative_update",
    "weighted_rigid_align",
    "windowed_biased_attention",
]

_MODULES = {
    "Unavailable": "_metal",
    "adaptive_layer_norm": "_normalize",
    "available": "_metal",
    "biased_attention": "attention",
    "factored_swiglu_gather": "swiglu",
    "gpu_capabilities": "_metal",
    "outer_product_mean": "folding_ops",
    "swiglu_transition": "swiglu",
    "token_atom_mean": "folding_ops",
    "triangle_attention": "triattn",
    "triangle_multiplicative_update": "trimul",
    "weighted_rigid_align": "kabsch",
    "windowed_biased_attention": "window_attention",
}


def __getattr__(name: str) -> Any:
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
