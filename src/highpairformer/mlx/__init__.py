"""Native MLX Metal kernels for Apple Silicon (zero JAX or PyTorch dependency)."""

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from highpairformer.mlx._metal import Unavailable, available
    from highpairformer.mlx._normalize import adaptive_layer_norm
    from highpairformer.mlx.attention import biased_attention
    from highpairformer.mlx.swiglu import swiglu_transition
    from highpairformer.mlx.triattn import triangle_attention
    from highpairformer.mlx.trimul import triangle_multiplicative_update

__all__ = [
    "Unavailable",
    "adaptive_layer_norm",
    "available",
    "biased_attention",
    "swiglu_transition",
    "triangle_attention",
    "triangle_multiplicative_update",
]

_MODULES = {
    "Unavailable": "_metal",
    "adaptive_layer_norm": "_normalize",
    "available": "_metal",
    "biased_attention": "attention",
    "swiglu_transition": "swiglu",
    "triangle_attention": "triattn",
    "triangle_multiplicative_update": "trimul",
}


def __getattr__(name: str) -> Any:
    module = _MODULES.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(f".{module}", __name__), name)
    globals()[name] = value
    return value
