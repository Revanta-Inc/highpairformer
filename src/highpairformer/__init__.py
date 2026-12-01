"""highpairformer: Apple Silicon Metal/MLX drop-in for cuEquivariance across JAX, PyTorch, and MLX.

- ``import highpairformer as cueq`` or ``import highpairformer.jax as cueq``:
  drop-in for ``cuequivariance_jax`` plus a zero-patch Jaxpr-to-MLX GPU runtime
  (``jit``, ``filter_jit``, ``grad``, ``value_and_grad``, ``compile_stage``).
- ``import highpairformer.torch as cueq``:
  drop-in for ``cuequivariance_torch`` with ``torch.mps.compile_shader`` Metal kernels.
- ``import highpairformer.mlx as hpf``:
  native MLX array ops with zero JAX or PyTorch dependency.
"""

from importlib import import_module
from typing import TYPE_CHECKING, Any

from highpairformer._precision import Precision

if TYPE_CHECKING:
    from highpairformer import jax, mlx, torch
    from highpairformer.jax import (
        available,
        biased_attention,
        compile_stage,
        filter_jit,
        grad,
        jit,
        swiglu_transition,
        triangle_attention,
        triangle_multiplicative_update,
        value_and_grad,
    )

__all__ = [
    "Precision",
    "available",
    "biased_attention",
    "compile_stage",
    "filter_jit",
    "grad",
    "jax",
    "jit",
    "mlx",
    "swiglu_transition",
    "torch",
    "triangle_attention",
    "triangle_multiplicative_update",
    "value_and_grad",
]

_SUBMODULES = frozenset({"jax", "mlx", "torch"})
_JAX_EXPORTS = frozenset(
    {
        "available",
        "biased_attention",
        "compile_stage",
        "filter_jit",
        "grad",
        "jit",
        "swiglu_transition",
        "triangle_attention",
        "triangle_multiplicative_update",
        "value_and_grad",
    }
)


def __getattr__(name: str) -> Any:
    if name in _SUBMODULES:
        mod = import_module(f".{name}", __name__)
        globals()[name] = mod
        return mod
    if name in _JAX_EXPORTS:
        jax_mod = import_module(".jax", __name__)
        value = getattr(jax_mod, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
