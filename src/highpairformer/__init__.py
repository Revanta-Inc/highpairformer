"""highpairformer: Apple Silicon Metal/MLX drop-in for cuEquivariance across JAX, PyTorch, and MLX.

- ``import highpairformer as cueq`` or ``import highpairformer.jax as cueq``:
  drop-in for ``cuequivariance_jax`` plus GPU runtime dispatch
  (``jit``, ``filter_jit``, ``grad``, ``value_and_grad``).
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
        active_backend,
        available,
        biased_attention,
        factored_swiglu_gather,
        filter_jit,
        gpu_capabilities,
        grad,
        jit,
        swiglu_transition,
        triangle_attention,
        triangle_multiplicative_update,
        value_and_grad,
        weighted_rigid_align,
        windowed_biased_attention,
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
    "jax",
    "jit",
    "mlx",
    "swiglu_transition",
    "torch",
    "triangle_attention",
    "triangle_multiplicative_update",
    "value_and_grad",
    "weighted_rigid_align",
    "windowed_biased_attention",
]

_SUBMODULES = frozenset({"jax", "mlx", "torch"})
_JAX_EXPORTS = frozenset(__all__) - _SUBMODULES - {"Precision"}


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
