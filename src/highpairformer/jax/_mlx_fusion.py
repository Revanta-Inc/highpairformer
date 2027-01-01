"""1B pure-JAX ``jax.jit(..., inline=False)`` fusion matcher and MLX Metal dispatch."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from highpairformer.jax._fusion_match import FusionMatchPolicy, match_common_fusion_eqn
from highpairformer.jax._jax_common import _is_ad_eqn  # noqa: F401

_MLX_POLICY = FusionMatchPolicy()

# Boundary name -> (folding_ops function name, kwargs)
_FUSION_HANDLERS: dict[str, tuple[str, dict[str, Any]]] = {
    "hpf_dt_pre_attn": ("dt_pre_attn", {"pre_sigmoid": False}),
    "hpf_dt_pre_attn_presig": ("dt_pre_attn", {"pre_sigmoid": True}),
    "hpf_dt_post_attn_ffn_0": ("dt_post_attn_ffn", {"ffn_mode": 0}),
    "hpf_dt_post_attn_ffn_1": ("dt_post_attn_ffn", {"ffn_mode": 1}),
    "hpf_dt_post_attn_ffn_1_presig": ("dt_post_attn_ffn", {"ffn_mode": 1, "pre_sigmoid": True}),
    "hpf_rmsnorm_rope_3d_qkvg": ("rmsnorm_rope_3d_qkvg", {}),
    "hpf_swa_atom_pre": ("swa_atom_pre", {}),
    "hpf_swa_atom_post": ("swa_atom_post", {}),
    "hpf_indexed_atom_pre": ("indexed_atom_pre", {}),
    "hpf_indexed_atom_post": ("indexed_atom_post", {}),
    "hpf_indexed_token_pre": ("indexed_token_pre", {}),
    "hpf_indexed_token_post": ("indexed_token_post", {}),
    "hpf_indexed_readout": ("indexed_readout", {}),
}


def is_fusion_name(name: str) -> bool:
    """True when ``name`` is a 1B fusion boundary handled by MLX."""
    return name in _FUSION_HANDLERS


def match_fusion_eqn(eqn: Any) -> str | None:
    """Return the matched 1B fusion boundary name if ``eqn`` matches MLX fusion rules, else ``None``."""
    name = match_common_fusion_eqn(eqn, _MLX_POLICY)
    return name if (name is not None and name in _FUSION_HANDLERS) else None


def run_fusion(name: str, vals: Sequence[Any]) -> Any:
    """Execute the matched 1B MLX fusion handler."""
    from highpairformer.mlx import folding_ops

    fn_name, kwargs = _FUSION_HANDLERS[name]
    return getattr(folding_ops, fn_name)(*vals, **kwargs)
