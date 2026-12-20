"""1B pure-JAX ``jax.jit(..., inline=False)`` fusion matcher and MLX Metal dispatch."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp

_FLOAT_DTYPES = (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), jnp.dtype(jnp.float32))


def _is_ad_eqn(eqn: Any) -> bool:
    """True when ``eqn`` was created inside a JAX ``jvp`` or ``transpose`` transform."""
    stack = getattr(getattr(eqn.source_info, "name_stack", None), "stack", ())
    return any(type(f).__name__ == "Transform" and getattr(f, "name", None) in ("jvp", "transpose") for f in stack)


def _sh(var: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in var.aval.shape)


def _dt(var: Any) -> Any:
    return jnp.dtype(var.aval.dtype)


def _is_unbatched(shape: tuple[int, ...], trailing: int) -> bool:
    return len(shape) >= trailing and math.prod(shape[:-trailing]) == 1


def _is_scalar_float(var: Any) -> bool:
    return math.prod(_sh(var)) == 1 and _dt(var) in _FLOAT_DTYPES


def _dt_cond_ok(cond_sh: tuple[int, ...], a_sh: tuple[int, ...]) -> bool:
    if len(cond_sh) < 2 or cond_sh[-2:] != a_sh[-2:]:
        return False
    if cond_sh == a_sh or _is_unbatched(cond_sh, 2):
        return True
    return len(a_sh) >= 3 and (
        cond_sh == a_sh[1:] or (len(cond_sh) == len(a_sh) and cond_sh[0] == 1 and cond_sh[1:] == a_sh[1:])
    )


def _check_mod(mod_sh: tuple[int, ...], a_sh: tuple[int, ...], *, n_dim: int | None, width: int) -> bool:
    if len(mod_sh) < 2 or mod_sh[-1] != width:
        return False
    if n_dim is not None and mod_sh[-2] != n_dim:
        return False
    return mod_sh[-2] > 0 and math.prod(mod_sh[:-2]) in (1, math.prod(a_sh[:-2]))


def _check_ffn_weights(wo: Any, wup: Any, wdn: Any, *, c: int, mult: int, h_exact: int | None = None) -> bool:
    if any(_dt(w) not in _FLOAT_DTYPES for w in (wo, wup, wdn)):
        return False
    wo_sh, wup_sh, wdn_sh = _sh(wo), _sh(wup), _sh(wdn)
    if wo_sh != (c, c) or len(wup_sh) != 2 or len(wdn_sh) != 2:
        return False
    h = wdn_sh[1]
    return h > 0 and (h_exact is None or h == h_exact) and wup_sh == (mult * h, c) and wdn_sh == (c, h)


# ---------------------------------------------------------------------------
# Shape/dtype matchers (DT & SWA support arbitrary C; BioEmu-2 indexed blocks match fixed widths)


def _match_dt_pre(eqn: Any) -> bool:
    if len(eqn.invars) != 5 or len(eqn.outvars) != 4:
        return False
    a_v, sc_v, sh_v, w_v, qb_v = eqn.invars
    a_sh, w_dt = _sh(a_v), _dt(w_v)
    if len(a_sh) < 2 or a_sh[-1] <= 0 or _dt(a_v) not in _FLOAT_DTYPES or w_dt not in _FLOAT_DTYPES:
        return False
    c = a_sh[-1]
    if _sh(w_v) != (4 * c, c) or _sh(qb_v) != (c,) or _sh(sc_v) != _sh(sh_v) or not _dt_cond_ok(_sh(sc_v), a_sh):
        return False
    return all(_sh(o) == a_sh and _dt(o) == w_dt for o in eqn.outvars)


def _match_dt_post(eqn: Any, *, ffn_mode: int) -> bool:
    if len(eqn.invars) != 10 or len(eqn.outvars) != 1:
        return False
    attn_v, g_v, a_v, g1_v, sc2_v, sh2_v, g2_v, wo_v, wup_v, wdn_v = eqn.invars
    a_sh = _sh(a_v)
    if len(a_sh) < 2 or a_sh[-1] <= 0 or any(_dt(v) not in _FLOAT_DTYPES for v in (attn_v, g_v, a_v)):
        return False
    if _sh(attn_v) != a_sh or _sh(g_v) != a_sh or _sh(eqn.outvars[0]) != a_sh or _dt(eqn.outvars[0]) != _dt(a_v):
        return False
    cond_shapes = {_sh(v) for v in (g1_v, sc2_v, sh2_v, g2_v)}
    if len(cond_shapes) != 1 or not _dt_cond_ok(next(iter(cond_shapes)), a_sh):
        return False
    return _check_ffn_weights(wo_v, wup_v, wdn_v, c=a_sh[-1], mult=2 if ffn_mode == 0 else 3)


def _match_rmsnorm_rope_3d_qkvg(eqn: Any) -> bool:
    if len(eqn.invars) != 3 or len(eqn.outvars) != 4:
        return False
    qkvg_v, cos_v, sin_v = eqn.invars
    sh, dt = _sh(qkvg_v), _dt(qkvg_v)
    if len(sh) < 4 or sh[-3] != 4 or sh[-1] != 32 or dt not in _FLOAT_DTYPES:
        return False
    if not all(_is_unbatched(_sh(v), 2) and _sh(v)[-2:] == (sh[-4], 16) for v in (cos_v, sin_v)):
        return False
    out_sh = (*sh[:-3], sh[-2], 32)
    return all(_sh(o) == out_sh and _dt(o) == dt for o in eqn.outvars)


def _match_swa_atom_pre(eqn: Any) -> bool:
    if len(eqn.invars) != 5 or len(eqn.outvars) != 4:
        return False
    a_v, mod_v, w_v, cos_v, sin_v = eqn.invars
    a_sh, w_dt = _sh(a_v), _dt(w_v)
    if (
        len(a_sh) < 2
        or a_sh[-1] <= 0
        or a_sh[-1] % 32 != 0
        or _dt(a_v) not in _FLOAT_DTYPES
        or w_dt not in _FLOAT_DTYPES
    ):
        return False
    n, c = a_sh[-2], a_sh[-1]
    if not _check_mod(_sh(mod_v), a_sh, n_dim=n, width=6 * c) or _sh(w_v) != (4 * c, c):
        return False
    if not all(_is_unbatched(_sh(v), 2) and _sh(v)[-2:] == (n, 16) for v in (cos_v, sin_v)):
        return False
    out_sh = (*a_sh[:-1], c // 32, 32)
    return all(_sh(o) == out_sh and _dt(o) == w_dt for o in eqn.outvars)


def _match_swa_atom_post(eqn: Any) -> bool:
    if len(eqn.invars) != 7 or len(eqn.outvars) != 1:
        return False
    attn_v, a_v, mod_v, mask_v, wo_v, wup_v, wdn_v = eqn.invars
    a_sh = _sh(a_v)
    if (
        len(a_sh) < 2
        or a_sh[-1] <= 0
        or a_sh[-1] % 32 != 0
        or _dt(a_v) not in _FLOAT_DTYPES
        or _dt(attn_v) not in _FLOAT_DTYPES
    ):
        return False
    n, c = a_sh[-2], a_sh[-1]
    if _sh(attn_v) not in (a_sh, (*a_sh[:-1], c // 32, 32)) or not _check_mod(_sh(mod_v), a_sh, n_dim=n, width=6 * c):
        return False
    if not _is_unbatched(_sh(mask_v), 1) or _sh(mask_v)[-1] != n:
        return False
    return (
        _sh(eqn.outvars[0]) == a_sh
        and _dt(eqn.outvars[0]) == _dt(a_v)
        and _check_ffn_weights(wo_v, wup_v, wdn_v, c=c, mult=2)
    )


def _match_indexed_atom_pre(eqn: Any) -> bool:
    if len(eqn.invars) != 5 or len(eqn.outvars) != 4:
        return False
    a_v, mod_v, ids_v, w_v, lns_v = eqn.invars
    a_sh, w_dt = _sh(a_v), _dt(w_v)
    if (
        len(a_sh) < 2
        or a_sh[-1] != 128
        or any(_dt(v) not in _FLOAT_DTYPES for v in (a_v, mod_v, w_v))
        or not _is_scalar_float(lns_v)
        or not _check_mod(_sh(mod_v), a_sh, n_dim=None, width=768)
        or _sh(ids_v) != (a_sh[-2],)
        or _sh(w_v) != (512, 128)
    ):
        return False
    out_sh = (*a_sh[:-1], 4, 32)
    return all(_sh(o) == out_sh and _dt(o) == w_dt for o in eqn.outvars)


def _match_indexed_atom_post(eqn: Any) -> bool:
    if len(eqn.invars) != 8 or len(eqn.outvars) != 1:
        return False
    attn_v, a_v, mod_v, ids_v, wo_v, wup_v, wdn_v, lns_v = eqn.invars
    a_sh = _sh(a_v)
    if (
        len(a_sh) < 2
        or a_sh[-1] != 128
        or any(_dt(v) not in _FLOAT_DTYPES for v in (attn_v, a_v, mod_v))
        or not _is_scalar_float(lns_v)
        or _sh(attn_v) not in (a_sh, (*a_sh[:-1], 4, 32))
        or not _check_mod(_sh(mod_v), a_sh, n_dim=None, width=768)
        or _sh(ids_v) != (a_sh[-2],)
    ):
        return False
    return (
        _sh(eqn.outvars[0]) == a_sh
        and _dt(eqn.outvars[0]) == _dt(a_v)
        and _check_ffn_weights(wo_v, wup_v, wdn_v, c=128, mult=2, h_exact=512)
    )


def _match_indexed_token_pre(eqn: Any) -> bool:
    if len(eqn.invars) != 6 or len(eqn.outvars) != 4:
        return False
    a_v, mod_v, mask_v, w_v, qb_v, lns_v = eqn.invars
    a_sh, w_dt = _sh(a_v), _dt(w_v)
    if (
        len(a_sh) < 2
        or a_sh[-1] != 768
        or any(_dt(v) not in _FLOAT_DTYPES for v in (a_v, mod_v, w_v))
        or not _is_scalar_float(lns_v)
        or not _check_mod(_sh(mod_v), a_sh, n_dim=a_sh[-2], width=4608)
        or not _is_unbatched(_sh(mask_v), 1)
        or _sh(mask_v)[-1] != a_sh[-2]
        or _sh(w_v) != (3072, 768)
        or _sh(qb_v) != (768,)
    ):
        return False
    qkv_sh = (*a_sh[:-1], 16, 48)
    return (
        all(_sh(o) == qkv_sh and _dt(o) == w_dt for o in eqn.outvars[:3])
        and _sh(eqn.outvars[3]) == a_sh
        and _dt(eqn.outvars[3]) == w_dt
    )


def _match_indexed_token_post(eqn: Any) -> bool:
    if len(eqn.invars) != 8 or len(eqn.outvars) != 1:
        return False
    attn_v, g_v, a_v, mod_v, wo_v, wup_v, wdn_v, lns_v = eqn.invars
    a_sh = _sh(a_v)
    if (
        len(a_sh) < 2
        or a_sh[-1] != 768
        or any(_dt(v) not in _FLOAT_DTYPES for v in (attn_v, g_v, a_v, mod_v))
        or not _is_scalar_float(lns_v)
        or _sh(attn_v) != a_sh
        or _sh(g_v) != a_sh
        or not _check_mod(_sh(mod_v), a_sh, n_dim=a_sh[-2], width=4608)
    ):
        return False
    return (
        _sh(eqn.outvars[0]) == a_sh
        and _dt(eqn.outvars[0]) == _dt(a_v)
        and _check_ffn_weights(wo_v, wup_v, wdn_v, c=768, mult=2, h_exact=3072)
    )


def _match_indexed_readout(eqn: Any) -> bool:
    if len(eqn.invars) != 6 or len(eqn.outvars) != 1:
        return False
    h_v, ah_v, tok_v, pad_v, nw_v, w_v = eqn.invars
    h_sh, ah_sh = _sh(h_v), _sh(ah_v)
    if len(h_sh) < 2 or h_sh[-1] <= 0 or any(_dt(v) not in _FLOAT_DTYPES for v in (h_v, ah_v, w_v)):
        return False
    n_atom, c = h_sh[-2], h_sh[-1]
    if (
        not _check_mod(ah_sh, h_sh, n_dim=None, width=c)
        or _sh(tok_v) != (n_atom,)
        or _sh(pad_v) != (n_atom,)
        or _sh(nw_v) != (c,)
        or _sh(w_v) != (3, c)
    ):
        return False
    return _sh(eqn.outvars[0]) == (*h_sh[:-1], 3) and _dt(eqn.outvars[0]) == jnp.dtype(jnp.float32)


# ---------------------------------------------------------------------------
# Registry: boundary name -> (matcher, folding_ops function name, kwargs)
# ---------------------------------------------------------------------------

_FUSION_SPECS: dict[str, tuple[Callable[[Any], bool], str, dict[str, Any]]] = {
    "hpf_dt_pre_attn": (_match_dt_pre, "dt_pre_attn", {"pre_sigmoid": False}),
    "hpf_dt_pre_attn_presig": (_match_dt_pre, "dt_pre_attn", {"pre_sigmoid": True}),
    "hpf_dt_post_attn_ffn_0": (lambda e: _match_dt_post(e, ffn_mode=0), "dt_post_attn_ffn", {"ffn_mode": 0}),
    "hpf_dt_post_attn_ffn_1": (lambda e: _match_dt_post(e, ffn_mode=1), "dt_post_attn_ffn", {"ffn_mode": 1}),
    "hpf_dt_post_attn_ffn_1_presig": (
        lambda e: _match_dt_post(e, ffn_mode=1),
        "dt_post_attn_ffn",
        {"ffn_mode": 1, "pre_sigmoid": True},
    ),
    "hpf_rmsnorm_rope_3d_qkvg": (_match_rmsnorm_rope_3d_qkvg, "rmsnorm_rope_3d_qkvg", {}),
    "hpf_swa_atom_pre": (_match_swa_atom_pre, "swa_atom_pre", {}),
    "hpf_swa_atom_post": (_match_swa_atom_post, "swa_atom_post", {}),
    "hpf_indexed_atom_pre": (_match_indexed_atom_pre, "indexed_atom_pre", {}),
    "hpf_indexed_atom_post": (_match_indexed_atom_post, "indexed_atom_post", {}),
    "hpf_indexed_token_pre": (_match_indexed_token_pre, "indexed_token_pre", {}),
    "hpf_indexed_token_post": (_match_indexed_token_post, "indexed_token_post", {}),
    "hpf_indexed_readout": (_match_indexed_readout, "indexed_readout", {}),
}


def is_fusion_name(name: str) -> bool:
    """True when ``name`` is a 1B fusion boundary handled by MLX."""
    return name in _FUSION_SPECS


def match_fusion_eqn(eqn: Any) -> str | None:
    """Return the matched 1B fusion boundary name if ``eqn`` matches MLX fusion rules, else ``None``."""
    if eqn.primitive.name != "jit" or jax.config.jax_default_matmul_precision is not None or _is_ad_eqn(eqn):
        return None
    jname = eqn.params.get("name", "")
    spec = _FUSION_SPECS.get(jname)
    return jname if (spec is not None and spec[0](eqn)) else None


def run_fusion(name: str, vals: Sequence[Any]) -> Any:
    """Execute the matched 1B MLX fusion handler."""
    from highpairformer.mlx import folding_ops

    _, fn_name, kwargs = _FUSION_SPECS[name]
    return getattr(folding_ops, fn_name)(*vals, **kwargs)
