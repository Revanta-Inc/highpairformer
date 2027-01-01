"""Shared 1B pure-JAX ``jax.jit(..., inline=False)`` fusion Jaxpr shape/dtype matchers."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp

from highpairformer.jax._jax_common import _dt_cond_shape_ok, _is_ad_eqn, _is_unbatched

_F32 = jnp.dtype(jnp.float32)
_FLOAT_DTYPES = (jnp.dtype(jnp.float16), jnp.dtype(jnp.bfloat16), _F32)


@dataclass(frozen=True)
class FusionMatchPolicy:
    """Backend-specific dtype and channel-width constraints for 1B Jaxpr fusion matching."""

    stream_dtypes: tuple[Any, ...] = _FLOAT_DTYPES
    weight_dtypes: tuple[Any, ...] = _FLOAT_DTYPES
    qkvg_dtypes: tuple[Any, ...] = _FLOAT_DTYPES
    check_attn_dtypes: bool = True
    check_all_ffn_weight_dtypes: bool = True
    check_scalar_float_lns: bool = True
    dt_h_mult: int | None = None
    swa_c: int | None = None
    swa_h: int | None = None
    readout_c: int | None = None
    readout_check_nw_dtype: bool = False
    readout_allow_bcast_ah: bool = True


def _sh(var: Any) -> tuple[int, ...]:
    return tuple(int(d) for d in var.aval.shape)


def _dt(var: Any) -> Any:
    return jnp.dtype(var.aval.dtype)


def _check_mod(
    mod_sh: tuple[int, ...], a_sh: tuple[int, ...], *, n_dim: int | None, width: int, allow_bcast: bool = True
) -> bool:
    if len(mod_sh) < 2 or mod_sh[-1] != width or mod_sh[-2] <= 0 or (n_dim is not None and mod_sh[-2] != n_dim):
        return False
    lead_m, lead_a = math.prod(mod_sh[:-2]), math.prod(a_sh[:-2])
    return (lead_m in (1, lead_a)) if allow_bcast else (lead_m == lead_a)


def _check_ffn_weights(
    wo: Any, wup: Any, wdn: Any, *, c: int, mult: int, h_exact: int | None, policy: FusionMatchPolicy
) -> bool:
    ws = (wo, wup, wdn) if policy.check_all_ffn_weight_dtypes else (wo,)
    if any(_dt(w) not in policy.weight_dtypes for w in ws):
        return False
    wo_sh, wup_sh, wdn_sh = _sh(wo), _sh(wup), _sh(wdn)
    if wo_sh != (c, c) or len(wup_sh) != 2 or len(wdn_sh) != 2:
        return False
    h = wdn_sh[1]
    return h > 0 and (h_exact is None or h == h_exact) and wup_sh == (mult * h, c) and wdn_sh == (c, h)


def _match_dt_pre(eqn: Any, policy: FusionMatchPolicy) -> bool:
    if len(eqn.invars) != 5 or len(eqn.outvars) != 4:
        return False
    a_v, sc_v, sh_v, w_v, qb_v = eqn.invars
    a_sh, w_dt = _sh(a_v), _dt(w_v)
    if len(a_sh) < 2 or a_sh[-1] <= 0 or _dt(a_v) not in policy.stream_dtypes or w_dt not in policy.weight_dtypes:
        return False
    c = a_sh[-1]
    if _sh(w_v) != (4 * c, c) or _sh(qb_v) != (c,) or _sh(sc_v) != _sh(sh_v) or not _dt_cond_shape_ok(_sh(sc_v), a_sh):
        return False
    return all(_sh(o) == a_sh and _dt(o) == w_dt for o in eqn.outvars)


def _match_dt_post(eqn: Any, policy: FusionMatchPolicy, *, ffn_mode: int) -> bool:
    if len(eqn.invars) != 10 or len(eqn.outvars) != 1:
        return False
    attn_v, g_v, a_v, g1_v, sc2_v, sh2_v, g2_v, wo_v, wup_v, wdn_v = eqn.invars
    a_sh = _sh(a_v)
    dt_vars = (attn_v, g_v, a_v) if policy.check_attn_dtypes else (a_v,)
    if len(a_sh) < 2 or a_sh[-1] <= 0 or any(_dt(v) not in policy.stream_dtypes for v in dt_vars):
        return False
    if _sh(attn_v) != a_sh or _sh(g_v) != a_sh or _sh(eqn.outvars[0]) != a_sh or _dt(eqn.outvars[0]) != _dt(a_v):
        return False
    cond_shapes = {_sh(v) for v in (g1_v, sc2_v, sh2_v, g2_v)}
    if len(cond_shapes) != 1 or not _dt_cond_shape_ok(next(iter(cond_shapes)), a_sh):
        return False
    c = a_sh[-1]
    h_exact = None if policy.dt_h_mult is None else policy.dt_h_mult * c
    return _check_ffn_weights(wo_v, wup_v, wdn_v, c=c, mult=2 if ffn_mode == 0 else 3, h_exact=h_exact, policy=policy)


def _match_rmsnorm_rope_3d_qkvg(eqn: Any, policy: FusionMatchPolicy) -> bool:
    if len(eqn.invars) != 3 or len(eqn.outvars) != 4:
        return False
    qkvg_v, cos_v, sin_v = eqn.invars
    sh, dt = _sh(qkvg_v), _dt(qkvg_v)
    if len(sh) < 4 or sh[-3] != 4 or sh[-1] != 32 or dt not in policy.qkvg_dtypes:
        return False
    if not all(_is_unbatched(_sh(v), 2) and _sh(v)[-2:] == (sh[-4], 16) for v in (cos_v, sin_v)):
        return False
    out_sh = (*sh[:-3], sh[-2], 32)
    return all(_sh(o) == out_sh and _dt(o) == dt for o in eqn.outvars)


def _is_scalar_stream(var: Any, policy: FusionMatchPolicy) -> bool:
    return math.prod(_sh(var)) == 1 and _dt(var) in policy.stream_dtypes


def _match_mod_pre(eqn: Any, policy: FusionMatchPolicy, *, kind: str) -> bool:
    nin = 6 if kind == "tok" else 5
    if len(eqn.invars) != nin or len(eqn.outvars) != 4:
        return False
    a_v, mod_v = eqn.invars[:2]
    w_v = eqn.invars[2] if kind == "swa" else eqn.invars[3]
    a_sh, w_dt = _sh(a_v), _dt(w_v)
    if len(a_sh) < 2 or _dt(a_v) not in policy.stream_dtypes or w_dt not in policy.weight_dtypes:
        return False
    n, c = a_sh[-2], a_sh[-1]
    c_req = policy.swa_c if kind == "swa" else (128 if kind == "atom" else 768)
    if (c != c_req) if c_req is not None else (c <= 0 or c % 32 != 0):
        return False
    if kind != "swa" and (
        _dt(mod_v) not in policy.stream_dtypes
        or (policy.check_scalar_float_lns and not _is_scalar_stream(eqn.invars[-1], policy))
    ):
        return False
    if not _check_mod(_sh(mod_v), a_sh, n_dim=None if kind == "atom" else n, width=6 * c) or _sh(w_v) != (4 * c, c):
        return False
    if kind == "swa":
        if not all(_is_unbatched(_sh(v), 2) and _sh(v)[-2:] == (n, 16) for v in eqn.invars[3:5]):
            return False
    elif kind == "atom":
        if _sh(eqn.invars[2]) != (n,):
            return False
    else:
        mask_sh = _sh(eqn.invars[2])
        if not _is_unbatched(mask_sh, 1) or mask_sh[-1] != n or _sh(eqn.invars[4]) != (c,):
            return False
    qkv_sh = (*a_sh[:-1], 16, 48) if kind == "tok" else (*a_sh[:-1], c // 32, 32)
    g_sh = a_sh if kind == "tok" else qkv_sh
    return (
        all(_sh(o) == qkv_sh and _dt(o) == w_dt for o in eqn.outvars[:3])
        and _sh(eqn.outvars[3]) == g_sh
        and _dt(eqn.outvars[3]) == w_dt
    )


def _match_mod_post(eqn: Any, policy: FusionMatchPolicy, *, kind: str) -> bool:
    nin = 7 if kind == "swa" else 8
    if len(eqn.invars) != nin or len(eqn.outvars) != 1:
        return False
    if kind == "tok":
        attn_v, g_v, a_v, mod_v, wo_v, wup_v, wdn_v, lns_v = eqn.invars
        aux_v = None
    elif kind == "swa":
        attn_v, a_v, mod_v, aux_v, wo_v, wup_v, wdn_v = eqn.invars
        g_v = lns_v = None
    else:
        attn_v, a_v, mod_v, aux_v, wo_v, wup_v, wdn_v, lns_v = eqn.invars
        g_v = None
    a_sh = _sh(a_v)
    dt_vars = (
        a_v,
        *(v for v in (attn_v, g_v) if policy.check_attn_dtypes and v is not None),
        *((mod_v,) if kind != "swa" else ()),
    )
    if len(a_sh) < 2 or any(_dt(v) not in policy.stream_dtypes for v in dt_vars):
        return False
    n, c = a_sh[-2], a_sh[-1]
    c_req = policy.swa_c if kind == "swa" else (128 if kind == "atom" else 768)
    h_req = policy.swa_h if kind == "swa" else (512 if kind == "atom" else 3072)
    if (c != c_req) if c_req is not None else (c <= 0 or c % 32 != 0):
        return False
    if lns_v is not None and policy.check_scalar_float_lns and not _is_scalar_stream(lns_v, policy):
        return False
    attn_ok = (
        (_sh(attn_v) == a_sh and _sh(g_v) == a_sh)
        if kind == "tok"
        else (_sh(attn_v) in (a_sh, (*a_sh[:-1], c // 32, 32)))
    )
    if not attn_ok or not _check_mod(_sh(mod_v), a_sh, n_dim=None if kind == "atom" else n, width=6 * c):
        return False
    if kind == "swa" and (not _is_unbatched(_sh(aux_v), 1) or _sh(aux_v)[-1] != n):
        return False
    if kind == "atom" and _sh(aux_v) != (n,):
        return False
    return (
        _sh(eqn.outvars[0]) == a_sh
        and _dt(eqn.outvars[0]) == _dt(a_v)
        and _check_ffn_weights(wo_v, wup_v, wdn_v, c=c, mult=2, h_exact=h_req, policy=policy)
    )


def _match_indexed_readout(eqn: Any, policy: FusionMatchPolicy) -> bool:
    if len(eqn.invars) != 6 or len(eqn.outvars) != 1:
        return False
    h_v, ah_v, tok_v, pad_v, nw_v, w_v = eqn.invars
    h_sh, ah_sh = _sh(h_v), _sh(ah_v)
    if len(h_sh) < 2:
        return False
    n_atom, c = h_sh[-2], h_sh[-1]
    if (c != policy.readout_c) if policy.readout_c is not None else (c <= 0):
        return False
    dt_vars = (h_v, ah_v, nw_v, w_v) if policy.readout_check_nw_dtype else (h_v, ah_v, w_v)
    if (
        any(_dt(v) not in policy.stream_dtypes for v in dt_vars)
        or not _check_mod(ah_sh, h_sh, n_dim=None, width=c, allow_bcast=policy.readout_allow_bcast_ah)
        or _sh(tok_v) != (n_atom,)
        or _sh(pad_v) != (n_atom,)
        or _sh(nw_v) != (c,)
        or _sh(w_v) != (3, c)
    ):
        return False
    return _sh(eqn.outvars[0]) == (*h_sh[:-1], 3) and _dt(eqn.outvars[0]) == _F32


_FUSION_MATCHERS: dict[str, Callable[[Any, FusionMatchPolicy], bool]] = {
    "hpf_dt_pre_attn": _match_dt_pre,
    "hpf_dt_pre_attn_presig": _match_dt_pre,
    "hpf_dt_post_attn_ffn_0": lambda e, p: _match_dt_post(e, p, ffn_mode=0),
    "hpf_dt_post_attn_ffn_1": lambda e, p: _match_dt_post(e, p, ffn_mode=1),
    "hpf_dt_post_attn_ffn_1_presig": lambda e, p: _match_dt_post(e, p, ffn_mode=1),
    "hpf_rmsnorm_rope_3d_qkvg": _match_rmsnorm_rope_3d_qkvg,
    "hpf_swa_atom_pre": lambda e, p: _match_mod_pre(e, p, kind="swa"),
    "hpf_swa_atom_post": lambda e, p: _match_mod_post(e, p, kind="swa"),
    "hpf_indexed_atom_pre": lambda e, p: _match_mod_pre(e, p, kind="atom"),
    "hpf_indexed_atom_post": lambda e, p: _match_mod_post(e, p, kind="atom"),
    "hpf_indexed_token_pre": lambda e, p: _match_mod_pre(e, p, kind="tok"),
    "hpf_indexed_token_post": lambda e, p: _match_mod_post(e, p, kind="tok"),
    "hpf_indexed_readout": _match_indexed_readout,
}


def is_common_fusion_name(name: str) -> bool:
    return name in _FUSION_MATCHERS


def match_common_fusion_eqn(eqn: Any, policy: FusionMatchPolicy) -> str | None:
    """Return the matched 1B fusion boundary name under ``policy``, else ``None``."""
    if eqn.primitive.name != "jit" or jax.config.jax_default_matmul_precision is not None or _is_ad_eqn(eqn):
        return None
    jname = eqn.params.get("name", "")
    matcher = _FUSION_MATCHERS.get(jname)
    return jname if (matcher is not None and matcher(eqn, policy)) else None
