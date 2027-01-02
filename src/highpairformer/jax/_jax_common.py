"""Backend-agnostic Jaxpr inspection, shape validation, and peephole-matching helpers."""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import ClosedJaxpr, Jaxpr, Literal, Var

_DEFAULT_WRAPPER_PRIMS = frozenset(
    {
        "remat2",
        "checkpoint_name",
        "named_call",
        "custom_jvp_call",
        "custom_vjp_call",
        "custom_vmap_call",
        "custom_lin",
        "eval_jaxpr",
        "closed_call",
        "linear_call",
        "hpf_linear_call",
        "xla_call",
        "pjit",
    }
)


def _pack_optional_args(required: Sequence[Any], *optional: Any) -> tuple[Any, ...]:
    return (*required, *(x for x in optional if x is not None))


def _unpack_optional_args(xs: Sequence[Any], offset: int, flags: Sequence[bool]) -> tuple[Any, ...]:
    it = iter(xs[offset:])
    return tuple(next(it) if flg else None for flg in flags)


def _can_broadcast_to(src_shape: tuple[int, ...], dst_shape: tuple[int, ...]) -> bool:
    if len(src_shape) > len(dst_shape):
        return False
    pad = len(dst_shape) - len(src_shape)
    return all(s == d or s == 1 for s, d in zip(src_shape, dst_shape[pad:], strict=True))


def _is_unbatched(shape: tuple[int, ...], trailing: int) -> bool:
    """True when all leading dimensions before the last ``trailing`` axes have product 1."""
    return len(shape) >= trailing and math.prod(shape[:-trailing]) == 1


def _dt_cond_shape_ok(cond_sh: tuple[int, ...], a_sh: tuple[int, ...]) -> bool:
    """True when ``cond_sh`` matches ``a_sh`` or cleanly broadcasts over a single leading batch axis."""
    if len(cond_sh) < 2 or cond_sh[-2:] != a_sh[-2:]:
        return False
    if cond_sh == a_sh or _is_unbatched(cond_sh, 2):
        return True
    return len(a_sh) >= 3 and (
        cond_sh == a_sh[1:] or (len(cond_sh) == len(a_sh) and cond_sh[0] == 1 and cond_sh[1:] == a_sh[1:])
    )


def _is_key_var(atom: Any) -> bool:
    aval = getattr(atom, "aval", None)
    return aval is not None and jax.dtypes.issubdtype(aval.dtype, jax.dtypes.prng_key)


def _is_ad_eqn(eqn: Any) -> bool:
    """True when ``eqn`` was created inside a JAX ``jvp`` or ``transpose`` transform."""
    stack = getattr(getattr(eqn.source_info, "name_stack", None), "stack", ())
    return any(type(f).__name__ == "Transform" and getattr(f, "name", None) in ("jvp", "transpose") for f in stack)


def _is_native_reduce_precision(dtype: Any, params: dict[str, Any]) -> bool:
    """True when ``reduce_precision`` matches ``dtype``'s native exponent/mantissa width (remat barrier no-op)."""
    dt = jnp.dtype(dtype)
    if not jnp.issubdtype(dt, jnp.floating):
        return False
    info = jnp.finfo(dt)
    return int(params["exponent_bits"]) == info.nexp and int(params["mantissa_bits"]) == info.nmant


def _scalar_literal(atom: Any) -> float | None:
    if not isinstance(atom, Literal):
        return None
    arr = np.asarray(atom.val)
    if arr.ndim != 0 or not jnp.issubdtype(arr.dtype, jnp.floating):
        return None
    val = float(arr.item())
    return val if math.isfinite(val) else None


def _int_literal(atom: Any) -> int | None:
    if not isinstance(atom, Literal):
        return None
    arr = np.asarray(atom.val)
    return int(arr.item()) if (arr.ndim == 0 and np.issubdtype(arr.dtype, np.integer)) else None


def _unwrap_subjaxpr(eqn: Any) -> tuple[Jaxpr | None, Sequence[Any]]:
    p = eqn.params
    for key in ("jaxpr", "call_jaxpr", "fun_jaxpr", "callee", "call"):
        sub = p.get(key)
        if sub is None:
            continue
        if isinstance(sub, ClosedJaxpr):
            return sub.jaxpr, sub.consts
        if isinstance(sub, Jaxpr):
            return sub, ()
    return None, ()


def _subjaxpr_has_prim(
    jaxpr: Jaxpr, prim_name: str, *, recurse_prims: Collection[str] = _DEFAULT_WRAPPER_PRIMS
) -> bool:
    for e in jaxpr.eqns:
        n = e.primitive.name
        if n == prim_name:
            return True
        if n in ("jit", "scan") or n in recurse_prims:
            callee, _ = _unwrap_subjaxpr(e)
            if callee is not None and _subjaxpr_has_prim(callee, prim_name, recurse_prims=recurse_prims):
                return True
    return False


def _is_primal_builtin(jit_name: str, eqn: Any, *, recurse_prims: Collection[str] = _DEFAULT_WRAPPER_PRIMS) -> bool:
    """Return True only when a builtin ``jit`` node is the primal activation (not a tangent/transpose wrapper)."""
    sub = eqn.params["jaxpr"].jaxpr
    if jit_name == "silu":
        return _subjaxpr_has_prim(sub, "logistic", recurse_prims=recurse_prims)
    if jit_name == "relu":
        return _subjaxpr_has_prim(sub, "max", recurse_prims=recurse_prims)
    if jit_name == "softplus":
        return (
            _subjaxpr_has_prim(sub, "log1p", recurse_prims=recurse_prims)
            or _subjaxpr_has_prim(sub, "exp", recurse_prims=recurse_prims)
            or _subjaxpr_has_prim(sub, "log", recurse_prims=recurse_prims)
        )
    if jit_name in ("erf", "erfc", "erf_inv"):
        return _subjaxpr_has_prim(sub, jit_name, recurse_prims=recurse_prims)
    return False


def _unpack_scan_inputs(params: dict[str, Any], seq: Sequence[Any]) -> tuple[list[Any], list[Any], list[Any]]:
    if "ft_in" in params:
        consts_t, carry_t, xs_t = params["ft_in"].update(seq).unpack()
        return list(consts_t), list(carry_t), list(xs_t)
    nc = int(params["num_consts"])
    n_carry = int(params["num_carry"])
    return list(seq[:nc]), list(seq[nc : nc + n_carry]), list(seq[nc + n_carry :])


def _valid_windowed_attn_shapes(
    q: Any,
    k: Any,
    v: Any,
    bias: Any,
    mask: Any | None,
    q_bias: Any | None,
    gate: Any | None,
    *,
    window_queries: int,
    window_keys: int,
    max_head_dim: int = 32,
    allow_non32: bool = False,
    valid_dtypes: Collection[Any] | None = None,
) -> bool:
    if (
        q is None
        or k is None
        or v is None
        or bias is None
        or (valid_dtypes is not None and np.dtype(q.dtype) not in valid_dtypes)
        or q.ndim < 3
        or k.shape != q.shape
        or v.shape != q.shape
        or q.shape[-1] <= 0
        or q.shape[-1] > max_head_dim
        or (q.shape[-1] != 32 and not allow_non32)
        or q.size == 0
    ):
        return False
    batch = q.shape[:-3]
    n_atoms, heads, width = q.shape[-3:]
    if (
        window_queries < 2
        or window_queries % 2
        or window_keys < window_queries
        or window_keys % 2
        or n_atoms <= 0
        or n_atoms % window_queries
    ):
        return False
    nw = n_atoms // window_queries
    if (
        bias.ndim < 4
        or bias.ndim > len(batch) + 4
        or bias.shape[-4:] != (nw, heads, window_queries, window_keys)
        or not _can_broadcast_to(bias.shape, (*batch, nw, heads, window_queries, window_keys))
    ):
        return False
    if mask is not None and (
        mask.ndim < 1 or mask.shape[-1] != n_atoms or not _can_broadcast_to(mask.shape, (*batch, n_atoms))
    ):
        return False
    if q_bias is not None and (q_bias.ndim > 2 or q_bias.size != heads * width):
        return False
    return gate is None or _can_broadcast_to(gate.shape, q.shape)


def _valid_factored_swiglu_gather_shapes(a: Any, b: Any, c: Any, hq: Any, ca_arr: Any, cb_arr: Any, ids: Any) -> bool:
    if any(x is None for x in (a, b, c, hq, ca_arr, cb_arr, ids)):
        return False
    if hq.ndim < 2 or hq.size == 0 or hq.shape[-1] <= 0 or hq.shape[-1] % 2 != 0:
        return False
    batch = hq.shape[:-2]
    n_atoms, two_h = hq.shape[-2:]
    if ids.ndim != 1 or ids.shape != (n_atoms,):
        return False
    if a.ndim < 2 or a.shape[-2] <= 0 or a.shape != (*batch, a.shape[-2], two_h):
        return False
    t1 = a.shape[-2]
    if b.ndim < 2 or c.shape != b.shape or b.shape[-2:] != (t1, two_h):
        return False
    b_prefix = b.shape[:-2]
    if b_prefix != batch and not all(d == 1 for d in b_prefix):
        return False
    return ca_arr.shape == (*batch, n_atoms) and cb_arr.shape == (*batch, n_atoms)


def _valid_weighted_rigid_align_shapes(src: Any, dst: Any, weights: Any) -> bool:
    if (
        src is None
        or dst is None
        or weights is None
        or src.ndim < 2
        or dst.shape != src.shape
        or src.shape[-1] != 3
        or src.size == 0
    ):
        return False
    return (
        1 <= weights.ndim <= src.ndim - 1
        and weights.shape[-1] == src.shape[-2]
        and _can_broadcast_to(weights.shape, src.shape[:-1])
    )


def _is_square_eqn(eqn: Any) -> bool:
    return eqn.primitive.name == "square" or (eqn.primitive.name == "integer_pow" and eqn.params.get("y") == 2)


def _get_var_def(
    v: Any,
    eqns: Sequence[Any],
    defs: dict[Var, int],
    uses: dict[Var, list[tuple[int, int]]],
    outvar_set: set[Var],
    expected_uses: int = 1,
) -> tuple[int, Any] | None:
    if not isinstance(v, Var) or v in outvar_set or len(uses.get(v, ())) != expected_uses:
        return None
    idx = defs.get(v)
    return None if idx is None else (idx, eqns[idx])


def _single_var_use(
    v: Var, eqns: Sequence[Any], uses: dict[Var, list[tuple[int, int]]], outvar_set: set[Var]
) -> tuple[int, int, Any] | None:
    if v in outvar_set or len(uses.get(v, ())) != 1:
        return None
    u_idx, u_slot = uses[v][0]
    return u_idx, u_slot, eqns[u_idx]


def _match_mean_last_axis(
    var: Any,
    expected_in: Var,
    ndim: int,
    c: int,
    eqns: Sequence[Any],
    defs: dict[Var, int],
    uses: dict[Var, list[tuple[int, int]]],
    outvar_set: set[Var],
    *,
    root_uses: int = 1,
    allow_cast: bool = False,
) -> list[int] | None:
    """Match ``mean(expected_in, axis=-1, keepdims=True)`` in ``div(bcast(sum))`` or ``bcast(div(sum))`` form."""

    def unwrap_cast(v: Any, n_u: int = 1) -> tuple[Any, list[int]]:
        if not allow_cast:
            return v, []
        hit = _get_var_def(v, eqns, defs, uses, outvar_set, n_u)
        return (
            (hit[1].invars[0], [hit[0]])
            if (hit is not None and hit[1].primitive.name == "convert_element_type")
            else (v, [])
        )

    def unwrap_scale(v: Any, n_u: int = 1) -> tuple[Any, int] | None:
        if (hit := _get_var_def(v, eqns, defs, uses, outvar_set, n_u)) is None:
            return None
        idx, eqn = hit
        if eqn.primitive.name == "div":
            s = _scalar_literal(eqn.invars[1])
            if s is not None and abs(s - float(c)) <= 1e-6 * max(1.0, float(c)):
                return eqn.invars[0], idx
        elif eqn.primitive.name == "mul":
            inv_c = 1.0 / float(c)
            for slot in (1, 0):
                s = _scalar_literal(eqn.invars[slot])
                if s is not None and abs(s - inv_c) <= 1e-5 * inv_c:
                    return eqn.invars[1 - slot], idx
        return None

    def unwrap_bcast(v: Any, n_u: int = 1) -> tuple[Any, int] | None:
        hit = _get_var_def(v, eqns, defs, uses, outvar_set, n_u)
        if (
            hit is not None
            and hit[1].primitive.name == "broadcast_in_dim"
            and tuple(hit[1].params["broadcast_dimensions"]) == tuple(range(ndim - 1))
        ):
            return hit[1].invars[0], hit[0]
        return None

    inner_var, post_cast = unwrap_cast(var, root_uses)
    inner_uses = 1 if post_cast else root_uses
    for first, second in ((unwrap_scale, unwrap_bcast), (unwrap_bcast, unwrap_scale)):
        if (s1 := first(inner_var, inner_uses)) is None or (s2 := second(s1[0], 1)) is None:
            continue
        red = _get_var_def(s2[0], eqns, defs, uses, outvar_set)
        if red is None or red[1].primitive.name != "reduce_sum" or tuple(red[1].params["axes"]) != (ndim - 1,):
            return None
        red_in = red[1].invars[0]
        if red_in is expected_in:
            return [red[0], s2[1], s1[1], *post_cast]
        pre_in, pre_cast = unwrap_cast(red_in, 1)
        return [*pre_cast, red[0], s2[1], s1[1], *post_cast] if (pre_cast and pre_in is expected_in) else None
    return None


def _match_layer_norm_core(
    norm_in_var: Var,
    var_var: Any,
    mul_norm_idx: int,
    add_eps_idx: int,
    rsqrt_idx: int,
    ndim: int,
    channels: int,
    eqns: Sequence[Any],
    defs: dict[Var, int],
    uses: dict[Var, list[tuple[int, int]]],
    outvar_set: set[Var],
    *,
    allow_cast_in_mean: bool = False,
) -> tuple[list[int], Var, int] | None:
    """Match ``(x - mean(x)) * rsqrt(mean((x - mean(x))**2) + eps)`` for both shared and duplicated ``sub``."""
    sub_idx = defs.get(norm_in_var)
    if (
        sub_idx is None
        or norm_in_var in outvar_set
        or eqns[sub_idx].primitive.name != "sub"
        or not isinstance(eqns[sub_idx].invars[0], Var)
    ):
        return None
    cand_x, mean_var = eqns[sub_idx].invars
    centered_uses = uses.get(norm_in_var, ())
    extra_sub_idx, sq_idx = None, -1
    if len(centered_uses) == 2:
        sq_cands = [ui for ui, _ in centered_uses if ui != mul_norm_idx]
        sq_idx = sq_cands[0] if len(sq_cands) == 1 else -1
    elif len(centered_uses) == 1:
        for ui, us in uses.get(cand_x, ()):
            if (
                ui != sub_idx
                and us == 0
                and eqns[ui].primitive.name == "sub"
                and eqns[ui].invars[1] is mean_var
                and (c2 := _single_var_use(eqns[ui].outvars[0], eqns, uses, outvar_set)) is not None
                and _is_square_eqn(c2[2])
            ):
                extra_sub_idx, sq_idx = ui, c2[0]
                break
    if sq_idx < 0 or not _is_square_eqn(eqns[sq_idx]):
        return None
    sq_var = eqns[sq_idx].outvars[0]
    if sq_var in outvar_set or len(uses.get(sq_var, ())) != 1:
        return None
    m_idxs = _match_mean_last_axis(
        mean_var,
        cand_x,
        ndim,
        channels,
        eqns,
        defs,
        uses,
        outvar_set,
        root_uses=2 if extra_sub_idx is not None else 1,
        allow_cast=allow_cast_in_mean,
    )
    v_idxs = _match_mean_last_axis(
        var_var, sq_var, ndim, channels, eqns, defs, uses, outvar_set, allow_cast=allow_cast_in_mean
    )
    if m_idxs is None or v_idxs is None:
        return None
    matched = [*m_idxs, sub_idx, sq_idx, *v_idxs, add_eps_idx, rsqrt_idx, mul_norm_idx]
    if extra_sub_idx is not None:
        matched.append(extra_sub_idx)
    return matched, cand_x, (3 if extra_sub_idx is not None else 2)
