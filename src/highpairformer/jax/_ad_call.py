"""Backend-agnostic custom AD call primitive (``hpf_linear_call``) and fused AD helper."""

from __future__ import annotations

import functools
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
from jax.custom_derivatives import SymbolicZero
from jax.extend.core import ClosedJaxpr, Primitive
from jax.interpreters import ad as jax_ad
from jax.interpreters import batching as jax_batching
from jax.interpreters import mlir as jax_mlir


@functools.cache
def _ad_tracer_types() -> tuple[type, ...]:
    from jax.interpreters import ad as public_ad

    types: list[type] = [public_ad.JVPTracer]
    linearize = getattr(public_ad, "LinearizeTracer", None)
    if linearize is None:
        try:
            from jax._src.interpreters import ad as src_ad

            linearize = getattr(src_ad, "LinearizeTracer", None)
        except ImportError:
            linearize = None
    if isinstance(linearize, type) and linearize not in types:
        types.append(linearize)
    return tuple(types)


def _has_ad_tracer(args: Sequence[Any]) -> bool:
    """True when any argument is a JAX forward/reverse AD tracer (possibly inside vmap)."""
    ad_types = _ad_tracer_types()
    for arg in args:
        cur = arg
        while isinstance(cur, jax.core.Tracer):
            if isinstance(cur, ad_types):
                return True
            cur = getattr(cur, "val", None)
    return False


@functools.cache
def _batch_tracer_type() -> type | None:
    from jax.interpreters import batching as public_batching

    bt = getattr(public_batching, "BatchTracer", None)
    if bt is None:
        try:
            from jax._src.interpreters import batching as src_batching

            bt = getattr(src_batching, "BatchTracer", None)
        except ImportError:
            bt = None
    return bt if isinstance(bt, type) else None


def _has_batch_tracer(args: Sequence[Any], *, nonleading_only: bool = False) -> bool:
    """True when any argument is a ``BatchTracer`` (optionally only for non-zero ``batch_dim``)."""
    bt = _batch_tracer_type()
    if bt is None:
        return False
    for arg in args:
        cur = arg
        while isinstance(cur, jax.core.Tracer):
            if isinstance(cur, bt):
                bd = getattr(cur, "batch_dim", None)
                if not nonleading_only or (isinstance(bd, int) and bd != 0):
                    return True
            cur = getattr(cur, "val", None)
    return False


def _eval_closed_jaxpr(cjaxpr: ClosedJaxpr, args: Sequence[Any]) -> list[Any]:
    return list(jax.core.eval_jaxpr(cjaxpr.jaxpr, cjaxpr.consts, *args))


def _to_structs(xs: Sequence[Any]) -> tuple[jax.ShapeDtypeStruct, ...]:
    return tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in xs)


def _resolve_platform_index(platforms: Sequence[str]) -> int:
    if "cpu" in platforms:
        return platforms.index("cpu")
    if "default" in platforms:
        return platforms.index("default")
    return len(platforms) - 1


_hpf_linear_call_p = Primitive("hpf_linear_call")
_hpf_linear_call_p.multiple_results = True


def _hpf_linear_call_impl(
    *args: Any,
    callee: ClosedJaxpr,
    transpose_thunk: Callable[[tuple[bool, ...]], ClosedJaxpr],
    num_res: int,
) -> list[Any]:
    del transpose_thunk, num_res
    return _eval_closed_jaxpr(callee, args)


def _hpf_linear_call_abstract_eval(
    *avals: Any,
    callee: ClosedJaxpr,
    transpose_thunk: Callable[[tuple[bool, ...]], ClosedJaxpr],
    num_res: int,
) -> list[Any]:
    del avals, transpose_thunk, num_res
    return list(callee.out_avals)


def _hpf_linear_call_jvp(
    primals: Sequence[Any],
    tangents: Sequence[Any],
    *,
    callee: ClosedJaxpr,
    transpose_thunk: Callable[[tuple[bool, ...]], ClosedJaxpr],
    num_res: int,
) -> tuple[list[Any], list[Any]]:
    res_p, lin_p = primals[:num_res], primals[num_res:]
    res_t, lin_t = tangents[:num_res], tangents[num_res:]
    if not all(type(t) is jax_ad.Zero for t in res_t):
        raise NotImplementedError("Differentiating through fused linear_call residuals is not supported")
    primals_out = _hpf_linear_call_p.bind(
        *res_p, *lin_p, callee=callee, transpose_thunk=transpose_thunk, num_res=num_res
    )
    if all(type(t) is jax_ad.Zero for t in lin_t):
        tangents_out: list[Any] = [jax_ad.Zero(a) for a in callee.out_avals]
    else:
        lin_t_vals = [jax_ad.instantiate_zeros(t) for t in lin_t]
        tangents_out = _hpf_linear_call_p.bind(
            *res_p, *lin_t_vals, callee=callee, transpose_thunk=transpose_thunk, num_res=num_res
        )
    return list(primals_out), list(tangents_out)


def _hpf_linear_call_transpose(
    cts: Sequence[Any],
    *args: Any,
    callee: ClosedJaxpr,
    transpose_thunk: Callable[[tuple[bool, ...]], ClosedJaxpr],
    num_res: int,
) -> list[Any]:
    nz_mask = tuple(type(ct) is not jax_ad.Zero for ct in cts)
    if not any(nz_mask):
        return [None] * len(args)
    res_args = args[:num_res]
    active_cts = [ct for ct, nz in zip(cts, nz_mask, strict=True) if nz]
    t_callee = transpose_thunk(nz_mask)

    @functools.cache
    def rev_thunk(rev_nz_mask: tuple[bool, ...]) -> ClosedJaxpr:
        lin_avals = callee.in_avals[num_res:]
        active_lin = [a for a, nz in zip(lin_avals, rev_nz_mask, strict=True) if nz]

        def _rev(*xs: Any) -> tuple[Any, ...]:
            lin_iter = iter(xs[num_res:])
            lin_full = [
                next(lin_iter) if nz else jnp.zeros(a.shape, a.dtype)
                for a, nz in zip(lin_avals, rev_nz_mask, strict=True)
            ]
            outs = _eval_closed_jaxpr(callee, (*xs[:num_res], *lin_full))
            return tuple(o for o, nz in zip(outs, nz_mask, strict=True) if nz)

        return jax.make_jaxpr(_rev)(*_to_structs(callee.in_avals[:num_res]), *_to_structs(active_lin))

    cts_out = _hpf_linear_call_p.bind(
        *res_args, *active_cts, callee=t_callee, transpose_thunk=rev_thunk, num_res=num_res
    )
    return [None] * num_res + [
        ct if jax_ad.is_undefined_primal(a) else None for ct, a in zip(cts_out, args[num_res:], strict=True)
    ]


def _hpf_linear_call_vmap(
    batched_args: Sequence[Any],
    batch_dims: Sequence[int | None],
    *,
    callee: ClosedJaxpr,
    transpose_thunk: Callable[[tuple[bool, ...]], ClosedJaxpr],
    num_res: int,
) -> tuple[list[Any], tuple[int, ...]]:
    args_m = [
        jnp.moveaxis(x, d, 0) if d is not None and d != 0 else x for x, d in zip(batched_args, batch_dims, strict=True)
    ]
    in_axes = tuple(0 if d is not None else None for d in batch_dims)
    res_axes, lin_axes = in_axes[:num_res], in_axes[num_res:]
    res_args, lin_args = args_m[:num_res], args_m[num_res:]
    res_structs = _to_structs(res_args)
    batched_callee = jax.make_jaxpr(
        jax.vmap(lambda *xs: tuple(_eval_closed_jaxpr(callee, xs)), in_axes=in_axes, out_axes=0)
    )(*res_structs, *_to_structs(lin_args))
    out_structs = _to_structs(batched_callee.out_avals)

    @functools.cache
    def batched_transpose_thunk(nz_mask: tuple[bool, ...]) -> ClosedJaxpr:
        t_callee = transpose_thunk(nz_mask)
        active_out = tuple(s for s, nz in zip(out_structs, nz_mask, strict=True) if nz)
        t_in_axes = res_axes + (0,) * len(active_out)

        def _batched_t(*xs: Any) -> tuple[Any, ...]:
            raw = jax.vmap(lambda *ys: tuple(_eval_closed_jaxpr(t_callee, ys)), in_axes=t_in_axes, out_axes=0)(*xs)
            return tuple(r if ax is not None else jnp.sum(r, axis=0) for r, ax in zip(raw, lin_axes, strict=True))

        return jax.make_jaxpr(_batched_t)(*res_structs, *active_out)

    outs = _hpf_linear_call_p.bind(
        *res_args, *lin_args, callee=batched_callee, transpose_thunk=batched_transpose_thunk, num_res=num_res
    )
    return list(outs), (0,) * len(outs)


_hpf_linear_call_p.def_impl(_hpf_linear_call_impl)
_hpf_linear_call_p.def_abstract_eval(_hpf_linear_call_abstract_eval)
jax_ad.primitive_jvps[_hpf_linear_call_p] = _hpf_linear_call_jvp
jax_ad.primitive_transposes[_hpf_linear_call_p] = _hpf_linear_call_transpose
jax_batching.primitive_batchers[_hpf_linear_call_p] = _hpf_linear_call_vmap
jax_mlir.register_lowering(_hpf_linear_call_p, jax_mlir.lower_fun(_hpf_linear_call_impl, multiple_results=True))


def _hpf_linear_call(
    fun: Callable[[Any, Any], Any],
    fun_transpose: Callable[[Any, Any], Any],
    res_args: Any,
    lin_args: Any,
) -> Any:
    """Linear call with custom transpose and full vmap + SymbolicZero support."""
    res_flat, res_tree = jax.tree_util.tree_flatten(res_args)
    lin_flat, lin_tree = jax.tree_util.tree_flatten(lin_args)
    res_structs = _to_structs(res_flat)
    n_res = len(res_flat)

    def _flat_fun(*xs: Any) -> Any:
        r = jax.tree_util.tree_unflatten(res_tree, xs[:n_res])
        lin = jax.tree_util.tree_unflatten(lin_tree, xs[n_res:])
        return fun(r, lin)

    callee, out_shape = jax.make_jaxpr(_flat_fun, return_shape=True)(*res_structs, *_to_structs(lin_flat))
    out_tree = jax.tree_util.tree_structure(out_shape)
    out_avals = callee.out_avals

    @functools.cache
    def transpose_thunk(nz_mask: tuple[bool, ...]) -> ClosedJaxpr:
        active_ct = [a for a, nz in zip(out_avals, nz_mask, strict=True) if nz]

        def _flat_t(*xs: Any) -> tuple[Any, ...]:
            r = jax.tree_util.tree_unflatten(res_tree, xs[:n_res])
            ct_iter = iter(xs[n_res:])
            ct_flat = [next(ct_iter) if nz else SymbolicZero(a) for a, nz in zip(out_avals, nz_mask, strict=True)]
            lin_ct = fun_transpose(r, jax.tree_util.tree_unflatten(out_tree, ct_flat))
            lin_ct_flat, lin_ct_tree = jax.tree_util.tree_flatten(lin_ct)
            if lin_ct_tree != lin_tree:
                raise TypeError(f"transpose output pytree {lin_ct_tree} != linear input pytree {lin_tree}")
            return tuple(lin_ct_flat)

        return jax.make_jaxpr(_flat_t)(*res_structs, *_to_structs(active_ct))

    outs = _hpf_linear_call_p.bind(*res_flat, *lin_flat, callee=callee, transpose_thunk=transpose_thunk, num_res=n_res)
    return jax.tree_util.tree_unflatten(out_tree, outs)


def _call_fused_ad(
    primal_fn: Callable[..., Any],
    ref_fn: Callable[..., Any],
    fwd_with_extra: Callable[..., tuple[Any, tuple[Any, ...]]],
    bwd_fn: Callable[..., tuple[Any, ...]],
    args: tuple[Any, ...],
    *,
    diff_count: int,
    call_untraced: Callable[..., Any],
    bwd_takes_active_idx: bool = False,
) -> Any:
    """Emit a ``custom_jvp`` fused op whose tangent is a vmap-safe linear call to plain JVP / fused backward."""

    @jax.custom_jvp
    def _op(*xs: Any) -> Any:
        return primal_fn(*xs)

    def _op_jvp(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, Any]:
        active_idx = tuple(
            i
            for i in range(diff_count)
            if not isinstance(tangents[i], SymbolicZero)
            and jnp.issubdtype(primals[i].dtype, jnp.inexact)
            and getattr(tangents[i], "dtype", None) != jax.dtypes.float0
        )
        if not active_idx:
            out = primal_fn(*primals)
            return out, jax.tree_util.tree_map(lambda o: SymbolicZero(o.aval), out)

        out, extra_res = fwd_with_extra(*primals)

        def _jvp_lin(res: tuple[tuple[Any, ...], tuple[Any, ...]], active_t: tuple[Any, ...]) -> Any:
            p_all, _ = res
            active_p = tuple(p_all[i] for i in active_idx)

            def _active_ref(*a_p: Any) -> Any:
                full_p = list(p_all)
                for idx, val in zip(active_idx, a_p, strict=True):
                    full_p[idx] = val
                return call_untraced(ref_fn, *full_p)

            _, tout = jax.jvp(_active_ref, active_p, active_t)
            return tout

        def _bwd_lin(res: tuple[tuple[Any, ...], tuple[Any, ...]], ct: Any) -> tuple[Any, ...]:
            p_all, extra = res
            if bwd_takes_active_idx:
                return bwd_fn(p_all, extra, ct, active_idx)
            grads = bwd_fn(p_all, extra, ct)
            return tuple(grads[i] for i in active_idx)

        tout = _hpf_linear_call(_jvp_lin, _bwd_lin, (primals, extra_res), tuple(tangents[i] for i in active_idx))
        return out, tout

    _op.defjvp(_op_jvp, symbolic_zeros=True)
    return _op(*args)


def _make_named_jit(
    name: str,
    fn: Callable[..., Any],
    *,
    call_untraced: Callable[..., Any],
    allow_vmap: bool = True,
    keep_unused: bool = False,
) -> Callable[..., Any]:
    """Wrap ``fn`` in an inline=False ``jit`` marker safe under AD and ``vmap``.

    When ``allow_vmap=False``, ``vmap`` calls (including ``B=1`` and ``lax.map(..., batch_size=1)``)
    unbatch via ``custom_vmap`` (zero-copy squeeze for ``axis_size == 1``, ``lax.scan`` for
    ``axis_size > 1``) so fixed-rank fused kernels still fire instead of falling back.
    """

    def raw_call(*args: Any) -> Any:
        return call_untraced(fn, *args)

    raw_call.__name__ = name
    jitted = jax.jit(raw_call, inline=False, keep_unused=keep_unused)
    if allow_vmap:

        def dispatch(*args: Any) -> Any:
            if _has_ad_tracer(args) or _has_batch_tracer(args, nonleading_only=True):
                return raw_call(*args)
            return jitted(*args)

        return dispatch

    from jax.custom_batching import custom_vmap

    from highpairformer.jax import _runtime

    @custom_vmap
    def _call(*args: Any) -> Any:
        return jitted(*args)

    @_call.def_vmap
    def _call_vmap(axis_size: int, in_batched: tuple[bool, ...], *args: Any) -> tuple[Any, Any]:
        if not any(in_batched):
            out = dispatch(*args)
            return out, jax.tree_util.tree_map(lambda _: False, out)
        if axis_size == 1:
            unbatched = [jnp.squeeze(a, axis=0) if b else a for a, b in zip(args, in_batched, strict=True)]
            out = dispatch(*unbatched)
            return (
                jax.tree_util.tree_map(lambda o: jnp.expand_dims(o, axis=0), out),
                jax.tree_util.tree_map(lambda _: True, out),
            )
        mapped_idx = [i for i, b in enumerate(in_batched) if b]
        xs = tuple(args[i] for i in mapped_idx)

        def _step(_: None, x_slice: tuple[Any, ...]) -> tuple[None, Any]:
            full = list(args)
            for idx, val in zip(mapped_idx, x_slice, strict=True):
                full[idx] = val
            return None, dispatch(*full)

        _, ys = jax.lax.scan(_step, None, xs, length=axis_size)
        return ys, jax.tree_util.tree_map(lambda _: True, ys)

    def dispatch(*args: Any) -> Any:
        if _runtime.is_differentiating() or _has_ad_tracer(args):
            return raw_call(*args)
        if _runtime.is_vmap_tracing() or _has_batch_tracer(args):
            return _call(*args)
        return jitted(*args)

    return dispatch


__all__ = [
    "_ad_tracer_types",
    "_batch_tracer_type",
    "_call_fused_ad",
    "_eval_closed_jaxpr",
    "_has_ad_tracer",
    "_has_batch_tracer",
    "_hpf_linear_call",
    "_hpf_linear_call_p",
    "_make_named_jit",
    "_resolve_platform_index",
    "_to_structs",
]
