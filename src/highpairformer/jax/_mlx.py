"""Pure-Python Jaxpr-to-MLX compiler and runtime for Apple Silicon GPU execution."""

from __future__ import annotations

import contextlib
import functools
import math
import os
import sys
import weakref
from collections.abc import Callable, Generator, Sequence
from contextvars import ContextVar
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero
from jax.extend.core import ClosedJaxpr, Jaxpr, Literal, Primitive, Var
from jax.interpreters import ad as jax_ad
from jax.interpreters import batching as jax_batching
from jax.interpreters import mlir as jax_mlir

mx: Any
try:
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-macOS or mlx extra not installed
    mx = None

__all__ = [
    "MlxStageExecutable",
    "available",
    "cast_array",
    "compile_stage",
    "concat_arrays",
    "evict_cached_arrays",
    "is_array",
    "is_tracing",
    "mark_attention",
    "mark_factored_swiglu_gather",
    "mark_outer_product_mean",
    "mark_swiglu",
    "mark_token_atom_mean",
    "mark_triattn",
    "mark_trimul",
    "mark_weighted_rigid_align",
    "mark_windowed_attention",
    "mx_to_jax",
    "supports_swiglu",
    "supports_swiglu_transition",
    "tensorferry_backend",
    "to_jax_aval",
    "to_numpy",
    "tracing",
]

_TRACING: ContextVar[bool] = ContextVar("hpf_mlx_tracing", default=False)
# jit_name -> (expected_nin, expected_nout, handler)
_CUSTOM_HANDLERS: dict[str, tuple[int, int, Callable[..., Any]]] = {}


def is_tracing() -> bool:
    """Whether a stage is currently being traced into a Jaxpr for MLX execution."""
    return _TRACING.get()


@contextlib.contextmanager
def tracing() -> Generator[None]:
    """Mark the current trace as targeting the MLX runtime."""
    token = _TRACING.set(True)
    try:
        yield
    finally:
        _TRACING.reset(token)


@functools.cache
def _mlx_gpu_available() -> bool:
    if sys.platform != "darwin" or mx is None:
        return False
    try:
        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)
    except Exception:
        return False


def _mlx_on_gpu() -> bool:
    return _mlx_gpu_available() and mx.default_device() == mx.gpu


def available() -> bool:
    """Whether JAX execution should target the Apple GPU via MLX."""
    if os.environ.get("HIGHPAIRFORMER_MLX", "1") == "0":
        return False
    if not _mlx_gpu_available():
        return False
    if jax.default_backend() != "cpu":
        return False
    return jax.config.jax_default_device is None


def _register_custom(name: str, handler: Callable[..., Any], *, nin: int, nout: int = 1) -> None:
    """Register an MLX implementation for a marked ``jit`` call name."""
    _CUSTOM_HANDLERS[name] = (nin, nout, handler)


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


def _eval_closed_jaxpr(cjaxpr: ClosedJaxpr, args: Sequence[Any]) -> list[Any]:
    return list(jax.core.eval_jaxpr(cjaxpr.jaxpr, cjaxpr.consts, *args))


def _to_structs(xs: Sequence[Any]) -> tuple[jax.ShapeDtypeStruct, ...]:
    return tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in xs)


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
    return [None] * num_res + list(cts_out)


def _hpf_linear_call_vmap(
    batched_args: Sequence[Any],
    batch_dims: Sequence[int | None],
    *,
    callee: ClosedJaxpr,
    transpose_thunk: Callable[[tuple[bool, ...]], ClosedJaxpr],
    num_res: int,
) -> tuple[list[Any], tuple[int, ...]]:
    args_m = [
        jnp.moveaxis(x, d, 0) if d is not None and d != 0 else x
        for x, d in zip(batched_args, batch_dims, strict=True)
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

    outs = _hpf_linear_call_p.bind(
        *res_flat, *lin_flat, callee=callee, transpose_thunk=transpose_thunk, num_res=n_res
    )
    return jax.tree_util.tree_unflatten(out_tree, outs)


def _call_fused_ad(
    primal_fn: Callable[..., Any],
    ref_fn: Callable[..., Any],
    fwd_with_extra: Callable[..., tuple[Any, tuple[Any, ...]]],
    bwd_fn: Callable[[tuple[Any, ...], tuple[Any, ...], Any], tuple[Any, ...]],
    args: tuple[Any, ...],
    *,
    diff_count: int,
) -> Any:
    """Emit a ``custom_jvp`` fused op whose tangent is a vmap-safe linear call to plain JVP / fused backward."""

    @jax.custom_jvp
    def _op(*xs: Any) -> Any:
        return primal_fn(*xs)

    def _op_jvp(primals: tuple[Any, ...], tangents: tuple[Any, ...]) -> tuple[Any, Any]:
        out, extra_res = fwd_with_extra(*primals)
        active_idx = tuple(
            i
            for i in range(diff_count)
            if not isinstance(tangents[i], SymbolicZero)
            and jnp.issubdtype(primals[i].dtype, jnp.inexact)
            and getattr(tangents[i], "dtype", None) != jax.dtypes.float0
        )
        if not active_idx:
            return out, jax.tree_util.tree_map(lambda o: SymbolicZero(o.aval), out)

        def _jvp_lin(res: tuple[tuple[Any, ...], tuple[Any, ...]], active_t: tuple[Any, ...]) -> Any:
            p_all, _ = res
            active_p = tuple(p_all[i] for i in active_idx)

            def _active_ref(*a_p: Any) -> Any:
                full_p = list(p_all)
                for idx, val in zip(active_idx, a_p, strict=True):
                    full_p[idx] = val
                return _call_untraced(ref_fn, *full_p)

            _, tout = jax.jvp(_active_ref, active_p, active_t)
            return tout

        def _bwd_lin(res: tuple[tuple[Any, ...], tuple[Any, ...]], ct: Any) -> tuple[Any, ...]:
            p_all, extra = res
            grads = bwd_fn(p_all, extra, ct)
            return tuple(grads[i] for i in active_idx)

        tout = _hpf_linear_call(_jvp_lin, _bwd_lin, (primals, extra_res), tuple(tangents[i] for i in active_idx))
        return out, tout

    _op.defjvp(_op_jvp, symbolic_zeros=True)
    return _op(*args)


def _call_untraced(fn: Callable[..., Any], *args: Any) -> Any:
    token = _TRACING.set(False)
    try:
        return fn(*args)
    finally:
        _TRACING.reset(token)


def _named_jit(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    def raw_call(*args: Any) -> Any:
        return _call_untraced(fn, *args)

    raw_call.__name__ = name
    jitted = jax.jit(raw_call, inline=False)

    def dispatch(*args: Any) -> Any:
        # Let JAX differentiate through the pure fallback body during grad/VJP/JVP
        # while still firing fused Metal kernels on non-differentiated calls.
        if _has_ad_tracer(args):
            return raw_call(*args)
        return jitted(*args)

    return dispatch


# ---------------------------------------------------------------------------
# High-level custom Metal kernel markers and MLX handlers


def supports_swiglu(dtype: Any, channels: int, w12: Any, w3: Any) -> bool:
    """Whether our fused Metal SwiGLU kernel handles this shape during MLX tracing."""
    if not is_tracing() or jax.config.jax_default_matmul_precision is not None:
        return False
    dt = jnp.dtype(dtype)
    if dt not in (jnp.bfloat16, jnp.float16):
        return False
    hidden = int(w3.shape[-1])
    return (
        channels % 64 == 0
        and channels <= 1024
        and hidden > 0
        and hidden % 32 == 0
        and w3.shape == (channels, hidden)
        and w12.shape == (2 * hidden, channels)
    )


supports_swiglu_transition = supports_swiglu


def _encode_eps(eps: float) -> str:
    return repr(float(eps)).replace(".", "p").replace("-", "m")


def mark_swiglu(
    x: Any,
    norm_weight: Any,
    norm_bias: Any,
    w12: Any,
    w3: Any,
    *,
    eps: float,
    residual: bool,
    update: Any | None,
    matmul_dtype: Any,
    fallback: Callable[..., Any],
) -> Any:
    """Emit named ``jit`` nodes for SwiGLU (forward + custom_jvp / linear_call backward) on MLX."""
    has_update = update is not None
    comp = jnp.dtype(matmul_dtype)
    tag = f"{int(residual)}_{int(has_update)}_{comp.name}_{_encode_eps(eps)}"
    name = f"hpf_mlx_swiglu_{tag}"
    bwd_name = f"hpf_mlx_swiglu_bwd_{tag}"

    if name not in _CUSTOM_HANDLERS:
        _register_swiglu_handler(name, residual=residual, has_update=has_update, comp_name=comp.name, eps=float(eps))
    if has_update:
        no_update_name = f"hpf_mlx_swiglu_{int(residual)}_0_{comp.name}_{_encode_eps(eps)}"
        if no_update_name not in _CUSTOM_HANDLERS:
            _register_swiglu_handler(
                no_update_name, residual=residual, has_update=False, comp_name=comp.name, eps=float(eps)
            )
    if bwd_name not in _CUSTOM_HANDLERS:
        _register_swiglu_bwd_handler(
            bwd_name, residual=residual, has_update=has_update, comp_name=comp.name, eps=float(eps)
        )

    def _call_ref(*xs: Any) -> Any:
        if has_update:
            a, u, nw, nb, m12, m3 = xs
            return fallback(a, nw, nb, m12, m3, update=u)
        a, nw, nb, m12, m3 = xs
        return fallback(a, nw, nb, m12, m3, update=None)

    args = (x, update, norm_weight, norm_bias, w12, w3) if has_update else (x, norm_weight, norm_bias, w12, w3)

    def _bwd_fallback(*xs: Any) -> tuple[Any, ...]:
        primals, douta = xs[:-1], xs[-1]
        _, pb = jax.vjp(_call_ref, *primals)
        return pb(douta)

    primal = _named_jit(name, _call_ref)
    bwd = _named_jit(bwd_name, _bwd_fallback)
    return _call_fused_ad(
        primal,
        _call_ref,
        lambda *xs: (primal(*xs), ()),
        lambda vals, _extra, dout: bwd(*vals, dout),
        args,
        diff_count=len(args),
    )


def _register_swiglu_handler(name: str, *, residual: bool, has_update: bool, comp_name: str, eps: float) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf

        if has_update:
            x, update, nw, nb, w12, w3 = args
            if update.shape != x.shape:
                return None
        else:
            x, nw, nb, w12, w3 = args
            update = None
        # JAX partial_eval under remat+grad may hoist broadcast_in_dim(nw/nb, (1, ..., C)) outside the jit node.
        nw, nb = nw.reshape(-1), nb.reshape(-1)
        comp = _to_mx_dtype(comp_name)
        stream_dtype = x.dtype if update is None else mx.result_type(x, update)
        rows = math.prod(x.shape[:-1])
        hidden = int(w3.shape[1])
        # Row-chunk very large SwiGLU transitions so [rows, hidden] stays bounded to <= 64 MiB.
        if rows > 0 and rows * hidden * comp.size >= (128 << 20):
            row_bytes = max(1, hidden * comp.size)
            chunk_rows = max(64, ((64 << 20) // row_bytes) // 64 * 64)
            if chunk_rows < rows:
                x2d = x.reshape(rows, x.shape[-1])
                u2d = None if update is None else update.reshape(rows, x.shape[-1])
                chunks: list[Any] = []
                for start in range(0, rows, chunk_rows):
                    stop = min(rows, start + chunk_rows)
                    chunk = hpf.swiglu_transition(
                        x2d[start:stop],
                        nw,
                        nb,
                        w12,
                        w3,
                        eps=eps,
                        residual=residual,
                        update=None if u2d is None else u2d[start:stop],
                        matmul_dtype=comp,
                    )
                    if not residual and chunk.dtype != stream_dtype:
                        chunk = chunk.astype(stream_dtype)
                    mx.eval(chunk)
                    chunks.append(chunk)
                return mx.concatenate(chunks, axis=0).reshape(x.shape)
        out = hpf.swiglu_transition(
            x, nw, nb, w12, w3, eps=eps, residual=residual, update=update, matmul_dtype=comp
        )
        return out.astype(stream_dtype) if not residual and out.dtype != stream_dtype else out

    _register_custom(name, handler, nin=6 if has_update else 5, nout=1)


def _swiglu_bwd_single(
    x: Any,
    update: Any | None,
    nw: Any,
    nb: Any,
    w12: Any,
    w3: Any,
    dout: Any,
    *,
    residual: bool,
    comp: Any,
    eps: float,
) -> tuple[Any, Any | None, Any, Any, Any, Any]:
    from highpairformer.mlx.swiglu import _swiglu_metal_backward

    shape = x.shape
    channels = shape[-1]
    rows = math.prod(shape[:-1])
    hidden = int(w3.shape[1])
    if rows == 0:
        return (
            mx.zeros_like(x),
            None if update is None else mx.zeros_like(update),
            mx.zeros((channels,), dtype=nw.dtype),
            mx.zeros((channels,), dtype=nb.dtype),
            mx.zeros_like(w12),
            mx.zeros_like(w3),
        )
    stream_dtype = x.dtype if update is None else mx.result_type(x, update)
    x2d = x.reshape(rows, channels).astype(stream_dtype)
    u2d = None if update is None else update.reshape(rows, channels).astype(stream_dtype)
    dout2d = dout.reshape(rows, channels)
    nw_f, nb_f = nw.reshape(channels).astype(mx.float32), nb.reshape(channels).astype(mx.float32)
    w12_c, w3_c = w12.astype(comp), w3.astype(comp)
    eps_arr = mx.array([eps], mx.float32)

    # Row-chunk very large SwiGLU backwards so [chunk, 2*hidden] stays bounded to <= 64 MiB.
    chunk_rows = (
        max(64, ((64 << 20) // max(1, 2 * hidden * comp.size)) // 64 * 64)
        if rows * 2 * hidden * comp.size >= (128 << 20)
        else rows
    )
    if chunk_rows < rows:
        dx_chunks: list[Any] = []
        dnw = mx.zeros((channels,), dtype=mx.float32)
        dnb = mx.zeros((channels,), dtype=mx.float32)
        dw12 = mx.zeros((2 * hidden, channels), dtype=mx.float32)
        dw3 = mx.zeros((channels, hidden), dtype=mx.float32)
        for start in range(0, rows, chunk_rows):
            stop = min(rows, start + chunk_rows)
            dxc, _, dnwc, dnbc, dw12c, dw3c = _swiglu_metal_backward(
                x2d[start:stop],
                None if u2d is None else u2d[start:stop],
                nw_f,
                nb_f,
                eps_arr,
                w12_c,
                w3_c,
                dout2d[start:stop],
                residual=residual,
                comp=comp,
            )
            dnw = dnw + dnwc
            dnb = dnb + dnbc
            dw12 = dw12 + dw12c.astype(mx.float32)
            dw3 = dw3 + dw3c.astype(mx.float32)
            mx.eval(dxc, dnw, dnb, dw12, dw3)
            dx_chunks.append(dxc)
        dstream = mx.concatenate(dx_chunks, axis=0)
    else:
        dstream, _, dnw, dnb, dw12, dw3 = _swiglu_metal_backward(
            x2d, u2d, nw_f, nb_f, eps_arr, w12_c, w3_c, dout2d, residual=residual, comp=comp
        )
    return (
        dstream.astype(x.dtype).reshape(shape),
        None if update is None else dstream.astype(update.dtype).reshape(shape),
        dnw.astype(nw.dtype),
        dnb.astype(nb.dtype),
        dw12.astype(w12.dtype),
        dw3.astype(w3.dtype),
    )


def _vmap_slice_input(arr: Any | None, vlead: tuple[int, ...], nbatch: int, tail_ndim: int) -> Any | None:
    """Flatten leading vmap axes ``vlead`` into ``nbatch`` if ``arr`` is batched along ``vlead``."""
    vlen = len(vlead)
    if arr is not None and arr.ndim >= vlen + tail_ndim and arr.shape[:vlen] == vlead:
        return arr.reshape(nbatch, *arr.shape[vlen:]) if tail_ndim > 1 else arr.reshape(nbatch, -1)
    return None


def _valid_bwd_norm_avals(pairs: tuple[tuple[Any, Any], ...], c: int, nbatch: int) -> bool:
    return all(
        p_a is not None
        and dp_a is not None
        and dp_a.dtype == p_a.dtype
        and dp_a.ndim >= 1
        and dp_a.shape[-1] == c
        and dp_a.size == nbatch * c
        and p_a.ndim >= 1
        and p_a.shape[-1] == c
        and p_a.size in (c, nbatch * c)
        for p_a, dp_a in pairs
    )


def _register_swiglu_bwd_handler(name: str, *, residual: bool, has_update: bool, comp_name: str, eps: float) -> None:
    def handler(*args: Any, out_shapes: tuple[tuple[int, ...], ...] | None = None) -> Any:
        if has_update:
            x, update, nw, nb, w12, w3, dout = args
        else:
            x, nw, nb, w12, w3, dout = args
            update = None
        comp = _to_mx_dtype(comp_name)
        w3_out_shape = w3.shape if out_shapes is None else out_shapes[-1]
        vlead = w3_out_shape[:-2]
        if not vlead:
            dx, du, dnw, dnb, dw12, dw3 = _swiglu_bwd_single(
                x, update, nw, nb, w12, w3, dout, residual=residual, comp=comp, eps=eps
            )
            nw_shape = nw.shape if out_shapes is None else out_shapes[2 if has_update else 1]
            nb_shape = nb.shape if out_shapes is None else out_shapes[3 if has_update else 2]
            dnw, dnb = dnw.reshape(nw_shape), dnb.reshape(nb_shape)
            return (dx, du, dnw, dnb, dw12, dw3) if has_update else (dx, dnw, dnb, dw12, dw3)

        # Vmapped backward: compute per-batch gradients when JAX expects leading batch axes on weight grads.
        nbatch, vlen = math.prod(vlead), len(vlead)
        x_b = x.reshape(nbatch, *x.shape[vlen:])
        u_b = None if update is None else update.reshape(nbatch, *update.shape[vlen:])
        dout_b = dout.reshape(nbatch, *dout.shape[vlen:])

        nw_b, nb_b = _vmap_slice_input(nw, vlead, nbatch, 1), _vmap_slice_input(nb, vlead, nbatch, 1)
        w12_b, w3_b = _vmap_slice_input(w12, vlead, nbatch, 2), _vmap_slice_input(w3, vlead, nbatch, 2)
        slices = [
            _swiglu_bwd_single(
                x_b[bi],
                None if u_b is None else u_b[bi],
                nw_b[bi] if nw_b is not None else nw,
                nb_b[bi] if nb_b is not None else nb,
                w12_b[bi] if w12_b is not None else w12,
                w3_b[bi] if w3_b is not None else w3,
                dout_b[bi],
                residual=residual,
                comp=comp,
                eps=eps,
            )
            for bi in range(nbatch)
        ]
        assert out_shapes is not None
        keep_idx = (0, 1, 2, 3, 4, 5) if has_update else (0, 2, 3, 4, 5)
        return tuple(
            mx.stack([s[i] for s in slices], axis=0).reshape(shape)
            for i, shape in zip(keep_idx, out_shapes, strict=True)
        )

    _register_custom(name, handler, nin=7 if has_update else 6, nout=6 if has_update else 5)


def mark_trimul(
    z: Any,
    mask: Any | None,
    weights: Any,
    *,
    outgoing: bool,
    eps: float,
    fallback: Callable[..., Any],
) -> Any:
    """Emit named ``jit`` nodes for triangle multiplication (forward + custom_jvp / linear_call backward) on MLX."""
    direction = "outgoing" if outgoing else "incoming"
    has_mask = mask is not None
    tag = f"{direction}_{int(has_mask)}_{_encode_eps(eps)}"
    name = f"hpf_mlx_trimul_{tag}"
    res_name = f"{name}_res"
    fwd_name = f"hpf_mlx_trimul_fwd_{tag}"
    bwd_name = f"hpf_mlx_trimul_bwd_{tag}"

    if name not in _CUSTOM_HANDLERS:
        _register_trimul_handler(name, direction=direction, has_mask=has_mask, eps=float(eps), residual=False)
        _register_trimul_handler(res_name, direction=direction, has_mask=has_mask, eps=float(eps), residual=True)
    if fwd_name not in _CUSTOM_HANDLERS:
        _register_trimul_fwd_handler(fwd_name, outgoing=outgoing, has_mask=has_mask, eps=float(eps))
    if bwd_name not in _CUSTOM_HANDLERS:
        _register_trimul_bwd_handler(bwd_name, outgoing=outgoing, has_mask=has_mask, eps=float(eps))

    w_args = tuple(weights[:8])
    args = (z, *w_args, mask) if has_mask else (z, *w_args)
    eps_f = float(eps)

    def _call_ref(*xs: Any) -> Any:
        if has_mask:
            za, *ws, ma = xs
            za, ma = jax.lax.optimization_barrier((za, ma))
            return fallback(za, ma, *ws)
        za, *ws = xs
        return fallback(za, None, *ws)

    def _fwd_fallback(*xs: Any) -> tuple[Any, ...]:
        if has_mask:
            za, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out, ma = xs
            za, ma = jax.lax.optimization_barrier((za, ma))
        else:
            za, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out = xs
            ma = None
        n, _, c = za.shape
        rows = n * n
        dt = za.dtype
        zf = za.reshape(rows, c).astype(jnp.float32)
        mean_in = jnp.mean(zf, axis=-1)
        rstd_in = jax.lax.rsqrt(jnp.mean((zf - mean_in[:, None]) ** 2, axis=-1) + jnp.float32(eps_f))
        xn = (
            (zf - mean_in[:, None]) * rstd_in[:, None] * nw_in.reshape(c).astype(jnp.float32)
            + nb_in.reshape(c).astype(jnp.float32)
        ).astype(dt)
        xn_f = xn.astype(jnp.float32)
        p_in = jnp.einsum("mc,kc->mk", xn_f, wp_in.astype(jnp.float32))
        g_in = jnp.einsum("mc,kc->mk", xn_f, wg_in.astype(jnp.float32))
        ab = p_in * jax.nn.sigmoid(g_in)
        if has_mask:
            assert ma is not None
            ab = ab * ma.reshape(rows, 1).astype(jnp.float32)
        packed = jnp.swapaxes(ab.astype(dt), 0, 1).reshape(2 * c, n, n)
        a, b = packed[:c], packed[c:]
        spec = "cik,cjk->cij" if outgoing else "cki,ckj->cij"
        mixed_f = jnp.einsum(spec, a, b, preferred_element_type=jnp.float32)
        mixed = mixed_f.astype(jnp.float32 if dt == jnp.float16 else dt)
        mf = jnp.swapaxes(mixed_f.reshape(c, rows), 0, 1)
        mean_out = jnp.mean(mf, axis=-1)
        rstd_out = jax.lax.rsqrt(jnp.mean((mf - mean_out[:, None]) ** 2, axis=-1) + jnp.float32(eps_f))
        mn = (
            (mf - mean_out[:, None]) * rstd_out[:, None] * nw_out.reshape(c).astype(jnp.float32)
            + nb_out.reshape(c).astype(jnp.float32)
        ).astype(dt)
        p_out = jnp.einsum("mc,kc->mk", mn.astype(jnp.float32), wp_out.astype(jnp.float32))
        g_out = jnp.einsum("mc,kc->mk", xn_f, wg_out.astype(jnp.float32)).astype(dt)
        out = (p_out * jax.nn.sigmoid(g_out.astype(jnp.float32))).astype(dt).reshape(n, n, c)
        return out, xn, mean_in, rstd_in, packed, mixed, mn, mean_out, rstd_out, g_out

    def _bwd_fallback(*xs: Any) -> tuple[Any, ...]:
        if has_mask:
            (
                za, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out,
                outa, xna, mean_ina, rstd_ina, packeda, mixeda, mna, mean_outa, rstd_outa, g_outa,
                douta, ma,
            ) = xs
        else:
            (
                za, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out,
                outa, xna, mean_ina, rstd_ina, packeda, mixeda, mna, mean_outa, rstd_outa, g_outa,
                douta,
            ) = xs
            ma = None
        n, _, c = za.shape
        rows = n * n
        s_out = jax.nn.sigmoid(g_outa.astype(jnp.float32))
        dout_f = douta.reshape(rows, c).astype(jnp.float32)
        dp_out = dout_f * s_out
        dg_out = dout_f * outa.reshape(rows, c).astype(jnp.float32) * (1.0 - s_out)
        mn_f = mna.astype(jnp.float32)
        xn_f = xna.astype(jnp.float32)
        dwp_out = jnp.einsum("mk,mc->kc", dp_out, mn_f).astype(wp_out.dtype)
        dwg_out = jnp.einsum("mk,mc->kc", dg_out, xn_f).astype(wg_out.dtype)
        dmn = jnp.einsum("mk,kc->mc", dp_out, wp_out.astype(jnp.float32))
        dxn_gate = jnp.einsum("mk,kc->mc", dg_out, wg_out.astype(jnp.float32))

        mf = jnp.swapaxes(mixeda.reshape(c, rows), 0, 1).astype(jnp.float32)
        xh2 = (mf - mean_outa[:, None]) * rstd_outa[:, None]
        dnw_out = jnp.sum(dmn * xh2, axis=0).reshape(nw_out.shape).astype(nw_out.dtype)
        dnb_out = jnp.sum(dmn, axis=0).reshape(nb_out.shape).astype(nb_out.dtype)
        dyw2 = dmn * nw_out.reshape(c).astype(jnp.float32)
        dmf = (
            dyw2
            - jnp.mean(dyw2, axis=-1, keepdims=True)
            - xh2 * jnp.mean(dyw2 * xh2, axis=-1, keepdims=True)
        ) * rstd_outa[:, None]
        dm = jnp.swapaxes(dmf, 0, 1).reshape(c, n, n)

        a = packeda[:c].astype(jnp.float32)
        b = packeda[c:].astype(jnp.float32)
        if outgoing:
            da = jnp.einsum("cij,cjk->cik", dm, b)
            db = jnp.einsum("cij,cik->cjk", dm, a)
        else:
            da = jnp.einsum("ckj,cij->cki", b, dm)
            db = jnp.einsum("cki,cij->ckj", a, dm)
        dab = jnp.swapaxes(jnp.concatenate([da, db], axis=0).reshape(2 * c, rows), 0, 1)

        g_in = jnp.einsum("mc,kc->mk", xn_f, wg_in.astype(jnp.float32))
        s_in = jax.nn.sigmoid(g_in)
        ab_f = jnp.swapaxes(packeda.reshape(2 * c, rows), 0, 1).astype(jnp.float32)
        m_f = ma.reshape(rows, 1).astype(jnp.float32) if has_mask and ma is not None else 1.0
        dp_in = dab * s_in * m_f
        dg_in = dab * ab_f * (1.0 - s_in)
        dwp_in = jnp.einsum("mk,mc->kc", dp_in, xn_f).astype(wp_in.dtype)
        dwg_in = jnp.einsum("mk,mc->kc", dg_in, xn_f).astype(wg_in.dtype)
        dxn = (
            jnp.einsum("mk,kc->mc", dp_in, wp_in.astype(jnp.float32))
            + jnp.einsum("mk,kc->mc", dg_in, wg_in.astype(jnp.float32))
            + dxn_gate
        )

        zf = za.reshape(rows, c).astype(jnp.float32)
        xh1 = (zf - mean_ina[:, None]) * rstd_ina[:, None]
        dnw_in = jnp.sum(dxn * xh1, axis=0).reshape(nw_in.shape).astype(nw_in.dtype)
        dnb_in = jnp.sum(dxn, axis=0).reshape(nb_in.shape).astype(nb_in.dtype)
        dyw1 = dxn * nw_in.reshape(c).astype(jnp.float32)
        dz = (
            (
                dyw1
                - jnp.mean(dyw1, axis=-1, keepdims=True)
                - xh1 * jnp.mean(dyw1 * xh1, axis=-1, keepdims=True)
            )
            * rstd_ina[:, None]
        ).reshape(za.shape).astype(za.dtype)
        return dz, dnw_in, dnb_in, dwp_in, dwg_in, dnw_out, dnb_out, dwp_out, dwg_out

    fwd = _named_jit(fwd_name, _fwd_fallback)
    bwd = _named_jit(bwd_name, _bwd_fallback)

    def _bwd(vals: tuple[Any, ...], states: tuple[Any, ...], dout: Any) -> tuple[Any, ...]:
        if has_mask:
            za, *ws, ma = vals
            return bwd(za, *ws, *states, dout.astype(za.dtype), ma)
        return bwd(*vals, *states, dout.astype(vals[0].dtype))

    return _call_fused_ad(
        _named_jit(name, _call_ref),
        _call_ref,
        lambda *xs: ((st := fwd(*xs))[0], st),
        _bwd,
        args,
        diff_count=len(args) - int(has_mask),
    )


def _register_trimul_handler(
    name: str, *, direction: str, has_mask: bool, eps: float, residual: bool = False
) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf

        if has_mask:
            z, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out, mask = args
        else:
            z, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out = args
            mask = None
        if z.ndim != 3 or wp_in.ndim != 2 or wp_out.ndim != 2:
            return None
        nw_in, nb_in, nw_out, nb_out = (w.reshape(-1) for w in (nw_in, nb_in, nw_out, nb_out))
        return hpf.triangle_multiplicative_update(
            z,
            direction=direction,
            mask=mask,
            norm_in_weight=nw_in,
            norm_in_bias=nb_in,
            p_in_weight=wp_in,
            g_in_weight=wg_in,
            norm_out_weight=nw_out,
            norm_out_bias=nb_out,
            p_out_weight=wp_out,
            g_out_weight=wg_out,
            eps=eps,
            residual=residual,
        )

    _register_custom(name, handler, nin=10 if has_mask else 9, nout=1)


def _register_trimul_fwd_handler(name: str, *, outgoing: bool, has_mask: bool, eps: float) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer.mlx.trimul import _trimul_metal_forward_with_states

        if has_mask:
            z, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out, mask = args
        else:
            z, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out = args
            mask = None
        if z.ndim != 3 or wp_in.ndim != 2 or wp_out.ndim != 2:
            return None
        nw_in, nb_in, nw_out, nb_out = (w.reshape(-1) for w in (nw_in, nb_in, nw_out, nb_out))
        return _trimul_metal_forward_with_states(
            z,
            mask,
            nw_in,
            nb_in,
            wp_in,
            wg_in,
            nw_out,
            nb_out,
            wp_out,
            wg_out,
            eps,
            outgoing=outgoing,
            residual=False,
        )

    _register_custom(name, handler, nin=10 if has_mask else 9, nout=10)


def _register_trimul_bwd_handler(name: str, *, outgoing: bool, has_mask: bool, eps: float) -> None:
    def handler(*args: Any, out_shapes: tuple[tuple[int, ...], ...] | None = None) -> Any:
        from highpairformer.mlx.trimul import _trimul_metal_backward

        if has_mask:
            (
                z, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out,
                out, xn, mean_in, rstd_in, packed, mixed, mn, mean_out, rstd_out, g_out,
                dout, mask,
            ) = args
        else:
            (
                z, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out,
                out, xn, mean_in, rstd_in, packed, mixed, mn, mean_out, rstd_out, g_out,
                dout,
            ) = args
            mask = None
        wp_out_shape = wp_out.shape if out_shapes is None else out_shapes[-2]
        vlead = wp_out_shape[:-2]
        if not vlead:
            grads = _trimul_metal_backward(
                z,
                mask,
                nw_in.reshape(-1),
                nb_in.reshape(-1),
                wp_in,
                wg_in,
                nw_out.reshape(-1),
                nb_out.reshape(-1),
                wp_out,
                wg_out,
                dout,
                eps,
                outgoing=outgoing,
                residual=False,
                out_no_res=out,
                saved=(xn, mean_in, rstd_in, packed, mixed, mn, mean_out, rstd_out, g_out),
            )
            if out_shapes is None:
                return grads
            return tuple(g.reshape(shape) for g, shape in zip(grads, out_shapes, strict=True))

        # Vmapped backward: compute per-batch gradients when JAX expects leading batch axes on weight grads.
        nbatch, vlen = math.prod(vlead), len(vlead)
        z_b = z.reshape(nbatch, *z.shape[vlen:])
        dout_b = dout.reshape(nbatch, *dout.shape[vlen:])
        out_b = out.reshape(nbatch, *out.shape[vlen:])
        saved_b = tuple(
            t.reshape(nbatch, *t.shape[vlen:])
            for t in (xn, mean_in, rstd_in, packed, mixed, mn, mean_out, rstd_out, g_out)
        )

        mask_b = _vmap_slice_input(mask, vlead, nbatch, 2)
        nw_in_b, nb_in_b = _vmap_slice_input(nw_in, vlead, nbatch, 1), _vmap_slice_input(nb_in, vlead, nbatch, 1)
        wp_in_b, wg_in_b = _vmap_slice_input(wp_in, vlead, nbatch, 2), _vmap_slice_input(wg_in, vlead, nbatch, 2)
        nw_out_b, nb_out_b = _vmap_slice_input(nw_out, vlead, nbatch, 1), _vmap_slice_input(nb_out, vlead, nbatch, 1)
        wp_out_b, wg_out_b = _vmap_slice_input(wp_out, vlead, nbatch, 2), _vmap_slice_input(wg_out, vlead, nbatch, 2)
        slices = [
            _trimul_metal_backward(
                z_b[bi],
                mask_b[bi] if mask_b is not None else mask,
                (nw_in_b[bi] if nw_in_b is not None else nw_in).reshape(-1),
                (nb_in_b[bi] if nb_in_b is not None else nb_in).reshape(-1),
                wp_in_b[bi] if wp_in_b is not None else wp_in,
                wg_in_b[bi] if wg_in_b is not None else wg_in,
                (nw_out_b[bi] if nw_out_b is not None else nw_out).reshape(-1),
                (nb_out_b[bi] if nb_out_b is not None else nb_out).reshape(-1),
                wp_out_b[bi] if wp_out_b is not None else wp_out,
                wg_out_b[bi] if wg_out_b is not None else wg_out,
                dout_b[bi],
                eps,
                outgoing=outgoing,
                residual=False,
                out_no_res=out_b[bi],
                saved=(
                    saved_b[0][bi],
                    saved_b[1][bi],
                    saved_b[2][bi],
                    saved_b[3][bi],
                    saved_b[4][bi],
                    saved_b[5][bi],
                    saved_b[6][bi],
                    saved_b[7][bi],
                    saved_b[8][bi],
                ),
            )
            for bi in range(nbatch)
        ]
        assert out_shapes is not None
        return tuple(
            mx.stack([s[i] for s in slices], axis=0).reshape(shape)
            for i, shape in enumerate(out_shapes)
        )

    _register_custom(name, handler, nin=21 if has_mask else 20, nout=9)


def _biased_attention_with_lse_jax(
    q: Any, k: Any, v: Any, bias: Any, mask: Any | None, *, scale: float
) -> tuple[Any, Any]:
    if mask is not None:
        q, k, v, bias, mask, neg_inf = jax.lax.optimization_barrier(
            (q, k, v, bias, mask, jnp.asarray(-1e9, jnp.float32))
        )
    else:
        neg_inf = -1e9
    logits = jnp.einsum("...qhd,...khd->...hqk", q, k, preferred_element_type=jnp.float32) * scale
    logits = logits + bias.astype(jnp.float32)
    if mask is not None:
        logits = jnp.where(mask != 0, logits, neg_inf)
    amax = jnp.max(logits, axis=-1, keepdims=True)
    exp_l = jnp.exp(logits - amax)
    denom = jnp.sum(exp_l, axis=-1, keepdims=True)
    lse = amax + jnp.log(denom)
    weights = exp_l / denom
    out = jnp.einsum("...hqk,...khd->...qhd", weights, v.astype(jnp.float32)).astype(q.dtype)
    return out, lse


def mark_attention(
    q: Any,
    k: Any,
    v: Any,
    bias: Any,
    mask: Any | None,
    *,
    scale: float = 1.0,
    fallback: Callable[..., Any],
) -> Any:
    """Emit named ``jit`` nodes for biased attention (forward + custom_jvp / linear_call backward) on MLX."""
    has_mask = mask is not None
    scale_f = float(scale)
    tag = f"{int(has_mask)}_{_encode_eps(scale_f)}"
    name = f"hpf_mlx_biased_attn_{tag}"
    fwd_name = f"hpf_mlx_biased_attn_fwd_{tag}"
    bwd_name = f"hpf_mlx_biased_attn_bwd_{tag}"

    if name not in _CUSTOM_HANDLERS:
        _register_attention_handler(name, has_mask=has_mask, scale=scale_f)
    if fwd_name not in _CUSTOM_HANDLERS:
        _register_attention_fwd_handler(fwd_name, has_mask=has_mask, scale=scale_f)
    if bwd_name not in _CUSTOM_HANDLERS:
        _register_attention_bwd_handler(bwd_name, has_mask=has_mask, scale=scale_f)

    def _call_ref(*xs: Any) -> Any:
        return fallback(*xs) if has_mask else fallback(*xs, None)

    args = (q, k, v, bias, mask) if has_mask else (q, k, v, bias)

    def _fwd_fallback(*xs: Any) -> tuple[Any, Any]:
        qa, ka, va, ba = xs[:4]
        ma = xs[4] if has_mask else None
        return _biased_attention_with_lse_jax(qa, ka, va, ba, ma, scale=scale_f)

    def _bwd_fallback(*xs: Any) -> tuple[Any, Any, Any, Any]:
        qa, ka, va, ba, _oa, _lsea, douta = xs[:7]
        ma = xs[7] if has_mask else None
        _, pb = jax.vjp(lambda q_, k_, v_, b_: fallback(q_, k_, v_, b_, ma), qa, ka, va, ba)
        return pb(douta)

    fwd = _named_jit(fwd_name, _fwd_fallback)
    bwd = _named_jit(bwd_name, _bwd_fallback)

    def _bwd(vals: tuple[Any, ...], extra: tuple[Any, ...], dout: Any) -> tuple[Any, ...]:
        qa, ka, va, ba = vals[:4]
        ma = (vals[4],) if has_mask else ()
        oa, lsea = extra
        return bwd(qa, ka, va, ba, oa, lsea, dout.astype(qa.dtype), *ma)

    return _call_fused_ad(
        _named_jit(name, _call_ref),
        _call_ref,
        lambda *xs: ((ol := fwd(*xs))[0], ol),
        _bwd,
        args,
        diff_count=4,
    )


def _valid_biased_attn_args(q: Any, k: Any, mask: Any | None, *, check_dtype: bool = False) -> bool:
    if q.ndim < 4 or k.ndim != q.ndim or q.shape[-1] > 128 or q.size == 0 or k.size == 0:
        return False
    if check_dtype and q.dtype not in (mx.float32, mx.float16, mx.bfloat16):
        return False
    return mask is None or (
        mask.ndim >= 3 and mask.shape[-3] == 1 and mask.shape[-2] == 1 and mask.shape[-1] == k.shape[-3]
    )


def _register_attention_handler(name: str, *, has_mask: bool, scale: float) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf

        q, k, v, bias = args[:4]
        mask = args[4] if has_mask else None
        if not _valid_biased_attn_args(q, k, mask):
            return None
        return hpf.biased_attention(q, k, v, bias, mask, scale=scale)

    _register_custom(name, handler, nin=5 if has_mask else 4, nout=1)


def _register_attention_fwd_handler(name: str, *, has_mask: bool, scale: float) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer.mlx.attention import _biased_attention_with_lse

        q, k, v, bias = args[:4]
        mask = args[4] if has_mask else None
        if not _valid_biased_attn_args(q, k, mask, check_dtype=True):
            return None
        return _biased_attention_with_lse(q, k, v, bias, mask, scale=scale)

    _register_custom(name, handler, nin=5 if has_mask else 4, nout=2)


def _register_attention_bwd_handler(name: str, *, has_mask: bool, scale: float) -> None:
    def handler(*args: Any, db_shape: tuple[int, ...] | None = None) -> Any:
        from highpairformer.mlx.attention import _biased_attention_backward

        q, k, v, bias, out, lse, dout = args[:7]
        mask = args[7] if has_mask else None
        if not _valid_biased_attn_args(q, k, mask, check_dtype=True):
            return None
        bias_in = bias if db_shape is None or bias.shape == db_shape else mx.broadcast_to(bias, db_shape)
        return _biased_attention_backward(q, k, v, bias_in, mask, out, lse, dout, scale=scale)

    _register_custom(name, handler, nin=8 if has_mask else 7, nout=4)


def mark_windowed_attention(
    q: Any,
    k: Any,
    v: Any,
    bias: Any,
    mask: Any | None,
    *,
    window_queries: int,
    window_keys: int,
    scale: float,
    q_bias: Any | None = None,
    gate: Any | None = None,
    fallback: Callable[..., Any],
) -> Any:
    """Emit named ``jit`` nodes for in-place sliding-window biased attention (fwd + O(N*W) Metal bwd) on MLX."""
    has_mask = mask is not None
    has_q_bias = q_bias is not None
    has_gate = gate is not None
    scale_f = float(scale)
    tag = (
        f"{window_queries}_{window_keys}_{int(has_mask)}_{int(has_q_bias)}_{int(has_gate)}_"
        f"{_encode_eps(scale_f)}"
    )
    name = f"hpf_mlx_win_attn_{tag}"
    fwd_name = f"hpf_mlx_win_attn_fwd_{tag}"
    bwd_name = f"hpf_mlx_win_attn_bwd_{tag}"
    if name not in _CUSTOM_HANDLERS:
        _register_windowed_attention_handler(
            name,
            window_queries=window_queries,
            window_keys=window_keys,
            scale=scale_f,
            has_mask=has_mask,
            has_q_bias=has_q_bias,
            has_gate=has_gate,
            save_lse=False,
        )
    if fwd_name not in _CUSTOM_HANDLERS:
        _register_windowed_attention_handler(
            fwd_name,
            window_queries=window_queries,
            window_keys=window_keys,
            scale=scale_f,
            has_mask=has_mask,
            has_q_bias=has_q_bias,
            has_gate=has_gate,
            save_lse=True,
        )
    if bwd_name not in _CUSTOM_HANDLERS:
        _register_windowed_attention_bwd_handler(
            bwd_name,
            window_queries=window_queries,
            window_keys=window_keys,
            scale=scale_f,
            has_mask=has_mask,
            has_q_bias=has_q_bias,
            has_gate=has_gate,
        )

    # Differentiable inputs first so `_call_fused_ad` covers q, k, v, bias, [q_bias], [gate].
    args: list[Any] = [q, k, v, bias]
    if has_q_bias:
        args.append(q_bias)
    if has_gate:
        args.append(gate)
    diff_count = len(args)
    if has_mask:
        args.append(mask)

    def _call_ref(*xs: Any) -> Any:
        qa, ka, va, ba, m, qb, g = _unpack_win_attn_args(
            xs, has_mask=has_mask, has_q_bias=has_q_bias, has_gate=has_gate
        )
        return fallback(qa, ka, va, ba, m, q_bias=qb, gate=g)

    def _fwd_fallback(*xs: Any) -> tuple[Any, Any]:
        qa, ka, va, ba, m, qb, g = _unpack_win_attn_args(
            xs, has_mask=has_mask, has_q_bias=has_q_bias, has_gate=has_gate
        )
        return fallback(qa, ka, va, ba, m, q_bias=qb, gate=g, return_lse=True)

    def _bwd_fallback(*xs: Any) -> tuple[Any, ...]:
        n_prim = len(args)
        primals = xs[:n_prim]
        douta = xs[n_prim + 2]
        diff_primals = primals[:diff_count]
        nondiff = primals[diff_count:]
        _, pb = jax.vjp(lambda *d: _call_ref(*d, *nondiff), *diff_primals)
        return pb(douta)

    fwd = _named_jit(fwd_name, _fwd_fallback)
    bwd = _named_jit(bwd_name, _bwd_fallback)

    def _bwd(vals: tuple[Any, ...], extra: tuple[Any, ...], dout: Any) -> tuple[Any, ...]:
        oa, lsea = extra
        return bwd(*vals, oa, lsea, dout.astype(vals[0].dtype))

    return _call_fused_ad(
        _named_jit(name, _call_ref),
        _call_ref,
        lambda *xs: ((ol := fwd(*xs))[0], ol),
        _bwd,
        tuple(args),
        diff_count=diff_count,
    )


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
) -> bool:
    if (
        q is None
        or k is None
        or v is None
        or bias is None
        or q.ndim < 3
        or k.shape != q.shape
        or v.shape != q.shape
        or q.shape[-1] != 32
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


def _valid_factored_swiglu_gather_shapes(
    a: Any, b: Any, c: Any, hq: Any, ca: Any, cb: Any, ids: Any
) -> bool:
    if any(x is None for x in (a, b, c, hq, ca, cb, ids)):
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
    return ca.shape == (*batch, n_atoms) and cb.shape == (*batch, n_atoms)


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


def _unpack_win_attn_args(
    args: Sequence[Any], *, has_mask: bool, has_q_bias: bool, has_gate: bool
) -> tuple[Any, Any, Any, Any, Any | None, Any | None, Any | None]:
    q, k, v, bias = args[:4]
    idx = 4
    q_bias = args[idx] if has_q_bias else None
    idx += int(has_q_bias)
    gate = args[idx] if has_gate else None
    idx += int(has_gate)
    mask = args[idx] if has_mask else None
    return q, k, v, bias, mask, q_bias, gate


def _register_windowed_attention_handler(
    name: str,
    *,
    window_queries: int,
    window_keys: int,
    scale: float,
    has_mask: bool,
    has_q_bias: bool,
    has_gate: bool,
    save_lse: bool = False,
) -> None:
    nin = 4 + int(has_mask) + int(has_q_bias) + int(has_gate)

    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf
        from highpairformer.mlx.window_attention import windowed_biased_attention_with_lse

        q, k, v, bias, mask, q_bias, gate = _unpack_win_attn_args(
            args, has_mask=has_mask, has_q_bias=has_q_bias, has_gate=has_gate
        )
        if not _valid_windowed_attn_shapes(
            q, k, v, bias, mask, q_bias, gate, window_queries=window_queries, window_keys=window_keys
        ):
            return None
        if gate is not None and gate.shape != q.shape:
            gate = mx.broadcast_to(gate, q.shape)
        fn = windowed_biased_attention_with_lse if save_lse else hpf.windowed_biased_attention
        return fn(
            q,
            k,
            v,
            bias,
            mask,
            window_queries=window_queries,
            window_keys=window_keys,
            scale=scale,
            q_bias=q_bias,
            gate=gate,
        )

    _register_custom(name, handler, nin=nin, nout=2 if save_lse else 1)


def _register_windowed_attention_bwd_handler(
    name: str,
    *,
    window_queries: int,
    window_keys: int,
    scale: float,
    has_mask: bool,
    has_q_bias: bool,
    has_gate: bool,
) -> None:
    n_prim = 4 + int(has_mask) + int(has_q_bias) + int(has_gate)
    nout = 4 + int(has_q_bias) + int(has_gate)

    def handler(*args: Any, out_shapes: tuple[tuple[int, ...], ...] | None = None) -> Any:
        from highpairformer.mlx.window_attention import windowed_biased_attention_backward

        q, k, v, bias, mask, q_bias, gate = _unpack_win_attn_args(
            args[:n_prim], has_mask=has_mask, has_q_bias=has_q_bias, has_gate=has_gate
        )
        out, lse, dout = args[n_prim], args[n_prim + 1], args[n_prim + 2]
        if not _valid_windowed_attn_shapes(
            q, k, v, bias, mask, q_bias, gate, window_queries=window_queries, window_keys=window_keys
        ):
            return None
        gate_in = mx.broadcast_to(gate, q.shape) if (gate is not None and gate.shape != q.shape) else gate
        db_sh = out_shapes[3] if out_shapes is not None else None
        idx = 4
        dqb_sh = out_shapes[idx] if (out_shapes is not None and has_q_bias) else None
        idx += int(has_q_bias)
        dg_sh = out_shapes[idx] if (out_shapes is not None and has_gate) else None
        bwd = windowed_biased_attention_backward(
            q,
            k,
            v,
            bias,
            mask,
            out,
            lse,
            dout,
            window_queries=window_queries,
            window_keys=window_keys,
            scale=scale,
            q_bias=q_bias,
            gate=gate_in,
            dbias_shape=db_sh,
            dq_bias_shape=dqb_sh,
            dgate_shape=dg_sh,
        )
        if bwd is None:
            return None
        dq, dk, dv, dbias, dqb, dg = bwd
        res: list[Any] = [dq, dk, dv, dbias]
        if has_q_bias:
            res.append(dqb)
        if has_gate:
            res.append(dg)
        return tuple(res)

    _register_custom(name, handler, nin=n_prim + 3, nout=nout)


def mark_factored_swiglu_gather(
    a: Any,
    b: Any,
    c: Any,
    hq: Any,
    ca: Any,
    cb: Any,
    ids: Any,
    *,
    inv_scale: float = 1.0,
    out_dtype: Any,
    fallback: Callable[..., Any],
) -> Any:
    """Emit a named ``jit`` node for fused token-to-atom gather + combine + SwiGLU on MLX."""
    odt = jnp.dtype(out_dtype)
    scale_f = float(inv_scale)
    name = f"hpf_mlx_factored_swiglu_gather_{odt.name}_{_encode_eps(scale_f)}"
    if name not in _CUSTOM_HANDLERS:
        _register_factored_swiglu_gather_handler(name, inv_scale=scale_f, out_dtype_name=odt.name)

    return _named_jit(name, fallback)(a, b, c, hq, ca, cb, ids)


def _register_factored_swiglu_gather_handler(name: str, *, inv_scale: float, out_dtype_name: str) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf

        a, b, c, hq, ca, cb, ids = args
        if not _valid_factored_swiglu_gather_shapes(a, b, c, hq, ca, cb, ids):
            return None
        odt = getattr(mx, out_dtype_name, None)
        if odt is None:
            return None
        return hpf.factored_swiglu_gather(
            a, b, c, hq, ca, cb, ids, inv_scale=inv_scale, out_dtype=odt
        )

    _register_custom(name, handler, nin=7, nout=1)


def mark_weighted_rigid_align(
    src: Any,
    dst: Any,
    weights: Any,
    *,
    min_weight: float = 0.0,
    fallback: Callable[..., Any],
) -> Any:
    """Emit a named ``jit`` node for single-kernel Metal weighted Kabsch rigid alignment on MLX."""
    mw = float(min_weight)
    name = f"hpf_mlx_weighted_rigid_align_{_encode_eps(mw)}"
    if name not in _CUSTOM_HANDLERS:
        _register_weighted_rigid_align_handler(name, min_weight=mw)

    return _named_jit(name, fallback)(src, dst, weights)


def _register_weighted_rigid_align_handler(name: str, *, min_weight: float) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf

        src, dst, weights = args
        if not _valid_weighted_rigid_align_shapes(src, dst, weights):
            return None
        return hpf.weighted_rigid_align(src, dst, weights, min_weight=min_weight)

    _register_custom(name, handler, nin=3, nout=1)


def mark_token_atom_mean(
    q: Any,
    index: Any,
    mask: Any,
    *,
    eps: float = 1e-6,
    fallback: Callable[..., Any],
) -> Any:
    """Emit a named ``jit`` node for single-pass Metal masked gather-mean on MLX."""
    eps_f = float(eps)
    name = f"hpf_mlx_token_atom_mean_{_encode_eps(eps_f)}"
    if name not in _CUSTOM_HANDLERS:

        def handler(*args: Any, _eps: float = eps_f) -> Any:
            from highpairformer.mlx import folding_ops

            qa, idxa, mska = args
            if qa.ndim < 2 or idxa.ndim != 2 or mska.shape != idxa.shape:
                return None
            return folding_ops.token_atom_mean(qa, idxa, mska, eps=_eps)

        _register_custom(name, handler, nin=3, nout=1)
    return _named_jit(name, fallback)(q, index, mask)


def mark_outer_product_mean(
    a: Any,
    b: Any,
    denom: Any,
    proj_weight: Any | None,
    proj_bias: Any | None,
    *,
    bias_div_num: bool,
    add_to: Any | None,
    scale: Any | None,
    chunk_size: int | None,
    fallback: Callable[..., Any],
) -> Any:
    """Emit a named ``jit`` node for chunked-GEMM + Metal epilogue OPM on MLX (no scan/DUS)."""
    has_w = proj_weight is not None
    has_b = proj_bias is not None
    has_add = add_to is not None
    has_sc = scale is not None
    cs = 0 if chunk_size is None else int(chunk_size)
    name = f"hpf_mlx_opm_{int(has_w)}_{int(has_b)}_{int(bias_div_num)}_{int(has_add)}_{int(has_sc)}_{cs}"
    opt_flags = (has_w, has_b, has_add, has_sc)
    if name not in _CUSTOM_HANDLERS:

        def handler(*args: Any, _flags: tuple[bool, ...] = opt_flags, _bdn: bool = bias_div_num, _cs: int = cs) -> Any:
            from highpairformer.mlx import folding_ops

            aa, ba, da = args[0], args[1], args[2]
            if aa.ndim != 3 or ba.ndim != 3 or da.ndim != 2:
                return None
            it = iter(args[3:])
            pw = next(it) if _flags[0] else None
            pb = next(it) if _flags[1] else None
            ad = next(it) if _flags[2] else None
            sc = next(it) if _flags[3] else None
            return folding_ops.outer_product_mean(
                aa,
                ba,
                da,
                pw,
                pb,
                bias_div_num=_bdn,
                add_to=ad,
                scale=sc,
                chunk_size=_cs if _cs > 0 else None,
            )

        _register_custom(name, handler, nin=3 + sum(opt_flags), nout=1)

    packed: list[Any] = [a, b, denom]
    for flag, val in zip(opt_flags, (proj_weight, proj_bias, add_to, scale), strict=True):
        if flag:
            packed.append(val)

    def _ref(*xs: Any) -> Any:
        it = iter(xs[3:])
        pw = next(it) if has_w else None
        pb = next(it) if has_b else None
        ad = next(it) if has_add else None
        sc = next(it) if has_sc else None
        return fallback(xs[0], xs[1], xs[2], pw, pb, ad, sc)

    return _named_jit(name, _ref)(*packed)


def mark_triattn(
    q: Any,
    k: Any,
    v: Any,
    bias: Any,
    mask: Any | None,
    *,
    scale: float,
    layout: str,
    fallback: Callable[..., Any],
) -> Any:
    """Emit named ``jit`` nodes for triangle attention (forward + custom_jvp / linear_call backward) on MLX."""
    has_mask = mask is not None
    scale_f = float(scale)
    tag = f"{int(has_mask)}_{layout}_{_encode_eps(scale_f)}"
    name = f"hpf_mlx_triattn_{tag}"
    out_only_name = f"{name}_out_only"
    bwd_name = f"hpf_mlx_triattn_bwd_{tag}"

    if name not in _CUSTOM_HANDLERS:
        _register_triattn_handler(name, has_mask=has_mask, scale=scale_f, layout=layout)
        _register_triattn_handler(out_only_name, has_mask=has_mask, scale=scale_f, layout=layout, out_only=True)
    if bwd_name not in _CUSTOM_HANDLERS:
        _register_triattn_bwd_handler(bwd_name, has_mask=has_mask, scale=scale_f, layout=layout)

    def _call_ref(*xs: Any) -> Any:
        return fallback(*xs) if has_mask else fallback(*xs, None)

    args = (q, k, v, bias, mask) if has_mask else (q, k, v, bias)

    def _bwd_fallback(*xs: Any) -> tuple[Any, Any, Any, Any]:
        qa, ka, va, ba, _oa, lsea, douta, dlsea = xs[:8]
        ma = xs[8] if has_mask else None
        _, pb = jax.vjp(lambda q_, k_, v_, b_: fallback(q_, k_, v_, b_, ma), qa, ka, va, ba)
        return pb((douta, dlsea, jnp.zeros_like(lsea)))

    primal = _named_jit(name, _call_ref)
    bwd = _named_jit(bwd_name, _bwd_fallback)

    def _bwd(vals: tuple[Any, ...], extra: tuple[Any, ...], cotangents: tuple[Any, Any, Any]) -> tuple[Any, ...]:
        qa, ka, va, ba = vals[:4]
        ma = vals[4] if has_mask else None
        oa, lsea = extra
        dout, dlse, damax = cotangents
        if not isinstance(damax, SymbolicZero):
            dout_v = jnp.zeros_like(oa) if isinstance(dout, SymbolicZero) else dout
            dlse_v = jnp.zeros_like(lsea) if isinstance(dlse, SymbolicZero) else dlse
            _, pb = jax.vjp(lambda q_, k_, v_, b_: _call_untraced(fallback, q_, k_, v_, b_, ma), qa, ka, va, ba)
            return pb((dout_v, dlse_v, damax))
        dout_v = jnp.zeros_like(oa) if isinstance(dout, SymbolicZero) else dout.astype(qa.dtype)
        dlse_v = jnp.zeros_like(lsea) if isinstance(dlse, SymbolicZero) else dlse.astype(jnp.float32)
        m_tail = (ma,) if has_mask else ()
        return bwd(qa, ka, va, ba, oa, lsea, dout_v, dlse_v, *m_tail)

    return _call_fused_ad(
        primal,
        _call_ref,
        lambda *xs: ((ola := primal(*xs)), (ola[0], ola[1])),
        _bwd,
        args,
        diff_count=4,
    )


def _register_triattn_handler(
    name: str, *, has_mask: bool, scale: float, layout: str, out_only: bool = False
) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf
        from highpairformer.mlx.triattn import _triangle_attention_output_only

        if has_mask:
            q, k, v, bias, mask = args
        else:
            q, k, v, bias = args
            mask = None
        if q.ndim < 5 or k.ndim != q.ndim or q.shape[-1] > 128 or q.size == 0 or k.size == 0:
            return None
        if q.ndim == 5:
            if out_only:
                return _triangle_attention_output_only(q, k, v, bias, mask, scale=scale, layout=layout)
            return hpf.triangle_attention(q, k, v, bias, mask, scale=scale, layout=layout)
        # Fold leading vmapped axes (*lead) into the batch axis of 5D triangle_attention.
        lead = q.shape[:-4]
        flat_b = math.prod(lead)
        n = q.shape[-4]
        seq_axis, head_axis = (-3, -2) if layout == "BNSHD" else (-2, -3)
        sq, heads = q.shape[seq_axis], q.shape[head_axis]
        sk = k.shape[seq_axis]
        q5 = q.reshape(flat_b, *q.shape[-4:])
        k5 = k.reshape(flat_b, *k.shape[-4:])
        v5 = v.reshape(flat_b, *v.shape[-4:])
        b5 = mx.broadcast_to(bias, (*lead, 1, heads, sq, sk)).reshape(flat_b, 1, heads, sq, sk)
        m5 = None if mask is None else mx.broadcast_to(mask, (*lead, n, 1, 1, sk)).reshape(flat_b, n, 1, 1, sk)
        if out_only:
            out5 = _triangle_attention_output_only(q5, k5, v5, b5, m5, scale=scale, layout=layout)
            return out5.reshape(q.shape)
        out5, lse5, amax5 = hpf.triangle_attention(q5, k5, v5, b5, m5, scale=scale, layout=layout)
        stat_shape = (*lead, n, heads, sq, 1)
        return out5.reshape(q.shape), lse5.reshape(stat_shape), amax5.reshape(stat_shape)

    _register_custom(name, handler, nin=5 if has_mask else 4, nout=1 if out_only else 3)


def _register_triattn_bwd_handler(name: str, *, has_mask: bool, scale: float, layout: str) -> None:
    def handler(*args: Any, db_shape: tuple[int, ...] | None = None) -> Any:
        from highpairformer.mlx.attention import _reduce_grad_to_shape
        from highpairformer.mlx.triattn import _simd_backward

        if has_mask:
            q, k, v, bias, out, lse, dout, dlse, mask = args
        else:
            q, k, v, bias, out, lse, dout, dlse = args
            mask = None
        if q.ndim < 5 or k.ndim != q.ndim or q.shape[-1] > 128 or q.size == 0 or k.size == 0:
            return None
        if q.dtype not in (mx.float32, mx.float16, mx.bfloat16):
            return None
        sequence_major = layout == "BNSHD"
        lead = q.shape[:-4]
        batch = math.prod(lead)
        rows = q.shape[-4]
        seq_axis, head_axis = (-3, -2) if sequence_major else (-2, -3)
        heads, sq, sk = q.shape[head_axis], q.shape[seq_axis], k.shape[seq_axis]
        if batch * rows >= 2**31 or sq >= 2**29:
            return None
        q5 = q.reshape(batch, *q.shape[-4:])
        k5 = k.astype(q.dtype).reshape(batch, *k.shape[-4:])
        v5 = v.astype(q.dtype).reshape(batch, *v.shape[-4:])
        out5 = out.astype(q.dtype).reshape(q5.shape)
        dout5 = dout.reshape(q5.shape)
        stat_full = (*lead, rows, heads, sq, 1)
        lse5 = mx.broadcast_to(lse, stat_full).reshape(batch, rows, heads, sq, 1)
        dlse5 = mx.broadcast_to(dlse, stat_full).reshape(batch, rows, heads, sq, 1)
        bias_4d = mx.broadcast_to(bias.astype(mx.float32), (*lead, 1, heads, sq, sk)).reshape(batch, heads, sq, sk)
        keep = (
            mx.array([[[True]]])
            if mask is None
            else mx.broadcast_to(mask != 0, (*lead, rows, 1, 1, sk)).reshape(batch, rows, sk)
        )
        dq5, dk5, dv5, db_4d = _simd_backward(
            q5,
            k5,
            v5,
            bias_4d,
            keep,
            mx.array(scale, mx.float32),
            out5,
            lse5,
            dout5,
            dlse5,
            sequence_major=sequence_major,
            has_mask=has_mask,
            additive_mask=False,
        )
        target_db = bias.shape if db_shape is None else db_shape
        db = _reduce_grad_to_shape(db_4d.reshape(*lead, 1, heads, sq, sk), target_db).astype(bias.dtype)
        return dq5.reshape(q.shape), dk5.astype(k.dtype).reshape(k.shape), dv5.astype(v.dtype).reshape(v.shape), db

    _register_custom(name, handler, nin=9 if has_mask else 8, nout=4)


# ---------------------------------------------------------------------------
# Dtypes and JAX <-> MLX array conversion with weak weight cache

_NP_TO_MX: dict[np.dtype, Any] = {}
_MX_TO_NP: dict[Any, np.dtype] = {}
_PRNG_BIT_DTYPES: dict[int, Any] = {}
_SIGNED_TO_UNSIGNED: dict[Any, Any] = {}
_UNARY_OPS: dict[str, Callable[[Any], Any]] = {}
_BINARY_OPS: dict[str, Callable[[Any, Any], Any]] = {}
_REDUCE_OPS: dict[str, Callable[..., Any]] = {}
_SCATTER_KINDS: dict[str, str] = {
    "scatter": "set",
    "scatter-add": "add",
    "scatter-max": "max",
    "scatter-min": "min",
    "scatter-mul": "mul",
}
_CUSTOM_AD_CALL_PRIMS = ("custom_jvp_call", "custom_vjp_call")
_CUSTOM_DISPATCH_PRIMS = ("jit", *_CUSTOM_AD_CALL_PRIMS)
_WRAPPER_PRIMS = (*_CUSTOM_AD_CALL_PRIMS, "remat2", "eval_jaxpr", "closed_call", "linear_call", "hpf_linear_call")
_HEAVY_CUSTOM_PREFIXES = ("hpf_mlx_trimul_", "hpf_mlx_triattn_", "hpf_mlx_swiglu_")
# A heavy custom op's outputs this large are evaluated eagerly so the lazy graph does not hold them.
_FLUSH_BYTES = 16 << 20
if mx is not None:
    _NP_TO_MX = {
        np.dtype(np.bool_): mx.bool_,
        np.dtype(np.int8): mx.int8,
        np.dtype(np.int16): mx.int16,
        np.dtype(np.int32): mx.int32,
        np.dtype(np.int64): mx.int64,
        np.dtype(np.uint8): mx.uint8,
        np.dtype(np.uint16): mx.uint16,
        np.dtype(np.uint32): mx.uint32,
        np.dtype(np.uint64): mx.uint64,
        np.dtype(np.float16): mx.float16,
        np.dtype(np.float32): mx.float32,
        np.dtype(np.float64): mx.float32,
        np.dtype(jnp.bfloat16): mx.bfloat16,
        np.dtype(np.complex64): mx.complex64,
    }
    _MX_TO_NP = {
        mx.bool_: np.dtype(np.bool_),
        mx.int8: np.dtype(np.int8),
        mx.int16: np.dtype(np.int16),
        mx.int32: np.dtype(np.int32),
        mx.int64: np.dtype(np.int64),
        mx.uint8: np.dtype(np.uint8),
        mx.uint16: np.dtype(np.uint16),
        mx.uint32: np.dtype(np.uint32),
        mx.uint64: np.dtype(np.uint64),
        mx.float16: np.dtype(np.float16),
        mx.float32: np.dtype(np.float32),
        mx.bfloat16: np.dtype(jnp.bfloat16),
        mx.complex64: np.dtype(np.complex64),
    }
    if hasattr(mx, "float64"):
        _MX_TO_NP[mx.float64] = np.dtype(np.float64)
    _PRNG_BIT_DTYPES = {8: mx.uint8, 16: mx.uint16, 32: mx.uint32, 64: mx.uint64}
    _SIGNED_TO_UNSIGNED = {mx.int8: mx.uint8, mx.int16: mx.uint16, mx.int32: mx.uint32, mx.int64: mx.uint64}
    _UNARY_OPS = {
        "neg": mx.negative,
        "abs": mx.abs,
        "conj": mx.conj,
        "real": mx.real,
        "imag": mx.imag,
        "exp": mx.exp,
        "expm1": mx.expm1,
        "log": mx.log,
        "log1p": mx.log1p,
        "log2": mx.log2,
        "log10": mx.log10,
        "sqrt": mx.sqrt,
        "rsqrt": mx.rsqrt,
        "square": mx.square,
        "sin": mx.sin,
        "cos": mx.cos,
        "tan": mx.tan,
        "asin": mx.arcsin,
        "acos": mx.arccos,
        "atan": mx.arctan,
        "asinh": mx.arcsinh,
        "acosh": mx.arccosh,
        "atanh": mx.arctanh,
        "sinh": mx.sinh,
        "cosh": mx.cosh,
        "tanh": mx.tanh,
        "zeros_like": mx.zeros_like,
        "logistic": mx.sigmoid,
        "erf": mx.erf,
        "erf_inv": mx.erfinv,
        "floor": mx.floor,
        "ceil": mx.ceil,
        "sign": mx.sign,
        "is_finite": mx.isfinite,
    }
    _BINARY_OPS = {
        "add": mx.add,
        "add_any": mx.add,
        "sub": mx.subtract,
        "mul": mx.multiply,
        "rem": mx.remainder,
        "pow": mx.power,
        "max": mx.maximum,
        "min": mx.minimum,
        "atan2": mx.arctan2,
        "eq": mx.equal,
        "ne": mx.not_equal,
        "lt": mx.less,
        "le": mx.less_equal,
        "gt": mx.greater,
        "ge": mx.greater_equal,
        "shift_left": mx.left_shift,
        "shift_right_arithmetic": mx.right_shift,
        "complex": lambda r, i: r.astype(mx.complex64) + 1j * i.astype(mx.complex64),
    }
    _REDUCE_OPS = {
        "reduce_sum": mx.sum,
        "reduce_prod": mx.prod,
        "reduce_max": mx.max,
        "reduce_min": mx.min,
        "reduce_or": lambda x, axis: _reduce_bitwise(x, axis, "or"),
        "reduce_and": lambda x, axis: _reduce_bitwise(x, axis, "and"),
        "reduce_xor": lambda x, axis: _reduce_bitwise(x, axis, "xor"),
    }

# Cache id(jax_array) -> (weakref, mx.array) so model weights transfer once.
_ARRAY_CACHE: dict[int, tuple[weakref.ref[Any], Any]] = {}


def evict_cached_arrays(tree: Any) -> int:
    """Evict cached MLX array mirrors for leaves in ``tree`` and return total bytes evicted."""
    evicted = 0
    seen: set[int] = set()
    for leaf in jax.tree.leaves(tree):
        key = id(leaf)
        entry = _ARRAY_CACHE.get(key)
        if entry is not None and entry[0]() is leaf:
            _ARRAY_CACHE.pop(key, None)
            arr = entry[1]
            if id(arr) not in seen:
                seen.add(id(arr))
                evicted += int(getattr(arr, "nbytes", 0))
    return evicted


def _to_mx_dtype(dtype: Any) -> Any:
    if dtype == jax.float0:
        return mx.bool_
    dt = np.dtype(dtype)
    if dt in _NP_TO_MX:
        return _NP_TO_MX[dt]
    raise TypeError(f"unsupported dtype for MLX: {dtype!r}")


def _from_mx_dtype(dtype: Any) -> np.dtype:
    if dtype in _MX_TO_NP:
        return _MX_TO_NP[dtype]
    raise TypeError(f"unsupported MLX dtype for JAX: {dtype!r}")


def is_array(x: Any) -> bool:
    """Whether ``x`` is an ``mlx.core.array``."""
    return mx is not None and isinstance(x, mx.array)


def to_numpy(leaf: Any) -> np.ndarray:
    """Convert an ``mx.array`` to host NumPy, preserving bfloat16."""
    return _mx_to_np(leaf)


def cast_array(x: Any, dtype: Any) -> Any:
    """Cast an ``mx.array`` to ``dtype`` (no-op if already matching)."""
    want = _to_mx_dtype(dtype)
    if x.dtype == want:
        return x
    f64 = getattr(mx, "float64", None)
    if f64 is not None and (x.dtype == f64 or want == f64):
        with mx.stream(mx.cpu):
            return x.astype(want)
    return x.astype(want)


def concat_arrays(xs: Sequence[Any], axis: int = 0) -> Any:
    """Concatenate arrays on MLX and evaluate the result immediately."""
    out = mx.concatenate([_to_mx(x, cache=False) for x in xs], axis=axis)
    mx.eval(out)
    return out


def tensorferry_backend() -> Any | None:
    """Return ``tensorferry.mlx.MlxBackend()`` when ``tensorferry`` is installed."""
    try:
        from tensorferry.mlx import MlxBackend
    except ImportError:
        return None
    return MlxBackend()


def to_jax_aval(leaf: Any) -> Any:
    """Convert an MLX, JAX, or NumPy array leaf to a ``jax.ShapeDtypeStruct`` for tracing."""
    if mx is not None and isinstance(leaf, mx.array):
        dt = _from_mx_dtype(leaf.dtype)
        return jax.ShapeDtypeStruct(tuple(leaf.shape), jax.dtypes.canonicalize_dtype(dt))
    if isinstance(leaf, (jax.Array, np.ndarray, jax.ShapeDtypeStruct)):
        return jax.ShapeDtypeStruct(
            leaf.shape,
            jax.dtypes.canonicalize_dtype(leaf.dtype) if isinstance(leaf, np.ndarray) else leaf.dtype,
        )
    return leaf


def mx_to_jax(leaf: Any) -> Any:
    """Materialize an ``mx.array`` as a ``jax.Array`` (no-op for non-MLX leaves)."""
    if mx is not None and isinstance(leaf, mx.array):
        return jnp.asarray(_mx_to_np(leaf))
    return leaf


def _to_mx(value: Any, *, cache: bool = True) -> Any:
    if isinstance(value, mx.array):
        return value
    if jax.dtypes.issubdtype(getattr(value, "dtype", None), jax.dtypes.prng_key):
        raw = np.asarray(jax.random.key_data(value), dtype=np.uint32)
        return mx.array(raw)
    if cache and isinstance(value, jax.Array):
        key = id(value)
        entry = _ARRAY_CACHE.get(key)
        if entry is not None and entry[0]() is value:
            return entry[1]
        arr = _np_to_mx(np.asarray(value))
        try:

            def _evict_key(ref: Any, k: int = key) -> None:
                cur = _ARRAY_CACHE.get(k)
                if cur is not None and cur[0] is ref:
                    _ARRAY_CACHE.pop(k, None)

            ref = weakref.ref(value, _evict_key)
            _ARRAY_CACHE[key] = (ref, arr)
        except TypeError:
            pass
        return arr
    return _np_to_mx(np.asarray(value))


def _np_to_mx(arr: np.ndarray) -> Any:
    dt = arr.dtype
    if dt == jax.float0:
        return mx.zeros(arr.shape, dtype=mx.bool_)
    if dt == np.dtype(jnp.bfloat16):
        shape = arr.shape
        return mx.array(np.ascontiguousarray(arr).view(np.uint16)).view(mx.bfloat16).reshape(shape)
    if dt == np.float64:
        return mx.array(arr.astype(np.float32))
    return mx.array(arr)


def _mx_to_np(arr: Any) -> np.ndarray:
    """Convert an MLX or array-like value to a NumPy array, preserving bfloat16."""
    if mx is not None and isinstance(arr, mx.array) and arr.dtype == mx.bfloat16:
        raw = np.asarray(arr.view(mx.uint16))
        return raw.view(np.dtype(jnp.bfloat16))
    return np.asarray(arr)


def _to_jax(arr: Any, aval: Any) -> Any:
    if aval.dtype == jax.float0:
        return jnp.zeros(aval.shape, dtype=jax.float0)
    if jax.dtypes.issubdtype(aval.dtype, jax.dtypes.prng_key):
        data = np.asarray(arr, dtype=np.uint32)
        return jax.random.wrap_key_data(jnp.asarray(data))
    out = jnp.asarray(_mx_to_np(arr))
    if out.dtype != aval.dtype:
        out = out.astype(aval.dtype)
    return out


# ---------------------------------------------------------------------------
# Bit-exact JAX Threefry2x32 PRNG in MLX (fused Metal kernels + CPU fallback)

_THREEFRY_ROTATIONS = (13, 15, 26, 6, 17, 29, 16, 24)
_THREEFRY_CONST = 0x1BD11BDA


def _grid_2d(count: int, batch: int) -> tuple[tuple[int, int, int], tuple[int, int, int]]:
    gx = min(count, 65536)
    gy = (count + 65535) // 65536
    return (gx, gy, batch), (min(gx, 256), 1, 1)


@functools.cache
def _threefry_bits_kernel() -> Callable[..., Any]:
    from highpairformer.kernels.metal._shaders import THREEFRY_BITS, THREEFRY_HEADER

    return mx.fast.metal_kernel(
        name="hpf_threefry2x32_bits",
        input_names=["keys", "n_out"],
        output_names=["out"],
        header=THREEFRY_HEADER,
        source=THREEFRY_BITS,
    )


@functools.cache
def _threefry_apply_kernel() -> Callable[..., Any]:
    from highpairformer.kernels.metal._shaders import THREEFRY_APPLY, THREEFRY_HEADER

    return mx.fast.metal_kernel(
        name="hpf_threefry2x32_apply",
        input_names=["keys", "x0", "x1"],
        output_names=["y0", "y1"],
        header=THREEFRY_HEADER,
        source=THREEFRY_APPLY,
    )


@functools.cache
def _threefry_compiled() -> Callable[[Any, Any, Any, Any], tuple[Any, Any]]:
    def _threefry2x32(k0: Any, k1: Any, x0: Any, x1: Any) -> tuple[Any, Any]:
        c = mx.array(_THREEFRY_CONST, dtype=mx.uint32)
        ks = (k0, k1, mx.bitwise_xor(mx.bitwise_xor(k0, k1), c))
        x0 = x0 + ks[0]
        x1 = x1 + ks[1]
        for r in range(20):
            rot = _THREEFRY_ROTATIONS[r & 7]
            x0 = x0 + x1
            x1 = mx.bitwise_or(mx.left_shift(x1, rot), mx.right_shift(x1, 32 - rot))
            x1 = mx.bitwise_xor(x1, x0)
            if (r & 3) == 3:
                s = (r + 1) // 4
                x0 = x0 + ks[s % 3]
                x1 = x1 + ks[(s + 1) % 3] + mx.array(s, dtype=mx.uint32)
        return x0, x1

    return mx.compile(_threefry2x32)


def _threefry_pair(key: Any, x0: Any, x1: Any) -> tuple[Any, Any]:
    """Run Threefry2x32 on ``key [..., 2]`` and uint32 counters ``x0, x1``."""
    x_shape = mx.broadcast_shapes(x0.shape, x1.shape)
    lead_key = key.shape[:-1]
    full_shape = mx.broadcast_shapes(lead_key, x_shape)
    if math.prod(full_shape) == 0:
        empty = mx.zeros(full_shape, dtype=mx.uint32)
        return empty, empty
    if _mlx_on_gpu():
        batch = math.prod(full_shape)
        keys_2d = mx.broadcast_to(key, (*full_shape, 2)).reshape(batch, 2).astype(mx.uint32)
        x0_2d = mx.broadcast_to(x0, full_shape).reshape(batch, 1).astype(mx.uint32)
        x1_2d = mx.broadcast_to(x1, full_shape).reshape(batch, 1).astype(mx.uint32)
        grid, tg = _grid_2d(1, batch)
        y0, y1 = _threefry_apply_kernel()(
            inputs=[keys_2d, x0_2d, x1_2d],
            grid=grid,
            threadgroup=tg,
            output_shapes=[(batch, 1), (batch, 1)],
            output_dtypes=[mx.uint32, mx.uint32],
        )
        return y0.reshape(full_shape), y1.reshape(full_shape)
    return _threefry_compiled()(key[..., 0], key[..., 1], x0, x1)


def _threefry_counter_bits(key: Any, shape: tuple[int, ...], *, bit_width: int, out_dt: Any) -> Any:
    """Generate counter-based Threefry2x32 outputs for ``_prng_split`` (bit_width=0) and ``_prng_bits``."""
    count = math.prod(shape)
    lead = key.shape[:-1]
    batch = math.prod(lead)
    out_shape = (*lead, *shape, 2) if bit_width == 0 else (*lead, *shape)
    if count == 0 or batch == 0:
        return mx.zeros(out_shape, dtype=out_dt)
    if _mlx_on_gpu():
        keys_2d = key.reshape(batch, 2).astype(mx.uint32)
        grid, tg = _grid_2d(count, batch)
        kernel_shape = (batch, count, 2) if bit_width == 0 else (batch, count)
        out = _threefry_bits_kernel()(
            inputs=[keys_2d, mx.array([count], dtype=mx.uint64)],
            template=[("T", out_dt), ("BitWidth", bit_width)],
            grid=grid,
            threadgroup=tg,
            output_shapes=[kernel_shape],
            output_dtypes=[out_dt],
        )[0]
        return out.reshape(out_shape)
    c0 = mx.zeros((count,), dtype=mx.uint32)
    c1 = mx.arange(count, dtype=mx.uint32)
    y0, y1 = _threefry_compiled()(key[..., 0:1], key[..., 1:2], c0, c1)
    if bit_width == 0:
        out = mx.stack([y0, y1], axis=-1)
    elif bit_width == 64:
        out = mx.bitwise_or(mx.left_shift(y0.astype(mx.uint64), 32), y1.astype(mx.uint64))
    else:
        word = mx.bitwise_xor(y0, y1)
        out = word if bit_width == 32 else word.astype(out_dt)
    return out.reshape(out_shape)


def _prng_split(key: Any, shape: tuple[int, ...]) -> Any:
    # Matches JAX's default ``threefry_partitionable=True`` (``_threefry_split_foldlike``).
    return _threefry_counter_bits(key, shape, bit_width=0, out_dt=mx.uint32)


def _prng_fold_in(key: Any, data: Any) -> Any:
    d = data.astype(mx.uint32)
    z = mx.zeros_like(d)
    y0, y1 = _threefry_pair(key, z, d)
    return mx.stack([y0, y1], axis=-1)


def _prng_bits(key: Any, bit_width: int, shape: tuple[int, ...]) -> Any:
    # Matches JAX's default ``threefry_partitionable=True`` (``_raw_bits_to_random_bits``):
    # raw_bits computes (y0, y1) for each element; 64-bit combines (y0 << 32) | y1,
    # while <=32-bit XORs the two streams (y0 ^ y1) and truncates to bit_width.
    out_dt = _PRNG_BIT_DTYPES.get(bit_width)
    if out_dt is None:
        raise ValueError(f"unsupported random_bits width: {bit_width}")
    return _threefry_counter_bits(key, shape, bit_width=bit_width, out_dt=out_dt)


# ---------------------------------------------------------------------------
# Primitive lowering helpers


@functools.cache
def _gemm_16_to_fp32_kernel() -> Callable[..., Any]:
    from highpairformer.kernels.metal._shaders import GEMM_16_TO_FP32

    return mx.fast.metal_kernel(
        name="hpf_gemm_16_to_fp32",
        input_names=["A", "B"],
        output_names=["out"],
        header="#include <metal_simdgroup_matrix>\n",
        source=GEMM_16_TO_FP32,
    )


def _dot_general(lhs: Any, rhs: Any, *, dimension_numbers: Any, preferred_element_type: Any = None, **_: Any) -> Any:
    (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
    lhs_c, rhs_c = tuple(lhs_c), tuple(rhs_c)
    lhs_b, rhs_b = tuple(lhs_b), tuple(rhs_b)

    orig_dtype = lhs.dtype
    target_dtype = _to_mx_dtype(preferred_element_type) if preferred_element_type is not None else orig_dtype

    lhs_free = tuple(i for i in range(lhs.ndim) if i not in lhs_b and i not in lhs_c)
    rhs_free = tuple(i for i in range(rhs.ndim) if i not in rhs_b and i not in rhs_c)
    b_shape = tuple(lhs.shape[i] for i in lhs_b)
    m_shape = tuple(lhs.shape[i] for i in lhs_free)
    n_shape = tuple(rhs.shape[i] for i in rhs_free)
    k_size = math.prod(lhs.shape[i] for i in lhs_c)
    m_size = math.prod(m_shape)
    n_size = math.prod(n_shape)
    b_size = math.prod(b_shape)

    # Prepare NT / NN layout views once without copying.
    lhs_perm = lhs_b + lhs_free + lhs_c
    if lhs_perm != tuple(range(lhs.ndim)):
        lhs = mx.transpose(lhs, lhs_perm)
    rhs_nt_perm = rhs_b + rhs_free + rhs_c
    rhs_nn_perm = rhs_b + rhs_c + rhs_free
    trans_b = rhs_nt_perm == tuple(range(rhs.ndim))
    if not trans_b and rhs_nn_perm != tuple(range(rhs.ndim)):
        rhs = mx.transpose(rhs, rhs_nn_perm)

    # Fused 16-bit -> FP32 GEMM when preferred_element_type=float32 on large fp16/bf16 operands
    # with enough output tiles to saturate the GPU (avoids serial-K regressions on small dW).
    # Without native 16-bit tiles (BF16 on GPUs lacking dynamic caching) the kernel stages FP32 tiles
    # and runs ~2x slower than the FP32 upcast + Steel GEMM below, so those GPUs take the upcast.
    from highpairformer.mlx import _metal

    out_tiles = b_size * ((m_size + 63) // 64) * ((n_size + 63) // 64)
    if (
        target_dtype == mx.float32
        and lhs.dtype in (mx.float16, mx.bfloat16)
        and rhs.dtype == lhs.dtype
        and (lhs.nbytes + rhs.nbytes) >= (4 << 20)
        and m_size > 0
        and n_size > 0
        and k_size > 0
        and b_size > 0
        and out_tiles >= 32
        and b_size < (1 << 31)
        and m_size < (1 << 31)
        and n_size < (1 << 29)
        and _mlx_on_gpu()
        and (lhs.dtype == mx.float16 or _metal.gpu_capabilities().dynamic_caching)
    ):
        a_3d = lhs.reshape(b_size, m_size, k_size)
        b_3d = rhs.reshape(b_size, n_size, k_size) if trans_b else rhs.reshape(b_size, k_size, n_size)
        out = _gemm_16_to_fp32_kernel()(
            inputs=[a_3d, b_3d],
            template=[("T", lhs.dtype), ("TransB", trans_b), ("NativeTile", True)],
            grid=(128 * ((n_size + 63) // 64), (m_size + 63) // 64, b_size),
            threadgroup=(128, 1, 1),
            output_shapes=[(b_size, m_size, n_size)],
            output_dtypes=[mx.float32],
        )[0]
        return out.reshape((*b_shape, *m_shape, *n_shape))

    if preferred_element_type is not None:
        if lhs.dtype != target_dtype:
            lhs = lhs.astype(target_dtype)
        if rhs.dtype != target_dtype:
            rhs = rhs.astype(target_dtype)

    lhs_2d = lhs.reshape(*b_shape, m_size, k_size)
    rhs_2d = (
        mx.swapaxes(rhs.reshape(*b_shape, n_size, k_size), -1, -2)
        if trans_b
        else rhs.reshape(*b_shape, k_size, n_size)
    )
    out = mx.matmul(lhs_2d, rhs_2d).reshape((*b_shape, *m_shape, *n_shape))
    if out.dtype != target_dtype:
        out = out.astype(target_dtype)
    return out


def _is_key_var(atom: Any) -> bool:
    aval = getattr(atom, "aval", None)
    return aval is not None and jax.dtypes.issubdtype(aval.dtype, jax.dtypes.prng_key)


def _broadcast_in_dim(
    x: Any, *, shape: tuple[int, ...], broadcast_dimensions: tuple[int, ...], is_key: bool = False, **_: Any
) -> Any:
    if is_key:
        shape = (*shape, 2)
        broadcast_dimensions = (*broadcast_dimensions, len(shape) - 1)
    if not shape:
        return x.reshape(())
    if len(broadcast_dimensions) != x.ndim:
        raise ValueError(f"broadcast_dimensions {broadcast_dimensions} does not match ndim {x.ndim}")
    new_shape = [1] * len(shape)
    for src_axis, dst_axis in enumerate(broadcast_dimensions):
        new_shape[dst_axis] = x.shape[src_axis]
    return mx.broadcast_to(x.reshape(tuple(new_shape)), shape)


def _slice(
    x: Any, *, start_indices: tuple[int, ...], limit_indices: tuple[int, ...], strides: tuple[int, ...] | None = None
) -> Any:
    if strides is None:
        strides = (1,) * x.ndim
    slices = tuple(slice(s, e, st) for s, e, st in zip(start_indices, limit_indices, strides, strict=True))
    return x[slices]


def _dynamic_slice(x: Any, *starts: Any, slice_sizes: tuple[int, ...]) -> Any:
    static_slices: list[slice] = [slice(None)] * x.ndim
    has_static = False
    dynamic_axes: list[tuple[int, Any, int]] = []
    for axis, (start, size) in enumerate(zip(starts, slice_sizes, strict=True)):
        dim = x.shape[axis]
        if size == dim:
            continue
        if size == 0:
            static_slices[axis] = slice(0, 0)
            has_static = True
        elif isinstance(start, mx.array):
            dynamic_axes.append((axis, start, size))
        else:
            # Clamp start to [0, dim - size] per XLA dynamic_slice semantics.
            s = max(0, min(int(start), dim - size))
            static_slices[axis] = slice(s, s + size)
            has_static = True
    if has_static:
        x = x[tuple(static_slices)]
    for axis, start, size in dynamic_axes:
        dim = x.shape[axis]
        clamped = mx.clip(start.reshape(()).astype(mx.int32), 0, dim - size)
        idx = clamped + mx.arange(size, dtype=mx.int32)
        x = mx.take(x, idx, axis=axis)
    return x


def _pad(x: Any, pad_value: Any, *, padding_config: Sequence[tuple[int, int, int]]) -> Any:
    lo_hi = [(lo, hi) for lo, hi, _ in padding_config]
    interiors = [inner for _, _, inner in padding_config]
    if any(inner != 0 for inner in interiors):
        raise NotImplementedError(f"interior padding not supported: {padding_config}")
    if any(lo < 0 or hi < 0 for lo, hi in lo_hi):
        # Negative padding is slicing in XLA.
        slices = []
        pos_pad = []
        for dim, (lo, hi) in zip(x.shape, lo_hi, strict=True):
            s = -lo if lo < 0 else 0
            e = dim + hi if hi < 0 else dim
            slices.append(slice(s, e))
            pos_pad.append((max(0, lo), max(0, hi)))
        x = x[tuple(slices)]
        lo_hi = pos_pad
    if all(lo == 0 and hi == 0 for lo, hi in lo_hi):
        return x
    return mx.pad(x, lo_hi, constant_values=pad_value.astype(x.dtype))


def _permute_to_target(
    arr: Any, dst_a: Sequence[int], src_a: Sequence[int], dst_b: Sequence[int], src_b: Sequence[int]
) -> Any:
    ndim = len(dst_a) + len(dst_b)
    perm = [0] * ndim
    for dst, src in zip(dst_a, src_a, strict=True):
        perm[dst] = src
    for dst, src in zip(dst_b, src_b, strict=True):
        perm[dst] = src
    return mx.transpose(arr, tuple(perm)) if perm != list(range(ndim)) else arr


def _batch_arange(dim_sz: int, idx_dim: int, idx_shape: tuple[int, ...]) -> Any:
    bshape = [1] * len(idx_shape)
    bshape[idx_dim] = dim_sz
    return mx.broadcast_to(mx.arange(dim_sz, dtype=mx.int32).reshape(tuple(bshape)), idx_shape)


def _reduce_bitwise(x: Any, axes: tuple[int, ...], op: str) -> Any:
    """Bitwise/boolean reduction for ``reduce_and``, ``reduce_or``, and ``reduce_xor``."""
    if x.dtype == mx.bool_:
        if op == "and":
            return mx.all(x, axis=axes)
        if op == "or":
            return mx.any(x, axis=axes)
        return (mx.sum(x.astype(mx.uint32), axis=axes) & mx.array(1, dtype=mx.uint32)).astype(mx.bool_)
    if not axes:
        return x
    axes_norm = tuple(sorted(a + x.ndim if a < 0 else a for a in axes))
    keep_axes = tuple(i for i in range(x.ndim) if i not in axes_norm)
    keep_shape = tuple(x.shape[i] for i in keep_axes)
    if keep_axes + axes_norm != tuple(range(x.ndim)):
        x = mx.transpose(x, keep_axes + axes_norm)
    k = math.prod(x.shape[len(keep_axes) :])
    if k == 0:
        ident = mx.bitwise_invert(mx.array(0, dtype=x.dtype)) if op == "and" else mx.array(0, dtype=x.dtype)
        return mx.broadcast_to(ident, keep_shape)
    cur = x.reshape(*keep_shape, k)
    fn = {"and": mx.bitwise_and, "or": mx.bitwise_or, "xor": mx.bitwise_xor}[op]
    while cur.shape[-1] > 1:
        n = cur.shape[-1]
        half = n // 2
        combined = fn(cur[..., :half], cur[..., half : 2 * half])
        cur = mx.concatenate([combined, cur[..., 2 * half :]], axis=-1) if n % 2 else combined
    return cur[..., 0]


def _gather(
    operand: Any,
    start_indices: Any,
    *,
    dimension_numbers: Any,
    slice_sizes: tuple[int, ...],
    mode: Any = None,
    fill_value: Any = None,
    is_key: bool = False,
    **_: Any,
) -> Any:
    offset_dims = tuple(dimension_numbers.offset_dims)
    collapsed = tuple(dimension_numbers.collapsed_slice_dims)
    start_map = tuple(dimension_numbers.start_index_map)
    op_batch = tuple(dimension_numbers.operand_batching_dims)
    idx_batch = tuple(dimension_numbers.start_indices_batching_dims)
    mode_name = getattr(mode, "name", "")
    if is_key:
        slice_sizes = (*slice_sizes, operand.shape[-1])
        offset_dims = (*offset_dims, len(offset_dims) + max(start_indices.ndim - 1, 0))

    # Fast path: single-axis take.
    if (
        mode_name != "FILL_OR_DROP"
        and not op_batch
        and not idx_batch
        and len(start_map) == 1
        and len(collapsed) == 1
        and start_map[0] == collapsed[0]
        and slice_sizes[start_map[0]] == 1
        and all(slice_sizes[i] == operand.shape[i] for i in range(operand.ndim) if i != start_map[0])
    ):
        axis = start_map[0]
        idx = start_indices[..., 0]
        if operand.shape[axis] > 0:
            idx = mx.clip(idx, 0, operand.shape[axis] - 1)
        idx_shape = idx.shape
        out = mx.take(operand, idx.reshape(-1), axis=axis)
        reshaped = out.reshape(operand.shape[:axis] + idx_shape + operand.shape[axis + 1 :])
        n_idx = len(idx_shape)
        out_ndim = len(offset_dims) + n_idx
        batch_out_dims = [d for d in range(out_ndim) if d not in offset_dims]
        cur_offset_axes = list(range(axis)) + list(range(axis + n_idx, out_ndim))
        return _permute_to_target(reshaped, offset_dims, cur_offset_axes, batch_out_dims, range(axis, axis + n_idx))

    # General path: multi-axis fancy indexing and batched gathers (e.g. take_along_axis).
    idx_shape = start_indices.shape[:-1]
    n_idx = len(idx_shape)
    out_ndim = len(offset_dims) + n_idx
    batch_out_dims = [d for d in range(out_ndim) if d not in offset_dims]
    indexed_set = set(start_map) | set(op_batch)
    if mode_name != "FILL_OR_DROP" and all(
        slice_sizes[d] == (1 if d in indexed_set else operand.shape[d]) for d in range(operand.ndim)
    ):
        indices: list[Any] = [slice(None)] * operand.ndim
        for k, op_dim in enumerate(start_map):
            ix = start_indices[..., k]
            if operand.shape[op_dim] > 0:
                ix = mx.clip(ix, 0, operand.shape[op_dim] - 1)
            indices[op_dim] = ix
        for op_dim, idx_dim in zip(op_batch, idx_batch, strict=True):
            indices[op_dim] = _batch_arange(operand.shape[op_dim], idx_dim, idx_shape)
        # Move fancy-indexed axes to the front so MLX places idx_shape at the leading axes.
        fancy_dims = sorted(i for i, ix in enumerate(indices) if not isinstance(ix, slice))
        other_dims = [i for i in range(operand.ndim) if i not in fancy_dims]
        if fancy_dims + other_dims != list(range(operand.ndim)):
            operand = mx.transpose(operand, tuple(fancy_dims + other_dims))
        gathered = operand[tuple(indices[d] for d in fancy_dims)]
        # XLA retains size-one slice axes unless explicitly collapsed or used for batching.
        window = tuple(size for d, size in enumerate(slice_sizes) if d not in collapsed and d not in op_batch)
        gathered = gathered.reshape(idx_shape + window)
        return _permute_to_target(gathered, batch_out_dims, range(n_idx), offset_dims, range(n_idx, out_ndim))

    # Windowed gather: broadcast start coordinates over the retained window axes.
    # Use int64 flat indexing so operands with > 2**31 elements never overflow.
    window_dims = [d for d in range(operand.ndim) if d not in collapsed and d not in op_batch]
    batch_shape = [1] * out_ndim
    for axis, size in zip(batch_out_dims, idx_shape, strict=True):
        batch_shape[axis] = size
    flat_index = mx.array(0, dtype=mx.int64)
    valid = mx.array(True)
    for dim, extent in enumerate(operand.shape):
        coord = mx.array(0, dtype=mx.int64)
        if dim in start_map:
            start = start_indices[..., start_map.index(dim)].reshape(tuple(batch_shape)).astype(mx.int64)
            limit = extent - slice_sizes[dim]
            valid = valid & (start >= 0) & (start <= limit)
            coord = mx.clip(start, 0, limit)
        if dim in op_batch or dim in window_dims:
            if dim in op_batch:
                axis, size = batch_out_dims[idx_batch[op_batch.index(dim)]], extent
            else:
                axis, size = offset_dims[window_dims.index(dim)], slice_sizes[dim]
            shape = [1] * out_ndim
            shape[axis] = size
            coord = coord + mx.arange(size, dtype=mx.int64).reshape(tuple(shape))
        flat_index = flat_index * extent + coord
    out = mx.take(operand.reshape(-1), flat_index)
    if getattr(mode, "name", "") == "FILL_OR_DROP" and fill_value is not None:
        out = mx.where(valid, out, mx.array(fill_value, dtype=operand.dtype))
    return out


def _apply_scatter(target: Any, key_idx: Any, upd: Any, kind: str) -> Any:
    if kind == "add":
        return target.at[key_idx].add(upd)
    if kind == "set":
        res = mx.array(target)
        res[key_idx] = upd
        return res
    if kind == "max":
        return target.at[key_idx].maximum(upd)
    if kind == "min":
        return target.at[key_idx].minimum(upd)
    if kind == "mul":
        return target.at[key_idx].multiply(upd)
    raise NotImplementedError(f"scatter kind={kind}")


def _scatter(
    operand: Any,
    scatter_indices: Any,
    updates: Any,
    *,
    kind: str,
    dimension_numbers: Any,
    mode: Any = None,
    is_key: bool = False,
    **_: Any,
) -> Any:
    update_window = tuple(dimension_numbers.update_window_dims)
    if is_key:
        update_window = (*update_window, updates.ndim - 1)
    inserted = tuple(dimension_numbers.inserted_window_dims)
    scatter_map = tuple(dimension_numbers.scatter_dims_to_operand_dims)
    op_batch = tuple(dimension_numbers.operand_batching_dims)
    idx_batch = tuple(dimension_numbers.scatter_indices_batching_dims)
    clip_oob = getattr(mode, "name", "") == "CLIP"

    if set(scatter_map) == set(inserted) and len(op_batch) == len(idx_batch):
        # Transpose operand so scatter_map + op_batch dims come first, followed by window dims.
        indexed_op_dims = scatter_map + op_batch
        window_op_dims = tuple(i for i in range(operand.ndim) if i not in indexed_op_dims)
        perm_to_front = indexed_op_dims + window_op_dims
        operand_f = mx.transpose(operand, perm_to_front) if perm_to_front != tuple(range(operand.ndim)) else operand

        # Permute updates so batch dims come first, followed by window dims.
        update_batch_dims = tuple(d for d in range(updates.ndim) if d not in update_window)
        upd_perm = update_batch_dims + update_window
        upd_f = mx.transpose(updates, upd_perm) if upd_perm != tuple(range(updates.ndim)) else updates

        idx_shape = scatter_indices.shape[:-1]
        n_flat = math.prod(idx_shape)
        idx_list = []
        valid = mx.array(True)
        for k, op_dim in enumerate(scatter_map):
            ix = scatter_indices[..., k].reshape(n_flat)
            last = operand.shape[op_dim] - 1
            valid = valid & (ix >= 0) & (ix <= last)
            idx_list.append(mx.clip(ix, 0, max(last, 0)))
        for op_dim, idx_dim in zip(op_batch, idx_batch, strict=True):
            idx_list.append(_batch_arange(operand.shape[op_dim], idx_dim, idx_shape).reshape(n_flat))
        window_shape = tuple(operand.shape[d] for d in window_op_dims)
        upd_flat = upd_f.reshape(n_flat, *window_shape)
        drop = bool(scatter_map) and not clip_oob
        if drop:
            # MLX does not check bounds, so dropped updates go to a spare row.
            idx_list[0] = mx.where(valid, idx_list[0], operand_f.shape[0])
            operand_f = mx.concatenate([operand_f, mx.zeros((1, *operand_f.shape[1:]), dtype=operand.dtype)])
        key_idx: Any = idx_list[0] if len(idx_list) == 1 else tuple(idx_list)

        res_f = _apply_scatter(operand_f, key_idx, upd_flat, kind)
        if drop:
            res_f = res_f[:-1]
        if perm_to_front != tuple(range(operand.ndim)):
            inv = [0] * operand.ndim
            for new_i, old_i in enumerate(perm_to_front):
                inv[old_i] = new_i
            return mx.transpose(res_f, tuple(inv))
        return res_f

    # General windowed scatter (e.g. vmapped dynamic_update_slice with inserted_window_dims=()).
    operand_window_dims = [d for d in range(operand.ndim) if d not in inserted and d not in op_batch]
    update_batch_dims = [d for d in range(updates.ndim) if d not in update_window]
    if len(operand_window_dims) == len(update_window):
        idx_shape = scatter_indices.shape[:-1]
        batch_bshape = [1] * updates.ndim
        for axis, size in zip(update_batch_dims, idx_shape, strict=True):
            batch_bshape[axis] = size
        flat_index = mx.array(0, dtype=mx.int64)
        valid = mx.array(True)
        for dim, extent in enumerate(operand.shape):
            coord = mx.array(0, dtype=mx.int64)
            win_size = 1
            if dim in operand_window_dims:
                u_axis = update_window[operand_window_dims.index(dim)]
                win_size = updates.shape[u_axis]
            if dim in scatter_map:
                start = scatter_indices[..., scatter_map.index(dim)].reshape(tuple(batch_bshape)).astype(mx.int64)
                limit = extent - win_size
                valid = valid & (start >= 0) & (start <= limit)
                coord = mx.clip(start, 0, max(limit, 0)) if clip_oob else start
            if dim in op_batch:
                u_axis = update_batch_dims[idx_batch[op_batch.index(dim)]]
                shape = [1] * updates.ndim
                shape[u_axis] = extent
                coord = coord + mx.arange(extent, dtype=mx.int64).reshape(tuple(shape))
            elif dim in operand_window_dims:
                u_axis = update_window[operand_window_dims.index(dim)]
                shape = [1] * updates.ndim
                shape[u_axis] = win_size
                coord = coord + mx.arange(win_size, dtype=mx.int64).reshape(tuple(shape))
            flat_index = flat_index * extent + coord
        target = operand.reshape(-1)
        if not clip_oob:
            flat_index = mx.where(valid, flat_index, operand.size)
            target = mx.concatenate([target, mx.zeros(1, dtype=target.dtype)])
        flat_idx = mx.broadcast_to(flat_index, updates.shape).reshape(-1)
        res_flat = _apply_scatter(target, flat_idx, updates.reshape(-1), kind)
        return res_flat[: operand.size].reshape(operand.shape)

    raise NotImplementedError(f"unsupported scatter: kind={kind}, dnums={dimension_numbers}")


def _sort(vals: list[Any], *, dimension: int, num_keys: int = 1) -> list[Any]:
    axis = dimension
    if num_keys == 1:
        if len(vals) == 1:
            return [mx.sort(vals[0], axis=axis)]
        order = mx.argsort(vals[0], axis=axis)
        return [mx.take_along_axis(v, order, axis=axis) for v in vals]
    # Multi-key lexicographic sort (keys are vals[:num_keys], highest priority first).
    # Iteratively permute from lowest-priority key to highest-priority key.
    n_ax = vals[0].shape[axis]
    order_shape = [1] * vals[0].ndim
    order_shape[axis] = n_ax
    order = mx.broadcast_to(mx.arange(n_ax, dtype=mx.int32).reshape(tuple(order_shape)), vals[0].shape)
    for k in range(num_keys - 1, -1, -1):
        key_k = mx.take_along_axis(vals[k], order, axis=axis)
        step = mx.argsort(key_k, axis=axis)
        order = mx.take_along_axis(order, step, axis=axis)
    return [mx.take_along_axis(v, order, axis=axis) for v in vals]


def _top_k(x: Any, *, k: int) -> list[Any]:
    # JAX top_k returns (values, indices) of the k largest elements along the last axis, sorted descending.
    if mx.issubdtype(x.dtype, mx.unsignedinteger):
        order = mx.argsort(x, axis=-1)[..., -k:]
        idx = order[..., ::-1].astype(mx.int32)
    else:
        idx = mx.argsort(mx.negative(x), axis=-1)[..., :k].astype(mx.int32)
    return [mx.take_along_axis(x, idx, axis=-1), idx]


def _scaled_bessel_i(x: Any, order: int) -> Any:
    """Exponentially scaled I0/I1, using a power series near zero and the large-x expansion above 16."""
    magnitude = mx.abs(x.astype(mx.float32))
    small = mx.minimum(magnitude, 16.0)
    term = mx.ones_like(small)
    series = term
    quarter_square = small * small * 0.25
    for k in range(1, 26):
        term = term * quarter_square / (k * (k + order))
        series = series + term
    low = mx.exp(-small) * series
    if order == 1:
        low = low * (0.5 * small)

    large = mx.maximum(magnitude, 16.0)
    term = mx.ones_like(large)
    series = term
    for k in range(1, 9):
        term = term * (((2 * k - 1) ** 2 - 4 * order**2) / (8 * k)) / large
        series = series + term
    high = series * mx.rsqrt(large) / math.sqrt(2 * math.pi)
    result = mx.where(magnitude <= 16.0, low, high)
    return (result if order == 0 else mx.sign(x) * result).astype(x.dtype)


def _eigh(x: Any, *, lower: bool = True, subset_by_index: tuple[int, int] | None = None, **_: Any) -> list[Any]:
    # MLX implements LAPACK eigh on CPU and returns (w, v); JAX's eigh primitive returns (v, w).
    if x.dtype == mx.complex64:
        w, v = mx.linalg.eigh(x, UPLO="L" if lower else "U", stream=mx.cpu)
        w_dtype = mx.float32
    else:
        w, v = mx.linalg.eigh(x.astype(mx.float32), UPLO="L" if lower else "U", stream=mx.cpu)
        w_dtype = x.dtype
    if subset_by_index is not None:
        lo, hi = subset_by_index
        w = w[..., lo:hi]
        v = v[..., :, lo:hi]
    return [v.astype(x.dtype), w.astype(w_dtype)]


def _svd(x: Any, *, compute_uv: bool = True, full_matrices: bool = True) -> list[Any]:
    # MLX implements LAPACK SVD on the CPU stream; JAX's svd primitive returns (s, u, vt) or (s,).
    is_complex = x.dtype == mx.complex64
    xf = x if is_complex else x.astype(mx.float32)
    s_dtype = mx.float32 if is_complex else x.dtype
    if not compute_uv:
        s = mx.linalg.svd(xf, compute_uv=False, stream=mx.cpu)
        return [s.astype(s_dtype)]
    u, s, vt = mx.linalg.svd(xf, compute_uv=True, stream=mx.cpu)
    if not full_matrices:
        k = min(x.shape[-2], x.shape[-1])
        u = u[..., :k]
        vt = vt[..., :k, :]
    return [s.astype(s_dtype), u.astype(x.dtype), vt.astype(x.dtype)]


def _lu_pivots_to_permutation(pivots: Any, permutation_size: int) -> Any:
    piv_np = np.asarray(pivots, dtype=np.int32)
    perm = np.broadcast_to(np.arange(permutation_size, dtype=np.int32), (*piv_np.shape[:-1], permutation_size)).copy()
    flat_piv = piv_np.reshape(-1, piv_np.shape[-1])
    flat_perm = perm.reshape(-1, permutation_size)
    for b in range(flat_piv.shape[0]):
        row = flat_perm[b]
        for i in range(flat_piv.shape[1]):
            j = int(flat_piv[b, i])
            row[i], row[j] = row[j], row[i]
    return mx.array(perm, dtype=mx.int32)


def _lu(x: Any) -> list[Any]:
    # JAX's lu primitive returns (lu, pivots, permutation) with 0-based int32 pivots/permutation.
    if x.dtype == mx.complex64:
        raise NotImplementedError("MLX runtime does not implement complex lu")
    xf = x.astype(mx.float32)
    lu, piv = mx.linalg.lu_factor(xf, stream=mx.cpu)
    piv_np = np.asarray(piv, dtype=np.int32)
    return [lu.astype(x.dtype), mx.array(piv_np), _lu_pivots_to_permutation(piv_np, x.shape[-2])]


def _triangular_solve(
    a: Any,
    b: Any,
    *,
    left_side: bool = False,
    lower: bool = False,
    transpose_a: bool = False,
    conjugate_a: bool = False,
    unit_diagonal: bool = False,
    **_: Any,
) -> Any:
    if a.dtype == mx.complex64 or b.dtype == mx.complex64:
        raise NotImplementedError("MLX runtime does not implement complex triangular_solve")
    del conjugate_a  # No-op for real inputs.
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    if unit_diagonal:
        n = af.shape[-1]
        eye = mx.eye(n, dtype=mx.float32)
        af = mx.where(eye == 1.0, eye, af)
    if not left_side:
        # X @ op(A) = B  <=>  op(A)^T @ X^T = B^T
        af = af if transpose_a else mx.swapaxes(af, -1, -2)
        bf = mx.swapaxes(bf, -1, -2)
        upper = lower if not transpose_a else not lower
        xf = mx.linalg.solve_triangular(af, bf, upper=upper, stream=mx.cpu)
        return mx.swapaxes(xf, -1, -2).astype(b.dtype)
    if transpose_a:
        af = mx.swapaxes(af, -1, -2)
        upper = lower
    else:
        upper = not lower
    return mx.linalg.solve_triangular(af, bf, upper=upper, stream=mx.cpu).astype(b.dtype)


def _dynamic_update_slice(operand: Any, update: Any, *start_indices: Any) -> Any:
    starts = [
        max(0, min(int(s.item()) if isinstance(s, mx.array) else int(s), operand.shape[ax] - update.shape[ax]))
        for ax, s in enumerate(start_indices)
    ]
    slices = tuple(slice(st, st + sz) for st, sz in zip(starts, update.shape, strict=True))
    out = mx.array(operand)
    out[slices] = update
    return out


@functools.cache
def _searchsorted_kernel() -> Callable[..., Any]:
    from highpairformer.kernels.metal._shaders import SEARCHSORTED

    return mx.fast.metal_kernel(
        name="hpf_searchsorted",
        input_names=["a", "v"],
        output_names=["out"],
        source=SEARCHSORTED,
    )


def _searchsorted(a: Any, v: Any, *, side: str, dimension: int, batch_dims: int, out_dtype: Any) -> Any:
    a = mx.moveaxis(a, dimension, -1)
    *b_shape, n = a.shape
    q_shape = v.shape[batch_dims:]
    v = v.reshape(*v.shape[:batch_dims], *[1] * (len(b_shape) - batch_dims), *q_shape)
    out_shape = (*b_shape, *q_shape)
    batch, k = math.prod(b_shape), math.prod(q_shape)

    if n == 0 or k == 0 or batch == 0:
        return mx.zeros(out_shape, dtype=out_dtype)

    a2 = a.reshape(batch, n)
    v2 = mx.broadcast_to(v, out_shape).reshape(batch, k)

    if _mlx_on_gpu():
        grid, tg = _grid_2d(k, batch)
        out = _searchsorted_kernel()(
            inputs=[a2, v2],
            template=[("T", a.dtype), ("Right", side == "right")],
            grid=grid,
            threadgroup=tg,
            output_shapes=[(batch, k)],
            output_dtypes=[mx.int32],
        )[0]
        return out.reshape(out_shape).astype(out_dtype)

    # Pure-MLX O(log N) binary search fallback (CPU)
    lo = mx.zeros((batch, k), dtype=mx.int32)
    hi = mx.full((batch, k), n, dtype=mx.int32)
    for _ in range(n.bit_length()):
        mid = mx.right_shift(lo + hi, 1)
        mid_clamped = mx.minimum(mid, n - 1)
        vals = mx.take_along_axis(a2, mid_clamped, axis=-1)
        go_right = mx.logical_not(v2 < vals) if side == "right" else mx.logical_not(v2 <= vals)
        go_right = go_right & (lo < hi)
        lo = mx.where(go_right, mid + 1, lo)
        hi = mx.where(go_right, hi, mx.where(lo < hi, mid, hi))
    return lo.reshape(out_shape).astype(out_dtype)


def _nonzero(a: Any, fills: list[Any], *, size: int, axes: tuple[int, ...], out_dtype: Any) -> list[Any]:
    shape = [a.shape[axis] for axis in axes]
    n = math.prod(shape)
    batch_axes = [axis for axis in range(a.ndim) if axis not in axes]
    mask = a.transpose(*batch_axes, *axes).reshape(*(a.shape[axis] for axis in batch_axes), n) != 0
    index = mx.sort(mx.where(mask, mx.arange(n), n), axis=-1)[..., :size]
    index = mx.pad(index, [(0, 0)] * len(batch_axes) + [(0, size - index.shape[-1])], constant_values=n)
    coords = [index // math.prod(shape[k + 1 :]) % dim for k, dim in enumerate(shape)]
    fills = [fill[..., None] for fill in fills] or [0] * len(axes)
    return [mx.where(index < n, c, fill).astype(out_dtype) for c, fill in zip(coords, fills, strict=True)]


def _nextafter(x: Any, y: Any) -> Any:
    # IEEE 754 float32 nextafter in MLX
    xf = x.astype(mx.float32)
    yf = y.astype(mx.float32)
    xi = xf.view(mx.uint32)
    neg = mx.bitwise_and(xi, mx.array(0x80000000, dtype=mx.uint32)) != 0
    is_zero = xf == 0.0
    inc = mx.where(neg, xi - mx.array(1, dtype=mx.uint32), xi + mx.array(1, dtype=mx.uint32))
    dec = mx.where(neg, xi + mx.array(1, dtype=mx.uint32), xi - mx.array(1, dtype=mx.uint32))
    step_up = mx.where(is_zero, mx.array(1, dtype=mx.uint32), inc)
    step_dn = mx.where(is_zero, mx.array(0x80000001, dtype=mx.uint32), dec)
    res_i = mx.where(yf > xf, step_up, mx.where(yf < xf, step_dn, xi))
    return res_i.view(mx.float32).astype(x.dtype)


# ---------------------------------------------------------------------------
# Built-in fast overrides for common JAX named jit blocks


def _fast_silu(x: Any) -> Any:
    return x * mx.sigmoid(x)


def _fast_relu(x: Any) -> Any:
    return mx.maximum(x, mx.array(0, dtype=x.dtype))


def _fast_softplus(x: Any) -> Any:
    return mx.logaddexp(x, mx.array(0, dtype=x.dtype))


_BUILTIN_JIT_OVERRIDES: dict[str, Callable[..., Any]] = {
    "silu": _fast_silu,
    "relu": _fast_relu,
    "softplus": _fast_softplus,
}


# ---------------------------------------------------------------------------
# Core Jaxpr evaluator


def _unwrap_subjaxpr(eqn: Any) -> tuple[Jaxpr | None, Sequence[Any]]:
    sub = eqn.params.get("call_jaxpr") or eqn.params.get("jaxpr") or eqn.params.get("callee")
    if isinstance(sub, ClosedJaxpr):
        return sub.jaxpr, sub.consts
    return sub, ()


def _eval_eqn(
    eqn: Any,
    vals: list[Any],
    *,
    scan_depth: int,
    in_compile: bool = False,
    cache: _ExecCache | None = None,
    pending: list[dict[Any, Any]] | None = None,
) -> list[Any]:
    name = eqn.primitive.name
    p = eqn.params

    if (unary := _UNARY_OPS.get(name)) is not None:
        return [unary(vals[0])]
    if (binary := _BINARY_OPS.get(name)) is not None:
        return [binary(vals[0], vals[1])]
    if (reduce_op := _REDUCE_OPS.get(name)) is not None:
        return [reduce_op(vals[0], axis=p["axes"])]
    if (scatter_kind := _SCATTER_KINDS.get(name)) is not None:
        return [_scatter(vals[0], vals[1], vals[2], kind=scatter_kind, is_key=_is_key_var(eqn.invars[0]), **p)]

    if name == "cbrt":
        return [mx.sign(vals[0]) * mx.power(mx.abs(vals[0]), mx.array(1.0 / 3.0, dtype=vals[0].dtype))]
    if name == "round":
        rm = p.get("rounding_method", 0)
        if getattr(rm, "value", rm) != 0:
            return [mx.round(vals[0])]
        x = vals[0]
        a = mx.abs(x)
        f = mx.floor(a)
        mag = mx.where(
            mx.subtract(a, f) >= mx.array(0.5, dtype=x.dtype),
            mx.add(f, mx.array(1.0, dtype=x.dtype)),
            f,
        )
        zero = mx.array(0.0, dtype=x.dtype)
        is_neg = (x < zero) | ((x == zero) & (mx.reciprocal(x) < zero))
        return [mx.where(is_neg, -mag, mag)]
    if name in ("bessel_i0e", "bessel_i1e"):
        return [_scaled_bessel_i(vals[0], 0 if name == "bessel_i0e" else 1)]
    if name == "erfc":
        return [mx.array(1.0, dtype=vals[0].dtype) - mx.erf(vals[0])]
    if name == "one_minus_square":
        one = mx.array(1, dtype=vals[0].dtype)
        return [mx.multiply(mx.subtract(one, vals[0]), mx.add(one, vals[0]))]
    if name == "exp2":
        return [mx.exp(mx.multiply(vals[0], mx.array(math.log(2.0), dtype=vals[0].dtype)))]
    if name == "not":
        return [mx.logical_not(vals[0]) if vals[0].dtype == mx.bool_ else mx.bitwise_invert(vals[0])]
    if name in ("copy", "stop_gradient", "random_wrap", "random_unwrap"):
        return [vals[0]]
    if name == "optimization_barrier":
        return list(vals)

    if name == "div":
        if mx.issubdtype(vals[0].dtype, mx.signedinteger):
            # XLA integer division truncates toward zero (unlike floor_divide).
            q = mx.floor_divide(mx.abs(vals[0]), mx.abs(vals[1]))
            neg = (vals[0] < 0) != (vals[1] < 0)
            return [mx.where(neg, -q, q).astype(vals[0].dtype)]
        if mx.issubdtype(vals[0].dtype, mx.unsignedinteger):
            return [mx.floor_divide(vals[0], vals[1])]
        return [mx.divide(vals[0], vals[1])]
    if name == "integer_pow":
        y = p["y"]
        return [mx.square(vals[0]) if y == 2 else mx.power(vals[0], mx.array(y, dtype=vals[0].dtype))]
    if name == "and":
        return [mx.logical_and(vals[0], vals[1]) if vals[0].dtype == mx.bool_ else mx.bitwise_and(vals[0], vals[1])]
    if name == "or":
        return [mx.logical_or(vals[0], vals[1]) if vals[0].dtype == mx.bool_ else mx.bitwise_or(vals[0], vals[1])]
    if name == "xor":
        return [mx.not_equal(vals[0], vals[1]) if vals[0].dtype == mx.bool_ else mx.bitwise_xor(vals[0], vals[1])]
    if name == "shift_right_logical":
        udt = _SIGNED_TO_UNSIGNED.get(vals[0].dtype)
        if udt is not None:
            return [mx.right_shift(vals[0].view(udt), vals[1].astype(udt)).view(vals[0].dtype)]
        return [mx.right_shift(vals[0], vals[1])]
    if name == "nextafter":
        return [_nextafter(vals[0], vals[1])]
    if name == "fmuladd":
        return [vals[0] * vals[1] + vals[2]]
    if name == "clamp":
        return [mx.clip(vals[1], vals[0], vals[2])]
    if name == "polynomial":
        x = vals[0]
        coeffs = vals[1:]
        acc = mx.broadcast_to(coeffs[-1], x.shape) if coeffs[-1].ndim < x.ndim else coeffs[-1]
        for c in reversed(coeffs[:-1]):
            acc = acc * x + c
        return [acc]

    if name == "select_n":
        cond = vals[0]
        if _is_key_var(eqn.invars[1]) and cond.ndim > 0:
            cond = cond[..., None]
        if len(vals) == 3:
            return [mx.where(cond, vals[2], vals[1])]
        out = vals[1]
        for idx, branch in enumerate(vals[2:], start=1):
            out = mx.where(cond == idx, branch, out)
        return [out]

    if name == "convert_element_type":
        dt = _to_mx_dtype(p["new_dtype"])
        return [vals[0] if vals[0].dtype == dt else vals[0].astype(dt)]
    if name == "bitcast_convert_type":
        return [vals[0].view(_to_mx_dtype(p["new_dtype"]))]

    if name == "reshape":
        x = vals[0]
        is_key = _is_key_var(eqn.invars[0])
        dims = p.get("dimensions")
        if dims is not None:
            perm = (*dims, x.ndim - 1) if is_key else tuple(dims)
            if perm != tuple(range(x.ndim)):
                x = mx.transpose(x, perm)
        new_sizes = (*p["new_sizes"], 2) if is_key else p["new_sizes"]
        return [x.reshape(new_sizes)]
    if name == "transpose":
        perm = p["permutation"]
        if _is_key_var(eqn.invars[0]):
            perm = (*perm, vals[0].ndim - 1)
        return [mx.transpose(vals[0], perm)]
    if name == "broadcast_in_dim":
        return [_broadcast_in_dim(vals[0], is_key=_is_key_var(eqn.invars[0]), **p)]
    if name == "squeeze":
        return [mx.squeeze(vals[0], axis=p["dimensions"])]
    if name == "concatenate":
        return [mx.concatenate(vals, axis=p["dimension"])]
    if name == "stack":
        return [mx.stack(vals, axis=p["axis"])]
    if name == "unstack":
        x = vals[0]
        axis = p["axis"]
        return [mx.squeeze(part, axis=axis) for part in mx.split(x, x.shape[axis], axis=axis)]
    if name == "split":
        sizes = p["sizes"]
        axis = p["axis"]
        if len(set(sizes)) == 1 and sizes[0] > 0:
            return list(mx.split(vals[0], len(sizes), axis=axis))
        indices = []
        acc = 0
        for s in sizes[:-1]:
            acc += s
            indices.append(acc)
        return list(mx.split(vals[0], indices, axis=axis))
    if name == "slice":
        if _is_key_var(eqn.invars[0]):
            return [
                _slice(
                    vals[0],
                    start_indices=(*p["start_indices"], 0),
                    limit_indices=(*p["limit_indices"], 2),
                    strides=None if p.get("strides") is None else (*p["strides"], 1),
                )
            ]
        return [_slice(vals[0], **p)]
    if name == "dynamic_slice":
        return [_dynamic_slice(vals[0], *vals[1:], slice_sizes=p["slice_sizes"])]
    if name == "dynamic_update_slice":
        starts = (*vals[2:], 0) if _is_key_var(eqn.invars[0]) else vals[2:]
        return [_dynamic_update_slice(vals[0], vals[1], *starts)]
    if name == "pad":
        cfg = (*p["padding_config"], (0, 0, 0)) if _is_key_var(eqn.invars[0]) else p["padding_config"]
        return [_pad(vals[0], vals[1], padding_config=cfg)]
    if name == "tile":
        reps = (*p["reps"], 1) if _is_key_var(eqn.invars[0]) else p["reps"]
        return [mx.tile(vals[0], reps)]
    if name == "rev":
        x = vals[0]
        for ax in p["dimensions"]:
            sl = [slice(None)] * x.ndim
            sl[ax] = slice(None, None, -1)
            x = x[tuple(sl)]
        return [x]
    if name in ("empty", "empty2"):
        aval = eqn.outvars[0].aval
        if _is_key_var(eqn.outvars[0]):
            return [mx.zeros((*aval.shape, 2), dtype=mx.uint32)]
        return [mx.zeros(aval.shape, dtype=_to_mx_dtype(aval.dtype))]
    if name == "iota":
        dt = _to_mx_dtype(p["dtype"])
        dim = p["dimension"]
        shape = p["shape"]
        vec = mx.arange(shape[dim], dtype=dt)
        bshape = [1] * len(shape)
        bshape[dim] = shape[dim]
        return [mx.broadcast_to(vec.reshape(tuple(bshape)), shape)]

    if name == "cumsum":
        return [mx.cumsum(vals[0], axis=p["axis"], reverse=p.get("reverse", False))]
    if name == "cumprod":
        return [mx.cumprod(vals[0], axis=p["axis"], reverse=p.get("reverse", False))]
    if name == "argmax":
        return [mx.argmax(vals[0], axis=p["axes"][0]).astype(_to_mx_dtype(p["index_dtype"]))]
    if name == "argmin":
        return [mx.argmin(vals[0], axis=p["axes"][0]).astype(_to_mx_dtype(p["index_dtype"]))]
    if name == "sort":
        return _sort(vals, dimension=p["dimension"], num_keys=p.get("num_keys", 1))
    if name == "top_k":
        return _top_k(vals[0], k=p["k"])
    if name == "unvmap_any":
        return [vals[0] if vals[0].ndim == 0 else mx.any(vals[0])]
    if name == "unvmap_max":
        return [vals[0] if vals[0].ndim == 0 else mx.max(vals[0])]

    if name == "dot_general":
        return [_dot_general(vals[0], vals[1], **p)]
    if name == "svd":
        return _svd(vals[0], compute_uv=p.get("compute_uv", True), full_matrices=p.get("full_matrices", True))
    if name == "eigh":
        return _eigh(vals[0], lower=p.get("lower", True), subset_by_index=p.get("subset_by_index"))
    if name == "lu":
        return _lu(vals[0])
    if name == "lu_pivots_to_permutation":
        return [_lu_pivots_to_permutation(vals[0], p["permutation_size"])]
    if name == "triangular_solve":
        return [_triangular_solve(vals[0], vals[1], **p)]
    if name == "gather":
        return [_gather(vals[0], vals[1], is_key=_is_key_var(eqn.invars[0]), **p)]

    if name == "random_seed":
        seed = vals[0]
        if seed.dtype in (mx.int64, mx.uint64):
            u64 = seed.view(mx.uint64)
            hi = mx.right_shift(u64, mx.array(32, dtype=mx.uint64)).astype(mx.uint32)
            lo = u64.astype(mx.uint32)
        else:
            lo = seed.astype(mx.uint32)
            hi = mx.zeros_like(lo)
        return [mx.stack([hi, lo], axis=-1)]
    if name == "random_split":
        return [_prng_split(vals[0], p["shape"])]
    if name == "random_fold_in":
        return [_prng_fold_in(vals[0], vals[1])]
    if name == "random_bits":
        return [_prng_bits(vals[0], p["bit_width"], p["shape"])]

    if name in ("debug_callback", "io_callback", "pure_callback"):
        cb = p["callback"]
        if name == "pure_callback" or pending is None:
            mx_vals = [v for v in vals if isinstance(v, mx.array)]
            if mx_vals:
                mx.eval(*mx_vals)
            if name != "pure_callback" and not in_compile:
                mx.synchronize()
        res = cb(*(_mx_to_np(v) for v in vals))
        if not eqn.outvars or res is None:
            return []
        res_list = list(res) if isinstance(res, (list, tuple)) and len(res) == len(eqn.outvars) else [res]
        return [_to_mx(r) for r in res_list]

    if name == "call_hi_primitive":
        prim = p.get("_prim")
        kind = type(prim).__name__
        if kind in ("SearchSorted", "Nonzero"):
            out_dtype = _to_mx_dtype(eqn.outvars[0].aval.dtype)
            if kind == "Nonzero":
                return _nonzero(vals[0], vals[1:], size=prim.size, axes=prim.axes, out_dtype=out_dtype)
            return [
                _searchsorted(
                    *vals, side=prim.side, dimension=prim.dimension, batch_dims=prim.batch_dims, out_dtype=out_dtype
                )
            ]
        raise NotImplementedError(f"unsupported call_hi_primitive: {prim!r}")

    if name in _CUSTOM_DISPATCH_PRIMS:
        matched = _matches_custom(eqn)
        if matched is not None:
            from highpairformer.jax import _mlx_fusion

            if _mlx_fusion.is_fusion_name(matched):
                result = _mlx_fusion.run_fusion(matched, vals)
            elif matched.startswith(("hpf_mlx_triattn_bwd_", "hpf_mlx_biased_attn_bwd_")):
                result = _CUSTOM_HANDLERS[matched][2](*vals, db_shape=tuple(eqn.outvars[3].aval.shape))
            elif matched.startswith(("hpf_mlx_swiglu_bwd_", "hpf_mlx_trimul_bwd_", "hpf_mlx_win_attn_bwd_")):
                result = _CUSTOM_HANDLERS[matched][2](
                    *vals, out_shapes=tuple(tuple(v.aval.shape) for v in eqn.outvars)
                )
            elif (
                matched.startswith("hpf_mlx_triattn_")
                and not matched.endswith("_out_only")
                and len(eqn.outvars) == 1
                and f"{matched}_out_only" in _CUSTOM_HANDLERS
            ):
                result = _CUSTOM_HANDLERS[f"{matched}_out_only"][2](*vals)
            elif (
                len(eqn.outvars) == 1
                and matched.startswith(("hpf_mlx_trimul_fwd_", "hpf_mlx_biased_attn_fwd_", "hpf_mlx_win_attn_fwd_"))
                and (out_only_name := matched.replace("_fwd_", "_", 1)) in _CUSTOM_HANDLERS
            ):
                result = _CUSTOM_HANDLERS[out_only_name][2](*vals)
            else:
                result = _CUSTOM_HANDLERS[matched][2](*vals)
            if result is not None:
                res_list = list(result) if isinstance(result, tuple) else [result]
                return res_list[: len(eqn.outvars)]
        if name == "jit":
            jit_name = p.get("name", "")
            builtin = _BUILTIN_JIT_OVERRIDES.get(jit_name)
            if builtin is not None and len(vals) == 1 and len(eqn.outvars) == 1 and _is_primal_builtin(jit_name, eqn):
                return [builtin(vals[0])]
            sub = p["jaxpr"]
            return _eval_jaxpr(
                sub.jaxpr, sub.consts, vals, scan_depth=scan_depth, in_compile=in_compile, cache=cache, pending=pending
            )

    if name in _WRAPPER_PRIMS:
        inner, consts = _unwrap_subjaxpr(eqn)
        assert inner is not None
        return _eval_jaxpr(
            inner, consts, vals, scan_depth=scan_depth, in_compile=in_compile, cache=cache, pending=pending
        )

    if name == "while":
        nc, nb = p["cond_nconsts"], p["body_nconsts"]
        cond, body = p["cond_jaxpr"], p["body_jaxpr"]
        cond_args, body_args, carry = vals[:nc], vals[nc : nc + nb], vals[nc + nb :]
        while True:
            (pred,) = _eval_jaxpr(
                cond.jaxpr, cond.consts, [*cond_args, *carry], scan_depth=scan_depth, cache=cache, pending=pending
            )
            if not mx.any(pred).item():
                return carry
            updated = _eval_jaxpr(
                body.jaxpr, body.consts, [*body_args, *carry], scan_depth=scan_depth, cache=cache, pending=pending
            )
            if pred.ndim:
                updated = [
                    mx.where(pred.reshape(pred.shape + (1,) * (x.ndim - pred.ndim)), y, x)
                    for x, y in zip(carry, updated, strict=True)
                ]
            carry = updated
            if not in_compile:
                carry_arrays = [a for a in carry if isinstance(a, mx.array)]
                if carry_arrays:
                    mx.async_eval(*carry_arrays)

    if name == "scan":
        return _eval_scan(p, vals, scan_depth=scan_depth, in_compile=in_compile, cache=cache, pending=pending)

    if name == "platform_index":
        platforms = p["platforms"]
        if "cpu" in platforms:
            idx = platforms.index("cpu")
        elif "default" in platforms:
            idx = platforms.index("default")
        else:
            idx = len(platforms) - 1
        return [mx.array(idx, dtype=mx.int32)]

    if name == "cond":
        branches = p["branches"]
        idx = max(0, min(int(vals[0].item()), len(branches) - 1))
        branch = branches[idx]
        return _eval_jaxpr(
            branch.jaxpr,
            branch.consts,
            vals[1:],
            scan_depth=scan_depth,
            in_compile=in_compile,
            cache=cache,
            pending=pending,
        )

    raise NotImplementedError(f"MLX runtime does not implement JAX primitive {name!r} (params={list(p.keys())})")


# ---------------------------------------------------------------------------
# Jaxpr optimization passes (peephole fusion, scan weight-cast LICM)

_LAYOUT_OPS = frozenset(
    {"slice", "squeeze", "reshape", "transpose", "broadcast_in_dim", "split", "unstack", "copy"}
)


class _JaxprPlan:
    __slots__ = ("has_host_callback", "keep_vars", "overrides", "release_after", "skip")

    def __init__(
        self,
        skip: set[int],
        overrides: dict[int, tuple[str, list[Any], list[Var]]],
        *,
        has_host_callback: bool,
        release_after: dict[int, tuple[Var, ...]],
        keep_vars: frozenset[Var],
    ) -> None:
        self.skip = skip
        self.overrides = overrides
        self.has_host_callback = has_host_callback
        self.release_after = release_after
        self.keep_vars = keep_vars


class _ScanPlan:
    __slots__ = ("const_casts",)

    def __init__(self, const_casts: list[tuple[int, Any]]) -> None:
        self.const_casts = const_casts


class _ExecCache:
    """Per-stage cache for constants, compiled scan bodies, and Jaxpr optimization plans."""

    __slots__ = ("compiled_bodies", "constants", "jaxpr_plans", "scan_plans")

    def __init__(self) -> None:
        self.constants: dict[int, Any] = {}
        self.compiled_bodies: dict[int, Callable[..., Any]] = {}
        self.jaxpr_plans: dict[int, _JaxprPlan] = {}
        self.scan_plans: dict[tuple[int, int, int, int], _ScanPlan] = {}

    def constant(self, value: Any) -> Any:
        # The stage owns the Jaxpr and its literals for the lifetime of this cache.
        key = id(value)
        if key not in self.constants:
            self.constants[key] = _to_mx(value, cache=False)
        return self.constants[key]


def _unpack_scan_vars(params: dict[str, Any], seq: Sequence[Any]) -> tuple[list[Any], list[Any], list[Any]]:
    if "ft_in" in params:
        consts_t, carry_t, xs_t = params["ft_in"].update(seq).unpack()
        return list(consts_t), list(carry_t), list(xs_t)
    num_consts = params["num_consts"]
    num_carry = params["num_carry"]
    return list(seq[:num_consts]), list(seq[num_consts : num_consts + num_carry]), list(seq[num_consts + num_carry :])


def _subjaxpr_has_prim(jaxpr: Jaxpr, prim_name: str) -> bool:
    for e in jaxpr.eqns:
        n = e.primitive.name
        if n == prim_name:
            return True
        if n in _CUSTOM_DISPATCH_PRIMS or n in _WRAPPER_PRIMS:
            callee, _ = _unwrap_subjaxpr(e)
            if callee is not None and _subjaxpr_has_prim(callee, prim_name):
                return True
        elif n == "scan" and _subjaxpr_has_prim(e.params["jaxpr"].jaxpr, prim_name):
            return True
    return False


def _is_primal_builtin(jit_name: str, eqn: Any) -> bool:
    sub = eqn.params["jaxpr"].jaxpr
    if jit_name == "silu":
        return _subjaxpr_has_prim(sub, "logistic")
    if jit_name == "relu":
        return _subjaxpr_has_prim(sub, "max")
    if jit_name == "softplus":
        return _subjaxpr_has_prim(sub, "log1p") or _subjaxpr_has_prim(sub, "exp") or _subjaxpr_has_prim(sub, "log")
    return False


def _is_channel_vec(aval: Any, channels: int) -> bool:
    return (
        aval is not None
        and getattr(aval, "ndim", -1) >= 1
        and aval.size == channels
        and aval.shape[-1] == channels
    )


def _can_broadcast_to(src: tuple[int, ...], dst: tuple[int, ...]) -> bool:
    if len(src) > len(dst):
        return False
    return all(s == 1 or s == d for s, d in zip(src, dst[len(dst) - len(src) :], strict=True))


def _validate_biased_attn_avals(
    q_aval: Any, k_aval: Any, bias_aval: Any, mask_aval: Any | None, *, has_mask: bool
) -> tuple[tuple[int, ...], int, int, int] | None:
    if getattr(q_aval, "ndim", -1) < 4 or getattr(k_aval, "ndim", -1) != q_aval.ndim:
        return None
    lead = q_aval.shape[:-3]
    sq, h, d = q_aval.shape[-3:]
    sk = k_aval.shape[-3]
    if k_aval.shape[:-3] != lead or k_aval.shape[-2:] != (h, d) or not (0 < d <= 128) or sk <= 0:
        return None
    if not _can_broadcast_to(bias_aval.shape, (*lead, h, sq, sk)):
        return None
    if has_mask and (
        mask_aval is None
        or getattr(mask_aval, "ndim", -1) < 3
        or mask_aval.shape[-3:] != (1, 1, sk)
        or not _can_broadcast_to(mask_aval.shape, (*lead, 1, 1, sk))
    ):
        return None
    return lead, h, sq, sk


def _validate_triattn_avals(
    layout: str, q_aval: Any, k_aval: Any, bias_aval: Any, mask_aval: Any | None, *, has_mask: bool
) -> tuple[tuple[int, ...], int, int, int, int] | None:
    if layout not in ("BNHSD", "BNSHD"):
        return None
    if getattr(q_aval, "ndim", -1) < 5 or getattr(k_aval, "ndim", -1) != q_aval.ndim:
        return None
    lead = q_aval.shape[:-4]
    n = q_aval.shape[-4]
    seq_axis, head_axis = (-3, -2) if layout == "BNSHD" else (-2, -3)
    sq, h, d = q_aval.shape[seq_axis], q_aval.shape[head_axis], q_aval.shape[-1]
    sk = k_aval.shape[seq_axis]
    if (
        k_aval.shape[:-3] != (*lead, n)
        or k_aval.shape[head_axis] != h
        or k_aval.shape[-1] != d
        or not (0 < d <= 128)
        or sk <= 0
    ):
        return None
    if not _can_broadcast_to(bias_aval.shape, (*lead, 1, h, sq, sk)):
        return None
    if has_mask and (mask_aval is None or not _can_broadcast_to(mask_aval.shape, (*lead, n, 1, 1, sk))):
        return None
    return lead, n, h, sq, sk


def _matches_attention_custom(jname: str, eqn: Any, sub: Jaxpr) -> str | None:
    q_aval, k_aval, v_aval, bias_aval = (getattr(v, "aval", None) for v in eqn.invars[:4])
    out_aval = getattr(eqn.outvars[0], "aval", None)
    if (
        q_aval is None
        or k_aval is None
        or v_aval is None
        or bias_aval is None
        or out_aval != q_aval
        or q_aval.dtype not in (jnp.float16, jnp.bfloat16, jnp.float32)
        or k_aval.shape != v_aval.shape
    ):
        return None
    has_mask = len(eqn.invars) == 5
    mask_aval = getattr(eqn.invars[4], "aval", None) if has_mask else None
    if jname.startswith("hpf_mlx_biased_attn_"):
        dims = _validate_biased_attn_avals(q_aval, k_aval, bias_aval, mask_aval, has_mask=has_mask)
        if dims is None:
            return None
        lead, h, sq, _ = dims
        if len(eqn.outvars) == 2:
            lse_aval = getattr(eqn.outvars[1], "aval", None)
            if lse_aval is None or lse_aval.shape != (*lead, h, sq, 1) or lse_aval.dtype != jnp.float32:
                return None
    else:
        parts = jname.split("_")
        dims = _validate_triattn_avals(
            parts[4] if len(parts) > 4 else "", q_aval, k_aval, bias_aval, mask_aval, has_mask=has_mask
        )
        if dims is None:
            return None
        lead, n, h, sq, _ = dims
        if len(eqn.outvars) in (2, 3):
            stat_shape = (*lead, n, h, sq, 1)
            for stat_var in eqn.outvars[1:]:
                s_aval = getattr(stat_var, "aval", None)
                if s_aval is None or s_aval.shape != stat_shape or s_aval.dtype != jnp.float32:
                    return None
    return jname if _subjaxpr_has_prim(sub, "exp") else None


def _matches_attention_bwd_custom(jname: str, eqn: Any) -> str | None:
    q_aval, k_aval, v_aval, bias_aval = (getattr(v, "aval", None) for v in eqn.invars[:4])
    out_avals = tuple(getattr(v, "aval", None) for v in eqn.outvars)
    if (
        q_aval is None
        or k_aval is None
        or v_aval is None
        or bias_aval is None
        or len(out_avals) != 4
        or out_avals[:3] != (q_aval, k_aval, v_aval)
        or out_avals[3] is None
        or out_avals[3].dtype != bias_aval.dtype
        or not _can_broadcast_to(bias_aval.shape, out_avals[3].shape)
        or q_aval.dtype not in (jnp.float16, jnp.bfloat16, jnp.float32)
        or k_aval.shape != v_aval.shape
    ):
        return None
    db_out_aval = out_avals[3]
    out_in_aval = getattr(eqn.invars[4], "aval", None)
    lse_aval = getattr(eqn.invars[5], "aval", None)
    dout_aval = getattr(eqn.invars[6], "aval", None)
    if out_in_aval != q_aval or dout_aval != q_aval or lse_aval is None or lse_aval.dtype != jnp.float32:
        return None
    if jname.startswith("hpf_mlx_biased_attn_bwd_"):
        has_mask = len(eqn.invars) == 8
        mask_aval = getattr(eqn.invars[7], "aval", None) if has_mask else None
        dims = _validate_biased_attn_avals(q_aval, k_aval, bias_aval, mask_aval, has_mask=has_mask)
        if dims is None:
            return None
        lead, h, sq, sk = dims
        if lse_aval.shape != (*lead, h, sq, 1) or not _can_broadcast_to(db_out_aval.shape, (*lead, h, sq, sk)):
            return None
        return jname
    parts = jname.split("_")
    has_mask = len(eqn.invars) == 9
    mask_aval = getattr(eqn.invars[8], "aval", None) if has_mask else None
    dims = _validate_triattn_avals(
        parts[5] if len(parts) > 5 else "", q_aval, k_aval, bias_aval, mask_aval, has_mask=has_mask
    )
    if dims is None:
        return None
    lead, n, h, sq, sk = dims
    stat_shape = (*lead, n, h, sq, 1)
    dlse_aval = getattr(eqn.invars[7], "aval", None)
    if (
        lse_aval.shape != stat_shape
        or dlse_aval is None
        or not _can_broadcast_to(dlse_aval.shape, stat_shape)
        or dlse_aval.dtype != jnp.float32
        or not _can_broadcast_to(db_out_aval.shape, (*lead, 1, h, sq, sk))
    ):
        return None
    return jname


def _matches_swiglu_bwd_custom(jname: str, eqn: Any) -> str | None:
    has_update = len(eqn.invars) == 7
    x_aval = getattr(eqn.invars[0], "aval", None)
    u_aval = getattr(eqn.invars[1], "aval", None) if has_update else None
    nw_idx = 2 if has_update else 1
    nw_aval = getattr(eqn.invars[nw_idx], "aval", None)
    nb_aval = getattr(eqn.invars[nw_idx + 1], "aval", None)
    w12_aval = getattr(eqn.invars[-3], "aval", None)
    w3_aval = getattr(eqn.invars[-2], "aval", None)
    dout_aval = getattr(eqn.invars[-1], "aval", None)
    out_avals = tuple(getattr(v, "aval", None) for v in eqn.outvars)
    if (
        x_aval is None
        or nw_aval is None
        or nb_aval is None
        or w12_aval is None
        or w3_aval is None
        or dout_aval is None
        or any(a is None for a in out_avals)
    ):
        return None
    supported = (jnp.float16, jnp.bfloat16, jnp.float32)
    if (
        x_aval.ndim < 2
        or x_aval.dtype not in supported
        or dout_aval.shape != x_aval.shape
        or dout_aval.dtype not in supported
        or out_avals[0] != x_aval
    ):
        return None
    if has_update and (
        u_aval is None or u_aval.shape != x_aval.shape or u_aval.dtype not in supported or out_avals[1] != u_aval
    ):
        return None
    dnw_aval, dnb_aval, dw12_aval, dw3_aval = out_avals[-4:]
    assert dnw_aval is not None and dnb_aval is not None and dw12_aval is not None and dw3_aval is not None
    if dw3_aval.ndim < 2 or dw12_aval.ndim != dw3_aval.ndim:
        return None
    vlead = dw3_aval.shape[:-2]
    c, h = dw3_aval.shape[-2], dw3_aval.shape[-1]
    if not (0 < c <= 1024) or h <= 0 or x_aval.shape[-1] != c:
        return None
    if vlead and (x_aval.ndim < len(vlead) + 2 or x_aval.shape[: len(vlead)] != vlead):
        return None
    if (
        dw12_aval.shape != (*vlead, 2 * h, c)
        or dw12_aval.dtype != w12_aval.dtype
        or dw3_aval.dtype != w3_aval.dtype
        or w12_aval.shape not in ((2 * h, c), (*vlead, 2 * h, c))
        or w3_aval.shape not in ((c, h), (*vlead, c, h))
    ):
        return None
    nbatch = math.prod(vlead) if vlead else 1
    if not _valid_bwd_norm_avals(((nw_aval, dnw_aval), (nb_aval, dnb_aval)), c, nbatch):
        return None
    return jname


def _matches_trimul_bwd_custom(jname: str, eqn: Any) -> str | None:
    has_mask = len(eqn.invars) == 21
    in_avals = [getattr(v, "aval", None) for v in eqn.invars]
    out_avals = [getattr(v, "aval", None) for v in eqn.outvars]
    if any(a is None for a in in_avals) or any(a is None for a in out_avals):
        return None
    z_aval = in_avals[0]
    nw_in_a, nb_in_a, wp_in_a, wg_in_a, nw_out_a, nb_out_a, wp_out_a, wg_out_a = in_avals[1:9]
    out_a, xn_a, mean_in_a, rstd_in_a, packed_a, mixed_a, mn_a, mean_out_a, rstd_out_a, g_out_a = in_avals[9:19]
    dout_aval = in_avals[19]
    dz_a, dnw_in_a, dnb_in_a, dwp_in_a, dwg_in_a, dnw_out_a, dnb_out_a, dwp_out_a, dwg_out_a = out_avals
    assert z_aval is not None and dout_aval is not None and dz_a is not None
    assert wp_in_a is not None and wg_in_a is not None and wp_out_a is not None and wg_out_a is not None
    assert dwp_in_a is not None and dwg_in_a is not None and dwp_out_a is not None and dwg_out_a is not None
    assert out_a is not None and xn_a is not None and mean_in_a is not None and rstd_in_a is not None
    assert packed_a is not None and mixed_a is not None and mn_a is not None
    assert mean_out_a is not None and rstd_out_a is not None and g_out_a is not None
    supported = (jnp.float32, jnp.float16, jnp.bfloat16)
    if (
        z_aval.dtype not in supported
        or dout_aval.shape != z_aval.shape
        or dz_a.shape != z_aval.shape
        or dz_a.dtype != z_aval.dtype
        or dwp_out_a.ndim < 2
    ):
        return None
    vlead = dwp_out_a.shape[:-2]
    vlen = len(vlead)
    if z_aval.ndim != vlen + 3 or z_aval.shape[:vlen] != vlead:
        return None
    n, n2, c = z_aval.shape[-3:]
    if n != n2 or n <= 0 or not (0 < c <= 512):
        return None
    rows = n * n
    if (
        out_a.shape != z_aval.shape
        or xn_a.shape != (*vlead, rows, c)
        or mean_in_a.shape != (*vlead, rows)
        or rstd_in_a.shape != (*vlead, rows)
        or packed_a.shape != (*vlead, 2 * c, n, n)
        or mixed_a.shape != (*vlead, c, n, n)
        or mn_a.shape != (*vlead, rows, c)
        or mean_out_a.shape != (*vlead, rows)
        or rstd_out_a.shape != (*vlead, rows)
        or g_out_a.shape != (*vlead, rows, c)
    ):
        return None
    if has_mask:
        mask_a = in_avals[20]
        if mask_a is None or mask_a.shape not in ((n, n), (*vlead, n, n)):
            return None
    for w_a, dw_a, tail in (
        (wp_in_a, dwp_in_a, (2 * c, c)),
        (wg_in_a, dwg_in_a, (2 * c, c)),
        (wp_out_a, dwp_out_a, (c, c)),
        (wg_out_a, dwg_out_a, (c, c)),
    ):
        if dw_a.shape != (*vlead, *tail) or dw_a.dtype != w_a.dtype or w_a.shape not in (tail, (*vlead, *tail)):
            return None
    nbatch = math.prod(vlead) if vlead else 1
    if not _valid_bwd_norm_avals(
        ((nw_in_a, dnw_in_a), (nb_in_a, dnb_in_a), (nw_out_a, dnw_out_a), (nb_out_a, dnb_out_a)), c, nbatch
    ):
        return None
    return jname


def _unwrap_passthrough_custom_ad(eqn: Any) -> Any:
    if eqn.primitive.name not in _CUSTOM_AD_CALL_PRIMS or eqn.params.get("num_consts", 0) != 0:
        return eqn
    cj = eqn.params.get("call_jaxpr")
    if cj is None:
        return eqn
    sub = cj.jaxpr if isinstance(cj, ClosedJaxpr) else cj
    consts = cj.consts if isinstance(cj, ClosedJaxpr) else ()
    if consts or len(sub.eqns) != 1:
        return eqn
    inner = sub.eqns[0]
    if inner.primitive.name == "jit" and inner.invars == sub.invars and inner.outvars == sub.outvars:
        return inner
    return eqn


def _matches_custom(eqn: Any) -> str | None:
    eqn = _unwrap_passthrough_custom_ad(eqn)
    if eqn.primitive.name != "jit":
        return None
    jname = eqn.params.get("name", "")
    entry = _CUSTOM_HANDLERS.get(jname)
    if entry is None:
        from highpairformer.jax import _mlx_fusion

        return _mlx_fusion.match_fusion_eqn(eqn)
    nin, nout, _ = entry
    if len(eqn.invars) != nin:
        return None
    is_triattn_fwd = (
        jname.startswith("hpf_mlx_triattn_")
        and not jname.startswith("hpf_mlx_triattn_bwd_")
        and not jname.endswith("_out_only")
    )
    is_trimul_fwd = jname.startswith("hpf_mlx_trimul_fwd_")
    valid_nouts = (
        (1, 2, 3)
        if is_triattn_fwd
        else (1, nout)
        if is_trimul_fwd or jname.startswith(("hpf_mlx_biased_attn_fwd_", "hpf_mlx_win_attn_fwd_"))
        else (nout,)
    )
    if len(eqn.outvars) not in valid_nouts:
        return None
    # Guard against AD-transposed jit nodes that kept the primal function name:
    # linear transposes never contain the nonlinear forward primitive (logistic/exp).
    sub = eqn.params["jaxpr"].jaxpr
    if jname.startswith("hpf_mlx_trimul_bwd_"):
        return _matches_trimul_bwd_custom(jname, eqn)
    if jname.startswith("hpf_mlx_trimul_"):
        z_aval = getattr(eqn.invars[0], "aval", None)
        wp_aval = getattr(eqn.invars[7], "aval", None)
        if z_aval is None or wp_aval is None or getattr(z_aval, "ndim", -1) != 3 or getattr(wp_aval, "ndim", -1) != 2:
            return None
        c_in, c_out = z_aval.shape[-1], wp_aval.shape[-1]
        if is_trimul_fwd and len(eqn.outvars) == 10 and (
            z_aval.shape[0] != z_aval.shape[1] or c_in != c_out or not (0 < c_in <= 512)
        ):
            return None
        if not (
            _is_channel_vec(getattr(eqn.invars[1], "aval", None), c_in)
            and _is_channel_vec(getattr(eqn.invars[2], "aval", None), c_in)
            and _is_channel_vec(getattr(eqn.invars[5], "aval", None), c_out)
            and _is_channel_vec(getattr(eqn.invars[6], "aval", None), c_out)
        ):
            return None
        if len(eqn.invars) == 10:
            mask_aval = getattr(eqn.invars[9], "aval", None)
            if mask_aval is None or getattr(mask_aval, "shape", None) != z_aval.shape[:2]:
                return None
        return jname if _subjaxpr_has_prim(sub, "logistic") else None
    if jname.startswith("hpf_mlx_swiglu_bwd_"):
        return _matches_swiglu_bwd_custom(jname, eqn)
    if jname.startswith("hpf_mlx_swiglu_"):
        x_aval = getattr(eqn.invars[0], "aval", None)
        w12_aval = getattr(eqn.invars[-2], "aval", None)
        w3_aval = getattr(eqn.invars[-1], "aval", None)
        if (
            x_aval is None
            or getattr(x_aval, "ndim", -1) < 2
            or getattr(eqn.outvars[0], "aval", None) != x_aval
            or getattr(w12_aval, "ndim", -1) != 2
            or getattr(w3_aval, "ndim", -1) != 2
        ):
            return None
        nw_idx = 2 if len(eqn.invars) == 6 else 1
        if len(eqn.invars) == 6:
            u_aval = getattr(eqn.invars[1], "aval", None)
            if u_aval is None or u_aval.shape != x_aval.shape:
                return None
        c = x_aval.shape[-1]
        if not (
            _is_channel_vec(getattr(eqn.invars[nw_idx], "aval", None), c)
            and _is_channel_vec(getattr(eqn.invars[nw_idx + 1], "aval", None), c)
        ):
            return None
        return jname if _subjaxpr_has_prim(sub, "logistic") else None
    if jname.startswith("hpf_mlx_biased_attn_bwd_") or jname.startswith("hpf_mlx_triattn_bwd_"):
        return _matches_attention_bwd_custom(jname, eqn)
    if jname.startswith("hpf_mlx_biased_attn_") or jname.startswith("hpf_mlx_triattn_"):
        return _matches_attention_custom(jname, eqn, sub)
    if jname.startswith("hpf_mlx_win_attn_"):
        is_bwd = jname.startswith("hpf_mlx_win_attn_bwd_")
        is_fwd = jname.startswith("hpf_mlx_win_attn_fwd_")
        tail = (
            jname.removeprefix("hpf_mlx_win_attn_bwd_")
            .removeprefix("hpf_mlx_win_attn_fwd_")
            .removeprefix("hpf_mlx_win_attn_")
        )
        parts = tail.split("_")
        if len(parts) < 6:
            return None
        wq, wk = int(parts[0]), int(parts[1])
        has_mask, has_q_bias, has_gate = parts[2] == "1", parts[3] == "1", parts[4] == "1"
        n_prim = 4 + int(has_mask) + int(has_q_bias) + int(has_gate)
        q_aval, k_aval, v_aval, bias_aval, mask_aval, qb_aval, gate_aval = _unpack_win_attn_args(
            [getattr(v, "aval", None) for v in eqn.invars[:n_prim]],
            has_mask=has_mask,
            has_q_bias=has_q_bias,
            has_gate=has_gate,
        )
        if (
            q_aval is None
            or q_aval.dtype not in (jnp.float16, jnp.bfloat16, jnp.float32)
            or (has_mask and mask_aval is None)
            or (has_q_bias and qb_aval is None)
            or (has_gate and gate_aval is None)
            or not _valid_windowed_attn_shapes(
                q_aval, k_aval, v_aval, bias_aval, mask_aval, qb_aval, gate_aval, window_queries=wq, window_keys=wk
            )
        ):
            return None
        if is_bwd:
            out_in, lse_in, dout_in = (getattr(eqn.invars[n_prim + i], "aval", None) for i in range(3))
            out_avals = tuple(getattr(v, "aval", None) for v in eqn.outvars)
            if (
                out_in != q_aval
                or dout_in != q_aval
                or lse_in is None
                or lse_in.shape != q_aval.shape[:-1]
                or lse_in.dtype != jnp.float32
                or any(a is None for a in out_avals)
                or out_avals[:3] != (q_aval, k_aval, v_aval)
            ):
                return None
            db_a = out_avals[3]
            batch = q_aval.shape[:-3]
            nw, h_dim = q_aval.shape[-3] // wq, q_aval.shape[-2]
            if (
                db_a is None
                or bias_aval is None
                or db_a.dtype != bias_aval.dtype
                or not _can_broadcast_to(bias_aval.shape, db_a.shape)
                or not _can_broadcast_to(db_a.shape, (*batch, nw, h_dim, wq, wk))
            ):
                return None
            o_idx = 4
            if has_q_bias:
                dqb_a = out_avals[o_idx]
                o_idx += 1
                if (
                    dqb_a is None
                    or qb_aval is None
                    or dqb_a.dtype != qb_aval.dtype
                    or not _can_broadcast_to(qb_aval.shape, dqb_a.shape)
                    or not _can_broadcast_to(dqb_a.shape, (*batch, h_dim, 32))
                ):
                    return None
            if has_gate:
                dg_a = out_avals[o_idx]
                if (
                    dg_a is None
                    or gate_aval is None
                    or dg_a.dtype != gate_aval.dtype
                    or not _can_broadcast_to(gate_aval.shape, dg_a.shape)
                    or not _can_broadcast_to(dg_a.shape, q_aval.shape)
                ):
                    return None
            return jname
        out_aval = getattr(eqn.outvars[0], "aval", None)
        if out_aval != q_aval:
            return None
        if is_fwd and len(eqn.outvars) == 2:
            lse_out = getattr(eqn.outvars[1], "aval", None)
            if lse_out is None or lse_out.shape != q_aval.shape[:-1] or lse_out.dtype != jnp.float32:
                return None
        return jname if _subjaxpr_has_prim(sub, "exp") else None
    if jname.startswith("hpf_mlx_factored_swiglu_gather_"):
        odt_name = jname.removeprefix("hpf_mlx_factored_swiglu_gather_").split("_", 1)[0]
        a_aval, b_aval, c_aval, hq_aval, ca_aval, cb_aval, ids_aval = (getattr(v, "aval", None) for v in eqn.invars)
        out_aval = getattr(eqn.outvars[0], "aval", None)
        if (
            out_aval is None
            or hq_aval is None
            or not _valid_factored_swiglu_gather_shapes(a_aval, b_aval, c_aval, hq_aval, ca_aval, cb_aval, ids_aval)
            or out_aval.shape != (*hq_aval.shape[:-1], hq_aval.shape[-1] // 2)
            or jnp.dtype(out_aval.dtype).name != odt_name
        ):
            return None
        return jname if _subjaxpr_has_prim(sub, "logistic") else None
    if jname.startswith("hpf_mlx_weighted_rigid_align_"):
        src_aval, dst_aval, w_aval = (getattr(v, "aval", None) for v in eqn.invars)
        out_aval = getattr(eqn.outvars[0], "aval", None)
        if (
            src_aval is None
            or out_aval != src_aval
            or src_aval.dtype not in (jnp.float16, jnp.bfloat16, jnp.float32)
            or not _valid_weighted_rigid_align_shapes(src_aval, dst_aval, w_aval)
        ):
            return None
        return jname if (_subjaxpr_has_prim(sub, "eigh") or _subjaxpr_has_prim(sub, "scan")) else None
    if jname.startswith("hpf_mlx_token_atom_mean_"):
        from highpairformer.jax import _mlx_fusion

        if _mlx_fusion._is_ad_eqn(eqn):
            return None
        q_a, idx_a, msk_a = (getattr(v, "aval", None) for v in eqn.invars)
        out_a = getattr(eqn.outvars[0], "aval", None)
        if (
            q_a is None
            or idx_a is None
            or msk_a is None
            or out_a is None
            or q_a.ndim < 2
            or idx_a.ndim != 2
            or msk_a.shape != idx_a.shape
            or out_a.shape != (*q_a.shape[:-2], idx_a.shape[0], q_a.shape[-1])
            or out_a.dtype != q_a.dtype
        ):
            return None
        return jname
    if jname.startswith("hpf_mlx_opm_"):
        from highpairformer.jax import _mlx_fusion

        if _mlx_fusion._is_ad_eqn(eqn):
            return None
        parts = jname.removeprefix("hpf_mlx_opm_").split("_")
        if len(parts) < 6:
            return None
        has_w, has_b, has_add, has_sc = parts[0] == "1", parts[1] == "1", parts[3] == "1", parts[4] == "1"
        a_a, b_a, d_a = (getattr(v, "aval", None) for v in eqn.invars[:3])
        out_a = getattr(eqn.outvars[0], "aval", None)
        if (
            a_a is None
            or b_a is None
            or d_a is None
            or out_a is None
            or a_a.ndim != 3
            or b_a.ndim != 3
            or d_a.ndim != 2
            or a_a.shape[0] != b_a.shape[0]
            or d_a.shape != (a_a.shape[1], b_a.shape[1])
        ):
            return None
        it = iter(getattr(v, "aval", None) for v in eqn.invars[3:])
        pw_a = next(it) if has_w else None
        pb_a = next(it) if has_b else None
        ad_a = next(it) if has_add else None
        sc_a = next(it) if has_sc else None
        cd = a_a.shape[2] * b_a.shape[2]
        c_out = pw_a.shape[0] if (pw_a is not None and pw_a.ndim == 2) else cd
        if has_w and (pw_a is None or pw_a.ndim != 2 or pw_a.shape[1] != cd):
            return None
        if has_b and (pb_a is None or pb_a.shape != (c_out,)):
            return None
        if has_add and (ad_a is None or ad_a.shape != (a_a.shape[1], b_a.shape[1], c_out)):
            return None
        if has_sc and (sc_a is None or math.prod(sc_a.shape) != 1):
            return None
        want_dt = ad_a.dtype if ad_a is not None else a_a.dtype
        if out_a.shape != (a_a.shape[1], b_a.shape[1], c_out) or out_a.dtype != want_dt:
            return None
        return jname
    return jname


def _jaxpr_has_host_callback(jaxpr: Jaxpr) -> bool:
    """Return True if `jaxpr` or any nested callee emits a side-effecting host callback."""
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name in ("debug_callback", "io_callback"):
            return True
        if name in ("jit", "scan", *_WRAPPER_PRIMS):
            inner, _ = _unwrap_subjaxpr(eqn)
            if inner is not None and _jaxpr_has_host_callback(inner):
                return True
        elif name == "while":
            for key in ("cond_jaxpr", "body_jaxpr"):
                sub = eqn.params[key]
                inner = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
                if _jaxpr_has_host_callback(inner):
                    return True
        elif name == "cond":
            for branch in eqn.params["branches"]:
                inner = branch.jaxpr if isinstance(branch, ClosedJaxpr) else branch
                if _jaxpr_has_host_callback(inner):
                    return True
    return False


def _register_ln_handler(name: str, *, has_weight: bool, has_bias: bool, out_dtype_name: str, eps: float) -> None:
    out_dt = _to_mx_dtype(out_dtype_name)

    def handler(*args: Any) -> Any:
        x, *rest = args
        w = rest[0] if has_weight else None
        b = rest[int(has_weight)] if has_bias else None
        shape = x.shape
        c = shape[-1]
        rows = math.prod(shape[:-1])
        if rows == 0:
            return mx.zeros(shape, dtype=out_dt)
        if x.dtype in (mx.float16, mx.bfloat16) and out_dt in (x.dtype, mx.float32) and c % 32 == 0 and c <= 1024:
            from highpairformer.mlx._normalize import ln_half

            nw = mx.ones((c,), mx.float32) if w is None else w.reshape(-1).astype(mx.float32)
            nb = mx.zeros((c,), mx.float32) if b is None else b.reshape(-1).astype(mx.float32)
            return ln_half(x.reshape(rows, c), nw, nb, mx.array([eps], mx.float32), out_dtype=out_dt).reshape(shape)
        if x.dtype in (mx.float16, mx.bfloat16) and out_dt == x.dtype:
            w_dt = None if w is None else w.reshape(-1).astype(x.dtype)
            b_dt = None if b is None else b.reshape(-1).astype(x.dtype)
            return mx.fast.layer_norm(x, w_dt, b_dt, eps)
        w32 = None if w is None else w.reshape(-1).astype(mx.float32)
        b32 = None if b is None else b.reshape(-1).astype(mx.float32)
        return mx.fast.layer_norm(x.astype(mx.float32), w32, b32, eps).astype(out_dt)

    _register_custom(name, handler, nin=1 + int(has_weight) + int(has_bias), nout=1)


def _scalar_literal(atom: Any) -> float | None:
    if not isinstance(atom, Literal):
        return None
    arr = np.asarray(atom.val)
    if arr.ndim != 0 or not np.issubdtype(arr.dtype, np.floating):
        return None
    val = float(arr.item())
    return val if math.isfinite(val) else None


def _fuse_layer_norms(
    eqns: Sequence[Any],
    uses: dict[Var, list[tuple[int, int]]],
    outvar_set: set[Var],
    skip: set[int],
    overrides: dict[int, tuple[str, list[Any], list[Var]]],
) -> None:
    """Fuse unfused last-axis LayerNorm subgraphs into ``LN_HALF`` / ``mx.fast.layer_norm``."""
    defs: dict[Var, int] = {
        v: idx for idx, eqn in enumerate(eqns) for v in eqn.outvars if isinstance(v, Var)
    }

    def get_def(v: Any, expected_uses: int = 1) -> tuple[int, Any] | None:
        if not isinstance(v, Var) or v in outvar_set or len(uses.get(v, ())) != expected_uses:
            return None
        idx = defs.get(v)
        return None if idx is None else (idx, eqns[idx])

    def is_square(eqn: Any) -> bool:
        return eqn.primitive.name == "square" or (eqn.primitive.name == "integer_pow" and eqn.params.get("y") == 2)

    def single_use(v: Var) -> tuple[int, int, Any] | None:
        if v in outvar_set or len(uses.get(v, ())) != 1:
            return None
        u_idx, u_slot = uses[v][0]
        return u_idx, u_slot, eqns[u_idx]

    def unwrap_1d_param(atom: Any, ndim: int, channels: int) -> tuple[Var, list[int]] | None:
        if not isinstance(atom, Var):
            return None
        extra_skip: list[int] = []
        cur: Var = atom
        for _ in range(3):
            aval = getattr(cur, "aval", None)
            if aval is None:
                return None
            if aval.shape == (channels,):
                return cur, extra_skip
            d_idx = defs.get(cur)
            if d_idx is None:
                return None
            deqn = eqns[d_idx]
            src = deqn.invars[0] if deqn.invars else None
            if not isinstance(src, Var):
                return None
            pname = deqn.primitive.name
            ok = (
                (pname == "broadcast_in_dim" and tuple(deqn.params["broadcast_dimensions"]) == (ndim - 1,))
                or (pname == "convert_element_type" and jnp.issubdtype(src.aval.dtype, jnp.floating))
            )
            if not ok:
                return None
            if cur not in outvar_set and len(uses.get(cur, ())) == 1:
                extra_skip.append(d_idx)
            cur = src
        return None

    def is_mean_last_axis(var: Any, expected_in: Var, ndim: int, c: int, *, root_uses: int = 1) -> list[int] | None:
        """Check `mean(expected_in, axis=-1, keepdims=True)` in `div(bcast(sum))` or `bcast(div(sum))` form."""

        def unwrap_scale(v: Any, max_uses: int = 1) -> tuple[Any, int] | None:
            hit = get_def(v, max_uses)
            if hit is None:
                return None
            idx, eqn = hit
            if eqn.primitive.name == "div":
                scale = _scalar_literal(eqn.invars[1])
                if scale is not None and abs(scale - float(c)) <= 1e-6 * max(1.0, float(c)):
                    return eqn.invars[0], idx
            elif eqn.primitive.name == "mul":
                inv_c = 1.0 / float(c)
                for slot in (1, 0):
                    s = _scalar_literal(eqn.invars[slot])
                    if s is not None and abs(s - inv_c) <= 1e-5 * inv_c:
                        return eqn.invars[1 - slot], idx
            return None

        def unwrap_bcast(v: Any, max_uses: int = 1) -> tuple[Any, int] | None:
            hit = get_def(v, max_uses)
            if hit is None:
                return None
            idx, eqn = hit
            if eqn.primitive.name == "broadcast_in_dim" and tuple(eqn.params["broadcast_dimensions"]) == tuple(
                range(ndim - 1)
            ):
                return eqn.invars[0], idx
            return None

        for first, second in ((unwrap_scale, unwrap_bcast), (unwrap_bcast, unwrap_scale)):
            s1 = first(var, root_uses)
            if s1 is None:
                continue
            s2 = second(s1[0], 1)
            if s2 is None:
                continue
            red = get_def(s2[0])
            if red is None:
                return None
            red_idx, red_eqn = red
            if (
                red_eqn.primitive.name == "reduce_sum"
                and tuple(red_eqn.params["axes"]) == (ndim - 1,)
                and red_eqn.invars[0] is expected_in
            ):
                return [red_idx, s2[1], s1[1]]
            return None
        return None

    for rsqrt_idx, rsqrt_eqn in enumerate(eqns):
        if rsqrt_eqn.primitive.name != "rsqrt" or rsqrt_idx in skip or rsqrt_idx in overrides:
            continue
        mul_hit = single_use(rsqrt_eqn.outvars[0])
        add_hit = get_def(rsqrt_eqn.invars[0])
        if mul_hit is None or add_hit is None:
            continue

        add_eps_idx, add_eps_eqn = add_hit
        if add_eps_eqn.primitive.name != "add":
            continue
        eps_pair = next(
            (
                (add_eps_eqn.invars[1 - slot], val)
                for slot in (1, 0)
                if (val := _scalar_literal(add_eps_eqn.invars[slot])) is not None and val > 0.0
            ),
            None,
        )
        if eps_pair is None:
            continue
        var_var, eps_val = eps_pair

        mul_norm_idx, mul_norm_slot, mul_norm_eqn = mul_hit
        if mul_norm_eqn.primitive.name != "mul":
            continue
        centered_var = mul_norm_eqn.invars[1 - mul_norm_slot]
        if not isinstance(centered_var, Var) or centered_var in outvar_set:
            continue
        centered_uses = uses.get(centered_var, ())
        c_aval = getattr(centered_var, "aval", None)
        if c_aval is None or c_aval.ndim < 1 or c_aval.dtype != jnp.float32:
            continue
        ndim, channels = c_aval.ndim, int(c_aval.shape[-1])
        if channels <= 0:
            continue

        sub_idx = defs.get(centered_var)
        if sub_idx is None or eqns[sub_idx].primitive.name != "sub":
            continue
        x32_var, mean_var = eqns[sub_idx].invars
        if not isinstance(x32_var, Var):
            continue

        # Support both shared `centered = x - mean` (2 uses) and duplicated
        # `sub(x, mean)` (e.g. `var = mean((x - mean)**2); (x - mean) * rsqrt(...)`).
        extra_sub_idx: int | None = None
        if len(centered_uses) == 2:
            sq_candidates = [u_idx for u_idx, _ in centered_uses if u_idx != mul_norm_idx]
            if len(sq_candidates) != 1:
                continue
            sq_idx = sq_candidates[0]
        elif len(centered_uses) == 1:
            sq_idx = -1
            for u_idx, u_slot in uses.get(x32_var, ()):
                if u_idx == sub_idx or u_slot != 0:
                    continue
                cand_eqn = eqns[u_idx]
                if cand_eqn.primitive.name != "sub" or cand_eqn.invars[1] is not mean_var:
                    continue
                c2_hit = single_use(cand_eqn.outvars[0])
                if c2_hit is not None and is_square(c2_hit[2]):
                    extra_sub_idx = u_idx
                    sq_idx = c2_hit[0]
                    break
            if sq_idx < 0:
                continue
        else:
            continue

        mean_idxs = is_mean_last_axis(
            mean_var, x32_var, ndim, channels, root_uses=2 if extra_sub_idx is not None else 1
        )
        if mean_idxs is None:
            continue

        sq_eqn = eqns[sq_idx]
        if not is_square(sq_eqn):
            continue
        sq_var = sq_eqn.outvars[0]
        if sq_var in outvar_set or len(uses.get(sq_var, ())) != 1:
            continue
        var_mean_idxs = is_mean_last_axis(var_var, sq_var, ndim, channels)
        if var_mean_idxs is None:
            continue

        matched_idxs: list[int] = [*mean_idxs, sub_idx, sq_idx, *var_mean_idxs, add_eps_idx, rsqrt_idx, mul_norm_idx]
        if extra_sub_idx is not None:
            matched_idxs.append(extra_sub_idx)

        x_orig: Var = x32_var
        expected_x32_uses = 3 if extra_sub_idx is not None else 2
        if (
            x32_var not in outvar_set
            and len(uses.get(x32_var, ())) == expected_x32_uses
            and (cast_in_idx := defs.get(x32_var)) is not None
        ):
            cast_in_eqn = eqns[cast_in_idx]
            if (
                cast_in_eqn.primitive.name == "convert_element_type"
                and isinstance(cast_in_eqn.invars[0], Var)
                and cast_in_eqn.invars[0].aval.dtype in (jnp.float16, jnp.bfloat16, jnp.float32)
            ):
                x_orig = cast_in_eqn.invars[0]
                matched_idxs.append(cast_in_idx)

        cur_var = mul_norm_eqn.outvars[0]
        end_idx = mul_norm_idx
        w_var: Var | None = None
        b_var: Var | None = None

        for op_name, is_weight in (("mul", True), ("add", False)):
            hit = single_use(cur_var)
            if hit is not None and hit[2].primitive.name == op_name:
                u_idx, u_slot, u_eqn = hit
                res = unwrap_1d_param(u_eqn.invars[1 - u_slot], ndim, channels)
                if res is not None:
                    p_var, extra = res
                    if is_weight:
                        w_var = p_var
                    else:
                        b_var = p_var
                    matched_idxs.extend(extra)
                    matched_idxs.append(u_idx)
                    cur_var = u_eqn.outvars[0]
                    end_idx = u_idx

        out_dt = jnp.dtype(cur_var.aval.dtype)
        hit = single_use(cur_var)
        if hit is not None and hit[2].primitive.name == "convert_element_type":
            u_idx, _, u_eqn = hit
            cand_dt = jnp.dtype(u_eqn.params["new_dtype"])
            if cand_dt in (jnp.float16, jnp.bfloat16, jnp.float32):
                matched_idxs.append(u_idx)
                cur_var = u_eqn.outvars[0]
                end_idx = u_idx
                out_dt = cand_dt

        if any(i in skip or i in overrides for i in matched_idxs):
            continue

        handler_name = (
            f"hpf_mlx_ln_{int(w_var is not None)}_{int(b_var is not None)}_{out_dt.name}_{_encode_eps(eps_val)}"
        )
        if handler_name not in _CUSTOM_HANDLERS:
            _register_ln_handler(
                handler_name,
                has_weight=w_var is not None,
                has_bias=b_var is not None,
                out_dtype_name=out_dt.name,
                eps=eps_val,
            )

        in_atoms: list[Any] = [a for a in (x_orig, w_var, b_var) if a is not None]
        skip.update(i for i in matched_idxs if i != end_idx)
        overrides[end_idx] = (handler_name, in_atoms, [cur_var])


def _build_jaxpr_plan(jaxpr: Jaxpr) -> _JaxprPlan:
    eqns = jaxpr.eqns
    uses: dict[Var, list[tuple[int, int]]] = {}
    for idx, eqn in enumerate(eqns):
        for slot, atom in enumerate(eqn.invars):
            if isinstance(atom, Var):
                uses.setdefault(atom, []).append((idx, slot))
    outvar_set = {atom for atom in jaxpr.outvars if isinstance(atom, Var)}

    skip: set[int] = set()
    overrides: dict[int, tuple[str, list[Any], list[Var]]] = {}

    # Peephole residual fusion for triangle multiplication:
    #   (a) y = trimul(z, ...); z_out = add(z, y)       -> z_out = trimul_res(z, ...)
    #   (b) y = trimul(z, ...); z_out = swiglu(z, y, .) -> y = trimul_res(z, ...); z_out = swiglu(y, ...)
    for idx, eqn in enumerate(eqns):
        jname = _matches_custom(eqn)
        if (
            jname is None
            or not jname.startswith("hpf_mlx_trimul_")
            or jname.startswith("hpf_mlx_trimul_bwd_")
            or jname.endswith("_res")
            or len(eqn.outvars) != 1
        ):
            continue
        base_name = jname.replace("hpf_mlx_trimul_fwd_", "hpf_mlx_trimul_", 1)
        res_name = f"{base_name}_res"
        if res_name not in _CUSTOM_HANDLERS:
            continue
        z_var = eqn.invars[0]
        y_var = eqn.outvars[0]
        if y_var in outvar_set:
            continue
        y_uses = uses.get(y_var, ())
        if len(y_uses) != 1:
            continue
        c_idx, c_slot = y_uses[0]
        consumer = eqns[c_idx]
        cname = consumer.primitive.name
        if cname == "add":
            other = consumer.invars[1 - c_slot]
            if other is z_var:
                overrides[idx] = (res_name, list(eqn.invars), list(consumer.outvars))
                skip.add(c_idx)
        elif cname in _CUSTOM_DISPATCH_PRIMS:
            cjname = _matches_custom(consumer) or ""
            if (
                cjname.startswith("hpf_mlx_swiglu_")
                and not cjname.startswith("hpf_mlx_swiglu_bwd_")
                and c_slot == 1
                and consumer.invars[0] is z_var
            ):
                parts = cjname.split("_")
                if len(parts) >= 6 and parts[4] == "1":
                    z_dt = getattr(getattr(z_var, "aval", None), "dtype", None)
                    y_dt = getattr(getattr(y_var, "aval", None), "dtype", None)
                    no_upd_name = "_".join([*parts[:4], "0", *parts[5:]])
                    if z_dt is not None and z_dt == y_dt and no_upd_name in _CUSTOM_HANDLERS:
                        overrides[idx] = (res_name, list(eqn.invars), [y_var])
                        overrides[c_idx] = (
                            no_upd_name,
                            [y_var, *consumer.invars[2:]],
                            list(consumer.outvars),
                        )

    # Skip float32 lse/amax allocations when triangle_attention's statistics outputs are unused.
    for idx, eqn in enumerate(eqns):
        if idx in skip or idx in overrides:
            continue
        jname = _matches_custom(eqn)
        if jname is None or not jname.startswith("hpf_mlx_triattn_") or jname.endswith("_out_only"):
            continue
        out_only_name = f"{jname}_out_only"
        if out_only_name not in _CUSTOM_HANDLERS or len(eqn.outvars) != 3:
            continue
        q_aval = getattr(eqn.invars[0], "aval", None)
        k_aval = getattr(eqn.invars[1], "aval", None)
        if (
            q_aval is None
            or k_aval is None
            or math.prod(q_aval.shape) == 0
            or math.prod(k_aval.shape) == 0
            or q_aval.shape[-1] > 128
        ):
            continue
        lse_var, amax_var = eqn.outvars[1], eqn.outvars[2]
        if (
            lse_var not in outvar_set
            and amax_var not in outvar_set
            and not uses.get(lse_var)
            and not uses.get(amax_var)
        ):
            overrides[idx] = (out_only_name, list(eqn.invars), [eqn.outvars[0]])

    _fuse_layer_norms(eqns, uses, outvar_set, skip, overrides)

    # Precompute variable liveness over the effective (post-fusion) equations so dead
    # MLX buffers are freed immediately rather than pinned in `env` until Jaxpr exit.
    last_use: dict[Var, int] = {}
    for idx, eqn in enumerate(eqns):
        if idx in skip:
            continue
        ov = overrides.get(idx)
        atoms = ov[1] if ov is not None else eqn.invars
        for atom in atoms:
            if isinstance(atom, Var):
                last_use[atom] = idx
    release_lists: dict[int, list[Var]] = {}
    for var, idx in last_use.items():
        if var not in outvar_set:
            release_lists.setdefault(idx, []).append(var)
    release_after = {idx: tuple(vs) for idx, vs in release_lists.items()}
    keep_vars = frozenset(last_use.keys() | outvar_set)

    return _JaxprPlan(
        skip,
        overrides,
        has_host_callback=_jaxpr_has_host_callback(jaxpr),
        release_after=release_after,
        keep_vars=keep_vars,
    )


def _get_jaxpr_plan(jaxpr: Jaxpr, cache: _ExecCache | None) -> _JaxprPlan:
    if cache is None:
        return _build_jaxpr_plan(jaxpr)
    key = id(jaxpr)
    plan = cache.jaxpr_plans.get(key)
    if plan is None:
        plan = _build_jaxpr_plan(jaxpr)
        cache.jaxpr_plans[key] = plan
    return plan


def _infer_var_cast_target(jaxpr: Jaxpr, var: Var, depth: int = 0) -> Any | None:
    """If every downstream use of `var` only casts it to a single floating dtype, return that dtype."""
    if depth > 8:
        return None
    aval = getattr(var, "aval", None)
    if aval is None or not jnp.issubdtype(aval.dtype, jnp.floating):
        return None
    if var in jaxpr.outvars:
        return None

    target: Any | None = None
    found_use = False

    for eqn in jaxpr.eqns:
        for slot, atom in enumerate(eqn.invars):
            if atom is not var:
                continue
            found_use = True
            pname = eqn.primitive.name
            dt: Any | None = None
            if pname == "convert_element_type":
                cand = _to_mx_dtype(eqn.params["new_dtype"])
                if cand in (mx.float16, mx.bfloat16, mx.float32):
                    dt = cand
            elif pname in _LAYOUT_OPS or (
                pname == "concatenate"
                and all(getattr(getattr(v, "aval", None), "dtype", None) == aval.dtype for v in eqn.invars)
            ):
                for out_v in eqn.outvars:
                    sub_dt = _infer_var_cast_target(jaxpr, out_v, depth + 1)
                    if sub_dt is None:
                        return None
                    if dt is None:
                        dt = sub_dt
                    elif dt != sub_dt:
                        return None
            elif pname == "jit":
                matched = _matches_custom(eqn)
                jname = eqn.params.get("name", "")
                if matched is None and not (
                    jname in _BUILTIN_JIT_OVERRIDES and len(eqn.invars) == 1 and len(eqn.outvars) == 1
                ):
                    sub = eqn.params["jaxpr"].jaxpr
                    dt = _infer_var_cast_target(sub, sub.invars[slot], depth + 1)
            elif pname in _WRAPPER_PRIMS:
                inner, _ = _unwrap_subjaxpr(eqn)
                if inner is None or slot >= len(inner.invars):
                    return None
                dt = _infer_var_cast_target(inner, inner.invars[slot], depth + 1)
            elif pname == "scan":
                sub = eqn.params["jaxpr"]
                inner = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
                c_vars, ca_vars, _ = _unpack_scan_vars(eqn.params, inner.invars)
                n_c = len(c_vars)
                n_ca = len(ca_vars)
                if slot < n_c or slot >= n_c + n_ca:
                    dt = _infer_var_cast_target(inner, inner.invars[slot], depth + 1)
                else:
                    return None
            else:
                return None

            if dt is None:
                return None
            if target is None:
                target = dt
            elif target != dt:
                return None

    return target if found_use else None


def _get_scan_plan(
    jaxpr: Jaxpr, num_consts: int, num_carry: int, length: int, cache: _ExecCache | None
) -> _ScanPlan:
    key = (id(jaxpr), num_consts, num_carry, length)
    if cache is not None and key in cache.scan_plans:
        return cache.scan_plans[key]

    const_casts: list[tuple[int, Any]] = []
    if length >= 2:
        for idx in range(num_consts):
            dt = _infer_var_cast_target(jaxpr, jaxpr.invars[idx])
            if dt is not None:
                const_casts.append((idx, dt))

    plan = _ScanPlan(const_casts)
    if cache is not None:
        cache.scan_plans[key] = plan
    return plan


def _is_heavy_pair_custom(jname: str, eqn: Any) -> bool:
    if jname.startswith("hpf_mlx_trimul_"):
        return True
    if jname.startswith("hpf_mlx_triattn_"):
        # mx.compile cannot flush outputs mid-graph, so only those the eager path would flush keep a scan uncompiled:
        # the diffusion transformer's token attention is far smaller and must not keep its denoising loop uncompiled.
        return any(
            (aval := getattr(var, "aval", None)) is None
            or math.prod(aval.shape) * jnp.dtype(aval.dtype).itemsize >= _FLUSH_BYTES
            for var in eqn.outvars
        )
    if jname.startswith("hpf_mlx_swiglu_"):
        x_aval = getattr(eqn.invars[0], "aval", None)
        if x_aval is None:
            return False
        if x_aval.ndim >= 3:
            return True
        w3_idx = -2 if jname.startswith("hpf_mlx_swiglu_bwd_") else -1
        w3_aval = getattr(eqn.invars[w3_idx], "aval", None)
        if w3_aval is not None and w3_aval.ndim >= 2:
            rows = math.prod(x_aval.shape[:-1])
            hidden = int(w3_aval.shape[-1])
            return rows * hidden * jnp.dtype(x_aval.dtype).itemsize >= (128 << 20)
    if jname.startswith("hpf_mlx_opm_"):
        a_aval = getattr(eqn.invars[0], "aval", None)
        b_aval = getattr(eqn.invars[1], "aval", None)
        if a_aval is not None and b_aval is not None and a_aval.ndim >= 3 and b_aval.ndim >= 3:
            return (
                int(a_aval.shape[1]) * int(b_aval.shape[1]) * int(a_aval.shape[2]) * int(b_aval.shape[2]) * 4
                >= (128 << 20)
            )
    return False


def _compilable_scan_cost(jaxpr: Jaxpr) -> int | None:
    """Return total inner scan step count if `jaxpr` is safe for ``mx.compile``, else None."""
    cost = 0
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name in (
            "cond",
            "while",
            "dynamic_update_slice",
            "debug_callback",
            "io_callback",
            "pure_callback",
            "svd",
            "eigh",
            "lu",
            "triangular_solve",
        ):
            return None
        if name == "scan":
            sub = eqn.params["jaxpr"]
            inner = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
            inner_cost = _compilable_scan_cost(inner)
            if inner_cost is None:
                return None
            cost += eqn.params["length"] * max(1, inner_cost)
            if cost > 32:
                return None
        elif name == "jit":
            matched = _matches_custom(eqn)
            if matched is not None:
                if _is_heavy_pair_custom(matched, eqn):
                    return None
                continue
            inner_cost = _compilable_scan_cost(eqn.params["jaxpr"].jaxpr)
            if inner_cost is None:
                return None
            cost += inner_cost
        elif name in _WRAPPER_PRIMS:
            inner, _ = _unwrap_subjaxpr(eqn)
            if inner is None:
                return None
            inner_cost = _compilable_scan_cost(inner)
            if inner_cost is None:
                return None
            cost += inner_cost
    return cost


def _eval_scan(
    params: dict[str, Any],
    vals: list[Any],
    *,
    scan_depth: int,
    in_compile: bool = False,
    cache: _ExecCache | None = None,
    pending: list[dict[Any, Any]] | None = None,
) -> list[Any]:
    sub = params["jaxpr"]
    consts_sub = sub.consts if isinstance(sub, ClosedJaxpr) else ()
    jaxpr = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
    length = params["length"]
    reverse = params.get("reverse", False)

    consts, carry, xs = _unpack_scan_vars(params, vals)
    num_consts = len(consts)
    num_carry = len(carry)

    scan_plan = _get_scan_plan(jaxpr, num_consts, num_carry, length, cache)

    # Hoist loop-invariant constant casts out of the scan loop (LICM).
    # Intentionally do NOT hoist per-step `xs` casts: each slice `xs[i]` is used once,
    # so casting the full stacked tensor upfront would duplicate all layers in memory.
    for idx, dt in scan_plan.const_casts:
        if consts[idx].dtype != dt:
            consts[idx] = consts[idx].astype(dt)

    if in_compile:

        def step_fn(*step_args: Any) -> tuple[Any, ...]:
            return tuple(
                _eval_jaxpr(jaxpr, consts_sub, list(step_args), scan_depth=scan_depth + 1, in_compile=True, cache=cache)
            )
    else:
        body_key = id(jaxpr)
        cached = cache.compiled_bodies.get(body_key) if cache is not None else None
        if cached is not None:
            step_fn = cached
        elif _compilable_scan_cost(jaxpr) is not None:

            def compiled_step(*step_args: Any) -> tuple[Any, ...]:
                return tuple(
                    _eval_jaxpr(
                        jaxpr, consts_sub, list(step_args), scan_depth=scan_depth + 1, in_compile=True, cache=cache
                    )
                )

            step_fn = mx.compile(compiled_step)
            if cache is not None:
                cache.compiled_bodies[body_key] = step_fn
        else:

            def step_fn(*step_args: Any) -> tuple[Any, ...]:
                return tuple(
                    _eval_jaxpr(
                        jaxpr,
                        consts_sub,
                        list(step_args),
                        scan_depth=scan_depth + 1,
                        in_compile=False,
                        cache=cache,
                        pending=pending,
                    )
                )

    indices = range(length - 1, -1, -1) if reverse else range(length)
    ys_lists: list[list[Any]] | None = None

    # Async-pipeline GPU command buffers on long scans, large carries (regardless of nesting depth),
    # or whenever host callbacks are present to bound peak memory and saturate Metal.
    carry_bytes = sum(a.nbytes for a in carry if isinstance(a, mx.array))
    if in_compile:
        eval_stride = 0
    elif carry_bytes >= (16 << 20) or _get_jaxpr_plan(jaxpr, cache).has_host_callback:
        eval_stride = 1
    elif scan_depth == 0 and length >= 4:
        # Small top-level carries (e.g. tiny proteins over long diffusion scans) are launch-bound
        # rather than memory-bound, so batching 4 steps per async commit avoids command-buffer overhead.
        eval_stride = 4 if (length >= 32 and carry_bytes < (128 << 10)) else 1
    elif length >= 16:
        eval_stride = 4
    else:
        eval_stride = 0

    for step_idx, i in enumerate(indices):
        x_i = [x[i] for x in xs]
        res = step_fn(*consts, *carry, *x_i)
        carry = list(res[:num_carry])
        y_i = res[num_carry:]
        if y_i:
            if ys_lists is None:
                ys_lists = [[] for _ in range(len(y_i))]
            for slot, item in zip(ys_lists, y_i, strict=True):
                slot.append(item)
        if eval_stride and (step_idx + 1) % eval_stride == 0 and step_idx + 1 < length:
            if carry_bytes >= (16 << 20):
                mx.eval(*carry, *(y_i or ()))
            else:
                mx.async_eval(*carry, *(y_i or ()))

    if ys_lists is None:
        ys_out: list[Any] = []
    else:
        ys_out = [mx.stack(list(reversed(slot)) if reverse else slot, axis=0) for slot in ys_lists]
    return carry + ys_out


def _eval_jaxpr(
    jaxpr: Jaxpr,
    consts: Sequence[Any],
    args: list[Any],
    *,
    scan_depth: int = 0,
    in_compile: bool = False,
    cache: _ExecCache | None = None,
    pending: list[dict[Any, Any]] | None = None,
) -> list[Any]:
    plan = _get_jaxpr_plan(jaxpr, cache)
    keep_vars = plan.keep_vars
    release_after = plan.release_after
    env: dict[Var, Any] = {}
    constant = _to_mx if cache is None else cache.constant
    for var, val in zip(jaxpr.constvars, consts, strict=True):
        if var in keep_vars:
            env[var] = constant(val)
    for var, val in zip(jaxpr.invars, args, strict=True):
        if var in keep_vars:
            env[var] = val

    def read(atom: Any) -> Any:
        if isinstance(atom, Literal):
            return constant(atom.val)
        return env[atom]

    active_pending: list[dict[Any, Any]] | None = None
    local_frontier: dict[Any, Any] | None = None
    if plan.has_host_callback and not in_compile:
        local_frontier = {
            var: val
            for var, val in zip(jaxpr.invars, args, strict=True)
            if var in keep_vars and isinstance(val, mx.array)
        }
        active_pending = [*pending, local_frontier] if pending is not None else [local_frontier]
    elif pending is not None:
        active_pending = pending

    for idx, eqn in enumerate(jaxpr.eqns):
        if idx in plan.skip:
            continue
        override = plan.overrides.get(idx)
        heavy_custom = False
        if override is not None:
            handler_name, in_atoms, out_vars = override
            in_vals = [read(atom) for atom in in_atoms]
            result = _CUSTOM_HANDLERS[handler_name][2](*in_vals)
            if result is None:
                in_atoms = eqn.invars
                out_vars = eqn.outvars
                in_vals = [read(atom) for atom in in_atoms]
                out_vals = _eval_eqn(
                    eqn, in_vals, scan_depth=scan_depth, in_compile=in_compile, cache=cache, pending=active_pending
                )
            else:
                out_vals = list(result) if isinstance(result, tuple) else [result]
                heavy_custom = handler_name.startswith(_HEAVY_CUSTOM_PREFIXES)
        else:
            in_atoms = eqn.invars
            out_vars = eqn.outvars
            in_vals = [read(atom) for atom in in_atoms]
            if active_pending is not None and eqn.primitive.name in ("debug_callback", "io_callback"):
                to_eval = [v for scope in active_pending for v in scope.values() if isinstance(v, mx.array)]
                to_eval.extend(v for v in in_vals if isinstance(v, mx.array))
                if to_eval:
                    mx.eval(*to_eval)
                mx.synchronize()
                for scope in active_pending:
                    scope.clear()
            out_vals = _eval_eqn(
                eqn, in_vals, scan_depth=scan_depth, in_compile=in_compile, cache=cache, pending=active_pending
            )
            if eqn.primitive.name == "jit" and eqn.params.get("name", "").startswith(_HEAVY_CUSTOM_PREFIXES):
                heavy_custom = _matches_custom(eqn) is not None
        if idx in release_after:
            for dead in release_after[idx]:
                env.pop(dead, None)
        if heavy_custom and not in_compile:
            large_outs = [v for v in out_vals if isinstance(v, mx.array) and v.nbytes >= _FLUSH_BYTES]
            if large_outs:
                mx.eval(*large_outs)
        if local_frontier is not None and any(isinstance(v, mx.array) for v in out_vals):
            for atom in in_atoms:
                if isinstance(atom, Var):
                    local_frontier.pop(atom, None)
            for var, val in zip(out_vars, out_vals, strict=True):
                if var in keep_vars and isinstance(val, mx.array):
                    local_frontier[var] = val
        for var, val in zip(out_vars, out_vals, strict=True):
            if var in keep_vars:
                env[var] = val

    return [read(atom) for atom in jaxpr.outvars]


# ---------------------------------------------------------------------------
# Stage compilation entry point


class MlxStageExecutable:
    """A traced JAX stage compiled for Apple Silicon GPU execution via MLX."""

    def __init__(
        self,
        closed_jaxpr: ClosedJaxpr,
        out_tree: Any,
        out_avals: tuple[Any, ...],
        out_info: Any,
    ) -> None:
        self._closed = closed_jaxpr
        self._out_tree = out_tree
        self._out_avals = out_avals
        self.out_info = out_info
        self._cache = _ExecCache()
        for value in closed_jaxpr.consts:
            self._cache.constant(value)

    def _run(self, args: tuple[Any, ...]) -> list[Any]:
        mx_args = []
        for leaf, invar in zip(jax.tree.leaves(args), self._closed.jaxpr.invars, strict=True):
            arr = _to_mx(leaf, cache=True)
            aval_dtype = getattr(invar.aval, "dtype", None)
            if aval_dtype is not None and not jax.dtypes.issubdtype(aval_dtype, jax.dtypes.prng_key):
                want = _to_mx_dtype(aval_dtype)
                if arr.dtype != want:
                    f64 = getattr(mx, "float64", None)
                    if f64 is not None and arr.dtype == f64:
                        with mx.stream(mx.cpu):
                            arr = arr.astype(want)
                    else:
                        arr = arr.astype(want)
            mx_args.append(arr)
        mx_outs = _eval_jaxpr(self._closed.jaxpr, self._closed.consts, mx_args, scan_depth=0, cache=self._cache)
        if mx_outs:
            mx.eval(*mx_outs)
        return mx_outs

    def __call__(self, *args: Any) -> Any:
        outs = [_to_jax(arr, aval) for arr, aval in zip(self._run(args), self._out_avals, strict=True)]
        return jax.tree.unflatten(self._out_tree, outs)

    def call_stage_arrays(self, *args: Any) -> Any:
        """Run the stage, leaving each output as an ``mx.array`` unless its JAX dtype has no MLX equivalent."""
        outs = [
            arr if is_array(arr) and aval.dtype == _MX_TO_NP.get(arr.dtype) else _to_jax(arr, aval)
            for arr, aval in zip(self._run(args), self._out_avals, strict=True)
        ]
        return jax.tree.unflatten(self._out_tree, outs)


def compile_stage(fn: Callable[..., Any], stage_args: tuple[Any, ...]) -> MlxStageExecutable:
    """Trace `fn(*stage_args)` to a Jaxpr and wrap it as an :class:`MlxStageExecutable`."""
    if mx is None:
        raise RuntimeError("compile_stage requires MLX (Apple Silicon)")
    in_leaves, in_tree = jax.tree.flatten(stage_args)
    avals = [to_jax_aval(leaf) for leaf in in_leaves]

    def flat_fn(*flat_args: Any) -> Any:
        return fn(*jax.tree.unflatten(in_tree, flat_args))

    with tracing():
        closed, out_struct = jax.make_jaxpr(flat_fn, return_shape=True)(*avals)
    out_avals, out_tree = jax.tree.flatten(out_struct)
    return MlxStageExecutable(closed, out_tree, tuple(out_avals), out_struct)
