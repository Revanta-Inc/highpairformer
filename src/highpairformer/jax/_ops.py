"""Drop-in ``cuequivariance_jax``-compatible triangle and SwiGLU ops for JAX.

When traced inside :func:`highpairformer.jax.jit`, ``filter_jit``, or
``compile_stage`` on Apple Silicon, compatible shapes automatically lower to
fused Metal kernels in :mod:`highpairformer.mlx`. Outside the MLX runtime
(CPU, autodiff backward passes, or explicit ``fallback=True``), they execute
with exact pure-JAX semantics matching ``cuequivariance_jax``.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from highpairformer._precision import Precision
from highpairformer.jax import _runtime

__all__ = [
    "Precision",
    "biased_attention",
    "factored_swiglu_gather",
    "gpu_capabilities",
    "supports_swiglu",
    "supports_triangle_attention",
    "supports_trimul",
    "swiglu_transition",
    "triangle_attention",
    "triangle_multiplicative_update",
    "weighted_rigid_align",
    "windowed_biased_attention",
]

_TRUNCNORM_STD = 0.87962566


def _lecun_normal(shape: tuple[int, int], key: jax.Array | None, dtype: jnp.dtype) -> jax.Array:
    if key is None:
        raise ValueError("Random key is required for weight initialization")
    std = math.sqrt(1.0 / max(1, shape[1]))
    return jax.random.truncated_normal(key, -2.0, 2.0, shape, dtype=dtype) * (std / _TRUNCNORM_STD)


def _layer_norm(x: jax.Array, w: jax.Array, b: jax.Array, eps: float) -> jax.Array:
    xf = x.astype(jnp.float32)
    mean = xf.mean(axis=-1, keepdims=True)
    var = jnp.mean(jnp.square(xf - mean), axis=-1, keepdims=True)
    out = (xf - mean) * jax.lax.rsqrt(var + eps) * w.astype(jnp.float32) + b.astype(jnp.float32)
    return out.astype(x.dtype)


def _linear(x: jax.Array, w: jax.Array, b: jax.Array | None, precision: Any) -> jax.Array:
    y = jnp.einsum("...i,oi->...o", x, w.astype(x.dtype), precision=precision, preferred_element_type=jnp.float32)
    return y if b is None else y + b.astype(jnp.float32)


_MLX_FLOAT_DTYPES = (jnp.float16, jnp.bfloat16, jnp.float32)


def _mlx_supports_trimul(
    x: jax.Array, c_h: int, *, c_out: int | None = None, has_bias: bool = False, fast_variance: bool = False
) -> bool:
    c_z = int(x.shape[-1])
    return (
        not has_bias
        and not fast_variance
        and x.ndim == 3
        and x.shape[0] == x.shape[1]
        and c_z == c_h
        and (c_out is None or c_out == c_z)
        and c_z % 64 == 0
        and c_z <= 512
        and jnp.dtype(x.dtype) in _MLX_FLOAT_DTYPES
    )


def _mlx_supports_triattn(
    dtype: Any, head_dim: int, *, ndim: int = 3, square: bool = True, masked: bool = False, inf: float = 1e9
) -> bool:
    return (
        ndim == 3
        and square
        and (not masked or inf == 1e9)
        and 0 < head_dim <= 128
        and jnp.dtype(dtype) in _MLX_FLOAT_DTYPES
    )


def supports_trimul(
    x: jax.Array,
    *,
    c_hidden: int | None = None,
    has_bias: bool = False,
    fast_variance: bool = False,
) -> bool:
    """Whether the active highpairformer backend has a fused triangle-multiplication kernel for ``x``."""
    c_z = int(x.shape[-1])
    c_h = c_z if c_hidden is None else int(c_hidden)
    backend = _runtime.active_kernel_backend()
    if backend is not None:
        fn = getattr(backend, "supports_trimul", None)
        if callable(fn):
            return bool(fn(x, c_hidden=c_h, has_bias=has_bias, fast_variance=fast_variance))
        return c_z == c_h and c_z % 32 == 0
    if _runtime._mlx_backend() is not None:
        return _mlx_supports_trimul(x, c_h, has_bias=has_bias, fast_variance=fast_variance)
    return False


def supports_triangle_attention(
    dtype: Any,
    head_dim: int,
    *,
    ndim: int = 3,
    square: bool = True,
    masked: bool = False,
    inf: float = 1e9,
) -> bool:
    """Whether the active highpairformer backend has a fused triangle-attention kernel for this call."""
    backend = _runtime.active_kernel_backend()
    if backend is not None:
        if masked and inf != 1e9:
            return False
        fn = getattr(backend, "supports_triangle_attention", None)
        return True if fn is None else bool(fn(dtype, head_dim))
    if _runtime._mlx_backend() is not None:
        return _mlx_supports_triattn(dtype, head_dim, ndim=ndim, square=square, masked=masked, inf=inf)
    return False


def supports_swiglu(dtype: Any, channels: int, w12: jax.Array, w3: jax.Array) -> bool:
    """Whether the active highpairformer backend has a fused SwiGLU transition kernel for this call."""
    backend = _runtime.active_kernel_backend()
    if backend is not None:
        if jax.config.jax_default_matmul_precision is not None:
            return False
        fn = getattr(backend, "supports_swiglu", None)
        if callable(fn):
            return bool(fn(dtype, channels, w12, w3))
        fn = getattr(backend, "swiglu_bf16_supported", None)
        if fn is None:
            return False
        return bool(fn(channels, w12, w3, matmul_dtype=dtype))
    if _runtime._mlx_backend() is not None:
        from highpairformer.jax import _mlx

        return _mlx.supports_swiglu(dtype, channels, w12, w3)
    return False


def _trimul_reference(
    x: jax.Array,
    mask: jax.Array | None,
    nw_in: jax.Array,
    nb_in: jax.Array,
    wp_in: jax.Array,
    wg_in: jax.Array,
    nw_out: jax.Array,
    nb_out: jax.Array,
    wp_out: jax.Array,
    wg_out: jax.Array,
    *,
    p_in_bias: jax.Array | None = None,
    g_in_bias: jax.Array | None = None,
    p_out_bias: jax.Array | None = None,
    g_out_bias: jax.Array | None = None,
    direction: str,
    eps: float,
    precision: Precision,
) -> jax.Array:
    prec = Precision(precision).to_jax()
    x_in = _layer_norm(x, nw_in, nb_in, eps)
    ab = jax.nn.sigmoid(_linear(x_in, wg_in, g_in_bias, prec)) * _linear(x_in, wp_in, p_in_bias, prec)
    if mask is not None:
        ab = ab * mask[..., None].astype(jnp.float32)
    ab = ab.astype(x.dtype)
    d_hid = int(wp_in.shape[0]) // 2
    a, b = ab[..., :d_hid], ab[..., d_hid:]
    spec = "...ikd,...jkd->...ijd" if direction == "outgoing" else "...kid,...kjd->...ijd"
    y = jnp.einsum(spec, a, b, precision=prec, preferred_element_type=jnp.float32)
    y = _layer_norm(y, nw_out, nb_out, eps)
    gate = jax.nn.sigmoid(_linear(x_in, wg_out, g_out_bias, prec))
    return (gate * _linear(y, wp_out, p_out_bias, prec)).astype(x.dtype)


def triangle_multiplicative_update(
    x: jax.Array,
    direction: str = "outgoing",
    key: jax.Array | None = None,
    mask: jax.Array | None = None,
    norm_in_weight: jax.Array | None = None,
    norm_in_bias: jax.Array | None = None,
    p_in_weight: jax.Array | None = None,
    p_in_bias: jax.Array | None = None,
    g_in_weight: jax.Array | None = None,
    g_in_bias: jax.Array | None = None,
    norm_out_weight: jax.Array | None = None,
    norm_out_bias: jax.Array | None = None,
    p_out_weight: jax.Array | None = None,
    p_out_bias: jax.Array | None = None,
    g_out_weight: jax.Array | None = None,
    g_out_bias: jax.Array | None = None,
    eps: float = 1e-5,
    precision: Precision = Precision.DEFAULT,
    fallback: bool | None = None,
) -> jax.Array:
    """Drop-in ``cuequivariance_jax.triangle_multiplicative_update``."""
    if direction not in ("outgoing", "incoming"):
        raise ValueError("direction must be either 'outgoing' or 'incoming'")
    n, n_other, d_in = x.shape[-3:]
    if n != n_other or not n or not d_in:
        raise ValueError(f"x must be nonempty [..., N, N, D], got {x.shape}")
    batch_dims = tuple(x.shape[:-3])
    if mask is not None:
        if mask.shape[-2:] != (n, n):
            raise ValueError(f"mask must be [..., {n}, {n}], got {mask.shape}")
        batch_dims = jnp.broadcast_shapes(batch_dims, mask.shape[:-2])
        x = jnp.broadcast_to(x, (*batch_dims, n, n, d_in))
        mask = jnp.broadcast_to(mask, (*batch_dims, n, n))
    d_out = next((int(w.shape[0]) for w in (p_out_weight, g_out_weight) if w is not None), d_in)
    d_hid = next(
        (
            int(w.shape[0]) // div
            for w, div in ((p_in_weight, 2), (g_in_weight, 2), (norm_out_weight, 1))
            if w is not None
        ),
        d_in,
    )
    precision = Precision(int(precision))
    if fallback is not True and not _runtime.is_mlx_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None and hasattr(backend, "triangle_multiplicative_update"):
            return backend.triangle_multiplicative_update(
                x,
                direction=direction,
                key=key,
                mask=mask,
                norm_in_weight=norm_in_weight,
                norm_in_bias=norm_in_bias,
                p_in_weight=p_in_weight,
                p_in_bias=p_in_bias,
                g_in_weight=g_in_weight,
                g_in_bias=g_in_bias,
                norm_out_weight=norm_out_weight,
                norm_out_bias=norm_out_bias,
                p_out_weight=p_out_weight,
                p_out_bias=p_out_bias,
                g_out_weight=g_out_weight,
                g_out_bias=g_out_bias,
                eps=eps,
                precision=precision,
                fallback=fallback,
            )

    dt = x.dtype
    keys = jax.random.split(key, 4) if key is not None else (None, None, None, None)

    nw_in = norm_in_weight if norm_in_weight is not None else jnp.ones(d_in, dt)
    nb_in = norm_in_bias if norm_in_bias is not None else jnp.zeros(d_in, dt)
    wp_in = p_in_weight if p_in_weight is not None else _lecun_normal((2 * d_hid, d_in), keys[0], dt)
    wg_in = g_in_weight if g_in_weight is not None else _lecun_normal((2 * d_hid, d_in), keys[1], dt)
    nw_out = norm_out_weight if norm_out_weight is not None else jnp.ones(d_hid, dt)
    nb_out = norm_out_bias if norm_out_bias is not None else jnp.zeros(d_hid, dt)
    wp_out = p_out_weight if p_out_weight is not None else _lecun_normal((d_out, d_hid), keys[2], dt)
    wg_out = g_out_weight if g_out_weight is not None else _lecun_normal((d_out, d_in), keys[3], dt)

    has_bias = any(b is not None for b in (p_in_bias, g_in_bias, p_out_bias, g_out_bias))

    if (
        fallback is not True
        and _runtime.is_mlx_tracing()
        and precision == Precision.DEFAULT
        and _mlx_supports_trimul(x, d_hid, c_out=d_out, has_bias=has_bias)
    ):
        from highpairformer.jax import _mlx

        return _mlx.mark_trimul(
            x,
            mask,
            (nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out),
            outgoing=(direction == "outgoing"),
            eps=eps,
            fallback=lambda za, ma, *ws: _trimul_reference(
                za, ma, *ws, direction=direction, eps=eps, precision=precision
            ),
        )

    return _trimul_reference(
        x,
        mask,
        nw_in,
        nb_in,
        wp_in,
        wg_in,
        nw_out,
        nb_out,
        wp_out,
        wg_out,
        p_in_bias=p_in_bias,
        g_in_bias=g_in_bias,
        p_out_bias=p_out_bias,
        g_out_bias=g_out_bias,
        direction=direction,
        eps=eps,
        precision=precision,
    )


def _triattn_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None,
    *,
    scale: float,
    layout: str,
    precision: Precision,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    prec = Precision(precision).to_jax()
    if mask is not None:
        q, k, v, bias, mask, neg_inf = jax.lax.optimization_barrier(
            (q, k, v, bias, mask, jnp.asarray(-1e9, jnp.float32))
        )
    else:
        neg_inf = -1e9
    q_h = q if layout == "BNHSD" else jnp.swapaxes(q, 2, 3)
    k_h = k if layout == "BNHSD" else jnp.swapaxes(k, 2, 3)
    v_h = v if layout == "BNHSD" else jnp.swapaxes(v, 2, 3)
    logits = jnp.einsum("bnhqd,bnhkd->bnhqk", q_h, k_h, precision=prec, preferred_element_type=jnp.float32) * scale
    logits = logits + bias.astype(jnp.float32)
    if mask is not None:
        logits = jnp.where(mask != 0, logits, neg_inf)
    amax = jnp.max(logits, axis=-1, keepdims=True)
    exp_l = jnp.exp(logits - amax)
    denom = jnp.sum(exp_l, axis=-1, keepdims=True)
    lse = amax + jnp.log(denom)
    weights = exp_l / denom
    out = jnp.einsum("bnhqk,bnhkd->bnhqd", weights, v_h.astype(jnp.float32), precision=prec).astype(q.dtype)
    if layout == "BNSHD":
        out = jnp.swapaxes(out, 2, 3)
    return out, lse, amax


def triangle_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None = None,
    scale: float | None = None,
    precision: Precision | None = None,
    *,
    layout: str = "BNHSD",
    fallback: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Drop-in ``cuequivariance_jax.triangle_attention`` returning ``(out, lse, amax)``."""
    if layout not in ("BNHSD", "BNSHD"):
        raise ValueError(f"layout must be 'BNHSD' or 'BNSHD', got {layout!r}")
    d = int(q.shape[-1])
    if d <= 0:
        raise ValueError(f"head width must be positive, got {d}")
    b, n = int(q.shape[0]), int(q.shape[1])
    h = int(q.shape[2] if layout == "BNHSD" else q.shape[3])
    sq = int(q.shape[3] if layout == "BNHSD" else q.shape[2])
    sk = int(k.shape[3] if layout == "BNHSD" else k.shape[2])
    if sk <= 0:
        raise ValueError(f"key sequence length must be positive, got {sk}")
    k, v = k.astype(q.dtype), v.astype(q.dtype)
    bias = jnp.broadcast_to(bias, (b, 1, h, sq, sk))
    if mask is not None:
        mask = jnp.broadcast_to(mask, (b, n, 1, 1, sk))
    scale_f = 1.0 / math.sqrt(d) if scale is None else float(scale)

    if fallback is not True and not _runtime.is_mlx_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None and hasattr(backend, "triangle_attention"):
            return backend.triangle_attention(
                q,
                k,
                v,
                bias,
                mask=mask,
                scale=scale_f,
                precision=precision,
                layout=layout,
                fallback=fallback,
            )

    prec = Precision.DEFAULT if precision is None else Precision(int(precision))

    if fallback is not True and _runtime.is_mlx_tracing() and _mlx_supports_triattn(q.dtype, d):
        from highpairformer.jax import _mlx

        return _mlx.mark_triattn(
            q,
            k,
            v,
            bias,
            mask,
            scale=scale_f,
            layout=layout,
            fallback=lambda qa, ka, va, ba, ma: _triattn_reference(
                qa, ka, va, ba, ma, scale=scale_f, layout=layout, precision=prec
            ),
        )
    return _triattn_reference(q, k, v, bias, mask, scale=scale_f, layout=layout, precision=prec)


def _biased_attention_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None,
    *,
    scale: float,
) -> jax.Array:
    # q, k, v: [..., S, H, D]; bias: [..., H, Sq, Sk]; mask: [..., 1, 1, Sk]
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
    weights = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("...hqk,...khd->...qhd", weights, v.astype(jnp.float32)).astype(q.dtype)


def biased_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None = None,
    *,
    scale: float | None = None,
    fallback: bool | None = None,
) -> jax.Array:
    """Output-only multi-head attention with additive pair bias (``[..., S, H, D]``)."""
    d = int(q.shape[-1])
    sk = int(k.shape[-3])
    if d <= 0 or sk <= 0:
        raise ValueError(f"head width and key length must be positive, got d={d}, sk={sk}")
    batch = tuple(q.shape[:-3])
    sq, h = int(q.shape[-3]), int(q.shape[-2])
    target_bias_shape = (*batch, h, sq, sk)
    if bias.ndim > len(target_bias_shape):
        raise ValueError(f"cannot broadcast bias of shape {bias.shape} to {target_bias_shape}")
    bias_padded = (1,) * (len(target_bias_shape) - bias.ndim) + tuple(int(s) for s in bias.shape)
    if any(b_dim not in (1, t_dim) for b_dim, t_dim in zip(bias_padded, target_bias_shape, strict=True)):
        raise ValueError(f"cannot broadcast bias of shape {bias.shape} to {target_bias_shape}")
    mask_b = None if mask is None else jnp.broadcast_to(mask, (*batch, 1, 1, sk))
    scale_f = 1.0 / math.sqrt(d) if scale is None else float(scale)
    if fallback is not True and not _runtime.is_mlx_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None:
            if hasattr(backend, "biased_attention"):
                bias_b = jnp.broadcast_to(bias, target_bias_shape)
                return backend.biased_attention(
                    q,
                    k,
                    v,
                    bias_b,
                    mask=mask_b,
                    scale=scale_f,
                    fallback=fallback,
                )
            if hasattr(backend, "triangle_attention"):
                size = math.prod(batch)
                supports = getattr(backend, "supports_triangle_attention", None)
                if size > 0 and sq > 0 and (fallback is False or supports is None or supports(q.dtype, d)):
                    # Map batch axes where bias is broadcast (size 1) into triangle_attention's
                    # shared row axis N so bias is never expanded across those rows in HBM.
                    bias_batch = bias_padded[: len(batch)]
                    unshared = tuple(i for i, b_dim in enumerate(bias_batch) if b_dim != 1)
                    shared = tuple(i for i, b_dim in enumerate(bias_batch) if b_dim == 1)
                    perm = (*unshared, *shared)
                    needs_perm = perm != tuple(range(len(batch)))
                    b_size = math.prod(batch[i] for i in unshared)
                    n_size = math.prod(batch[i] for i in shared)
                    if needs_perm:
                        axes = (*perm, len(batch), len(batch) + 1, len(batch) + 2)
                        q_p = jnp.transpose(q, axes)
                        k_p = jnp.transpose(k.astype(q.dtype), axes)
                        v_p = jnp.transpose(v.astype(q.dtype), axes)
                        m_p = None if mask_b is None else jnp.transpose(mask_b, axes)
                    else:
                        q_p = q
                        k_p = k.astype(q.dtype)
                        v_p = v.astype(q.dtype)
                        m_p = mask_b
                    q5 = q_p.reshape(b_size, n_size, sq, h, d)
                    k5 = k_p.reshape(b_size, n_size, sk, h, d)
                    v5 = v_p.reshape(b_size, n_size, sk, h, d)
                    bias5 = jnp.broadcast_to(bias, (*bias_batch, h, sq, sk)).reshape(b_size, 1, h, sq, sk)
                    mask5 = None if m_p is None else m_p.reshape(b_size, n_size, 1, 1, sk)
                    out = backend.triangle_attention(
                        q5,
                        k5,
                        v5,
                        bias5,
                        mask=mask5,
                        scale=scale_f,
                        layout="BNSHD",
                        fallback=fallback,
                    )[0]
                    if needs_perm:
                        inv_perm = tuple(perm.index(i) for i in range(len(batch)))
                        out = out.reshape(*(batch[i] for i in perm), sq, h, d)
                        return jnp.transpose(out, (*inv_perm, len(batch), len(batch) + 1, len(batch) + 2))
                    return out.reshape(q.shape)

    if fallback is not True and _runtime.is_mlx_tracing() and q.ndim == 4 and d <= 128:
        from highpairformer.jax import _mlx

        # Pass `bias` without pre-expanding over batch so mlx.biased_attention can share
        # broadcast bias slices across batch rows without materializing a contiguous copy.
        return _mlx.mark_attention(
            q,
            k,
            v,
            bias,
            mask_b,
            scale=scale_f,
            fallback=lambda qa, ka, va, ba, ma: _biased_attention_reference(qa, ka, va, ba, ma, scale=scale_f),
        )
    bias_b = jnp.broadcast_to(bias, (*batch, h, sq, sk))
    return _biased_attention_reference(q, k, v, bias_b, mask_b, scale=scale_f)


def _swiglu_reference(
    x: jax.Array,
    norm_weight: jax.Array,
    norm_bias: jax.Array,
    w12: jax.Array,
    w3: jax.Array,
    *,
    eps: float,
    residual: bool,
    update: jax.Array | None,
    matmul_dtype: Any,
) -> jax.Array:
    stream = x if update is None else x + update
    normed = _layer_norm(stream, norm_weight, norm_bias, eps).astype(matmul_dtype)
    ab = jnp.einsum("...c,oc->...o", normed, w12.astype(matmul_dtype), preferred_element_type=jnp.float32)
    a, b = jnp.split(ab, 2, axis=-1)
    gated = (jax.nn.silu(a) * b).astype(matmul_dtype)
    out = jnp.einsum("...h,ch->...c", gated, w3.astype(matmul_dtype), preferred_element_type=jnp.float32)
    out = out.astype(stream.dtype)
    return stream + out if residual else out


def swiglu_transition(
    x: jax.Array,
    norm_weight: jax.Array,
    norm_bias: jax.Array,
    w12: jax.Array,
    w3: jax.Array,
    *,
    eps: float = 1e-5,
    residual: bool = True,
    update: jax.Array | None = None,
    matmul_dtype: Any = None,
    fallback: bool | None = None,
) -> jax.Array:
    """Normalized SwiGLU transition with optional fused preceding residual update."""
    comp = x.dtype if matmul_dtype is None else jnp.dtype(matmul_dtype)
    if fallback is not True and not _runtime.is_mlx_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None:
            if hasattr(backend, "swiglu_transition"):
                return backend.swiglu_transition(
                    x,
                    norm_weight,
                    norm_bias,
                    w12,
                    w3,
                    eps=eps,
                    residual=residual,
                    update=update,
                    matmul_dtype=comp,
                    fallback=fallback,
                )
            swiglu_bf16 = getattr(backend, "swiglu_bf16", None)
            swiglu_supported = getattr(backend, "swiglu_bf16_supported", None)
            stream_dtype = x.dtype if update is None else jnp.result_type(x.dtype, update.dtype)
            if (
                swiglu_bf16 is not None
                and swiglu_supported is not None
                and x.ndim >= 2
                and (update is None or update.shape == x.shape)
                and jnp.dtype(stream_dtype) in (jnp.bfloat16, jnp.float32)
                and jax.config.jax_default_matmul_precision is None
                and swiglu_supported(int(x.shape[-1]), w12, w3, matmul_dtype=comp)
            ):
                out = swiglu_bf16(
                    x,
                    norm_weight,
                    norm_bias,
                    w12,
                    w3,
                    eps=eps,
                    residual=residual,
                    update=update,
                )
                return out if residual or out.dtype == stream_dtype else out.astype(stream_dtype)
    if fallback is not True and _runtime.is_mlx_tracing():
        from highpairformer.jax import _mlx

        if _mlx.supports_swiglu(comp, int(x.shape[-1]), w12, w3):
            return _mlx.mark_swiglu(
                x,
                norm_weight,
                norm_bias,
                w12,
                w3,
                eps=eps,
                residual=residual,
                update=update,
                matmul_dtype=comp,
                fallback=lambda a, nw, nb, m12, m3, update=None: _swiglu_reference(
                    a, nw, nb, m12, m3, eps=eps, residual=residual, update=update, matmul_dtype=comp
                ),
            )
    return _swiglu_reference(
        x, norm_weight, norm_bias, w12, w3, eps=eps, residual=residual, update=update, matmul_dtype=comp
    )


def gpu_capabilities() -> Any:
    """Return Apple Silicon GPU capabilities when MLX is available, else unknown capabilities."""
    from highpairformer.kernels.metal._device import apple_gpu_capabilities

    if _runtime._mlx_backend() is not None:
        from highpairformer.mlx._metal import gpu_capabilities as mlx_gpu_capabilities

        return mlx_gpu_capabilities()
    return apple_gpu_capabilities(None)


def _windowed_attention_reference(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None,
    *,
    window_queries: int,
    window_keys: int,
    scale: float,
    q_bias: jax.Array | None = None,
    gate: jax.Array | None = None,
) -> jax.Array:
    *batch, n_atoms, heads, width = q.shape
    nw = n_atoms // window_queries
    pad_left = (window_keys - window_queries) // 2
    idx = jnp.arange(nw)[:, None] * window_queries + jnp.arange(window_keys)[None, :] - pad_left
    inside = (idx >= 0) & (idx < n_atoms)
    clipped = jnp.clip(idx, 0, n_atoms - 1)

    qf = q.astype(jnp.float32)
    if q_bias is not None:
        qf = qf + q_bias.astype(jnp.float32).reshape((1,) * len(batch) + (1, heads, width))
    kf = k.astype(jnp.float32)
    vf = v.astype(jnp.float32)

    qw = qf.reshape(*batch, nw, window_queries, heads, width)
    kw = jnp.take(kf, clipped, axis=-3)
    vw = jnp.take(vf, clipped, axis=-3)
    valid = inside
    if mask is not None:
        valid = valid & jnp.take(mask != 0, clipped, axis=-1)
    valid_kv = valid[..., None, None]
    kw = jnp.where(valid_kv, kw, 0.0)
    vw = jnp.where(valid_kv, vw, 0.0)

    logits = jnp.einsum("...wqhd,...wkhd->...whqk", qw, kw, preferred_element_type=jnp.float32) * scale
    logits = logits + bias.astype(jnp.float32)
    logits = jnp.where(valid[..., None, None, :], logits, -1e9)
    any_valid = jnp.any(valid, axis=-1)[..., None, None, None]
    weights = jnp.where(any_valid, jax.nn.softmax(logits, axis=-1), 0.0)
    out = jnp.einsum("...whqk,...wkhd->...wqhd", weights, vw, preferred_element_type=jnp.float32)
    out = out.reshape(*batch, n_atoms, heads, width)
    if gate is not None:
        out = out * jax.nn.sigmoid(gate.astype(jnp.float32))
    return out.astype(q.dtype)


def windowed_biased_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None = None,
    *,
    window_queries: int,
    window_keys: int,
    scale: float | None = None,
    q_bias: jax.Array | None = None,
    gate: jax.Array | None = None,
    fallback: bool | None = None,
) -> jax.Array:
    """In-place sliding-window biased attention over ``[..., N, H, D]`` with bias ``[..., NW, H, W, WK]``."""
    if q.ndim < 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v must have matching [..., N, H, D] shapes")
    n_atoms, _, width = q.shape[-3:]
    if window_queries < 2 or window_queries % 2 or window_keys < window_queries or window_keys % 2:
        raise ValueError("window_queries and window_keys must be even with window_keys >= window_queries >= 2")
    if n_atoms % window_queries:
        raise ValueError(f"sequence length {n_atoms} must be divisible by window_queries={window_queries}")
    scale_f = 1.0 / math.sqrt(width) if scale is None else float(scale)
    if fallback is not True and _runtime.is_mlx_tracing() and width == 32:
        from highpairformer.jax import _mlx

        return _mlx.mark_windowed_attention(
            q,
            k,
            v,
            bias,
            mask,
            window_queries=window_queries,
            window_keys=window_keys,
            scale=scale_f,
            q_bias=q_bias,
            gate=gate,
            fallback=lambda qa, ka, va, ba, ma, q_bias=None, gate=None: _windowed_attention_reference(
                qa,
                ka,
                va,
                ba,
                ma,
                window_queries=window_queries,
                window_keys=window_keys,
                scale=scale_f,
                q_bias=q_bias,
                gate=gate,
            ),
        )
    return _windowed_attention_reference(
        q,
        k,
        v,
        bias,
        mask,
        window_queries=window_queries,
        window_keys=window_keys,
        scale=scale_f,
        q_bias=q_bias,
        gate=gate,
    )


def _factored_swiglu_gather_reference(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    hq: jax.Array,
    ca: jax.Array,
    cb: jax.Array,
    ids: jax.Array,
    *,
    inv_scale: float,
    out_dtype: Any,
) -> jax.Array:
    h = (
        ca[..., None].astype(jnp.float32) * jnp.take(a, ids, axis=-2).astype(jnp.float32)
        + cb[..., None].astype(jnp.float32) * jnp.take(b, ids, axis=-2).astype(jnp.float32)
        + jnp.take(c, ids, axis=-2).astype(jnp.float32)
        + hq.astype(jnp.float32)
    )
    h1, h2 = jnp.split(h, 2, axis=-1)
    return (jax.nn.silu(h1) * h2 * jnp.float32(inv_scale)).astype(out_dtype)


def factored_swiglu_gather(
    a: jax.Array,
    b: jax.Array,
    c: jax.Array,
    hq: jax.Array,
    ca: jax.Array,
    cb: jax.Array,
    ids: jax.Array,
    *,
    inv_scale: float = 1.0,
    out_dtype: Any = None,
    fallback: bool | None = None,
) -> jax.Array:
    """Fused token-to-atom gather + linear combine + SwiGLU activation."""
    odt = hq.dtype if out_dtype is None else jnp.dtype(out_dtype)
    scale_f = float(inv_scale)
    if fallback is not True and _runtime.is_mlx_tracing():
        from highpairformer.jax import _mlx

        return _mlx.mark_factored_swiglu_gather(
            a,
            b,
            c,
            hq,
            ca,
            cb,
            ids,
            inv_scale=scale_f,
            out_dtype=odt,
            fallback=lambda aa, ba, ca_, hqa, caa, cba, idsa: _factored_swiglu_gather_reference(
                aa, ba, ca_, hqa, caa, cba, idsa, inv_scale=scale_f, out_dtype=odt
            ),
        )
    return _factored_swiglu_gather_reference(a, b, c, hq, ca, cb, ids, inv_scale=scale_f, out_dtype=odt)


def _weighted_rigid_align_reference(
    src: jax.Array,
    dst: jax.Array,
    weights: jax.Array,
    *,
    min_weight: float,
    stop_alignment_gradient: bool = False,
) -> jax.Array:
    out_dtype = src.dtype
    s = src.astype(jnp.float32)
    d = dst.astype(jnp.float32)
    w = weights.astype(jnp.float32)[..., None]
    denom = jnp.maximum(jnp.sum(w, axis=-2, keepdims=True), min_weight)
    inv = jnp.where(denom > 0.0, 1.0 / denom, 0.0)
    sc = jnp.sum(s * w, axis=-2, keepdims=True) * inv
    dc = jnp.sum(d * w, axis=-2, keepdims=True) * inv
    s0 = s - sc
    d0 = d - dc
    cov = jnp.einsum("...ni,...nj->...ij", w * d0, s0, preferred_element_type=jnp.float32)
    cov_scale = jnp.max(jnp.abs(cov), axis=(-2, -1))
    degenerate = cov_scale < 1e-30
    safe_scale = jnp.where(degenerate, 1.0, cov_scale)
    cs = jnp.where(degenerate[..., None, None], 0.0, cov / safe_scale[..., None, None])
    c00, c01, c02 = cs[..., 0, 0], cs[..., 0, 1], cs[..., 0, 2]
    c10, c11, c12 = cs[..., 1, 0], cs[..., 1, 1], cs[..., 1, 2]
    c20, c21, c22 = cs[..., 2, 0], cs[..., 2, 1], cs[..., 2, 2]
    mat = jnp.stack(
        [
            jnp.stack([c00 + c11 + c22, c21 - c12, c02 - c20, c10 - c01], axis=-1),
            jnp.stack([c21 - c12, c00 - c11 - c22, c01 + c10, c02 + c20], axis=-1),
            jnp.stack([c02 - c20, c01 + c10, -c00 + c11 - c22, c12 + c21], axis=-1),
            jnp.stack([c10 - c01, c02 + c20, c12 + c21, -c00 - c11 + c22], axis=-1),
        ],
        axis=-2,
    )
    eye4 = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), mat.shape)
    _, vecs = jnp.linalg.eigh(jnp.where(degenerate[..., None, None], eye4, mat))
    q = vecs[..., :, -1]
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    inv_n = jax.lax.rsqrt(jnp.maximum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, 1e-30))
    qw, qx, qy, qz = q0 * inv_n, q1 * inv_n, q2 * inv_n, q3 * inv_n
    rot = jnp.stack(
        [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qw * qz),
            2.0 * (qx * qz + qw * qy),
            2.0 * (qx * qy + qw * qz),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qw * qx),
            2.0 * (qx * qz - qw * qy),
            2.0 * (qy * qz + qw * qx),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ],
        axis=-1,
    ).reshape(*cov.shape[:-2], 3, 3)
    eye3 = jnp.broadcast_to(jnp.eye(3, dtype=jnp.float32), rot.shape)
    rot = jnp.where(degenerate[..., None, None], eye3, rot)
    if stop_alignment_gradient:
        # Stop gradients through the fitted rotation and destination centroid while keeping
        # gradient flow through the source centering (sc), giving a translation-invariant
        # gradient w.r.t. src matching AlphaFold3/Boltz/mufold weighted_rigid_align.
        rot = jax.lax.stop_gradient(rot)
        dc = jax.lax.stop_gradient(dc)
    return (jnp.einsum("...ni,...ji->...nj", s0, rot, preferred_element_type=jnp.float32) + dc).astype(out_dtype)


def weighted_rigid_align(
    src: jax.Array,
    dst: jax.Array,
    weights: jax.Array,
    *,
    min_weight: float = 0.0,
    stop_alignment_gradient: bool = False,
    fallback: bool | None = None,
) -> jax.Array:
    """Align ``src`` onto ``dst`` (``[..., N, 3]``) under nonnegative per-atom ``weights`` (``[..., N]``)."""
    if src.ndim < 2 or dst.shape != src.shape or src.shape[-1] != 3:
        raise ValueError("src and dst must have matching [..., N, 3] shapes")
    mw = float(min_weight)
    if fallback is not True and _runtime.is_mlx_tracing():
        from highpairformer.jax import _mlx

        return _mlx.mark_weighted_rigid_align(
            src,
            dst,
            weights,
            min_weight=mw,
            fallback=lambda sa, da, wa: _weighted_rigid_align_reference(
                sa, da, wa, min_weight=mw, stop_alignment_gradient=stop_alignment_gradient
            ),
        )
    return _weighted_rigid_align_reference(
        src, dst, weights, min_weight=mw, stop_alignment_gradient=stop_alignment_gradient
    )
