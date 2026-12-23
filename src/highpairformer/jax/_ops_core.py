"""Core drop-in ``cuequivariance_jax``-compatible triangle and SwiGLU ops for JAX."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp

from highpairformer._precision import Precision
from highpairformer.jax import _runtime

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


def supports_triangle_multiplicative_update(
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
        fn = getattr(backend, "supports_triangle_multiplicative_update", None) or getattr(
            backend, "supports_trimul", None
        )
        if callable(fn):
            return bool(fn(x, c_hidden=c_h, has_bias=has_bias, fast_variance=fast_variance))
        return c_z == c_h and c_z % 32 == 0
    if _runtime._mlx_backend() is not None:
        return _mlx_supports_trimul(x, c_h, has_bias=has_bias, fast_variance=fast_variance)
    return False


supports_trimul = supports_triangle_multiplicative_update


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


def supports_biased_attention(
    dtype: Any,
    head_dim: int,
    *,
    ndim: int = 4,
    has_bias: bool = True,
) -> bool:
    """Whether the active highpairformer backend has a fused biased-attention kernel for this call."""
    if jax.config.jax_default_matmul_precision is not None:
        return False
    backend = _runtime.active_kernel_backend()
    if backend is not None:
        if not has_bias:
            return False
        fn = getattr(backend, "supports_biased_attention", None) or getattr(
            backend, "supports_triangle_attention", None
        )
        return True if fn is None else bool(fn(dtype, head_dim))
    if _runtime._mlx_backend() is not None:
        return has_bias and ndim == 4 and 0 < head_dim <= 128 and jnp.dtype(dtype) in _MLX_FLOAT_DTYPES
    return False


def supports_unbiased_attention() -> bool:
    """True when ``biased_attention(..., bias=None)`` executes without materializing a zero bias."""
    backend = _runtime.active_kernel_backend()
    if backend is not None:
        fn = getattr(backend, "supports_unbiased_attention", None)
        if callable(fn):
            return bool(fn())
    return False


def supports_swiglu_transition(dtype: Any, channels: int, w12: jax.Array, w3: jax.Array) -> bool:
    """Whether the active highpairformer backend has a fused SwiGLU transition kernel for this call."""
    backend = _runtime.active_kernel_backend()
    if backend is not None:
        if jax.config.jax_default_matmul_precision is not None:
            return False
        fn = getattr(backend, "supports_swiglu_transition", None) or getattr(backend, "supports_swiglu", None)
        if callable(fn):
            return bool(fn(dtype, channels, w12, w3))
        fn = getattr(backend, "swiglu_bf16_supported", None)
        if fn is None:
            return False
        return bool(fn(channels, w12, w3, matmul_dtype=dtype))
    if _runtime._mlx_backend() is not None:
        from highpairformer.jax import _mlx

        return _mlx.supports_swiglu_transition(dtype, channels, w12, w3)
    return False


supports_swiglu = supports_swiglu_transition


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
    if fallback is not True and not _runtime.is_stage_tracing():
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

    if fallback is not True and not _runtime.is_stage_tracing():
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
    bias: jax.Array | None,
    mask: jax.Array | None,
    *,
    scale: float,
) -> jax.Array:
    # q, k, v: [..., S, H, D]; bias: broadcastable to [..., H, Sq, Sk] or None; mask: broadcastable to [..., H, Sq, Sk]
    if mask is not None:
        if bias is not None:
            q, k, v, bias, mask, neg_inf = jax.lax.optimization_barrier(
                (q, k, v, bias, mask, jnp.asarray(-1e9, jnp.float32))
            )
        else:
            q, k, v, mask, neg_inf = jax.lax.optimization_barrier((q, k, v, mask, jnp.asarray(-1e9, jnp.float32)))
    else:
        neg_inf = -1e9
    logits = jnp.einsum("...qhd,...khd->...hqk", q, k, preferred_element_type=jnp.float32) * scale
    if bias is not None:
        logits = logits + bias.astype(jnp.float32)
    if mask is not None:
        logits = jnp.where(mask != 0, logits, neg_inf)
    weights = jax.nn.softmax(logits, axis=-1)
    return jnp.einsum("...hqk,...khd->...qhd", weights, v.astype(jnp.float32)).astype(q.dtype)


def _pad_and_validate_broadcast(arr: jax.Array, target: tuple[int, ...], name: str) -> tuple[int, ...]:
    if arr.ndim > len(target):
        raise ValueError(f"cannot broadcast {name} of shape {arr.shape} to {target}")
    padded = (1,) * (len(target) - arr.ndim) + tuple(int(s) for s in arr.shape)
    if any(dim not in (1, t_dim) for dim, t_dim in zip(padded, target, strict=True)):
        raise ValueError(f"cannot broadcast {name} of shape {arr.shape} to {target}")
    return padded


def _cast_cudnn_bias(bias: jax.Array, dtype: Any) -> jax.Array:
    if jnp.dtype(dtype) == jnp.float16 and jnp.dtype(bias.dtype) != jnp.float16:
        # Avoid overflowing finite masking sentinels like -1e6/-1e9 to -inf in float16.
        max_f16 = float(jnp.finfo(jnp.float16).max)
        bias = jnp.where(jnp.isfinite(bias), jnp.clip(bias, -max_f16, max_f16), bias)
    return bias.astype(dtype)


def _try_cudnn_sdpa(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array | None,
    bias_padded: tuple[int, ...],
    mask: jax.Array | None,
    *,
    batch: tuple[int, ...],
    sq: int,
    sk: int,
    h: int,
    d: int,
    scale: float,
) -> jax.Array | None:
    if (
        mask is not None
        or jax.default_backend() != "gpu"
        or jnp.dtype(q.dtype) not in (jnp.float16, jnp.bfloat16)
        or d % 8 != 0
        or d > 128
    ):
        return None
    q_flat = q.reshape(-1, sq, h, d)
    k_flat = k.astype(q.dtype).reshape(-1, sk, h, d)
    v_flat = v.astype(q.dtype).reshape(-1, sk, h, d)
    bias_flat = None
    if bias is not None:
        if all(dim == 1 for dim in bias_padded[: len(batch)]):
            bias_flat = _cast_cudnn_bias(jnp.broadcast_to(bias, (1, *bias_padded[-3:])), q.dtype)
        else:
            bias_flat = _cast_cudnn_bias(
                jnp.broadcast_to(bias, (*batch, *bias_padded[-3:])).reshape(-1, *bias_padded[-3:]), q.dtype
            )
    fused_args: tuple[jax.Array, ...] = (q_flat, k_flat, v_flat)
    fused_bias = bias_flat
    if bias_flat is not None and (sq % 2 or sk % 2):
        # cuDNN's biased backward requires even Q/K lengths even though forward accepts odd lengths.
        fused_args = tuple(
            jnp.pad(a, ((0, 0), (0, pad), (0, 0), (0, 0)))
            for a, pad in zip(fused_args, (sq % 2, sk % 2, sk % 2), strict=True)
        )
        fused_bias = jnp.broadcast_to(bias_flat, (*bias_flat.shape[:-2], sq, sk))
        fused_bias = jnp.pad(fused_bias, ((0, 0), (0, 0), (0, sq % 2), (0, 0)))
        fused_bias = jnp.pad(fused_bias, ((0, 0), (0, 0), (0, 0), (0, sk % 2)), constant_values=-jnp.inf)
    candidates = [fused_bias]
    if fused_bias is not None and fused_bias.shape[0] != q_flat.shape[0]:
        candidates.append(jnp.broadcast_to(fused_bias, (q_flat.shape[0], *fused_bias.shape[1:])))
    for candidate in candidates:
        try:
            out = jax.nn.dot_product_attention(*fused_args, bias=candidate, scale=scale, implementation="cudnn")
            return out[:, :sq].reshape(q.shape)
        except (ValueError, NotImplementedError, TypeError, RuntimeError):
            continue
    return None


def prepare_attention_bias(
    bias: jax.Array,
    mask: jax.Array | None = None,
    *,
    neg_inf: float = -1e6,
) -> jax.Array:
    """Apply an optional validity ``mask`` with ``neg_inf`` and cast ``bias`` to the backend-preferred dtype."""
    out = bias.astype(jnp.float32)
    if mask is not None:
        if mask.ndim == bias.ndim - 2 and mask.shape[-1] == bias.shape[-1] and mask.shape[:-1] == bias.shape[:-3]:
            mask = mask[..., None, None, :]
        out = jnp.where(mask != 0, out, jnp.float32(neg_inf))
    return out.astype(_runtime.preferred_bias_dtype(bias.dtype))


def biased_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array | None = None,
    mask: jax.Array | None = None,
    *,
    scale: float | None = None,
    fallback: bool | None = None,
) -> jax.Array:
    """Output-only multi-head attention with optional additive pair bias (``[..., S, H, D]``)."""
    d = int(q.shape[-1])
    sk = int(k.shape[-3])
    if d <= 0 or sk <= 0:
        raise ValueError(f"head width and key length must be positive, got d={d}, sk={sk}")
    batch = tuple(q.shape[:-3])
    sq, h = int(q.shape[-3]), int(q.shape[-2])
    target_shape = (*batch, h, sq, sk)
    bias_padded = () if bias is None else _pad_and_validate_broadcast(bias, target_shape, "bias")
    mask_padded = () if mask is None else _pad_and_validate_broadcast(mask, target_shape, "mask")
    is_key_mask = mask is None or (mask_padded[-3] == 1 and mask_padded[-2] == 1)
    mask_key = None if (mask is None or not is_key_mask) else jnp.broadcast_to(mask, (*batch, 1, 1, sk))
    scale_f = 1.0 / math.sqrt(d) if scale is None else float(scale)
    allow_fused = fallback is not True and jax.config.jax_default_matmul_precision is None

    def try_cudnn() -> jax.Array | None:
        return _try_cudnn_sdpa(
            q, k, v, bias, bias_padded, mask, batch=batch, sq=sq, sk=sk, h=h, d=d, scale=scale_f
        )

    if allow_fused and not _runtime.is_stage_tracing() and is_key_mask:
        backend = _runtime.active_kernel_backend()
        if backend is not None:
            prefers_cudnn = getattr(backend, "prefers_cudnn_biased_attention", None)
            if (
                callable(prefers_cudnn)
                and mask is None
                and prefers_cudnn(q.dtype, d)
                and (cudnn_out := try_cudnn()) is not None
            ):
                return cudnn_out
            if hasattr(backend, "biased_attention") and (bias is not None or supports_unbiased_attention()):
                bias_arg = None if bias is None else jnp.broadcast_to(bias, target_shape)
                return backend.biased_attention(
                    q,
                    k,
                    v,
                    bias_arg,
                    mask=mask_key,
                    scale=scale_f,
                    fallback=fallback,
                )
            if bias is not None and hasattr(backend, "triangle_attention"):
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
                        m_p = None if mask_key is None else jnp.transpose(mask_key, axes)
                    else:
                        q_p = q
                        k_p = k.astype(q.dtype)
                        v_p = v.astype(q.dtype)
                        m_p = mask_key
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

    if (
        allow_fused
        and _runtime.is_mlx_tracing()
        and q.ndim in (3, 4)
        and d <= 128
        and bias is not None
        and is_key_mask
    ):
        from highpairformer.jax import _mlx

        # Pass `bias` without pre-expanding over batch so mlx.biased_attention can share
        # broadcast bias slices across batch rows without materializing a contiguous copy.
        if q.ndim == 3:
            bias_4d = bias.reshape((1,) * (4 - bias.ndim) + bias.shape)
            mask_4d = None if mask_key is None else mask_key[None]
            return _mlx.mark_attention(
                q[None],
                k[None],
                v[None],
                bias_4d,
                mask_4d,
                scale=scale_f,
                fallback=lambda qa, ka, va, ba, ma: _biased_attention_reference(qa, ka, va, ba, ma, scale=scale_f),
            )[0]
        return _mlx.mark_attention(
            q,
            k,
            v,
            bias,
            mask_key,
            scale=scale_f,
            fallback=lambda qa, ka, va, ba, ma: _biased_attention_reference(qa, ka, va, ba, ma, scale=scale_f),
        )

    if allow_fused and not _runtime.is_stage_tracing() and (cudnn_out := try_cudnn()) is not None:
        return cudnn_out

    bias_b = None if bias is None else jnp.broadcast_to(bias, target_shape)
    mask_ref = (
        mask_key
        if is_key_mask
        else (None if mask is None else jnp.broadcast_to(mask, (*batch, *mask_padded[-3:])))
    )
    return _biased_attention_reference(q, k, v, bias_b, mask_ref, scale=scale_f)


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
    if fallback is not True and not _runtime.is_stage_tracing():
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

        if _mlx.supports_swiglu_transition(comp, int(x.shape[-1]), w12, w3):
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
