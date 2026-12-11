"""Extra fused JAX ops (windowed attention, factored SwiGLU gather, weighted rigid align)."""

from __future__ import annotations

import functools
import math
from typing import Any

import jax
import jax.numpy as jnp

from highpairformer.jax import _runtime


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


def supports_windowed_biased_attention(dtype: Any = jnp.bfloat16, head_dim: int = 32) -> bool:
    """Whether the active highpairformer backend has a fused sliding-window biased-attention kernel."""
    if head_dim != 32 or jnp.dtype(dtype) not in (jnp.float16, jnp.bfloat16, jnp.float32):
        return False
    backend = _runtime.active_kernel_backend()
    if backend is not None:
        fn = getattr(backend, "supports_windowed_biased_attention", None)
        return bool(fn(dtype, head_dim)) if callable(fn) else False
    return _runtime._mlx_backend() is not None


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
    fb = functools.partial(
        _windowed_attention_reference, window_queries=window_queries, window_keys=window_keys, scale=scale_f
    )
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
            fallback=fb,
        )
    return fb(q, k, v, bias, mask, q_bias=q_bias, gate=gate)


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


def supports_factored_swiglu_gather() -> bool:
    """Whether the active highpairformer backend has a fused factored-SwiGLU-gather kernel."""
    backend = _runtime.active_kernel_backend()
    if backend is not None:
        fn = getattr(backend, "supports_factored_swiglu_gather", None)
        return bool(fn()) if callable(fn) else False
    return _runtime._mlx_backend() is not None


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
    fb = functools.partial(_factored_swiglu_gather_reference, inv_scale=scale_f, out_dtype=odt)
    if fallback is not True and _runtime.is_mlx_tracing():
        from highpairformer.jax import _mlx

        return _mlx.mark_factored_swiglu_gather(a, b, c, hq, ca, cb, ids, inv_scale=scale_f, out_dtype=odt, fallback=fb)
    return fb(a, b, c, hq, ca, cb, ids)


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
    fb = functools.partial(
        _weighted_rigid_align_reference, min_weight=mw, stop_alignment_gradient=stop_alignment_gradient
    )
    if fallback is not True and _runtime.is_mlx_tracing():
        from highpairformer.jax import _mlx

        return _mlx.mark_weighted_rigid_align(src, dst, weights, min_weight=mw, fallback=fb)
    return fb(src, dst, weights)
