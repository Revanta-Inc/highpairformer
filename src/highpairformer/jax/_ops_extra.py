"""Extra fused JAX ops, promoted general folding ops, and backend-agnostic pair-block planning."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp

from highpairformer.jax import _runtime
from highpairformer.jax._ops_core import _layer_norm

_OPM_CHUNK_BUDGET = 256 << 20
_PAIR_BIAS_CHUNK_BUDGET = 512 << 20


def _map_axis_chunks(
    size: int,
    fn: Callable[[jax.Array | int, int], jax.Array],
    *,
    chunk_size: int,
    axis: int,
) -> jax.Array:
    """Apply ``fn(start, length)`` in chunks along ``axis`` and concatenate."""
    if chunk_size >= size:
        return fn(0, size)
    full = (size // chunk_size) * chunk_size
    starts = jnp.arange(0, full, chunk_size, dtype=jnp.int32)
    _, parts = jax.lax.scan(lambda _, i0: (None, fn(i0, chunk_size)), None, starts)
    ax = axis + parts.ndim - 1 if axis < 0 else axis
    if ax != 0:
        parts = jnp.moveaxis(parts, 0, ax)
    merged = parts.reshape(*parts.shape[:ax], full, *parts.shape[ax + 2 :])
    if full == size:
        return merged
    tail = fn(full, size - full)
    return jnp.concatenate([merged, tail], axis=axis)


def _update_axis_chunks(
    target: jax.Array,
    fn: Callable[[jax.Array, jax.Array | int, int], jax.Array],
    *,
    chunk_size: int,
    axis: int,
) -> jax.Array:
    """Update ``target`` in chunks along ``axis`` via ``dynamic_update_slice_in_dim`` (in-place on XLA/MLX)."""
    size = int(target.shape[axis])
    if chunk_size >= size:
        return fn(target, 0, size)
    full = (size // chunk_size) * chunk_size
    starts = jnp.arange(0, full, chunk_size, dtype=jnp.int32)

    def step(acc: jax.Array, i0: jax.Array) -> tuple[jax.Array, None]:
        sl = jax.lax.dynamic_slice_in_dim(acc, i0, chunk_size, axis=axis)
        return jax.lax.dynamic_update_slice_in_dim(acc, fn(sl, i0, chunk_size), i0, axis=axis), None

    acc, _ = jax.lax.scan(step, target, starts)
    if full < size:
        tail_sz = size - full
        sl = jax.lax.dynamic_slice_in_dim(acc, full, tail_sz, axis=axis)
        acc = jax.lax.dynamic_update_slice_in_dim(acc, fn(sl, full, tail_sz), full, axis=axis)
    return acc


def _auto_chunk(n: int, per_row_bytes: int, budget: int, explicit: int | None) -> int:
    if explicit == 0:
        return n
    if explicit is not None:
        return max(1, min(n, int(explicit)))
    if per_row_bytes <= 0 or n * per_row_bytes <= budget:
        return n
    return max(1, min(n, budget // per_row_bytes))


# ---------------------------------------------------------------------------
# Windowed biased attention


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
    return_lse: bool = False,
) -> Any:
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
    if return_lse:
        max_l = jnp.max(logits, axis=-1, keepdims=True)
        exp_l = jnp.exp(logits - max_l)
        denom = jnp.sum(exp_l, axis=-1, keepdims=True)
        weights = jnp.where(any_valid, exp_l / denom, 0.0)
        lse = jnp.where(any_valid, max_l + jnp.log(denom), -jnp.inf)[..., 0]
        lse = jnp.swapaxes(lse, -2, -1).reshape(*batch, n_atoms, heads).astype(jnp.float32)
    else:
        weights = jnp.where(any_valid, jax.nn.softmax(logits, axis=-1), 0.0)
    out = jnp.einsum("...whqk,...wkhd->...wqhd", weights, vw, preferred_element_type=jnp.float32)
    out = out.reshape(*batch, n_atoms, heads, width)
    if gate is not None:
        out = out * jax.nn.sigmoid(gate.astype(jnp.float32))
    out = out.astype(q.dtype)
    return (out, lse) if return_lse else out


def supports_windowed_biased_attention(dtype: Any = jnp.bfloat16, head_dim: int = 32) -> bool:
    """Whether the active highpairformer backend has a fused sliding-window biased-attention kernel."""
    if jax.config.jax_default_matmul_precision is not None:
        return False
    backend = _runtime.active_kernel_backend()
    if backend is not None:
        fn = getattr(backend, "supports_windowed_biased_attention", None)
        return bool(fn(dtype, head_dim)) if callable(fn) else False
    if _runtime._mlx_backend() is not None:
        return head_dim == 32 and jnp.dtype(dtype) in (jnp.float16, jnp.bfloat16, jnp.float32)
    stage = _runtime._stage_backend()
    if stage is not None:
        fn = getattr(stage, "supports_windowed_biased_attention", None)
        return bool(fn(dtype, head_dim)) if callable(fn) else False
    return False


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
    pad_to_window: bool = False,
    fallback: bool | None = None,
) -> jax.Array:
    """In-place sliding-window biased attention over ``[..., N, H, D]`` with bias ``[..., NW, H, W, WK]``."""
    if q.ndim < 3 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v must have matching [..., N, H, D] shapes")
    n_atoms, _, width = q.shape[-3:]
    if window_queries < 2 or window_queries % 2 or window_keys < window_queries or window_keys % 2:
        raise ValueError("window_queries and window_keys must be even with window_keys >= window_queries >= 2")
    q_pad = (-n_atoms) % window_queries if pad_to_window else 0
    if not pad_to_window and n_atoms % window_queries:
        raise ValueError(f"sequence length {n_atoms} must be divisible by window_queries={window_queries}")
    if q_pad:
        pad_cfg = [(0, 0)] * q.ndim
        pad_cfg[-3] = (0, q_pad)
        q, k, v = (jnp.pad(t, pad_cfg) for t in (q, k, v))
        if gate is not None:
            gate = jnp.pad(gate, pad_cfg)
        if mask is None:
            mask = jnp.arange(n_atoms + q_pad) < n_atoms
        elif int(mask.shape[-1]) == n_atoms:
            m_pad = [(0, 0)] * mask.ndim
            m_pad[-1] = (0, q_pad)
            mask = jnp.pad(mask, m_pad)

    scale_f = 1.0 / math.sqrt(width) if scale is None else float(scale)
    allow_fused = fallback is not True and jax.config.jax_default_matmul_precision is None
    fb = functools.partial(
        _windowed_attention_reference, window_queries=window_queries, window_keys=window_keys, scale=scale_f
    )
    if allow_fused and not _runtime.is_stage_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None and hasattr(backend, "windowed_biased_attention"):
            out = backend.windowed_biased_attention(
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
                fallback=fallback,
            )
            return out[..., :n_atoms, :, :] if q_pad else out
    if allow_fused and _runtime.is_mlx_tracing() and width == 32:
        from highpairformer.jax import _mlx

        out = _mlx.mark_windowed_attention(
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
        return out[..., :n_atoms, :, :] if q_pad else out
    out = fb(q, k, v, bias, mask, q_bias=q_bias, gate=gate)
    return out[..., :n_atoms, :, :] if q_pad else out


# ---------------------------------------------------------------------------
# Factored SwiGLU gather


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
    if _runtime._mlx_backend() is not None:
        return True
    stage = _runtime._stage_backend()
    if stage is not None:
        fn = getattr(stage, "supports_factored_swiglu_gather", None)
        return bool(fn()) if callable(fn) else False
    return False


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
    if fallback is not True and not _runtime.is_stage_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None and hasattr(backend, "factored_swiglu_gather"):
            return backend.factored_swiglu_gather(
                a, b, c, hq, ca, cb, ids, inv_scale=scale_f, out_dtype=odt, fallback=fallback
            )
    if fallback is not True and _runtime.is_mlx_tracing():
        from highpairformer.jax import _mlx

        return _mlx.mark_factored_swiglu_gather(a, b, c, hq, ca, cb, ids, inv_scale=scale_f, out_dtype=odt, fallback=fb)
    return fb(a, b, c, hq, ca, cb, ids)


# ---------------------------------------------------------------------------
# Weighted rigid alignment (Kabsch / Horn with implicit custom_jvp)


def _jacobi_largest_eigvec(a: list[list[jax.Array]]) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    """Leading eigenvector of a pre-scaled symmetric 4x4 matrix via 5 cyclic Jacobi sweeps (MLX-safe)."""
    zeros = jnp.zeros_like(a[0][0])
    ones = jnp.ones_like(a[0][0])
    v = [[ones if i == j else zeros for j in range(4)] for i in range(4)]
    pairs = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))

    def sweep(
        a_cur: list[list[jax.Array]], v_cur: list[list[jax.Array]]
    ) -> tuple[list[list[jax.Array]], list[list[jax.Array]]]:
        a_cur, v_cur = [row.copy() for row in a_cur], [row.copy() for row in v_cur]
        for p, q in pairs:
            apq = a_cur[p][q]
            active = jnp.abs(apq) > 1e-12
            safe_apq = jnp.where(active, apq, 1.0)
            tau = (a_cur[q][q] - a_cur[p][p]) / (2.0 * safe_apq)
            denom = jnp.abs(tau) + jnp.sqrt(1.0 + tau * tau)
            t = jnp.where(tau >= 0.0, 1.0 / denom, -1.0 / denom)
            t = jnp.where(active, t, 0.0)
            c = jax.lax.rsqrt(1.0 + t * t)
            s = t * c
            a_cur[p][p] = a_cur[p][p] - t * apq
            a_cur[q][q] = a_cur[q][q] + t * apq
            a_cur[p][q] = jnp.where(active, 0.0, apq)
            a_cur[q][p] = a_cur[p][q]
            for r in range(4):
                if r != p and r != q:
                    arp, arq = a_cur[r][p], a_cur[r][q]
                    nrp = c * arp - s * arq
                    nrq = s * arp + c * arq
                    a_cur[r][p] = a_cur[p][r] = nrp
                    a_cur[r][q] = a_cur[q][r] = nrq
            for r in range(4):
                vrp, vrq = v_cur[r][p], v_cur[r][q]
                v_cur[r][p] = c * vrp - s * vrq
                v_cur[r][q] = s * vrp + c * vrq
        return a_cur, v_cur

    a, v = jax.lax.fori_loop(0, 5, lambda _, state: sweep(*state), (a, v))

    best = a[0][0]
    q0, q1, q2, q3 = v[0][0], v[1][0], v[2][0], v[3][0]
    for col in (1, 2, 3):
        dc = a[col][col]
        take = dc > best
        best = jnp.where(take, dc, best)
        q0 = jnp.where(take, v[0][col], q0)
        q1 = jnp.where(take, v[1][col], q1)
        q2 = jnp.where(take, v[2][col], q2)
        q3 = jnp.where(take, v[3][col], q3)
    return q0, q1, q2, q3


def _horn_rotation(cov: jax.Array) -> jax.Array:
    """Proper rotation maximizing ``tr(R^T cov)`` via Horn's 4x4 eigensystem (Jacobi on MLX, ``eigh`` elsewhere)."""
    cov_scale = jnp.max(jnp.abs(cov), axis=(-2, -1))
    degenerate = cov_scale < 1e-30
    safe_scale = jnp.where(degenerate, 1.0, cov_scale)
    cs = jnp.where(degenerate[..., None, None], 0.0, cov / safe_scale[..., None, None])
    c00, c01, c02 = cs[..., 0, 0], cs[..., 0, 1], cs[..., 0, 2]
    c10, c11, c12 = cs[..., 1, 0], cs[..., 1, 1], cs[..., 1, 2]
    c20, c21, c22 = cs[..., 2, 0], cs[..., 2, 1], cs[..., 2, 2]

    k01, k02, k03 = c21 - c12, c02 - c20, c10 - c01
    k12, k13, k23 = c01 + c10, c02 + c20, c12 + c21
    rows = [
        [c00 + c11 + c22, k01, k02, k03],
        [k01, c00 - c11 - c22, k12, k13],
        [k02, k12, -c00 + c11 - c22, k23],
        [k03, k13, k23, -c00 - c11 + c22],
    ]

    if _runtime.is_mlx_tracing() or _runtime._mlx_backend() is not None:
        q0, q1, q2, q3 = _jacobi_largest_eigvec(rows)
    else:
        mat = jnp.stack([jnp.stack(row, axis=-1) for row in rows], axis=-2)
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
    return jnp.where(degenerate[..., None, None], eye3, rot)


@jax.custom_jvp
def _kabsch_rotation(cov: jax.Array) -> jax.Array:
    return _horn_rotation(cov)


@_kabsch_rotation.defjvp
def _kabsch_rotation_jvp(primals: tuple[jax.Array], tangents: tuple[jax.Array]) -> tuple[jax.Array, jax.Array]:
    # Implicit derivative of `R^T C = S = S^T`: `[M omega]_x = R^T dC - dC^T R`, `M = tr(S) I - S`, `dR = R [omega]_x`.
    # The linear map `dC -> dR` is self-adjoint, so JAX's automatic transpose yields the exact implicit VJP as well.
    (cov,) = primals
    (d_cov,) = tangents
    rot = _horn_rotation(cov)
    cov_scale = jnp.max(jnp.abs(cov), axis=(-2, -1))
    degenerate = cov_scale < 1e-30
    safe_scale = jnp.where(degenerate, 1.0, cov_scale)
    cov_s = jnp.where(degenerate[..., None, None], 0.0, cov / safe_scale[..., None, None])

    s = jnp.einsum("...ji,...jk->...ik", rot, cov_s, precision=jax.lax.Precision.HIGHEST)
    s = 0.5 * (s + jnp.swapaxes(s, -1, -2))
    a = s[..., 1, 1] + s[..., 2, 2]
    b = s[..., 0, 0] + s[..., 2, 2]
    c = s[..., 0, 0] + s[..., 1, 1]
    d, e, f = -s[..., 0, 1], -s[..., 0, 2], -s[..., 1, 2]

    c00 = b * c - f * f
    c01 = e * f - d * c
    c02 = d * f - b * e
    c11 = a * c - e * e
    c12 = d * e - a * f
    c22 = a * b - d * d
    det = a * c00 + d * c01 + e * c02
    singular = degenerate | (det <= 1e-6)
    scale_factor = jnp.where(singular, 0.0, 1.0 / jnp.where(singular, 1.0, det)) / safe_scale

    rt_dc = jnp.einsum("...ji,...jk->...ik", rot, d_cov, precision=jax.lax.Precision.HIGHEST)
    r0 = rt_dc[..., 2, 1] - rt_dc[..., 1, 2]
    r1 = rt_dc[..., 0, 2] - rt_dc[..., 2, 0]
    r2 = rt_dc[..., 1, 0] - rt_dc[..., 0, 1]
    u0 = (c00 * r0 + c01 * r1 + c02 * r2) * scale_factor
    u1 = (c01 * r0 + c11 * r1 + c12 * r2) * scale_factor
    u2 = (c02 * r0 + c12 * r1 + c22 * r2) * scale_factor

    zeros = jnp.zeros_like(u0)
    skew = jnp.stack(
        [
            jnp.stack([zeros, -u2, u1], axis=-1),
            jnp.stack([u2, zeros, -u0], axis=-1),
            jnp.stack([-u1, u0, zeros], axis=-1),
        ],
        axis=-2,
    )
    d_rot = jnp.einsum("...ij,...jk->...ik", rot, skew, precision=jax.lax.Precision.HIGHEST)
    return rot, d_rot


def _weighted_rigid_align_reference(
    src: jax.Array,
    dst: jax.Array,
    weights: jax.Array,
    *,
    min_weight: float,
    stop_alignment_gradient: bool = False,
    precision: Any = None,
) -> jax.Array:
    out_dtype = src.dtype
    s = src.astype(jnp.float32)
    d = dst.astype(jnp.float32)
    w = weights.astype(jnp.float32)[..., None]
    denom = jnp.maximum(jnp.sum(w, axis=-2, keepdims=True), min_weight)
    safe_denom = jnp.where(denom > 0.0, denom, 1.0)
    inv = jnp.where(denom > 0.0, 1.0 / safe_denom, 0.0)
    sc = jnp.sum(s * w, axis=-2, keepdims=True) * inv
    dc = jnp.sum(d * w, axis=-2, keepdims=True) * inv
    s0 = s - sc
    d0 = d - dc
    cov = jnp.einsum("...ni,...nj->...ij", w * d0, s0, precision=precision, preferred_element_type=jnp.float32).astype(
        jnp.float32
    )
    rot = _kabsch_rotation(cov)
    if stop_alignment_gradient:
        rot = jax.lax.stop_gradient(rot)
        dc = jax.lax.stop_gradient(dc)
    return (
        jnp.einsum("...ni,...ji->...nj", s0, rot, precision=precision, preferred_element_type=jnp.float32) + dc
    ).astype(out_dtype)


def weighted_rigid_align(
    src: jax.Array,
    dst: jax.Array,
    weights: jax.Array,
    mask: jax.Array | None = None,
    *,
    min_weight: float = 0.0,
    stop_alignment_gradient: bool = False,
    precision: Any = None,
    fallback: bool | None = None,
) -> jax.Array:
    """Align ``src`` onto ``dst`` (``[..., N, 3]``) under nonnegative per-atom ``weights`` (and optional ``mask``)."""
    if src.ndim < 2 or dst.shape != src.shape or src.shape[-1] != 3:
        raise ValueError("src and dst must have matching [..., N, 3] shapes")
    mw = float(min_weight)
    eff_weights = weights if mask is None else weights * mask
    fb = functools.partial(
        _weighted_rigid_align_reference,
        min_weight=mw,
        stop_alignment_gradient=stop_alignment_gradient,
        precision=precision,
    )
    allow_fused = (
        fallback is not True
        and precision in (None, jax.lax.Precision.HIGHEST)
        and not _runtime.is_differentiating()
    )
    if allow_fused and not _runtime.is_stage_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None and hasattr(backend, "weighted_rigid_align"):
            supports = getattr(backend, "supports_weighted_rigid_align", None)
            if supports is None or supports():
                return backend.weighted_rigid_align(
                    src,
                    dst,
                    weights,
                    mask=mask,
                    min_weight=mw,
                    stop_alignment_gradient=stop_alignment_gradient,
                    fallback=fallback,
                )
    if allow_fused and _runtime.is_mlx_tracing():
        from highpairformer.jax import _mlx

        return _mlx.mark_weighted_rigid_align(src, dst, eff_weights, min_weight=mw, fallback=fb)
    return fb(src, dst, eff_weights)


# ---------------------------------------------------------------------------
# Promoted general folding ops


def outer_product_mean(
    a: jax.Array,
    b: jax.Array,
    denom: jax.Array,
    proj_weight: jax.Array | None = None,
    proj_bias: jax.Array | None = None,
    *,
    bias_div_num: bool = False,
    add_to: jax.Array | None = None,
    scale: jax.Array | None = None,
    chunk_size: int | None = None,
    fallback: bool | None = None,
) -> jax.Array:
    """Outer product mean ``(einsum('sic,sjd->ijcd', a, b) / denom)`` with optional projection, bias, scale, and add."""
    allow_fused = (
        fallback is not True
        and jax.config.jax_default_matmul_precision is None
        and not _runtime.is_differentiating()
    )
    if allow_fused and not _runtime.is_stage_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None and hasattr(backend, "outer_product_mean"):
            return backend.outer_product_mean(
                a,
                b,
                denom,
                proj_weight=proj_weight,
                proj_bias=proj_bias,
                bias_div_num=bias_div_num,
                add_to=add_to,
                scale=scale,
                chunk_size=chunk_size,
                fallback=fallback,
            )

    if allow_fused and _runtime.is_mlx_tracing():
        from highpairformer.jax import _mlx

        if a.ndim == 3 and b.ndim == 3 and denom.ndim == 2:
            return _mlx.mark_outer_product_mean(
                a,
                b,
                denom,
                proj_weight,
                proj_bias,
                bias_div_num=bias_div_num,
                add_to=add_to,
                scale=scale,
                chunk_size=chunk_size,
                fallback=lambda aa, ba, da, pw, pb, ad, sc: outer_product_mean(
                    aa,
                    ba,
                    da,
                    proj_weight=pw,
                    proj_bias=pb,
                    bias_div_num=bias_div_num,
                    add_to=ad,
                    scale=sc,
                    chunk_size=chunk_size,
                    fallback=True,
                ),
            )

    if proj_weight is None:
        z = jnp.einsum("sic,sjd->ijcd", a, b, preferred_element_type=jnp.float32)
        out = (z.reshape(*z.shape[:2], -1) / denom[..., None].astype(jnp.float32)).astype(a.dtype)
        if scale is not None:
            out = (out.astype(jnp.float32) * scale.astype(jnp.float32)).astype(out.dtype)
        if add_to is not None:
            return (add_to.astype(jnp.float32) + out.astype(jnp.float32)).astype(add_to.dtype)
        return out

    n_i = int(a.shape[1])
    n_j = int(b.shape[1])
    c_a, c_b = int(a.shape[2]), int(b.shape[2])
    i_chunk = _auto_chunk(n_i, n_j * c_a * c_b * 4, _OPM_CHUNK_BUDGET, chunk_size)
    out_dtype = add_to.dtype if add_to is not None else a.dtype

    def slab(i0: jax.Array | int, sz: int, add_sl: jax.Array | None = None) -> jax.Array:
        a_sl = jax.lax.dynamic_slice_in_dim(a, i0, sz, axis=1)
        d_sl = jax.lax.dynamic_slice_in_dim(denom, i0, sz, axis=0).astype(jnp.float32)[..., None]
        z_sl = jnp.einsum("sic,sjd->ijcd", a_sl, b, preferred_element_type=jnp.float32)
        flat = (z_sl.reshape(sz, n_j, c_a * c_b) / d_sl).astype(a.dtype)
        proj = jnp.einsum("ijk,ok->ijo", flat, proj_weight.astype(flat.dtype), preferred_element_type=jnp.float32)
        if proj_bias is not None:
            b_f32 = proj_bias.astype(jnp.float32)
            proj = proj + (b_f32 / d_sl if bias_div_num else b_f32)
        if scale is not None:
            proj = proj * scale.astype(jnp.float32)
        if add_sl is not None:
            proj = add_sl.astype(jnp.float32) + proj
        return proj.astype(out_dtype)

    if add_to is not None:
        return _update_axis_chunks(add_to, lambda add_sl, i0, sz: slab(i0, sz, add_sl), chunk_size=i_chunk, axis=0)
    return _map_axis_chunks(n_i, slab, chunk_size=i_chunk, axis=0)


def pair_weighted_averaging(
    v: jax.Array,
    w: jax.Array,
    g_logits: jax.Array | None = None,
    *,
    fallback: bool | None = None,
) -> jax.Array:
    """Pair-weighted MSA averaging ``sigmoid(g) * einsum('...hij,...sjhd->...sihd', w, v)`` -> ``[..., S, N, H*D]``."""
    allow_fused = (
        fallback is not True
        and jax.config.jax_default_matmul_precision is None
        and not _runtime.is_differentiating()
    )
    if allow_fused and not _runtime.is_stage_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None and hasattr(backend, "pair_weighted_averaging"):
            return backend.pair_weighted_averaging(v, w, g_logits=g_logits, fallback=fallback)

    if g_logits is None and v.ndim == w.ndim + 2 and v.shape[-3] == 2:
        v_part = v[..., 0, :, :]
        g_part: jax.Array | None = v[..., 1, :, :].reshape(*v.shape[:-3], -1)
    else:
        v_part = v
        g_part = None if g_logits is None else g_logits.reshape(*v.shape[:-2], -1)

    o = jnp.einsum("...hij,...sjhd->...sihd", w.astype(v_part.dtype), v_part).reshape(*v_part.shape[:-2], -1)
    if g_part is None:
        return o
    return jax.nn.sigmoid(g_part.astype(o.dtype)) * o


def pair_bias_projection(
    z: jax.Array,
    norm_weight: jax.Array,
    norm_bias: jax.Array | None,
    linear_weight: jax.Array,
    *,
    eps: float = 1e-5,
    out_dtype: Any = None,
    heads_first: bool = True,
    row_chunk: int | None = None,
    fallback: bool | None = None,
) -> jax.Array:
    """LayerNorm + linear head projection on pair tensor ``z``, optionally moving heads from axis -1 to -3."""
    target_dtype = z.dtype if out_dtype is None else jnp.dtype(out_dtype)
    allow_fused = fallback is not True and jax.config.jax_default_matmul_precision is None
    if allow_fused and not _runtime.is_stage_tracing():
        backend = _runtime.active_kernel_backend()
        if backend is not None and hasattr(backend, "pair_bias_projection"):
            return backend.pair_bias_projection(
                z,
                norm_weight,
                norm_bias,
                linear_weight,
                eps=eps,
                out_dtype=target_dtype,
                heads_first=heads_first,
                row_chunk=row_chunk,
                fallback=fallback,
            )

    nb = jnp.zeros((int(z.shape[-1]),), jnp.float32) if norm_bias is None else norm_bias

    def project(z_in: jax.Array) -> jax.Array:
        ln = _layer_norm(z_in, norm_weight, nb, eps)
        w = linear_weight.astype(ln.dtype)
        return jnp.einsum("...c,hc->...h", ln, w, preferred_element_type=jnp.float32).astype(target_dtype)

    if z.ndim >= 3:
        n_rows = int(z.shape[-3])
        rc = _auto_chunk(n_rows, int(z.shape[-2]) * int(z.shape[-1]) * 4, _PAIR_BIAS_CHUNK_BUDGET, row_chunk)
        out = _map_axis_chunks(
            n_rows,
            lambda i0, sz: project(jax.lax.dynamic_slice_in_dim(z, i0, sz, axis=-3)),
            chunk_size=rc,
            axis=-3,
        )
    else:
        out = project(z)
    return jnp.moveaxis(out, -1, -3) if heads_first else out


def token_atom_mean(
    q: jax.Array,
    index: jax.Array,
    mask: jax.Array,
    *,
    eps: float = 1e-6,
    fallback: bool | None = None,
) -> jax.Array:
    """Masked gather-mean of atom features ``q`` (``[..., N, D]``) into tokens via ``index``/``mask`` (``[M, A]``)."""
    if fallback is not True and not _runtime.is_stage_tracing() and not _runtime.is_differentiating():
        backend = _runtime.active_kernel_backend()
        if backend is not None and hasattr(backend, "token_atom_mean"):
            return backend.token_atom_mean(q, index, mask, eps=eps, fallback=fallback)
    if fallback is not True and not _runtime.is_differentiating() and _runtime.is_mlx_tracing():
        from highpairformer.jax import _mlx

        if q.ndim >= 2 and index.ndim == 2 and mask.shape == index.shape:
            return _mlx.mark_token_atom_mean(
                q,
                index,
                mask,
                eps=eps,
                fallback=lambda qa, idxa, mska: token_atom_mean(qa, idxa, mska, eps=eps, fallback=True),
            )
    m = mask.astype(jnp.float32)
    gathered = jnp.take(q.astype(jnp.float32), index, axis=-2)
    summed = jnp.sum(gathered * m[..., None], axis=-2)
    return (summed / (jnp.sum(m, axis=-1)[:, None] + jnp.float32(eps))).astype(q.dtype)


# ---------------------------------------------------------------------------
# Backend-agnostic pair-block weight structs and planner


@jax.tree_util.register_dataclass
@dataclass(frozen=True, kw_only=True)
class TriMulWeights:
    """Raw parameters for one ``TriangleMultiplication`` (unstacked or stacked along axis 0)."""

    wp_in: jax.Array
    wg_in: jax.Array
    wo: jax.Array
    wg_out: jax.Array
    nw_in: jax.Array
    nb_in: jax.Array
    nw_out: jax.Array
    nb_out: jax.Array
    bp_in: jax.Array | None = None
    bg_in: jax.Array | None = None
    bo: jax.Array | None = None
    bg_out: jax.Array | None = None


class TriAttnWeights(NamedTuple):
    """Raw parameters for one ``TriangleAttention`` (unstacked or stacked along axis 0)."""

    wq: jax.Array
    wk: jax.Array
    wv: jax.Array
    wb: jax.Array
    wg: jax.Array
    wo: jax.Array
    nw: jax.Array
    nb: jax.Array
    bg: jax.Array | None = None
    bo: jax.Array | None = None


class SwiGluWeights(NamedTuple):
    """Raw parameters for one residual SwiGLU transition (unstacked or stacked along axis 0)."""

    w1: jax.Array
    w2: jax.Array
    w3: jax.Array
    nw: jax.Array
    nb: jax.Array


def plan_pair_block(
    z: jax.Array,
    *,
    c_hidden: int | None = None,
    trimul_bias: bool = False,
    n_heads: int | None = None,
    triattn_bias: bool = False,
    swiglu_hidden: int | None = None,
    allow_triattn: bool = True,
    allow_swiglu: bool = True,
    check_small_fp32: bool = False,
    require_all: bool = False,
    eps_tm: float = 1e-5,
    eps_ta: float = 1e-5,
    eps_sw: float = 1e-5,
) -> Any | None:
    """Return a backend-specific ``PairBlockPlan`` when accelerated pair-block kernels apply, else ``None``."""
    if jax.config.jax_default_matmul_precision is not None:
        return None
    for provider in (_runtime.active_kernel_backend(), _runtime._stage_backend()):
        planner = getattr(provider, "plan_pair_block", None)
        if callable(planner):
            return planner(
                z,
                c_hidden=c_hidden,
                trimul_bias=trimul_bias,
                n_heads=n_heads,
                triattn_bias=triattn_bias,
                swiglu_hidden=swiglu_hidden,
                allow_triattn=allow_triattn,
                allow_swiglu=allow_swiglu,
                check_small_fp32=check_small_fp32,
                require_all=require_all,
                eps_tm=eps_tm,
                eps_ta=eps_ta,
                eps_sw=eps_sw,
            )
    return None
