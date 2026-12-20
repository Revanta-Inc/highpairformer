"""In-place sliding-window attention with shared pair bias, optional Q bias / sigmoid gate, and Metal backward."""

from collections.abc import Callable
from functools import cache, partial
from math import prod

import mlx.core as mx

from highpairformer.kernels.metal._shaders import WINDOWED_ATTENTION_D32_16Q
from highpairformer.kernels.metal._shaders_extra import (
    WINDOWED_ATTN_BWD_DELTA_SHADER,
    WINDOWED_ATTN_BWD_DKDV_D32_SHADER,
    WINDOWED_ATTN_BWD_DQ_D32_SHADER,
)
from highpairformer.mlx import _metal
from highpairformer.mlx._metal import SIMD_HEADER, metal_kernel, use_metal, with_transforms
from highpairformer.mlx.attention import _reduce_grad_to_shape


@cache
def _windowed_d32_kernel(*, save_lse: bool = False) -> Callable:
    hdr = SIMD_HEADER + ("#define HPF_SAVE_LSE 1\n" if save_lse else "")
    return metal_kernel(
        name="hpf_windowed_biased_attn_d32_16q_lse" if save_lse else "hpf_windowed_biased_attn_d32_16q",
        input_names=["q", "k", "v", "bias", "keep", "q_bias", "gate", "scale"],
        output_names=["out", "lse"] if save_lse else ["out"],
        header=hdr,
        source=WINDOWED_ATTENTION_D32_16Q,
    )


@cache
def _windowed_bwd_delta_kernel() -> Callable:
    return metal_kernel(
        name="hpf_windowed_attn_bwd_delta",
        input_names=["dout", "out"],
        output_names=["delta"],
        source=WINDOWED_ATTN_BWD_DELTA_SHADER,
    )


@cache
def _windowed_bwd_dq_kernel() -> Callable:
    return metal_kernel(
        name="hpf_windowed_attn_bwd_dq_d32",
        input_names=["q", "k", "v", "bias", "keep", "q_bias", "dout", "lse", "delta", "scale"],
        output_names=["dq", "ds_out"],
        source=WINDOWED_ATTN_BWD_DQ_D32_SHADER,
    )


@cache
def _windowed_bwd_dkdv_kernel() -> Callable:
    return metal_kernel(
        name="hpf_windowed_attn_bwd_dkdv_d32",
        input_names=["q", "k", "v", "bias", "keep", "q_bias", "dout", "lse", "ds_in", "scale"],
        output_names=["dk", "dv"],
        source=WINDOWED_ATTN_BWD_DKDV_D32_SHADER,
    )


def _windowed_reference(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    keep: mx.array,
    q_bias: mx.array,
    gate: mx.array,
    scale: mx.array,
    *,
    has_mask: bool,
    has_q_bias: bool,
    has_gate: bool,
) -> mx.array:
    dtype = q.dtype
    b_outer, rows, n_atoms, heads, width = q.shape
    if b_outer == 0 or rows == 0 or n_atoms == 0:
        return q
    nw, _, wq, wk = bias.shape[1:]
    pad_left = (wk - wq) // 2

    qf = q.astype(mx.float32)
    if has_q_bias:
        qf = qf + q_bias.astype(mx.float32).reshape(1, 1, 1, heads, width)
    kf, vf = k.astype(mx.float32), v.astype(mx.float32)

    idx = mx.arange(nw, dtype=mx.int32)[:, None] * wq + mx.arange(wk, dtype=mx.int32)[None, :] - pad_left
    inside = (idx >= 0) & (idx < n_atoms)
    clipped = mx.clip(idx, 0, n_atoms - 1)

    qw = qf.reshape(b_outer, rows, nw, wq, heads, width).swapaxes(3, 4)
    kw, vw = mx.take(kf, clipped, axis=2), mx.take(vf, clipped, axis=2)
    valid = inside[None, None, :, :]
    if has_mask:
        valid = valid & mx.take(keep, clipped, axis=2)
    valid_kv = valid[..., None, None]
    kw = mx.where(valid_kv, kw, 0.0).swapaxes(3, 4)
    vw = mx.where(valid_kv, vw, 0.0).swapaxes(3, 4)

    logits = (qw @ kw.swapaxes(-1, -2)) * scale + bias[:, None].astype(mx.float32)
    logits = mx.where(valid[:, :, :, None, None, :], logits, -1e9)
    any_valid = mx.any(valid, axis=-1)[:, :, :, None, None, None]
    weights = mx.where(any_valid, mx.softmax(logits, axis=-1), 0.0)
    out = (weights @ vw).swapaxes(3, 4).reshape(b_outer, rows, n_atoms, heads, width)
    if has_gate:
        out = out * mx.sigmoid(gate.astype(mx.float32))
    return out.astype(dtype)


def _launch_windowed_fwd(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    keep: mx.array,
    q_bias: mx.array,
    gate: mx.array,
    scale: mx.array,
    *,
    has_mask: bool,
    has_q_bias: bool,
    has_gate: bool,
    save_lse: bool,
) -> list[mx.array]:
    b_outer, rows, n_atoms, heads, _ = q.shape
    nw, wq = bias.shape[1], bias.shape[3]
    q_tiles_per_win = (wq + 31) // 32
    widen_bf16 = q.dtype == mx.bfloat16 and not _metal.gpu_capabilities().dynamic_caching
    return _windowed_d32_kernel(save_lse=save_lse)(
        inputs=[q, k, v, bias, keep, q_bias, gate, scale],
        template=[
            ("T", q.dtype),
            ("HasMask", has_mask),
            ("HasQBias", has_q_bias),
            ("HasGate", has_gate),
            ("WidenBF16", widen_bf16),
        ],
        grid=(64 * nw * q_tiles_per_win, b_outer * rows, heads),
        threadgroup=(64, 1, 1),
        output_shapes=[q.shape, (b_outer, rows, n_atoms, heads)] if save_lse else [q.shape],
        output_dtypes=[q.dtype, mx.float32] if save_lse else [q.dtype],
    )


def _run_windowed_bwd_core(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    keep: mx.array,
    q_bias: mx.array,
    gate: mx.array,
    scale: mx.array,
    out: mx.array,
    lse: mx.array,
    dout: mx.array,
    *,
    has_mask: bool,
    has_q_bias: bool,
    has_gate: bool,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    b_outer, rows, n_atoms, heads, width = q.shape
    nw, _, wq, wk = bias.shape[1:]
    br = b_outer * rows
    dout_c = dout.astype(q.dtype).reshape(q.shape)
    out_c = out.astype(q.dtype).reshape(q.shape)

    if has_gate:
        sig = mx.sigmoid(gate.astype(mx.float32))
        d_gate = (dout_c.astype(mx.float32) * out_c.astype(mx.float32) * (1.0 - sig)).astype(gate.dtype)
        do_attn = (dout_c.astype(mx.float32) * sig).astype(q.dtype)
    else:
        d_gate = mx.zeros_like(gate)
        do_attn = dout_c

    # delta = sum_d(do_attn * out_attn) == sum_d(dout * out) even when gated.
    n_rows_delta = br * n_atoms * heads
    delta = _windowed_bwd_delta_kernel()(
        inputs=[dout_c.reshape(n_rows_delta, width), out_c.reshape(n_rows_delta, width)],
        template=[],
        grid=(32, n_rows_delta, 1),
        threadgroup=(32, min(8, max(1, n_rows_delta)), 1),
        output_shapes=[(n_rows_delta,)],
        output_dtypes=[mx.float32],
    )[0]

    lse_c = lse.astype(mx.float32).reshape(n_rows_delta)
    tg_x = min(32 * n_atoms, 256)
    dq, ds = _windowed_bwd_dq_kernel()(
        inputs=[q, k, v, bias, keep, q_bias, do_attn, lse_c, delta, scale],
        template=[("T", q.dtype), ("HasMask", has_mask), ("HasQBias", has_q_bias)],
        grid=(32 * n_atoms, br, heads),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[q.shape, (br, nw, heads, wq, wk)],
        output_dtypes=[q.dtype, mx.float32],
    )
    dk, dv = _windowed_bwd_dkdv_kernel()(
        inputs=[q, k, v, bias, keep, q_bias, do_attn, lse_c, ds, scale],
        template=[("T", q.dtype), ("HasMask", has_mask), ("HasQBias", has_q_bias)],
        grid=(32 * n_atoms, br, heads),
        threadgroup=(tg_x, 1, 1),
        output_shapes=[k.shape, v.shape],
        output_dtypes=[k.dtype, v.dtype],
    )
    dbias = mx.sum(ds.reshape(b_outer, rows, nw, heads, wq, wk), axis=1)
    dq_bias = mx.sum(dq.astype(mx.float32), axis=(0, 1, 2)) if has_q_bias else mx.zeros_like(q_bias)
    return dq, dk, dv, dbias, mx.zeros_like(keep), dq_bias, d_gate, mx.zeros_like(scale)


@cache
def _windowed_forward(has_mask: bool, has_q_bias: bool, has_gate: bool) -> Callable:
    flags = {"has_mask": has_mask, "has_q_bias": has_q_bias, "has_gate": has_gate}

    def metal(*args: mx.array) -> mx.array:
        return _launch_windowed_fwd(*args, **flags, save_lse=False)[0]

    def vjp(primals: tuple[mx.array, ...], cotangent: mx.array, output: mx.array) -> tuple[mx.array, ...]:
        out_fwd, lse = _launch_windowed_fwd(*primals, **flags, save_lse=True)
        return _run_windowed_bwd_core(*primals, out_fwd, lse, cotangent, **flags)

    return with_transforms(metal, partial(_windowed_reference, **flags), vjp_fn=vjp)


def _normalize_windowed_args(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None,
    *,
    window_queries: int,
    window_keys: int,
    scale: float | None,
    q_bias: mx.array | None,
    gate: mx.array | None,
) -> tuple[tuple[mx.array, ...], int, bool, bool, bool, str | None]:
    if q.ndim < 3 or k.ndim != q.ndim or k.shape != q.shape or v.shape != q.shape:
        raise ValueError("q, k and v must have matching [..., N, H, D] shapes")
    batch = q.shape[:-3]
    n_atoms, heads, width = q.shape[-3:]
    if window_queries < 2 or window_queries % 2 or window_keys < window_queries or window_keys % 2:
        raise ValueError("window_queries and window_keys must be even with window_keys >= window_queries >= 2")
    if n_atoms % window_queries:
        raise ValueError(f"sequence length {n_atoms} must be divisible by window_queries={window_queries}")
    nw = n_atoms // window_queries
    if bias.ndim < 4 or bias.shape[-4:] != (nw, heads, window_queries, window_keys):
        raise ValueError(f"bias trailing shape {bias.shape[-4:]} != {(nw, heads, window_queries, window_keys)}")
    if bias.ndim > len(batch) + 4:
        target = (*batch, nw, heads, window_queries, window_keys)
        raise ValueError(f"bias shape {bias.shape} cannot broadcast to {target}")

    bias_prefix = bias.shape[: max(0, bias.ndim - 4)]
    padded_prefix = (1,) * (len(batch) - len(bias_prefix)) + bias_prefix
    split = len(batch)
    while split > 0 and padded_prefix[split - 1] == 1:
        split -= 1
    b_outer, b_shared = prod(batch[:split]), prod(batch[split:])

    q5 = q.reshape(b_outer, b_shared, n_atoms, heads, width)
    k5 = k.astype(q.dtype).reshape(b_outer, b_shared, n_atoms, heads, width)
    v5 = v.astype(q.dtype).reshape(b_outer, b_shared, n_atoms, heads, width)

    bias_keep = max(0, len(bias_prefix) - (len(batch) - split))
    bias_squeezed = (
        bias.reshape(*bias_prefix[:bias_keep], *bias.shape[-4:]) if bias_keep < len(bias_prefix) else bias
    )
    bias5 = mx.broadcast_to(
        bias_squeezed.astype(mx.float32), (*batch[:split], nw, heads, window_queries, window_keys)
    ).reshape(b_outer, nw, heads, window_queries, window_keys)

    has_mask = mask is not None
    keep = (
        mx.array([[[True]]])
        if mask is None
        else mx.broadcast_to(mask != 0, (*batch, n_atoms)).reshape(b_outer, b_shared, n_atoms)
    )
    has_q_bias = q_bias is not None
    qb = mx.zeros((1,), dtype=mx.float32) if q_bias is None else q_bias.astype(mx.float32).reshape(heads, width)

    has_gate = gate is not None
    if gate is not None:
        if gate.shape != q.shape:
            raise ValueError(f"gate shape {gate.shape} must match q shape {q.shape}")
        gate5 = gate.astype(q.dtype).reshape(b_outer, b_shared, n_atoms, heads, width)
    else:
        gate5 = mx.zeros((1,), dtype=q.dtype)

    logit_scale = mx.array([width**-0.5 if scale is None else float(scale)], dtype=mx.float32)
    reason = None
    if q.dtype not in (mx.float32, mx.float16, mx.bfloat16) or width != 32 or not q.size:
        reason = "Metal windowed attention requires nonempty float32/float16/bfloat16 inputs with head width 32"
    elif b_outer * b_shared >= 2**31:
        reason = "windowed attention batch exceeds Metal limits"
    return (q5, k5, v5, bias5, keep, qb, gate5, logit_scale), split, has_mask, has_q_bias, has_gate, reason


def windowed_biased_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None = None,
    *,
    window_queries: int,
    window_keys: int,
    scale: float | None = None,
    q_bias: mx.array | None = None,
    gate: mx.array | None = None,
    fallback: bool | None = None,
) -> mx.array:
    """In-place sliding-window attention over ``[..., N, H, D]`` with bias ``[..., NW, H, W, WK]``.

    Reads K and V directly from ungathered ``[..., N, H, D]`` tensors without allocating
    windowed copies, optionally fusing ``+ q_bias`` and ``* sigmoid(gate)``, with O(N*W)
    Metal backward for D == 32.
    """
    args, _split, has_mask, has_q_bias, has_gate, reason = _normalize_windowed_args(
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
    if use_metal(fallback, reason):
        out = _windowed_forward(has_mask, has_q_bias, has_gate)(*args)
    else:
        out = _windowed_reference(*args, has_mask=has_mask, has_q_bias=has_q_bias, has_gate=has_gate)
    return out.reshape(q.shape)


def windowed_biased_attention_with_lse(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None = None,
    *,
    window_queries: int,
    window_keys: int,
    scale: float | None = None,
    q_bias: mx.array | None = None,
    gate: mx.array | None = None,
) -> tuple[mx.array, mx.array] | None:
    """Forward Metal windowed attention returning ``(out, lse)``, or ``None`` if unsupported."""
    args, _split, has_mask, has_q_bias, has_gate, reason = _normalize_windowed_args(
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
    if not use_metal(None, reason):
        return None
    out, lse = _launch_windowed_fwd(
        *args, has_mask=has_mask, has_q_bias=has_q_bias, has_gate=has_gate, save_lse=True
    )
    return out.reshape(q.shape), lse.reshape(*q.shape[:-1])


def windowed_biased_attention_backward(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None,
    out: mx.array,
    lse: mx.array,
    dout: mx.array,
    *,
    window_queries: int,
    window_keys: int,
    scale: float | None = None,
    q_bias: mx.array | None = None,
    gate: mx.array | None = None,
    dbias_shape: tuple[int, ...] | None = None,
    dq_bias_shape: tuple[int, ...] | None = None,
    dgate_shape: tuple[int, ...] | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array | None, mx.array | None] | None:
    """Fused O(N*W) Metal backward returning ``(dq, dk, dv, dbias, dq_bias, dgate)``, or ``None`` if unsupported."""
    args, split, has_mask, has_q_bias, has_gate, reason = _normalize_windowed_args(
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
    if not use_metal(None, reason):
        return None
    q5, k5, v5, bias5, keep, qb, gate5, logit_scale = args
    batch = q.shape[:-3]
    b_outer, b_shared, n_atoms, heads, _ = q5.shape
    nw, _, wq, wk = bias5.shape[1:]
    # When dbias_shape preserves axes inside batch[split:] (e.g. vmapped unbatched bias),
    # avoid collapsing them inside _run_windowed_bwd_core by lifting split to len(batch).
    target_db = bias.shape if dbias_shape is None else dbias_shape
    if target_db != bias.shape and split < len(batch):
        b_outer, b_shared, split = prod(batch), 1, len(batch)
        q5 = q.reshape(b_outer, 1, n_atoms, heads, 32)
        k5 = k.astype(q.dtype).reshape(b_outer, 1, n_atoms, heads, 32)
        v5 = v.astype(q.dtype).reshape(b_outer, 1, n_atoms, heads, 32)
        bias5 = mx.broadcast_to(bias.astype(mx.float32), (*batch, nw, heads, wq, wk)).reshape(
            b_outer, nw, heads, wq, wk
        )
        if has_mask:
            keep = keep.reshape(b_outer, 1, n_atoms)
        if has_gate:
            gate5 = gate5.reshape(b_outer, 1, n_atoms, heads, 32)

    dq, dk, dv, dbias5, _dk, dqb, dg5, _ds = _run_windowed_bwd_core(
        q5,
        k5,
        v5,
        bias5,
        keep,
        qb,
        gate5,
        logit_scale,
        out.reshape(q5.shape),
        lse.reshape(b_outer, b_shared, n_atoms, heads),
        dout.reshape(q5.shape),
        has_mask=has_mask,
        has_q_bias=has_q_bias,
        has_gate=has_gate,
    )
    # Place trailing singleton dims for batch[split:] so axis alignment matches batch + bias dims.
    db_full = dbias5.reshape(*batch[:split], *((1,) * (len(batch) - split)), nw, heads, wq, wk)
    dbias = _reduce_grad_to_shape(db_full, target_db).astype(bias.dtype)

    dq_out = dq.reshape(q.shape)
    dqb_out: mx.array | None = None
    if q_bias is not None:
        target_dqb = q_bias.shape if dq_bias_shape is None else dq_bias_shape
        if len(target_dqb) > 2:
            dqb_full = mx.sum(dq_out.astype(mx.float32), axis=-3)
            dqb_out = _reduce_grad_to_shape(dqb_full, target_dqb).astype(q_bias.dtype)
        else:
            dqb_out = dqb.reshape(target_dqb).astype(q_bias.dtype)

    dg_out: mx.array | None = None
    if gate is not None:
        target_dg = gate.shape if dgate_shape is None else dgate_shape
        dg_out = _reduce_grad_to_shape(dg5.reshape(q.shape), target_dg).astype(gate.dtype)

    return dq_out, dk.reshape(k.shape), dv.reshape(v.shape), dbias, dqb_out, dg_out
