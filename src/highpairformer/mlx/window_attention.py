"""In-place sliding-window attention with shared pair bias and optional Q bias / sigmoid gate."""

from collections.abc import Callable
from functools import cache, partial
from math import prod

import mlx.core as mx

from highpairformer.kernels.metal._shaders import WINDOWED_ATTENTION_D32_16Q
from highpairformer.mlx import _metal
from highpairformer.mlx._metal import SIMD_HEADER, metal_kernel, use_metal, with_transforms


@cache
def _windowed_d32_kernel() -> Callable:
    return metal_kernel(
        name="hpf_windowed_biased_attn_d32_16q",
        input_names=["q", "k", "v", "bias", "keep", "q_bias", "gate", "scale"],
        output_names=["out"],
        header=SIMD_HEADER,
        source=WINDOWED_ATTENTION_D32_16Q,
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
    nw = bias.shape[1]
    wq = bias.shape[3]
    wk = bias.shape[4]
    pad_left = (wk - wq) // 2

    qf = q.astype(mx.float32)
    if has_q_bias:
        qf = qf + q_bias.astype(mx.float32).reshape(1, 1, 1, heads, width)
    kf = k.astype(mx.float32)
    vf = v.astype(mx.float32)

    idx = mx.arange(nw, dtype=mx.int32)[:, None] * wq + mx.arange(wk, dtype=mx.int32)[None, :] - pad_left
    inside = (idx >= 0) & (idx < n_atoms)
    clipped = mx.clip(idx, 0, n_atoms - 1)

    qw = qf.reshape(b_outer, rows, nw, wq, heads, width).swapaxes(3, 4)  # [Bo, R, NW, H, W, D]
    kw = mx.take(kf, clipped, axis=2)  # [Bo, R, NW, WK, H, D]
    vw = mx.take(vf, clipped, axis=2)
    valid = inside[None, None, :, :]
    if has_mask:
        valid = valid & mx.take(keep, clipped, axis=2)
    valid_kv = valid[..., None, None]
    kw = mx.where(valid_kv, kw, 0.0).swapaxes(3, 4)  # [Bo, R, NW, H, WK, D]
    vw = mx.where(valid_kv, vw, 0.0).swapaxes(3, 4)

    logits = (qw @ kw.swapaxes(-1, -2)) * scale + bias[:, None].astype(mx.float32)
    logits = mx.where(valid[:, :, :, None, None, :], logits, -1e9)
    any_valid = mx.any(valid, axis=-1)[:, :, :, None, None, None]
    weights = mx.where(any_valid, mx.softmax(logits, axis=-1), 0.0)
    out = (weights @ vw).swapaxes(3, 4).reshape(b_outer, rows, n_atoms, heads, width)
    if has_gate:
        out = out * mx.sigmoid(gate.astype(mx.float32))
    return out.astype(dtype)


@cache
def _windowed_forward(has_mask: bool, has_q_bias: bool, has_gate: bool) -> Callable:
    kernel = _windowed_d32_kernel()

    def metal(
        q: mx.array,
        k: mx.array,
        v: mx.array,
        bias: mx.array,
        keep: mx.array,
        q_bias: mx.array,
        gate: mx.array,
        scale: mx.array,
    ) -> mx.array:
        b_outer, rows, _n_atoms, heads, _ = q.shape
        nw = bias.shape[1]
        wq = bias.shape[3]
        q_tiles_per_win = (wq + 31) // 32
        widen_bf16 = q.dtype == mx.bfloat16 and not _metal.gpu_capabilities().dynamic_caching
        return kernel(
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
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )[0]

    return with_transforms(
        metal,
        partial(_windowed_reference, has_mask=has_mask, has_q_bias=has_q_bias, has_gate=has_gate),
    )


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
    windowed copies, optionally fusing ``+ q_bias`` and ``* sigmoid(gate)``.
    """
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
    b_outer = prod(batch[:split])
    b_shared = prod(batch[split:])

    q5 = mx.contiguous(q.reshape(b_outer, b_shared, n_atoms, heads, width))
    k5 = mx.contiguous(k.astype(q.dtype).reshape(b_outer, b_shared, n_atoms, heads, width))
    v5 = mx.contiguous(v.astype(q.dtype).reshape(b_outer, b_shared, n_atoms, heads, width))

    bias_keep = max(0, len(bias_prefix) - (len(batch) - split))
    bias_squeezed = (
        bias.reshape(*bias_prefix[:bias_keep], *bias.shape[-4:]) if bias_keep < len(bias_prefix) else bias
    )
    bias5 = mx.contiguous(
        mx.broadcast_to(bias_squeezed.astype(mx.float32), (*batch[:split], nw, heads, window_queries, window_keys))
        .reshape(b_outer, nw, heads, window_queries, window_keys)
    )

    has_mask = mask is not None
    keep = (
        mx.array([[[True]]])
        if mask is None
        else mx.contiguous(mx.broadcast_to(mask != 0, (*batch, n_atoms)).reshape(b_outer, b_shared, n_atoms))
    )

    has_q_bias = q_bias is not None
    qb = (
        mx.zeros((1,), dtype=mx.float32)
        if q_bias is None
        else mx.contiguous(q_bias.astype(mx.float32).reshape(heads, width))
    )

    has_gate = gate is not None
    if gate is not None:
        if gate.shape != q.shape:
            raise ValueError(f"gate shape {gate.shape} must match q shape {q.shape}")
        gate5 = mx.contiguous(gate.astype(q.dtype).reshape(b_outer, b_shared, n_atoms, heads, width))
    else:
        gate5 = mx.zeros((1,), dtype=q.dtype)

    logit_scale = mx.array([width**-0.5 if scale is None else float(scale)], dtype=mx.float32)

    reason = None
    if q.dtype not in (mx.float32, mx.float16, mx.bfloat16) or width != 32 or not q.size:
        reason = "Metal windowed attention requires nonempty float32/float16/bfloat16 inputs with head width 32"
    elif b_outer * b_shared >= 2**31:
        reason = "windowed attention batch exceeds Metal limits"

    args = (q5, k5, v5, bias5, keep, qb, gate5, logit_scale)
    if use_metal(fallback, reason):
        out = _windowed_forward(has_mask, has_q_bias, has_gate)(*args)
    else:
        out = _windowed_reference(*args, has_mask=has_mask, has_q_bias=has_q_bias, has_gate=has_gate)
    return out.reshape(q.shape)
