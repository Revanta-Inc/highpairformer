"""Output-only attention with a pair bias and key mask."""

from collections.abc import Callable
from functools import cache, partial
from math import prod

import mlx.core as mx

from highpairformer.mlx._metal import use_metal, with_transforms
from highpairformer.mlx.triattn import _simd_forward


def _reference(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    keep: mx.array,
    scale: mx.array,
    *,
    has_mask: bool,
) -> mx.array:
    dtype = q.dtype
    b_outer, rows, sq, heads, _ = q.shape
    sk = k.shape[2]
    a, b, c = (x.swapaxes(2, 3) for x in (q, k, v))
    bias_5d = bias[:, None]
    # Bound the size of any individual float32 logits tensor for fallback and pullback.
    logits_per_row = max(1, heads * sq * sk)
    if rows > 1:
        row_chunk = max(1, (1 << 20) // max(1, b_outer * logits_per_row))
        chunks = []
        for start in range(0, rows, row_chunk):
            stop = start + row_chunk
            qi, ki, vi = (x[:, start:stop].astype(mx.float32) for x in (a, b, c))
            logits = (qi @ ki.swapaxes(-1, -2)) * scale + bias_5d
            if has_mask:
                logits = mx.where(keep[:, start:stop, None, None, :], logits, -1e9)
            chunks.append((mx.softmax(logits, axis=-1) @ vi).astype(dtype))
        out = mx.concatenate(chunks, axis=1) if chunks else a
    elif b_outer > 1 and b_outer * logits_per_row > (1 << 20):
        batch_chunk = max(1, (1 << 20) // logits_per_row)
        chunks = []
        for start in range(0, b_outer, batch_chunk):
            stop = start + batch_chunk
            qi, ki, vi = (x[start:stop].astype(mx.float32) for x in (a, b, c))
            logits = (qi @ ki.swapaxes(-1, -2)) * scale + bias_5d[start:stop]
            if has_mask:
                logits = mx.where(keep[start:stop, :, None, None, :], logits, -1e9)
            chunks.append((mx.softmax(logits, axis=-1) @ vi).astype(dtype))
        out = mx.concatenate(chunks, axis=0) if chunks else a
    else:
        logits = (a.astype(mx.float32) @ b.astype(mx.float32).swapaxes(-1, -2)) * scale + bias_5d
        if has_mask:
            logits = mx.where(keep[:, :, None, None, :], logits, -1e9)
        out = (mx.softmax(logits, axis=-1) @ c.astype(mx.float32)).astype(dtype)
    return out.swapaxes(2, 3)


@cache
def _forward(has_mask: bool) -> Callable:
    def metal(q: mx.array, k: mx.array, v: mx.array, bias: mx.array, keep: mx.array, scale: mx.array) -> mx.array:
        return _simd_forward(q, k, v, bias, keep, scale, sequence_major=True, has_mask=has_mask, stats=False)[0]

    return with_transforms(metal, partial(_reference, has_mask=has_mask))


def biased_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None = None,
    *,
    scale: float | None = None,
    fallback: bool | None = None,
) -> mx.array:
    """Attend over [..., S, H, D] with bias [..., H, S_q, S_k] and a key mask.

    Bias and the optional key mask [..., 1, 1, S_k] broadcast across the
    batch. The output uses q's shape and dtype. Pass scale=1 for a query
    that already carries the logit scale.
    """
    if q.ndim < 3 or k.ndim != q.ndim or k.shape != v.shape:
        raise ValueError("q, k and v must be [..., S, H, D], and k and v must match")
    batch = q.shape[:-3]
    sq, heads, width = q.shape[-3:]
    sk = k.shape[-3]
    if k.shape[:-3] != batch or k.shape[-2:] != (heads, width) or not sk or not width:
        raise ValueError("inputs must share their batch, heads and positive width, with at least one key")
    size = prod(batch)
    # Keep trailing batch dimensions over which `bias` is broadcast in `rows` so Metal
    # shares one bias slice across those rows instead of materializing a contiguous copy.
    if bias.ndim > len(batch) + 3:
        raise ValueError(f"bias shape {bias.shape} cannot broadcast to {(*batch, heads, sq, sk)}")
    bias_prefix = bias.shape[: max(0, bias.ndim - 3)]
    padded_prefix = (1,) * (len(batch) - len(bias_prefix)) + bias_prefix
    split = len(batch)
    while split > 0 and padded_prefix[split - 1] == 1:
        split -= 1
    b_outer = prod(batch[:split])
    b_shared = prod(batch[split:])
    qkv = (
        q.reshape(b_outer, b_shared, sq, heads, width),
        k.astype(q.dtype).reshape(b_outer, b_shared, sk, heads, width),
        v.astype(q.dtype).reshape(b_outer, b_shared, sk, heads, width),
    )
    bias_target = (*batch[:split], heads, sq, sk)
    bias_keep = max(0, len(bias_prefix) - (len(batch) - split))
    if bias_keep < len(bias_prefix):
        # Validate trailing broadcast dims (all size 1) and squeeze them before broadcasting.
        mx.broadcast_shapes(bias.shape, (*batch, heads, sq, sk))
        bias_squeezed = bias.reshape(*bias_prefix[:bias_keep], *bias.shape[-3:])
    else:
        bias_squeezed = bias
    bias = mx.broadcast_to(bias_squeezed.astype(mx.float32), bias_target).reshape(b_outer, heads, sq, sk)
    has_mask = mask is not None
    keep = (
        mx.array([[[True]]])
        if mask is None
        else mx.broadcast_to(mask != 0, (*batch, 1, 1, sk)).reshape(b_outer, b_shared, sk)
    )
    logit_scale = mx.array(width**-0.5 if scale is None else scale, mx.float32)
    reason = None
    if q.dtype not in (mx.float32, mx.float16, mx.bfloat16) or width > 128 or not q.size:
        reason = "Metal attention requires nonempty float32, float16 or bfloat16 inputs and head width up to 128"
    elif size >= 2**31 or sq >= 2**29:
        reason = "attention grid dimensions exceed Metal limits"
    args = (*qkv, bias, keep, logit_scale)
    out = _forward(has_mask)(*args) if use_metal(fallback, reason) else _reference(*args, has_mask=has_mask)
    return out.reshape(q.shape)
