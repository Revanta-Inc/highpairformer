"""Output-only attention with a pair bias and key mask."""

from collections.abc import Callable
from functools import cache, partial
from math import prod

import mlx.core as mx

from highpairformer.mlx._metal import use_metal, with_transforms
from highpairformer.mlx.triattn import _simd_backward, _simd_forward, _simd_lse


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
    if b_outer == 0 or rows == 0:
        return q
    sk = k.shape[2]
    a, b, c = (x.swapaxes(2, 3) for x in (q, k, v))
    bias_5d = bias[:, None]

    def _attend(bs: slice, rs: slice) -> mx.array:
        qi, ki, vi = (x[bs, rs].astype(mx.float32) for x in (a, b, c))
        logits = (qi @ ki.swapaxes(-1, -2)) * scale + bias_5d[bs]
        if has_mask:
            logits = mx.where(keep[bs, rs, None, None, :], logits, -1e9)
        return (mx.softmax(logits, axis=-1) @ vi).astype(dtype)

    # Bound any individual float32 logits tensor across both outer batch and shared rows.
    logits_per_row = max(1, heads * sq * sk)
    batch_chunk = max(1, (1 << 20) // logits_per_row)
    row_chunk = max(1, (1 << 20) // (min(b_outer, batch_chunk) * logits_per_row))
    if batch_chunk >= b_outer and row_chunk >= rows:
        out = _attend(slice(None), slice(None))
    else:
        batch_outs = []
        for b0 in range(0, b_outer, batch_chunk):
            bs = slice(b0, b0 + batch_chunk)
            if row_chunk >= rows:
                batch_outs.append(_attend(bs, slice(None)))
            else:
                row_outs = [_attend(bs, slice(r0, r0 + row_chunk)) for r0 in range(0, rows, row_chunk)]
                batch_outs.append(mx.concatenate(row_outs, axis=1))
        out = batch_outs[0] if len(batch_outs) == 1 else mx.concatenate(batch_outs, axis=0)
    return out.swapaxes(2, 3)


@cache
def _forward(has_mask: bool) -> Callable:
    def metal(q: mx.array, k: mx.array, v: mx.array, bias: mx.array, keep: mx.array, scale: mx.array) -> mx.array:
        return _simd_forward(q, k, v, bias, keep, scale, sequence_major=True, has_mask=has_mask, stats=False)[0]

    def vjp(primals: tuple[mx.array, ...], cotangent: mx.array, output: mx.array) -> tuple[mx.array, ...]:
        q, k, v, bias, keep, scale = primals
        lse = _simd_lse(q, k, bias, keep, scale, sequence_major=True, has_mask=has_mask)
        dq, dk, dv, db = _simd_backward(
            q,
            k,
            v,
            bias,
            keep,
            scale,
            output,
            lse,
            cotangent,
            None,
            sequence_major=True,
            has_mask=has_mask,
            additive_mask=False,
        )
        return dq, dk, dv, db, mx.zeros_like(keep), mx.zeros_like(scale)

    return with_transforms(metal, partial(_reference, has_mask=has_mask), vjp_fn=vjp)


def _reduce_grad_to_shape(grad: mx.array, target_shape: tuple[int, ...]) -> mx.array:
    """Sum a broadcast gradient back to ``target_shape``."""
    if grad.shape == target_shape:
        return grad
    if grad.ndim < len(target_shape):
        grad = grad.reshape((1,) * (len(target_shape) - grad.ndim) + grad.shape)
    lead = grad.ndim - len(target_shape)
    axes: list[int] = list(range(lead)) if lead > 0 else []
    for i, dim in enumerate(target_shape):
        if dim == 1 and grad.shape[lead + i] != 1:
            axes.append(lead + i)
    if axes:
        grad = mx.sum(grad, axis=tuple(axes), keepdims=True)
    return grad.reshape(target_shape)


def _prepare_biased_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None,
    scale: float | None,
) -> tuple[tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array], bool, int, str | None]:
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
    bias_squeezed = (
        bias.reshape(*bias_prefix[:bias_keep], *bias.shape[-3:]) if bias_keep < len(bias_prefix) else bias
    )
    bias_4d = mx.broadcast_to(bias_squeezed.astype(mx.float32), bias_target).reshape(b_outer, heads, sq, sk)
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
    return (*qkv, bias_4d, keep, logit_scale), has_mask, split, reason


def _biased_attention_with_lse(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None = None,
    *,
    scale: float | None = None,
) -> tuple[mx.array, mx.array]:
    """Forward biased attention returning ``(out, lse)`` for JAX ``custom_vjp``."""
    args, has_mask, _, reason = _prepare_biased_attention(q, k, v, bias, mask, scale)
    use_metal(False, reason)
    out, lse, _ = _simd_forward(*args, sequence_major=True, has_mask=has_mask, stats=True)
    batch = q.shape[:-3]
    sq, heads = q.shape[-3], q.shape[-2]
    return out.reshape(q.shape), lse.reshape(*batch, heads, sq, 1)


def _biased_attention_backward(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None,
    out: mx.array,
    lse: mx.array,
    dout: mx.array,
    *,
    scale: float | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Backward biased attention returning ``(dq, dk, dv, dbias)`` matching input shapes and dtypes."""
    args, has_mask, split, reason = _prepare_biased_attention(q, k, v, bias, mask, scale)
    use_metal(False, reason)
    q5 = args[0]
    b_outer, b_shared, sq, heads, _ = q5.shape
    dq5, dk5, dv5, db4 = _simd_backward(
        *args,
        out.astype(q.dtype).reshape(q5.shape),
        lse.reshape(b_outer, b_shared, heads, sq, 1),
        dout.reshape(q5.shape),
        None,
        sequence_major=True,
        has_mask=has_mask,
        additive_mask=False,
    )
    batch = q.shape[:-3]
    sk = k.shape[-3]
    db_full = db4.reshape(*batch[:split], *((1,) * (len(batch) - split)), heads, sq, sk)
    db = _reduce_grad_to_shape(db_full, bias.shape).astype(bias.dtype)
    return (
        dq5.reshape(q.shape),
        dk5.astype(k.dtype).reshape(k.shape),
        dv5.astype(v.dtype).reshape(v.shape),
        db,
    )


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
    args, has_mask, _, reason = _prepare_biased_attention(q, k, v, bias, mask, scale)
    out = _forward(has_mask)(*args) if use_metal(fallback, reason) else _reference(*args, has_mask=has_mask)
    return out.reshape(q.shape)
