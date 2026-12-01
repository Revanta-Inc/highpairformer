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
    a, b, c = (x.swapaxes(2, 3).astype(mx.float32) for x in (q, k, v))
    logits = a @ b.swapaxes(-1, -2) * scale + bias[:, None]
    if has_mask:
        logits = mx.where(keep[:, :, None, None, :], logits, -1e9)
    return (mx.softmax(logits, axis=-1) @ c).swapaxes(2, 3).astype(q.dtype)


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
    qkv = (
        q.reshape(size, 1, sq, heads, width),
        k.astype(q.dtype).reshape(size, 1, sk, heads, width),
        v.astype(q.dtype).reshape(size, 1, sk, heads, width),
    )
    bias = mx.broadcast_to(bias.astype(mx.float32), (*batch, heads, sq, sk)).reshape(size, heads, sq, sk)
    has_mask = mask is not None
    keep = mx.array([[[True]]]) if mask is None else mx.broadcast_to(mask != 0, (*batch, 1, 1, sk)).reshape(size, 1, sk)
    logit_scale = mx.array(width**-0.5 if scale is None else scale, mx.float32)
    reason = None
    if q.dtype not in (mx.float32, mx.float16, mx.bfloat16) or width > 128 or not q.size:
        reason = "Metal attention requires nonempty float32, float16 or bfloat16 inputs and head width up to 128"
    elif max(q.size, k.size, bias.size) >= 2**32:
        reason = "attention tensor too large for Metal's 32-bit offsets"
    args = (*qkv, bias, keep, logit_scale)
    out = _forward(has_mask)(*args) if use_metal(fallback, reason) else _reference(*args, has_mask=has_mask)
    return out.reshape(q.shape)
