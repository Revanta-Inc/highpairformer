"""Layer norm that rounds once before the float32 projections."""

from collections.abc import Callable
from functools import cache, partial
from typing import cast

import mlx.core as mx

from highpairformer.kernels.metal._shaders import LN_HALF as _LN_HALF
from highpairformer.kernels.metal._shaders import NORMALIZE as _NORMALIZE
from highpairformer.mlx._metal import with_transforms


def adaptive_layer_norm(x: mx.array, scale: mx.array, shift: mx.array, *, eps: float = 1e-5) -> mx.array:
    """Normalize the last axis of x, then apply broadcastable conditioning scale and shift.

    The caller supplies the multiplicative scale, including any desired activation.
    Keeping the affine operation in the MLX graph lets a compiled caller fuse it
    with the operations that produce or consume the conditioning.
    """
    if x.ndim == 0 or not x.shape[-1]:
        raise ValueError("adaptive_layer_norm requires a nonempty feature axis")
    if mx.broadcast_shapes(x.shape, scale.shape, shift.shape) != x.shape:
        raise ValueError(f"scale and shift must broadcast to the input shape {x.shape}")
    if scale.shape == shift.shape == (x.shape[-1],) and x.dtype == scale.dtype == shift.dtype == mx.float32:
        return mx.fast.layer_norm(x, scale, shift, eps)
    return mx.fast.layer_norm(x, None, None, eps) * scale + shift


@cache
def _kernel() -> Callable:
    kernel = mx.fast.metal_kernel(
        name="hpf_triangle_layer_norm",
        input_names=["x", "weight", "bias", "eps", "update"],
        output_names=["out"],
        source=_NORMALIZE,
    )
    return cast(Callable, kernel)


def normalize_reference(
    x: mx.array,
    weight: mx.array,
    bias: mx.array,
    eps: mx.array,
    update: mx.array | None = None,
    *,
    channel_first: bool,
    out_dtype: mx.Dtype,
) -> mx.array:
    if update is not None:
        x = x + update
    xf = (x.swapaxes(-1, -2) if channel_first else x).astype(mx.float32)
    centered = xf - xf.mean(axis=-1, keepdims=True)
    scale = mx.rsqrt(mx.square(centered).mean(axis=-1, keepdims=True) + eps)
    return (centered * scale * weight + bias).astype(x.dtype).astype(out_dtype)


@cache
def normalize(channel_first: bool, *, out_dtype: mx.Dtype = mx.float32) -> Callable:
    def metal(x: mx.array, weight: mx.array, bias: mx.array, eps: mx.array, update: mx.array | None = None) -> mx.array:
        batch = x.shape[0]
        channels, positions = (x.shape[1], x.shape[2]) if channel_first else (x.shape[2], x.shape[1])
        if channel_first:
            grid = ((positions + 31) // 32 * 32, 4, batch)
            group = (32, 4, 1)
        else:
            grid = (32, positions, batch)
            group = (32, min(positions, 4), 1)
        return _kernel()(
            inputs=[x, weight, bias, eps, mx.array([0], dtype=x.dtype) if update is None else update],
            template=[
                ("T", x.dtype),
                ("O", out_dtype),
                ("C", channels),
                ("ChannelFirst", channel_first),
                ("HasUpdate", update is not None),
            ],
            grid=grid,
            threadgroup=group,
            output_shapes=[(batch, positions, channels)],
            output_dtypes=[out_dtype],
        )[0]

    return with_transforms(metal, partial(normalize_reference, channel_first=channel_first, out_dtype=out_dtype))


@cache
def _ln_half_kernel() -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_ln_half",
            input_names=["x", "update", "nw", "nb", "eps"],
            output_names=["out"],
            source=_LN_HALF,
        ),
    )


@cache
def _ln_half_op(has_update: bool, out_dtype: mx.Dtype | None = None) -> Callable:
    def metal(x2d: mx.array, u_in: mx.array, weight: mx.array, bias: mx.array, eps: mx.array) -> mx.array:
        rows, c = x2d.shape
        out_dt = x2d.dtype if out_dtype is None else out_dtype
        return _ln_half_kernel()(
            inputs=[x2d, u_in, weight, bias, eps],
            template=[("T", x2d.dtype), ("O", out_dt), ("C", c), ("HasUpdate", has_update)],
            grid=(128, (rows + 3) // 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, c)],
            output_dtypes=[out_dt],
        )[0]

    def reference(x2d: mx.array, u_in: mx.array, weight: mx.array, bias: mx.array, eps: mx.array) -> mx.array:
        out_dt = x2d.dtype if out_dtype is None else out_dtype
        stream = x2d + u_in if has_update else x2d
        xf = stream.astype(mx.float32)
        centered = xf - xf.mean(axis=-1, keepdims=True)
        scale = mx.rsqrt(mx.square(centered).mean(axis=-1, keepdims=True) + eps)
        return (centered * scale * weight + bias).astype(out_dt)

    return with_transforms(metal, reference)


def ln_half(
    x2d: mx.array,
    weight: mx.array,
    bias: mx.array,
    eps: mx.array,
    update: mx.array | None = None,
    *,
    out_dtype: mx.Dtype | None = None,
) -> mx.array:
    """Apply fused fp16/bf16 LayerNorm (FP32 stats) over `[rows, c]` (`c % 32 == 0, c <= 1024`)."""
    u_in = mx.zeros((1,), dtype=x2d.dtype) if update is None else update
    return _ln_half_op(update is not None, out_dtype)(x2d, u_in, weight, bias, eps)
