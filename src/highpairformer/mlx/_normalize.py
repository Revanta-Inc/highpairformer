"""Layer norm that rounds once before the float32 projections."""

from collections.abc import Callable
from functools import cache, partial
from typing import cast

import mlx.core as mx

from highpairformer.kernels.metal._shaders import NORMALIZE as _NORMALIZE
from highpairformer.mlx._metal import with_transforms


@cache
def _kernel() -> Callable:
    kernel = mx.fast.metal_kernel(
        name="hpf_triangle_layer_norm",
        input_names=["x", "weight", "bias", "eps", "update"],
        output_names=["out"],
        source=_NORMALIZE,
    )
    return cast(Callable, kernel)


def _reference(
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
            grid = (positions * 32, 1, batch)
            group = (min(positions * 32, 128), 1, 1)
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

    return with_transforms(metal, partial(_reference, channel_first=channel_first, out_dtype=out_dtype))
