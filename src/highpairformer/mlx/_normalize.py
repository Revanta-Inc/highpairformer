"""Layer normalization ops and Metal kernels for Pairformer streams."""

from collections.abc import Callable
from functools import cache, partial

import mlx.core as mx

from highpairformer.kernels.metal._shaders import LN_BWD, LN_HALF, NORMALIZE
from highpairformer.mlx._metal import metal_kernel, with_transforms


def _layer_norm_f32(x: mx.array, weight: mx.array, bias: mx.array, eps: mx.array) -> mx.array:
    xf = x.astype(mx.float32)
    centered = xf - xf.mean(axis=-1, keepdims=True)
    return centered * mx.rsqrt(mx.square(centered).mean(axis=-1, keepdims=True) + eps) * weight + bias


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
    return metal_kernel(
        name="hpf_triangle_layer_norm",
        input_names=["x", "weight", "bias", "eps", "update"],
        output_names=["out"],
        source=NORMALIZE,
    )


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
    arr = x.swapaxes(-1, -2) if channel_first else x
    return _layer_norm_f32(arr, weight, bias, eps).astype(x.dtype).astype(out_dtype)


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
    return metal_kernel(
        name="hpf_ln_half",
        input_names=["x", "update", "nw", "nb", "eps"],
        output_names=["out"],
        source=LN_HALF,
    )


@cache
def _ln_fwd_stats_kernel() -> Callable:
    return metal_kernel(
        name="hpf_ln_fwd_stats",
        input_names=["x", "update", "nw", "nb", "eps"],
        output_names=["out", "mean_out", "rstd_out"],
        header="#define HPF_LN_STATS 1\n",
        source=LN_HALF,
    )


@cache
def _ln_bwd_kernel() -> Callable:
    return metal_kernel(
        name="hpf_ln_bwd",
        input_names=["x", "update", "mean", "rstd", "nw", "dxn", "dout"],
        output_names=["dx", "dnw_partial", "dnb_partial"],
        source=LN_BWD,
    )


def ln_fwd_stats(
    x2d: mx.array,
    weight: mx.array,
    bias: mx.array,
    eps: mx.array,
    update: mx.array | None = None,
    *,
    out_dtype: mx.Dtype | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Apply fused LayerNorm over `[rows, c]` (`0 < c <= 1024`), returning `(out, mean, rstd)`."""
    rows, c = x2d.shape
    out_dt = x2d.dtype if out_dtype is None else out_dtype
    u_in = mx.zeros((1,), dtype=x2d.dtype) if update is None else update
    out, mean, rstd = _ln_fwd_stats_kernel()(
        inputs=[x2d, u_in, weight, bias, eps],
        template=[("O", out_dt), ("C", c), ("HasUpdate", update is not None)],
        grid=(128, (rows + 3) // 4, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, c), (rows,), (rows,)],
        output_dtypes=[out_dt, mx.float32, mx.float32],
    )
    return out, mean, rstd


def ln_bwd(
    x2d: mx.array,
    mean: mx.array,
    rstd: mx.array,
    weight: mx.array,
    dxn: mx.array,
    *,
    update: mx.array | None = None,
    dout: mx.array | None = None,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused LayerNorm (+ optional residual add) backward over `[rows, c]` (`0 < c <= 1024`)."""
    rows, c = x2d.shape
    groups = min(256, max(1, (rows + 3) // 4))
    u_in = mx.zeros((1,), dtype=x2d.dtype) if update is None else update
    dout_in = mx.zeros((1,), dtype=x2d.dtype) if dout is None else dout
    dx, dnw_partial, dnb_partial = _ln_bwd_kernel()(
        inputs=[x2d, u_in, mean, rstd, weight, dxn, dout_in],
        template=[
            ("T", x2d.dtype),
            ("C", c),
            ("HasUpdate", update is not None),
            ("HasResidual", dout is not None),
        ],
        grid=(128, groups, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, c), (groups, c), (groups, c)],
        output_dtypes=[x2d.dtype, mx.float32, mx.float32],
    )
    return dx, mx.sum(dnw_partial, axis=0), mx.sum(dnb_partial, axis=0)


@cache
def _ln_half_op(has_update: bool, out_dtype: mx.Dtype | None = None) -> Callable:
    def metal(x2d: mx.array, u_in: mx.array, weight: mx.array, bias: mx.array, eps: mx.array) -> mx.array:
        rows, c = x2d.shape
        out_dt = x2d.dtype if out_dtype is None else out_dtype
        return _ln_half_kernel()(
            inputs=[x2d, u_in, weight, bias, eps],
            template=[("O", out_dt), ("C", c), ("HasUpdate", has_update)],
            grid=(128, (rows + 3) // 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, c)],
            output_dtypes=[out_dt],
        )[0]

    def reference(x2d: mx.array, u_in: mx.array, weight: mx.array, bias: mx.array, eps: mx.array) -> mx.array:
        out_dt = x2d.dtype if out_dtype is None else out_dtype
        stream = x2d + u_in if has_update else x2d
        return _layer_norm_f32(stream, weight, bias, eps).astype(out_dt)

    def vjp(primals: tuple[mx.array, ...], cotangent: mx.array, output: mx.array) -> tuple[mx.array, ...]:
        x2d, u_in, weight, bias, eps = primals
        upd = u_in if has_update else None
        _, mean, rstd = ln_fwd_stats(x2d, weight, bias, eps, update=upd, out_dtype=output.dtype)
        dx, dnw, dnb = ln_bwd(x2d, mean, rstd, weight, cotangent, update=upd)
        return dx, dx if has_update else mx.zeros_like(u_in), dnw, dnb, mx.zeros_like(eps)

    return with_transforms(metal, reference, vjp_fn=vjp)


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
