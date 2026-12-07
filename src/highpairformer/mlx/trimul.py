"""Gated triangle multiplication with fused Metal projections and packing."""

from collections.abc import Callable
from functools import cache, partial
from math import prod
from typing import cast

import mlx.core as mx

from highpairformer.kernels.metal._shaders import (
    LN_CHFIRST_HALF,
    LN_HALF,
    TRIMUL_BMM_FP16_TO_FP32,
    TRIMUL_GATED_PROJECTION,
    TRIMUL_IN_PACK_FP16,
    TRIMUL_OUT_GATE_FP16,
)
from highpairformer.mlx import _metal
from highpairformer.mlx._metal import use_metal, with_transforms
from highpairformer.mlx._normalize import normalize, normalize_reference

_SIMD_HEADER = "#include <metal_simdgroup_matrix>\n"

_PACK = """
    // Load channels together and store pair positions together.
    constexpr uint pitch = TileChannels + (Vector == 4 ? 4 : 1);
    constexpr uint items = TileRows * TileChannels / Vector;
    threadgroup float tile[TileRows][pitch];
    const uint tid = thread_index_in_threadgroup;
    const uint position = threadgroup_position_in_grid.y * TileRows;
    const uint channel = threadgroup_position_in_grid.x * TileChannels;
    const ulong batch = threadgroup_position_in_grid.z;
    const ulong positions = projected_shape[1];
    const ulong channels = projected_shape[2] / 2;
    #pragma clang loop unroll(full)
    for (uint i = tid; i < items; i += Threads) {
        uint row = i / (TileChannels / Vector), col = i % (TileChannels / Vector) * Vector;
        uint p = position + row, c = channel + col;
        if (p >= positions || c >= channels) continue;
        ulong index = batch * positions + p;
        ulong offset = index * (2 * channels) + c;
        float m = HasMask ? float(mask[index]) : 1.0f;
        if constexpr (Vector == 4) {
            float4 signal = float4(*reinterpret_cast<const device vec<InT, 4>*>(projected + offset));
            float4 gate = float4(*reinterpret_cast<const device vec<InT, 4>*>(projected + offset + channels));
            if (HasBias) {
                signal += float4(bias[c], bias[c + 1], bias[c + 2], bias[c + 3]);
                uint g = c + channels;
                gate += float4(bias[g], bias[g + 1], bias[g + 2], bias[g + 3]);
            }
            *reinterpret_cast<threadgroup float4*>(tile[row] + col) = (signal / (1.0f + exp(-gate))) * m;
        } else {
            float signal = float(projected[offset]) + (HasBias ? bias[c] : 0.0f);
            float gate = float(projected[offset + channels]) + (HasBias ? bias[c + channels] : 0.0f);
            tile[row][col] = (signal / (1.0f + exp(-gate))) * m;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = tid; i < items; i += Threads) {
        uint row = i % (TileRows / Vector) * Vector, col = i / (TileRows / Vector);
        uint p = position + row, c = channel + col;
        if (p >= positions || c >= channels) continue;
        ulong offset = (batch * channels + c) * positions + p;
        if constexpr (Vector == 4) {
            auto values = vec<T, 4>(
                T(tile[row][col]), T(tile[row + 1][col]), T(tile[row + 2][col]), T(tile[row + 3][col])
            );
            *reinterpret_cast<device vec<T, 4>*>(packed + offset) = values;
        } else {
            packed[offset] = T(tile[row][col]);
        }
    }
"""


@cache
def _pack_kernel() -> Callable:
    kernel = mx.fast.metal_kernel(
        name="hpf_triangle_multiplication_pack",
        input_names=["projected", "bias", "mask"],
        output_names=["packed"],
        source=_PACK,
    )
    return cast(Callable, kernel)


@cache
def _ln_half_kernel() -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_trimul_ln_half",
            input_names=["x", "update", "nw", "nb", "eps"],
            output_names=["out"],
            source=LN_HALF,
        ),
    )


@cache
def _ln_chfirst_half_kernel() -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_trimul_ln_chfirst_half",
            input_names=["x", "nw", "nb", "eps"],
            output_names=["out"],
            source=LN_CHFIRST_HALF,
        ),
    )


@cache
def _trimul_in_pack_fp16_kernel() -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_trimul_in_pack_fp16",
            input_names=["X", "Wp", "Wg", "mask"],
            output_names=["packed"],
            header=_SIMD_HEADER,
            source=TRIMUL_IN_PACK_FP16,
        ),
    )


@cache
def _trimul_bmm_fp16_to_fp32_kernel() -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_trimul_bmm_fp16_to_fp32",
            input_names=["packed"],
            output_names=["out"],
            header=_SIMD_HEADER,
            source=TRIMUL_BMM_FP16_TO_FP32,
        ),
    )


@cache
def _trimul_out_gate_fp16_kernel() -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_trimul_out_gate_fp16",
            input_names=["Mn", "Xn", "Wp", "Wg", "X_res"],
            output_names=["out"],
            header=_SIMD_HEADER,
            source=TRIMUL_OUT_GATE_FP16,
        ),
    )


def _fused_16bit_trimul_ref(
    x: mx.array,
    mask: mx.array,
    nw_in: mx.array,
    nb_in: mx.array,
    wp_in: mx.array,
    wg_in: mx.array,
    nw_out: mx.array,
    nb_out: mx.array,
    wp_out: mx.array,
    wg_out: mx.array,
    eps: mx.array,
    *,
    outgoing: bool,
    has_mask: bool,
    residual: bool,
) -> mx.array:
    n, _, c = x.shape
    rows = n * n
    dtype = x.dtype
    eps_val = float(cast(float, eps.item()))
    xn = mx.fast.layer_norm(x.astype(mx.float32), nw_in, nb_in, eps_val).astype(dtype)
    p = xn @ wp_in.T
    g = mx.sigmoid(xn @ wg_in.T)
    ab = p * g
    if has_mask:
        ab = ab * mask.reshape(n, n, 1)
    ab = ab.reshape(rows, 2 * c).T.reshape(2 * c, n, n)
    a, b = mx.split(ab, 2, axis=0)
    mixed = (a @ b.swapaxes(-1, -2)) if outgoing else (a.swapaxes(-1, -2) @ b)
    mn = mx.fast.layer_norm(mixed.reshape(c, rows).T.astype(mx.float32), nw_out, nb_out, eps_val).astype(dtype)
    out = ((mn @ wp_out.T) * mx.sigmoid(xn.reshape(rows, c) @ wg_out.T)).reshape(n, n, c)
    return x + out if residual else out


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


def _ln_chfirst_half(
    mixed_c_rows: mx.array, weight: mx.array, bias: mx.array, eps: mx.array, out_dtype: mx.Dtype
) -> mx.array:
    c, rows = mixed_c_rows.shape
    return _ln_chfirst_half_kernel()(
        inputs=[mixed_c_rows, weight, bias, eps],
        template=[("T", out_dtype), ("C", c)],
        grid=(((rows + 31) // 32) * 32, 4, 1),
        threadgroup=(32, 4, 1),
        output_shapes=[(rows, c)],
        output_dtypes=[out_dtype],
    )[0]


@cache
def _fused_16bit_trimul(
    dtype: mx.Dtype, outgoing: bool, has_mask: bool, residual: bool, *, steel_out: bool = False
) -> Callable:
    def metal(
        x: mx.array,
        mask: mx.array,
        nw_in: mx.array,
        nb_in: mx.array,
        wp_in: mx.array,
        wg_in: mx.array,
        nw_out: mx.array,
        nb_out: mx.array,
        wp_out: mx.array,
        wg_out: mx.array,
        eps: mx.array,
    ) -> mx.array:
        n, _, c = x.shape
        rows = n * n
        x2d = x.reshape(rows, c)
        dummy = mx.zeros((1,), dtype=dtype)
        xn = ln_half(x2d, nw_in, nb_in, eps)
        packed = _trimul_in_pack_fp16_kernel()(
            inputs=[xn, wp_in, wg_in, mask.reshape(rows) if has_mask else dummy],
            template=[("T", dtype), ("NativeTile", True), ("K_DIM", c), ("HasMask", has_mask)],
            grid=(128 * ((rows + 63) // 64), 2 * c // 32, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(2 * c, n, n)],
            output_dtypes=[dtype],
        )[0]
        # FP16 sums over N can exceed 65504 so store BMM output in FP32; BF16 already has FP32 range.
        bmm_out_dtype = mx.float32 if dtype == mx.float16 else mx.bfloat16
        mixed = _trimul_bmm_fp16_to_fp32_kernel()(
            inputs=[packed],
            template=[("T", dtype), ("OutT", bmm_out_dtype), ("Outgoing", outgoing)],
            grid=(128 * ((n + 63) // 64), (n + 63) // 64, c),
            threadgroup=(128, 1, 1),
            output_shapes=[(c, n, n)],
            output_dtypes=[bmm_out_dtype],
        )[0]
        mn = _ln_chfirst_half(mixed.reshape(c, rows), nw_out, nb_out, eps, dtype)
        if steel_out:
            p_out = mn @ wp_out.T
            g_out = xn @ wg_out.T
            if residual:
                return _steel_out_gate_res(p_out, g_out, x)
            return _steel_out_gate(p_out, g_out).reshape(n, n, c)
        return _trimul_out_gate_fp16_kernel()(
            inputs=[mn, xn, wp_out, wg_out, x2d if residual else dummy],
            template=[("T", dtype), ("K_DIM", c), ("HasResidual", residual)],
            grid=(128 * ((rows + 63) // 64), c // 64, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(n, n, c)],
            output_dtypes=[dtype],
        )[0]

    return with_transforms(
        metal, partial(_fused_16bit_trimul_ref, outgoing=outgoing, has_mask=has_mask, residual=residual)
    )


def _pack_reference(
    projected: mx.array, bias: mx.array, mask: mx.array, *, dtype: mx.Dtype, has_mask: bool, has_bias: bool
) -> mx.array:
    projection, gate = mx.split(projected + bias if has_bias else projected, 2, axis=-1)
    values = projection * mx.sigmoid(gate)
    if has_mask:
        values = values * mask[..., None]
    return values.astype(dtype).swapaxes(-1, -2)


@cache
def _projection_kernel(pack: bool) -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_trimul_project_pack" if pack else "hpf_trimul_norm_project",
            input_names=["x", "wp", "wg"] + (["mask"] if pack else ["mixed", "nw", "nb", "eps"]),
            output_names=["out"],
            header=("#define HPF_PACK_INPUT 1\n" if pack else "") + _SIMD_HEADER,
            source=TRIMUL_GATED_PROJECTION,
        ),
    )


@cache
def _project_pack(dtype: mx.Dtype, has_mask: bool) -> Callable:
    def metal(x: mx.array, wp: mx.array, wg: mx.array, mask: mx.array) -> mx.array:
        batch, positions, c = x.shape
        return _projection_kernel(True)(
            inputs=[x, wp.T, wg.T, mask],
            template=[("C", c), ("T", dtype), ("HasMask", has_mask)],
            grid=(128 * (2 * c // 32), (positions + 63) // 64, batch),
            threadgroup=(128, 1, 1),
            output_shapes=[(batch, 2 * c, positions)],
            output_dtypes=[dtype],
        )[0]

    def reference(x: mx.array, wp: mx.array, wg: mx.array, mask: mx.array) -> mx.array:
        xf = x.astype(mx.float32)
        values = (xf @ wp.T) * mx.sigmoid(xf @ wg.T)
        if has_mask:
            values = values * mask[..., None]
        return values.astype(dtype).swapaxes(-1, -2)

    return with_transforms(metal, reference)


@cache
def _norm_project(dtype: mx.Dtype) -> Callable:
    def metal(
        x: mx.array, wp: mx.array, wg: mx.array, mixed: mx.array, nw: mx.array, nb: mx.array, eps: mx.array
    ) -> mx.array:
        batch, positions, c = x.shape
        # All output channel tiles for these 16 positions share one LayerNorm.
        groups = min(c // 16, 8)
        threads = 32 * groups
        return _projection_kernel(False)(
            inputs=[x, wp.T, wg.T, mixed, nw, nb, eps],
            template=[("C", c), ("T", dtype), ("Groups", groups)],
            grid=(threads, (positions + 15) // 16, batch),
            threadgroup=(threads, 1, 1),
            output_shapes=[x.shape],
            output_dtypes=[dtype],
        )[0]

    def reference(
        x: mx.array, wp: mx.array, wg: mx.array, mixed: mx.array, nw: mx.array, nb: mx.array, eps: mx.array
    ) -> mx.array:
        normalized = normalize_reference(mixed, nw, nb, eps, channel_first=True, out_dtype=mx.float32)
        return ((normalized @ wp.T) * mx.sigmoid(x.astype(mx.float32) @ wg.T)).astype(dtype)

    return with_transforms(metal, reference)


@cache
def _pack(dtype: mx.Dtype, has_mask: bool, has_bias: bool = True, in_dtype: mx.Dtype = mx.float32) -> Callable:
    def metal(projected: mx.array, bias: mx.array, mask: mx.array) -> mx.array:
        batch, positions, width = projected.shape
        channels = width // 2
        if (
            positions >= 128**2
            and channels >= 128
            and positions % 4 == 0
            and channels % 4 == 0
            and _static_register_gpu()
        ):
            # Four adjacent lanes of data move together on both sides of the transpose.
            rows, cols, threads = (64, 32, 256) if dtype == mx.float32 else (64, 16, 128)
            vector = 4
        else:
            rows, cols, threads, vector = 32, 32, 256, 1
        return _pack_kernel()(
            inputs=[projected, bias, mask],
            template=[
                ("InT", in_dtype),
                ("T", dtype),
                ("HasMask", has_mask),
                ("HasBias", has_bias),
                ("TileRows", rows),
                ("TileChannels", cols),
                ("Threads", threads),
                ("Vector", vector),
            ],
            grid=((channels + cols - 1) // cols * threads, (positions + rows - 1) // rows, batch),
            threadgroup=(threads, 1, 1),
            output_shapes=[(batch, channels, positions)],
            output_dtypes=[dtype],
        )[0]

    return with_transforms(metal, partial(_pack_reference, dtype=dtype, has_mask=has_mask, has_bias=has_bias))


def _weights_or_init(
    weight: mx.array | None, shape: tuple[int, int], dtype: mx.Dtype, key: mx.array | None
) -> mx.array:
    if weight is not None:
        if weight.shape != shape:
            raise ValueError(f"expected projection weight shape {shape}, got {weight.shape}")
        return weight.astype(dtype).astype(mx.float32)
    if key is None:
        raise ValueError("Random key is required for weight initialization")
    scale = (shape[1] ** -0.5) / 0.87962566  # Standard deviation correction for truncation to [-2, 2].
    return (mx.random.truncated_normal(-2, 2, shape, key=key) * scale).astype(dtype).astype(mx.float32)


def _norm_params(channels: int, weight: mx.array | None, bias: mx.array | None) -> tuple[mx.array, mx.array]:
    if weight is not None and weight.shape != (channels,):
        raise ValueError(f"expected normalization weight shape {(channels,)}, got {weight.shape}")
    if bias is not None and bias.shape != (channels,):
        raise ValueError(f"expected normalization bias shape {(channels,)}, got {bias.shape}")
    norm_weight = mx.ones((channels,)) if weight is None else weight.astype(mx.float32)
    norm_bias = mx.zeros((channels,)) if bias is None else bias.astype(mx.float32)
    return norm_weight, norm_bias


def _norm(
    x: mx.array,
    weight: mx.array | None,
    bias: mx.array | None,
    eps: float,
    *,
    metal: bool,
    channel_first: bool = False,
    out_dtype: mx.Dtype = mx.float32,
) -> mx.array:
    if metal:
        channels = x.shape[1 if channel_first else 2]
        norm_weight, norm_bias = _norm_params(channels, weight, bias)
        return normalize(channel_first, out_dtype=out_dtype)(x, norm_weight, norm_bias, mx.array(eps, mx.float32))
    if channel_first:
        x = x.swapaxes(-1, -2)
    return mx.fast.layer_norm(x.astype(mx.float32), weight, bias, eps).astype(x.dtype).astype(out_dtype)


@mx.compile
def _output(
    projected: mx.array, gate: mx.array, p_bias: mx.array, g_bias: mx.array, dtype_anchor: mx.array
) -> mx.array:
    return ((projected + p_bias) * mx.sigmoid(gate + g_bias)).astype(dtype_anchor.dtype)


def _static_register_gpu() -> bool:
    caps = _metal.gpu_capabilities()
    return caps.generation is not None and not caps.dynamic_caching


@mx.compile
def _steel_out_gate(p: mx.array, g: mx.array) -> mx.array:
    return p * mx.sigmoid(g)


@mx.compile
def _steel_out_gate_res(p: mx.array, g: mx.array, x: mx.array) -> mx.array:
    return x + (p * mx.sigmoid(g)).reshape(x.shape)


@cache
def _steel_bf16_trimul(outgoing: bool, has_mask: bool, residual: bool) -> Callable:
    def metal(
        x: mx.array,
        mask: mx.array,
        nw_in: mx.array,
        nb_in: mx.array,
        wp_in: mx.array,
        wg_in: mx.array,
        nw_out: mx.array,
        nb_out: mx.array,
        wp_out: mx.array,
        wg_out: mx.array,
        eps: mx.array,
    ) -> mx.array:
        n, _, c = x.shape
        rows = n * n
        dummy = mx.zeros((1,), dtype=mx.bfloat16)
        xn = ln_half(x.reshape(rows, c), nw_in, nb_in, eps)
        packed = _trimul_in_pack_fp16_kernel()(
            inputs=[xn, wp_in, wg_in, mask.reshape(rows) if has_mask else dummy],
            template=[("T", mx.bfloat16), ("NativeTile", False), ("K_DIM", c), ("HasMask", has_mask)],
            grid=(128 * ((rows + 63) // 64), 2 * c // 32, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(2 * c, n, n)],
            output_dtypes=[mx.bfloat16],
        )[0]
        a, b = mx.split(packed, 2, axis=0)
        mixed = (a @ b.swapaxes(-1, -2)) if outgoing else (a.swapaxes(-1, -2) @ b)
        mn = _ln_chfirst_half(mixed.reshape(c, rows), nw_out, nb_out, eps, mx.bfloat16)
        p_out = mn @ wp_out.T
        g_out = xn @ wg_out.T
        if residual:
            return _steel_out_gate_res(p_out, g_out, x)
        return _steel_out_gate(p_out, g_out).reshape(n, n, c)

    return with_transforms(
        metal, partial(_fused_16bit_trimul_ref, outgoing=outgoing, has_mask=has_mask, residual=residual)
    )


def _uses_fused_16bit_trimul(
    dtype: mx.Dtype, batch_size: int, channels: int, out_width: int, *, has_biases: bool, has_weights: bool
) -> bool:
    return (
        (dtype == mx.float16 or (dtype == mx.bfloat16 and _metal.gpu_capabilities().dynamic_caching))
        and batch_size == 1
        and channels % 64 == 0
        and channels <= 512
        and out_width == channels
        and not has_biases
        and has_weights
    )


def _uses_steel_bf16_trimul(
    dtype: mx.Dtype, batch_size: int, channels: int, out_width: int, *, has_biases: bool, has_weights: bool
) -> bool:
    return (
        dtype == mx.bfloat16
        and not _metal.gpu_capabilities().dynamic_caching
        and batch_size == 1
        and channels >= 256
        and channels % 32 == 0
        and channels <= 512
        and out_width == channels
        and not has_biases
        and has_weights
    )


def _uses_fused_project_trimul(
    dtype: mx.Dtype, n: int, channels: int, out_width: int, *, has_biases: bool
) -> bool:
    return (
        dtype in (mx.float32, mx.bfloat16)
        and channels in (64, 128, 256)
        and out_width == channels
        and n >= 32
        and not has_biases
        and _static_register_gpu()
    )


def _trimul_backend(dtype: mx.Dtype, n: int, channels: int) -> str:
    if _uses_fused_16bit_trimul(dtype, 1, channels, channels, has_biases=False, has_weights=True):
        return "metal_fused_fp16" if dtype == mx.float16 else "metal_fused_bf16"
    if _uses_steel_bf16_trimul(dtype, 1, channels, channels, has_biases=False, has_weights=True):
        return "metal_steel_bf16"
    if _uses_fused_project_trimul(dtype, n, channels, channels, has_biases=False):
        return "metal_fused_project"
    return "metal_pack"


def triangle_multiplicative_update(
    x: mx.array,
    direction: str = "outgoing",
    key: mx.array | None = None,
    mask: mx.array | None = None,
    norm_in_weight: mx.array | None = None,
    norm_in_bias: mx.array | None = None,
    p_in_weight: mx.array | None = None,
    p_in_bias: mx.array | None = None,
    g_in_weight: mx.array | None = None,
    g_in_bias: mx.array | None = None,
    norm_out_weight: mx.array | None = None,
    norm_out_bias: mx.array | None = None,
    p_out_weight: mx.array | None = None,
    p_out_bias: mx.array | None = None,
    g_out_weight: mx.array | None = None,
    g_out_bias: mx.array | None = None,
    eps: float = 1e-5,
    *,
    residual: bool = False,
    fallback: bool | None = None,
) -> mx.array:
    """Apply a gated incoming or outgoing triangle update to [..., N, N, C].

    Input projection weights are [2C, C], output projection weights are
    [C_out, C], and an optional [..., N, N] mask broadcasts over batch axes.
    Omitted projection weights are initialized from an MLX random key.
    """
    if direction not in ("outgoing", "incoming"):
        raise ValueError(f"direction must be outgoing or incoming, got {direction!r}")
    if x.ndim < 3 or x.shape[-3] != x.shape[-2] or not x.shape[-1]:
        raise ValueError(f"x must be [..., N, N, C] with positive C, got {x.shape}")
    dtype = x.dtype
    n, _, channels = x.shape[-3:]
    batch = x.shape[:-3]
    if mask is not None:
        if mask.shape[-2:] != (n, n):
            raise ValueError(f"mask must be [..., {n}, {n}], got {mask.shape}")
        batch = mx.broadcast_shapes(batch, mask.shape[:-2])
        x = mx.broadcast_to(x, (*batch, n, n, channels))
        raw_mask = mx.broadcast_to(mask, (*batch, n, n)).reshape(prod(batch), n * n)
    else:
        raw_mask = None
    out_width = next((w.shape[0] for w in (p_out_weight, g_out_weight) if w is not None), channels)
    reason = None
    if dtype not in (mx.float16, mx.bfloat16, mx.float32) or not x.size:
        reason = "Metal triangle multiplication requires nonempty float32, float16 or bfloat16 inputs"
    elif n * n >= 2**30:
        reason = "triangle multiplication pair count exceeds Metal grid limits"
    metal = use_metal(fallback, reason)

    has_biases = any(b is not None for b in (p_in_bias, g_in_bias, p_out_bias, g_out_bias))
    has_weights = all(w is not None for w in (p_in_weight, g_in_weight, p_out_weight, g_out_weight))
    use_fused_16bit = metal and _uses_fused_16bit_trimul(
        dtype, prod(batch), channels, out_width, has_biases=has_biases, has_weights=has_weights
    )
    use_steel_bf16 = (
        metal
        and not use_fused_16bit
        and _uses_steel_bf16_trimul(
            dtype, prod(batch), channels, out_width, has_biases=has_biases, has_weights=has_weights
        )
    )
    if use_fused_16bit or use_steel_bf16:
        assert p_in_weight is not None
        assert g_in_weight is not None
        assert p_out_weight is not None
        assert g_out_weight is not None
        if p_in_weight.shape != (2 * channels, channels) or g_in_weight.shape != (2 * channels, channels):
            raise ValueError(
                f"expected input projection weight shape {(2 * channels, channels)}, "
                f"got {p_in_weight.shape} and {g_in_weight.shape}"
            )
        if p_out_weight.shape != (channels, channels) or g_out_weight.shape != (channels, channels):
            raise ValueError(
                f"expected output projection weight shape {(channels, channels)}, "
                f"got {p_out_weight.shape} and {g_out_weight.shape}"
            )
        for name, arr in (
            ("norm_in_weight", norm_in_weight),
            ("norm_in_bias", norm_in_bias),
            ("norm_out_weight", norm_out_weight),
            ("norm_out_bias", norm_out_bias),
        ):
            if arr is not None and arr.shape != (channels,):
                raise ValueError(f"expected {name} shape {(channels,)}, got {arr.shape}")
        nw_in = mx.ones((channels,), mx.float32) if norm_in_weight is None else norm_in_weight.astype(mx.float32)
        nb_in = mx.zeros((channels,), mx.float32) if norm_in_bias is None else norm_in_bias.astype(mx.float32)
        nw_out = mx.ones((channels,), mx.float32) if norm_out_weight is None else norm_out_weight.astype(mx.float32)
        nb_out = mx.zeros((channels,), mx.float32) if norm_out_bias is None else norm_out_bias.astype(mx.float32)
        kernel_fn = (
            _fused_16bit_trimul(
                dtype,
                direction == "outgoing",
                mask is not None,
                residual,
                steel_out=dtype == mx.float16 and not _metal.gpu_capabilities().dynamic_caching,
            )
            if use_fused_16bit
            else _steel_bf16_trimul(direction == "outgoing", mask is not None, residual)
        )
        out = kernel_fn(
            x.reshape(n, n, channels),
            mx.array([1.0], dtype=dtype) if raw_mask is None else raw_mask.astype(dtype),
            nw_in,
            nb_in,
            p_in_weight.astype(dtype),
            g_in_weight.astype(dtype),
            nw_out,
            nb_out,
            p_out_weight.astype(dtype),
            g_out_weight.astype(dtype),
            mx.array([eps], mx.float32),
        )
        return out.reshape(*batch, n, n, out_width)

    packed_mask = mx.array([1.0]) if raw_mask is None else raw_mask.astype(mx.float32)
    keys = mx.random.split(key, 4) if key is not None else (None,) * 4
    p_in_weight = _weights_or_init(p_in_weight, (2 * channels, channels), dtype, keys[0])
    g_in_weight = _weights_or_init(g_in_weight, (2 * channels, channels), dtype, keys[1])
    p_out_weight = _weights_or_init(p_out_weight, (out_width, channels), dtype, keys[2])
    g_out_weight = _weights_or_init(g_out_weight, (out_width, channels), dtype, keys[3])

    metal_norm = metal and dtype != mx.float32 and channels <= 256
    fused = metal and _uses_fused_project_trimul(dtype, n, channels, out_width, has_biases=has_biases)
    x_in = x.reshape(prod(batch), n * n, channels)
    normalized = _norm(
        x_in, norm_in_weight, norm_in_bias, eps, metal=metal_norm, out_dtype=dtype if fused else mx.float32
    )
    if fused:
        packed = _project_pack(dtype, mask is not None)(normalized, p_in_weight, g_in_weight, packed_mask)
    else:
        has_in_bias = p_in_bias is not None or g_in_bias is not None
        in_bias = mx.array([0.0])
        if has_in_bias:
            bias_shape = (2 * channels,)
            biases = []
            for bias in (p_in_bias, g_in_bias):
                if bias is None:
                    biases.append(mx.zeros(bias_shape, mx.float32))
                else:
                    if bias.shape != bias_shape:
                        raise ValueError(f"expected input projection bias shape {bias_shape}, got {bias.shape}")
                    biases.append(bias.astype(mx.float32))
            in_bias = mx.concatenate(biases)
        # Avoid materializing a huge [B, N^2, 4C] float32 buffer on wide non-fused fallbacks.
        if not metal or prod(batch) * n * n * 4 * channels * 4 >= (256 << 20):
            p_proj = normalized @ p_in_weight.T
            g_proj = normalized @ g_in_weight.T
            if has_in_bias:
                p_proj = p_proj + (0.0 if p_in_bias is None else p_in_bias.astype(mx.float32))
                g_proj = g_proj + (0.0 if g_in_bias is None else g_in_bias.astype(mx.float32))
            values = p_proj * mx.sigmoid(g_proj)
            if mask is not None:
                values = values * packed_mask[..., None]
            packed = values.astype(dtype).swapaxes(-1, -2)
        else:
            projected = normalized @ mx.concatenate([p_in_weight, g_in_weight]).T
            packed = _pack(dtype, mask is not None, has_in_bias)(projected, in_bias, packed_mask)

    planes = packed.reshape(prod(batch), 2 * channels, n, n)
    a, b = mx.split(planes, 2, axis=-3)
    contracted = a @ b.swapaxes(-1, -2) if direction == "outgoing" else a.swapaxes(-1, -2) @ b
    mixed = contracted.reshape(prod(batch), channels, n * n)
    if fused:
        nw, nb = _norm_params(channels, norm_out_weight, norm_out_bias)
        out = _norm_project(dtype)(normalized, p_out_weight, g_out_weight, mixed, nw, nb, mx.array(eps, mx.float32))
    else:
        contracted = _norm(mixed, norm_out_weight, norm_out_bias, eps, metal=metal_norm, channel_first=True)
        p_out_bias = mx.array(0.0) if p_out_bias is None else p_out_bias.astype(mx.float32)
        g_out_bias = mx.array(0.0) if g_out_bias is None else g_out_bias.astype(mx.float32)
        out = _output(contracted @ p_out_weight.T, normalized @ g_out_weight.T, p_out_bias, g_out_bias, x_in)
    out = out.reshape(*batch, n, n, out_width)
    return x + out if residual else out
