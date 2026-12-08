"""Gated triangle multiplication with fused Metal projections and packing."""

from collections.abc import Callable
from functools import cache, partial
from math import prod

import mlx.core as mx

from highpairformer.kernels.metal._shaders import (
    LN_CHFIRST_BWD,
    LN_CHFIRST_HALF,
    TRIMUL_BMM_FP16_TO_FP32,
    TRIMUL_GATED_PROJECTION,
    TRIMUL_IN_GATE_BWD_FROM_AB,
    TRIMUL_IN_PACK_FP16,
    TRIMUL_OUT_GATE_BWD_FROM_OUT,
    TRIMUL_OUT_GATE_FP16,
)
from highpairformer.mlx import _metal
from highpairformer.mlx._metal import SIMD_HEADER, metal_kernel, use_metal, with_transforms
from highpairformer.mlx._normalize import _layer_norm_f32, ln_bwd, ln_fwd_stats, ln_half, normalize, normalize_reference
from highpairformer.mlx.swiglu import _splitk_tmm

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
            float4 signal = *reinterpret_cast<const device float4*>(projected + offset);
            float4 gate = *reinterpret_cast<const device float4*>(projected + offset + channels);
            if (HasBias) {
                signal += float4(bias[c], bias[c + 1], bias[c + 2], bias[c + 3]);
                uint g = c + channels;
                gate += float4(bias[g], bias[g + 1], bias[g + 2], bias[g + 3]);
            }
            *reinterpret_cast<threadgroup float4*>(tile[row] + col) = (signal / (1.0f + exp(-gate))) * m;
        } else {
            float signal = projected[offset] + (HasBias ? bias[c] : 0.0f);
            float gate = projected[offset + channels] + (HasBias ? bias[c + channels] : 0.0f);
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
    return metal_kernel(
        name="hpf_triangle_multiplication_pack",
        input_names=["projected", "bias", "mask"],
        output_names=["packed"],
        source=_PACK,
    )


@cache
def _ln_chfirst_half_kernel() -> Callable:
    return metal_kernel(
        name="hpf_trimul_ln_chfirst_half",
        input_names=["x", "nw", "nb", "eps"],
        output_names=["out"],
        source=LN_CHFIRST_HALF,
    )


@cache
def _ln_chfirst_fwd_stats_kernel() -> Callable:
    return metal_kernel(
        name="hpf_trimul_ln_chfirst_fwd_stats",
        input_names=["x", "nw", "nb", "eps"],
        output_names=["out", "mean_out", "rstd_out"],
        header="#define HPF_LN_STATS 1\n",
        source=LN_CHFIRST_HALF,
    )


@cache
def _ln_chfirst_bwd_kernel() -> Callable:
    return metal_kernel(
        name="hpf_trimul_ln_chfirst_bwd",
        input_names=["x", "mean", "rstd", "nw", "dmn"],
        output_names=["dx", "dnw_partial", "dnb_partial"],
        source=LN_CHFIRST_BWD,
    )


@cache
def _trimul_out_gate_bwd_from_out_kernel() -> Callable:
    return metal_kernel(
        name="hpf_trimul_out_gate_bwd_from_out",
        input_names=["out_no_res", "g_out", "dout"],
        output_names=["dp_out", "dg_out"],
        source=TRIMUL_OUT_GATE_BWD_FROM_OUT,
    )


@cache
def _trimul_in_gate_bwd_from_ab_kernel() -> Callable:
    return metal_kernel(
        name="hpf_trimul_in_gate_bwd_from_ab",
        input_names=["da", "db", "packed", "g_in", "mask"],
        output_names=["dpg_in"],
        source=TRIMUL_IN_GATE_BWD_FROM_AB,
    )


@cache
def _trimul_in_pack_fp16_kernel() -> Callable:
    return metal_kernel(
        name="hpf_trimul_in_pack_fp16",
        input_names=["X", "Wp", "Wg", "mask"],
        output_names=["packed"],
        header=SIMD_HEADER,
        source=TRIMUL_IN_PACK_FP16,
    )


@cache
def _trimul_bmm_fp16_to_fp32_kernel() -> Callable:
    return metal_kernel(
        name="hpf_trimul_bmm_fp16_to_fp32",
        input_names=["packed"],
        output_names=["out"],
        header=SIMD_HEADER,
        source=TRIMUL_BMM_FP16_TO_FP32,
    )


@cache
def _trimul_out_gate_fp16_kernel() -> Callable:
    return metal_kernel(
        name="hpf_trimul_out_gate_fp16",
        input_names=["Mn", "Xn", "Wp", "Wg", "X_res"],
        output_names=["out"],
        header=SIMD_HEADER,
        source=TRIMUL_OUT_GATE_FP16,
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
    xn = _layer_norm_f32(x, nw_in, nb_in, eps).astype(dtype)
    p = xn @ wp_in.T
    g = mx.sigmoid(xn @ wg_in.T)
    ab = p * g
    if has_mask:
        ab = ab * mask.reshape(n, n, 1)
    ab = ab.reshape(rows, 2 * c).T.reshape(2 * c, n, n)
    a, b = mx.split(ab, 2, axis=0)
    mixed = (a @ b.swapaxes(-1, -2)) if outgoing else (a.swapaxes(-1, -2) @ b)
    mn = _layer_norm_f32(mixed.reshape(c, rows).T, nw_out, nb_out, eps).astype(dtype)
    out = ((mn @ wp_out.T) * mx.sigmoid(xn.reshape(rows, c) @ wg_out.T)).reshape(n, n, c)
    return x + out if residual else out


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


def _ln_chfirst_fwd_stats(
    mixed_c_rows: mx.array, weight: mx.array, bias: mx.array, eps: mx.array, out_dtype: mx.Dtype
) -> tuple[mx.array, mx.array, mx.array]:
    c, rows = mixed_c_rows.shape
    if c % 32 == 0:
        out, mean, rstd = _ln_chfirst_fwd_stats_kernel()(
            inputs=[mixed_c_rows, weight, bias, eps],
            template=[("T", out_dtype), ("C", c)],
            grid=(((rows + 31) // 32) * 32, 4, 1),
            threadgroup=(32, 4, 1),
            output_shapes=[(rows, c), (rows,), (rows,)],
            output_dtypes=[out_dtype, mx.float32, mx.float32],
        )
        return out, mean, rstd
    return ln_fwd_stats(mixed_c_rows.T, weight, bias, eps, out_dtype=out_dtype)


def _ln_chfirst_bwd(
    mixed_c_rows: mx.array, mean: mx.array, rstd: mx.array, weight: mx.array, dmn: mx.array, out_dtype: mx.Dtype
) -> tuple[mx.array, mx.array, mx.array]:
    c, rows = mixed_c_rows.shape
    p_tile = 32 if c <= 128 else (16 if c <= 256 else 8)
    groups = min(256, max(1, (rows + p_tile - 1) // p_tile))
    dmixed, dnw_p, dnb_p = _ln_chfirst_bwd_kernel()(
        inputs=[mixed_c_rows, mean, rstd, weight, dmn],
        template=[("InT", mixed_c_rows.dtype), ("T", dmn.dtype), ("OutT", out_dtype), ("C", c)],
        grid=(128, groups, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(c, rows), (groups, c), (groups, c)],
        output_dtypes=[out_dtype, mx.float32, mx.float32],
    )
    return dmixed, mx.sum(dnw_p, axis=0), mx.sum(dnb_p, axis=0)


def _trimul_pack_inputs(
    xn: mx.array,
    wp_in: mx.array,
    wg_in: mx.array,
    mask_t: mx.array,
    n: int,
    c: int,
    dt: mx.Dtype,
    *,
    has_mask: bool,
) -> mx.array:
    rows = n * n
    caps = _metal.gpu_capabilities()
    if dt in (mx.float16, mx.bfloat16) and c % 32 == 0 and c <= 512 and (dt == mx.float16 or caps.dynamic_caching):
        return _trimul_in_pack_fp16_kernel()(
            inputs=[xn, wp_in, wg_in, mask_t],
            template=[("T", dt), ("NativeTile", True), ("K_DIM", c), ("HasMask", has_mask)],
            grid=(128 * ((rows + 63) // 64), (2 * c) // 32, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(2 * c, n, n)],
            output_dtypes=[dt],
        )[0]
    if dt in (mx.bfloat16, mx.float32) and c in (64, 128, 256) and n >= 32 and caps.static_registers:
        mask_f = mask_t.reshape(1, rows).astype(mx.float32) if has_mask else mx.array([1.0], mx.float32)
        return _project_pack(dt, has_mask)(
            xn.reshape(1, rows, c), wp_in.astype(mx.float32), wg_in.astype(mx.float32), mask_f
        ).reshape(2 * c, n, n)
    if dt == mx.bfloat16 and c % 32 == 0 and c <= 512:
        return _trimul_in_pack_fp16_kernel()(
            inputs=[xn, wp_in, wg_in, mask_t],
            template=[("T", dt), ("NativeTile", False), ("K_DIM", c), ("HasMask", has_mask)],
            grid=(128 * ((rows + 63) // 64), (2 * c) // 32, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(2 * c, n, n)],
            output_dtypes=[dt],
        )[0]
    p_in = xn @ wp_in.T
    g_in = xn @ wg_in.T
    ab = (p_in.astype(mx.float32) * mx.sigmoid(g_in.astype(mx.float32))).astype(dt)
    if has_mask:
        ab = ab * mask_t[:, None]
    return ab.T.reshape(2 * c, n, n)


def _trimul_metal_forward_with_states(
    x: mx.array,
    mask: mx.array | None,
    nw_in: mx.array,
    nb_in: mx.array,
    wp_in: mx.array,
    wg_in: mx.array,
    nw_out: mx.array,
    nb_out: mx.array,
    wp_out: mx.array,
    wg_out: mx.array,
    eps: float | mx.array,
    *,
    outgoing: bool,
    residual: bool = False,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused Metal TriMul forward returning ``out`` plus saved states for zero-recompute backward."""
    n, _, c = x.shape
    rows = n * n
    dt = x.dtype
    mixed_dt = mx.float32 if dt == mx.float16 else dt
    if rows == 0:
        return (
            mx.zeros_like(x),
            mx.zeros((0, c), dt),
            mx.zeros((0,), mx.float32),
            mx.zeros((0,), mx.float32),
            mx.zeros((2 * c, 0, 0), dt),
            mx.zeros((c, 0, 0), mixed_dt),
            mx.zeros((0, c), dt),
            mx.zeros((0,), mx.float32),
            mx.zeros((0,), mx.float32),
            mx.zeros((0, c), dt),
        )
    eps_arr = eps.reshape(1).astype(mx.float32) if isinstance(eps, mx.array) else mx.array([float(eps)], mx.float32)
    x2d = x.reshape(rows, c)
    nw_in_f, nb_in_f = nw_in.reshape(c).astype(mx.float32), nb_in.reshape(c).astype(mx.float32)
    nw_out_f, nb_out_f = nw_out.reshape(c).astype(mx.float32), nb_out.reshape(c).astype(mx.float32)
    wp_in_t, wg_in_t = wp_in.astype(dt), wg_in.astype(dt)
    wp_out_t, wg_out_t = wp_out.astype(dt), wg_out.astype(dt)
    has_mask = mask is not None
    mask_t = mask.reshape(rows).astype(dt) if mask is not None else mx.zeros((1,), dtype=dt)

    xn, mean_in, rstd_in = ln_fwd_stats(x2d, nw_in_f, nb_in_f, eps_arr, out_dtype=dt)
    packed = _trimul_pack_inputs(xn, wp_in_t, wg_in_t, mask_t, n, c, dt, has_mask=has_mask)
    if dt == mx.float16:
        mixed = _trimul_bmm_fp16_to_fp32_kernel()(
            inputs=[packed],
            template=[("T", dt), ("OutT", mx.float32), ("Outgoing", outgoing)],
            grid=(128 * ((n + 63) // 64), (n + 63) // 64, c),
            threadgroup=(128, 1, 1),
            output_shapes=[(c, n, n)],
            output_dtypes=[mx.float32],
        )[0]
    else:
        a, b = mx.split(packed, 2, axis=0)
        mixed = (a @ b.swapaxes(-1, -2)) if outgoing else (a.swapaxes(-1, -2) @ b)
    mn, mean_out, rstd_out = _ln_chfirst_fwd_stats(mixed.reshape(c, rows), nw_out_f, nb_out_f, eps_arr, dt)
    p_out = mn @ wp_out_t.T
    g_out = xn @ wg_out_t.T
    out = _steel_out_gate_res(p_out, g_out, x) if residual else _steel_out_gate(p_out, g_out).reshape(n, n, c)
    return out, xn, mean_in, rstd_in, packed, mixed, mn, mean_out, rstd_out, g_out


def _trimul_metal_backward(
    x: mx.array,
    mask: mx.array | None,
    nw_in: mx.array,
    nb_in: mx.array,
    wp_in: mx.array,
    wg_in: mx.array,
    nw_out: mx.array,
    nb_out: mx.array,
    wp_out: mx.array,
    wg_out: mx.array,
    dout: mx.array,
    eps: float | mx.array,
    *,
    outgoing: bool,
    residual: bool,
    out_no_res: mx.array | None = None,
    saved: tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]
    | None = None,
) -> tuple[mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array, mx.array]:
    """Fused Metal triangle multiplicative update backward over ``[N, N, C]`` (``0 < C <= 512``)."""
    n, _, c = x.shape
    rows = n * n
    if rows == 0:
        return (
            mx.zeros_like(x),
            mx.zeros_like(nw_in),
            mx.zeros_like(nb_in),
            mx.zeros_like(wp_in),
            mx.zeros_like(wg_in),
            mx.zeros_like(nw_out),
            mx.zeros_like(nb_out),
            mx.zeros_like(wp_out),
            mx.zeros_like(wg_out),
        )
    dt = x.dtype
    eps_arr = eps.reshape(1).astype(mx.float32) if isinstance(eps, mx.array) else mx.array([float(eps)], mx.float32)
    x2d = x.reshape(rows, c)
    dout2d = dout.reshape(rows, c).astype(dt)
    nw_in_f, nb_in_f = nw_in.reshape(c).astype(mx.float32), nb_in.reshape(c).astype(mx.float32)
    nw_out_f, nb_out_f = nw_out.reshape(c).astype(mx.float32), nb_out.reshape(c).astype(mx.float32)
    wp_in_t, wg_in_t = wp_in.astype(dt), wg_in.astype(dt)
    wp_out_t, wg_out_t = wp_out.astype(dt), wg_out.astype(dt)
    has_mask = mask is not None
    mask_t = mask.reshape(rows).astype(dt) if mask is not None else mx.zeros((1,), dtype=dt)

    # 1. Consume saved forward states when provided; otherwise recompute without [M, 4C] pg_in.
    if saved is not None:
        xn, mean_in, rstd_in, packed, mixed, mn, mean_out, rstd_out, g_out = saved
        a, b = mx.split(packed, 2, axis=0)
    else:
        xn, mean_in, rstd_in = ln_fwd_stats(x2d, nw_in_f, nb_in_f, eps_arr, out_dtype=dt)
        packed = _trimul_pack_inputs(xn, wp_in_t, wg_in_t, mask_t, n, c, dt, has_mask=has_mask)
        a, b = mx.split(packed, 2, axis=0)
        if dt == mx.float16:
            mixed = _trimul_bmm_fp16_to_fp32_kernel()(
                inputs=[packed],
                template=[("T", dt), ("OutT", mx.float32), ("Outgoing", outgoing)],
                grid=(128 * ((n + 63) // 64), (n + 63) // 64, c),
                threadgroup=(128, 1, 1),
                output_shapes=[(c, n, n)],
                output_dtypes=[mx.float32],
            )[0]
        else:
            mixed = (a @ b.swapaxes(-1, -2)) if outgoing else (a.swapaxes(-1, -2) @ b)
        mn, mean_out, rstd_out = _ln_chfirst_fwd_stats(mixed.reshape(c, rows), nw_out_f, nb_out_f, eps_arr, dt)
        g_out = xn @ wg_out_t.T

    # 2. Output projection + gate backward (uses out_no_res = p_out * sigmoid(g_out), skipping p_out).
    out_nr2d = (
        out_no_res.reshape(rows, c).astype(dt)
        if out_no_res is not None
        else _steel_out_gate(mn @ wp_out_t.T, g_out).reshape(rows, c).astype(dt)
    )
    nvec = (rows * c + 3) // 4
    gx = min(nvec, 65536)
    gy = (nvec + 65535) // 65536
    dp_out, dg_out = _trimul_out_gate_bwd_from_out_kernel()(
        inputs=[out_nr2d, g_out.reshape(rows, c).astype(dt), dout2d],
        template=[("T", dt)],
        grid=(gx, gy, 1),
        threadgroup=(min(gx, 256), 1, 1),
        output_shapes=[(rows, c), (rows, c)],
        output_dtypes=[dt, dt],
    )
    dwp_out = _splitk_tmm(dp_out, mn, dt)
    dwg_out = _splitk_tmm(dg_out, xn, dt)
    dmn = dp_out @ wp_out_t
    dxn_gate = dg_out @ wg_out_t

    # 3. Output channel-first LayerNorm backward -> dmixed [C, rows].
    dmixed, dnw_out, dnb_out = _ln_chfirst_bwd(mixed.reshape(c, rows), mean_out, rstd_out, nw_out_f, dmn, dt)

    # 4. Triangle contraction backward.
    dm = dmixed.reshape(c, n, n)
    if outgoing:
        da = dm @ b
        db = dm.swapaxes(-1, -2) @ a
    else:
        da = b @ dm.swapaxes(-1, -2)
        db = a @ dm

    # 5. Input gate + unpack backward using packed = p_in * sigmoid(g_in) * mask (only g_in, no p_in).
    g_in = xn @ wg_in_t.T
    if c % 16 == 0:
        dpg_in = _trimul_in_gate_bwd_from_ab_kernel()(
            inputs=[da.reshape(c, rows), db.reshape(c, rows), packed.reshape(2 * c, rows), g_in, mask_t],
            template=[("T", dt), ("HasMask", has_mask)],
            grid=(128 * ((rows + 31) // 32), (2 * c) // 32, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, 4 * c)],
            output_dtypes=[dt],
        )[0]
    else:
        dab = mx.concatenate([da.reshape(c, rows), db.reshape(c, rows)], axis=0).T
        ab = packed.reshape(2 * c, rows).T
        s = mx.sigmoid(g_in.astype(mx.float32))
        dab_f = dab.astype(mx.float32)
        m_f = mask_t[:, None].astype(mx.float32) if has_mask else 1.0
        dp_in_s = (dab_f * s * m_f).astype(dt)
        dg_in_s = (dab_f * ab.astype(mx.float32) * (1.0 - s)).astype(dt)
        dpg_in = mx.concatenate([dp_in_s, dg_in_s], axis=-1)

    dw_in = _splitk_tmm(dpg_in, xn, dt)
    dwp_in, dwg_in = mx.split(dw_in, 2, axis=0)
    w_in = mx.concatenate([wp_in_t, wg_in_t], axis=0)
    dxn = dpg_in @ w_in + dxn_gate

    # 6. Input LayerNorm (+ optional residual) backward.
    dx, dnw_in, dnb_in = ln_bwd(x2d, mean_in, rstd_in, nw_in_f, dxn, dout=dout2d if residual else None)
    return (
        dx.reshape(n, n, c).astype(x.dtype),
        dnw_in.astype(nw_in.dtype),
        dnb_in.astype(nb_in.dtype),
        dwp_in.astype(wp_in.dtype),
        dwg_in.astype(wg_in.dtype),
        dnw_out.astype(nw_out.dtype),
        dnb_out.astype(nb_out.dtype),
        dwp_out.astype(wp_out.dtype),
        dwg_out.astype(wg_out.dtype),
    )


def _make_trimul_vjp(outgoing: bool, has_mask: bool, residual: bool) -> Callable:
    def vjp(primals: tuple[mx.array, ...], cotangent: mx.array, output: mx.array) -> tuple[mx.array, ...]:
        x, mask, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out, eps = primals
        dx, dnw_in, dnb_in, dwp_in, dwg_in, dnw_out, dnb_out, dwp_out, dwg_out = _trimul_metal_backward(
            x,
            mask if has_mask else None,
            nw_in,
            nb_in,
            wp_in,
            wg_in,
            nw_out,
            nb_out,
            wp_out,
            wg_out,
            cotangent,
            eps,
            outgoing=outgoing,
            residual=residual,
            out_no_res=None if residual else output,
        )
        return (
            dx,
            mx.zeros_like(mask),
            dnw_in,
            dnb_in,
            dwp_in,
            dwg_in,
            dnw_out,
            dnb_out,
            dwp_out,
            dwg_out,
            mx.zeros_like(eps),
        )

    return vjp


@cache
def _fused_project_trimul(dtype: mx.Dtype, outgoing: bool, has_mask: bool, residual: bool) -> Callable:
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
        x_in = x.reshape(1, n * n, c)
        eps_scalar = eps.reshape(())
        normalized = (
            normalize(False, out_dtype=dtype)(x_in, nw_in, nb_in, eps_scalar)
            if dtype != mx.float32
            else _layer_norm_f32(x_in, nw_in, nb_in, eps_scalar)
        )
        packed_mask = mask.reshape(1, n * n).astype(mx.float32) if has_mask else mx.array([1.0], mx.float32)
        packed = _project_pack(dtype, has_mask)(
            normalized, wp_in.astype(mx.float32), wg_in.astype(mx.float32), packed_mask
        )
        planes = packed.reshape(1, 2 * c, n, n)
        a, b = mx.split(planes, 2, axis=-3)
        contracted = a @ b.swapaxes(-1, -2) if outgoing else a.swapaxes(-1, -2) @ b
        mixed = contracted.reshape(1, c, n * n)
        out = _norm_project(dtype)(
            normalized, wp_out.astype(mx.float32), wg_out.astype(mx.float32), mixed, nw_out, nb_out, eps_scalar
        ).reshape(n, n, c)
        return x + out if residual else out

    return with_transforms(
        metal,
        partial(_fused_16bit_trimul_ref, outgoing=outgoing, has_mask=has_mask, residual=residual),
        vjp_fn=_make_trimul_vjp(outgoing, has_mask, residual),
    )


@cache
def _fused_16bit_trimul(
    dtype: mx.Dtype,
    outgoing: bool,
    has_mask: bool,
    residual: bool,
    *,
    native_tile: bool = True,
    steel_bmm: bool = False,
    steel_out: bool = False,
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
            template=[("T", dtype), ("NativeTile", native_tile), ("K_DIM", c), ("HasMask", has_mask)],
            grid=(128 * ((rows + 63) // 64), 2 * c // 32, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(2 * c, n, n)],
            output_dtypes=[dtype],
        )[0]
        if steel_bmm:
            a, b = mx.split(packed, 2, axis=0)
            mixed = (a @ b.swapaxes(-1, -2)) if outgoing else (a.swapaxes(-1, -2) @ b)
        else:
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
        metal,
        partial(_fused_16bit_trimul_ref, outgoing=outgoing, has_mask=has_mask, residual=residual),
        vjp_fn=_make_trimul_vjp(outgoing, has_mask, residual),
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
    return metal_kernel(
        name="hpf_trimul_project_pack" if pack else "hpf_trimul_norm_project",
        input_names=["x", "wp", "wg"] + (["mask"] if pack else ["mixed", "nw", "nb", "eps"]),
        output_names=["out"],
        header=("#define HPF_PACK_INPUT 1\n" if pack else "") + SIMD_HEADER,
        source=TRIMUL_GATED_PROJECTION,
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
def _pack(dtype: mx.Dtype, has_mask: bool, has_bias: bool = True) -> Callable:
    def metal(projected: mx.array, bias: mx.array, mask: mx.array) -> mx.array:
        batch, positions, width = projected.shape
        channels = width // 2
        if (
            positions >= 128**2
            and channels >= 128
            and positions % 4 == 0
            and channels % 4 == 0
            and _metal.gpu_capabilities().static_registers
        ):
            # Four adjacent lanes of data move together on both sides of the transpose.
            rows, cols, threads = (64, 32, 256) if dtype == mx.float32 else (64, 16, 128)
            vector = 4
        else:
            rows, cols, threads, vector = 32, 32, 256, 1
        return _pack_kernel()(
            inputs=[projected, bias, mask],
            template=[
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


@mx.compile
def _steel_out_gate(p: mx.array, g: mx.array) -> mx.array:
    return p * mx.sigmoid(g)


@mx.compile
def _steel_out_gate_res(p: mx.array, g: mx.array, x: mx.array) -> mx.array:
    return x + (p * mx.sigmoid(g)).reshape(x.shape)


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
        and _metal.gpu_capabilities().static_registers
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
        batch_size = prod(batch)
        raw_mask = mx.broadcast_to(mask, (*batch, n, n)).reshape(batch_size, n * n)
    else:
        batch_size = prod(batch)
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
        dtype, batch_size, channels, out_width, has_biases=has_biases, has_weights=has_weights
    )
    use_steel_bf16 = (
        metal
        and not use_fused_16bit
        and _uses_steel_bf16_trimul(
            dtype, batch_size, channels, out_width, has_biases=has_biases, has_weights=has_weights
        )
    )
    use_fused_project = (
        metal
        and not use_fused_16bit
        and not use_steel_bf16
        and batch_size == 1
        and has_weights
        and _uses_fused_project_trimul(dtype, n, channels, out_width, has_biases=has_biases)
    )
    if use_fused_16bit or use_steel_bf16 or use_fused_project:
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
        nw_in, nb_in = _norm_params(channels, norm_in_weight, norm_in_bias)
        nw_out, nb_out = _norm_params(channels, norm_out_weight, norm_out_bias)
        if use_fused_project:
            kernel_fn = _fused_project_trimul(dtype, direction == "outgoing", mask is not None, residual)
        else:
            kernel_fn = _fused_16bit_trimul(
                dtype,
                direction == "outgoing",
                mask is not None,
                residual,
                native_tile=use_fused_16bit,
                steel_bmm=use_steel_bf16,
                steel_out=use_steel_bf16 or (dtype == mx.float16 and not _metal.gpu_capabilities().dynamic_caching),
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
    x_in = x.reshape(batch_size, n * n, channels)
    normalized = _norm(
        x_in, norm_in_weight, norm_in_bias, eps, metal=metal_norm, out_dtype=dtype if fused else mx.float32
    )
    if fused:
        packed = _project_pack(dtype, mask is not None)(normalized, p_in_weight, g_in_weight, packed_mask)
    else:
        bias_shape = (2 * channels,)
        for bias in (p_in_bias, g_in_bias):
            if bias is not None and bias.shape != bias_shape:
                raise ValueError(f"expected input projection bias shape {bias_shape}, got {bias.shape}")
        # Avoid materializing a huge [B, N^2, 4C] float32 buffer on wide non-fused fallbacks.
        if not metal or batch_size * n * n * 4 * channels * 4 >= (256 << 20):
            p_proj = normalized @ p_in_weight.T
            g_proj = normalized @ g_in_weight.T
            if p_in_bias is not None:
                p_proj = p_proj + p_in_bias.astype(mx.float32)
            if g_in_bias is not None:
                g_proj = g_proj + g_in_bias.astype(mx.float32)
            values = p_proj * mx.sigmoid(g_proj)
            if mask is not None:
                values = values * packed_mask[..., None]
            packed = values.astype(dtype).swapaxes(-1, -2)
        else:
            has_in_bias = p_in_bias is not None or g_in_bias is not None
            in_bias = (
                mx.concatenate([
                    mx.zeros(bias_shape, mx.float32) if b is None else b.astype(mx.float32)
                    for b in (p_in_bias, g_in_bias)
                ])
                if has_in_bias
                else mx.array([0.0])
            )
            projected = normalized @ mx.concatenate([p_in_weight, g_in_weight]).T
            packed = _pack(dtype, mask is not None, has_in_bias)(projected, in_bias, packed_mask)

    planes = packed.reshape(batch_size, 2 * channels, n, n)
    a, b = mx.split(planes, 2, axis=-3)
    contracted = a @ b.swapaxes(-1, -2) if direction == "outgoing" else a.swapaxes(-1, -2) @ b
    mixed = contracted.reshape(batch_size, channels, n * n)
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
