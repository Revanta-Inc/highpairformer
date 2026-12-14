"""SwiGLU transitions with fused Metal FP16 and generic normalization/gate kernels."""

from collections.abc import Callable
from functools import cache, partial
from math import prod

import mlx.core as mx

from highpairformer.kernels.metal._shaders import (
    FACTORED_SWIGLU_GATHER,
    GEMM_RESIDUAL_FP16,
    SWIGLU_BWD_UP_GATE_FP16,
    SWIGLU_GATE,
    SWIGLU_GATE_BWD,
    SWIGLU_UP_GATE_FP16,
)
from highpairformer.mlx import _metal
from highpairformer.mlx._metal import SIMD_HEADER, metal_kernel, use_metal, with_transforms
from highpairformer.mlx._normalize import _layer_norm_f32, ln_bwd, ln_fwd_stats, ln_half, normalize


def _gate_reference(ab: mx.array) -> mx.array:
    a, b = mx.split(ab, 2, axis=-1)
    return (a * mx.sigmoid(a)) * b


@cache
def _gate_bwd_kernel(save_g: bool) -> Callable:
    return metal_kernel(
        name="hpf_swiglu_gate_bwd_g" if save_g else "hpf_swiglu_gate_bwd",
        input_names=["ab", "dg"],
        output_names=["dab", "g_out"] if save_g else ["dab"],
        header="#define HPF_SAVE_G 1\n" if save_g else "",
        source=SWIGLU_GATE_BWD,
    )


def _run_gate_bwd(ab: mx.array, dg: mx.array, *, save_g: bool) -> list[mx.array]:
    rows, hidden = dg.shape
    vec4 = hidden % 4 == 0
    nx = hidden // 4 if vec4 else hidden
    tg_x = min(nx, 256)
    tg_y = min(rows, 256 // tg_x)
    shapes = [(rows, 2 * hidden), (rows, hidden)] if save_g else [(rows, 2 * hidden)]
    dtypes = [dg.dtype, dg.dtype] if save_g else [dg.dtype]
    return _gate_bwd_kernel(save_g)(
        inputs=[ab, dg],
        template=[("T", dg.dtype), ("Vec4", vec4)],
        grid=(nx, rows, 1),
        threadgroup=(tg_x, tg_y, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )


@cache
def _gate() -> Callable:
    kernel = metal_kernel(
        name="hpf_swiglu_gate",
        input_names=["ab"],
        output_names=["out"],
        source=SWIGLU_GATE,
    )

    def metal(ab: mx.array) -> mx.array:
        rows, width = ab.shape
        hidden = width // 2
        tg_x = min(hidden, 256)
        tg_y = min(rows, 256 // tg_x)
        return kernel(
            inputs=[ab],
            template=[("T", ab.dtype)],
            grid=(hidden, rows, 1),
            threadgroup=(tg_x, tg_y, 1),
            output_shapes=[(rows, hidden)],
            output_dtypes=[ab.dtype],
        )[0]

    def vjp(primal: mx.array, cotangent: mx.array, output: mx.array) -> mx.array:
        return _run_gate_bwd(primal, cotangent.astype(primal.dtype), save_g=False)[0]

    return with_transforms(metal, _gate_reference, vjp_fn=vjp)


@cache
def _swiglu_up_gate_fp16_kernel() -> Callable:
    return metal_kernel(
        name="hpf_swiglu_up_gate_fp16",
        input_names=["X", "W12"],
        output_names=["G"],
        header=SIMD_HEADER,
        source=SWIGLU_UP_GATE_FP16,
    )


@cache
def _swiglu_bwd_up_gate_kernel(save_g: bool) -> Callable:
    hdr = SIMD_HEADER + ("#define HPF_SAVE_G 1\n" if save_g else "")
    return metal_kernel(
        name="hpf_swiglu_bwd_up_gate_g" if save_g else "hpf_swiglu_bwd_up_gate",
        input_names=["X", "W12", "dG"],
        output_names=["dAB", "G"] if save_g else ["dAB"],
        header=hdr,
        source=SWIGLU_BWD_UP_GATE_FP16,
    )


@cache
def _gemm_residual_fp16_kernel() -> Callable:
    return metal_kernel(
        name="hpf_gemm_residual_fp16",
        input_names=["G", "W", "X_res", "U_res"],
        output_names=["Out"],
        header=SIMD_HEADER,
        source=GEMM_RESIDUAL_FP16,
    )


def _run_up_gate_16bit(x: mx.array, w12: mx.array, dtype: mx.Dtype, native_tile: bool) -> mx.array:
    rows, channels = x.shape
    hidden = w12.shape[0] // 2
    return _swiglu_up_gate_fp16_kernel()(
        inputs=[x, w12],
        template=[("T", dtype), ("NativeTile", native_tile), ("K_DIM", channels), ("H_DIM", hidden)],
        grid=(128 * (hidden // 32), (rows + 63) // 64, 1),
        threadgroup=(128, 1, 1),
        output_shapes=[(rows, hidden)],
        output_dtypes=[dtype],
    )[0]


def _run_up_gate_bwd_16bit(
    x: mx.array, w12: mx.array, dg: mx.array, dtype: mx.Dtype, native_tile: bool, *, save_g: bool
) -> list[mx.array]:
    rows, channels = x.shape
    hidden = w12.shape[0] // 2
    shapes = [(rows, 2 * hidden), (rows, hidden)] if save_g else [(rows, 2 * hidden)]
    dtypes = [dtype, dtype] if save_g else [dtype]
    return _swiglu_bwd_up_gate_kernel(save_g)(
        inputs=[x, w12, dg],
        template=[("T", dtype), ("NativeTile", native_tile), ("K_DIM", channels), ("H_DIM", hidden)],
        grid=(128 * (hidden // 32), (rows + 63) // 64, 1),
        threadgroup=(128, 1, 1),
        output_shapes=shapes,
        output_dtypes=dtypes,
    )


def _splitk_tmm(a: mx.array, b: mx.array, dtype: mx.Dtype) -> mx.array:
    """Compute ``a.T @ b`` with batched split-K when ``a.shape[0]`` is large."""
    rows, out_m = a.shape
    out_n = b.shape[1]
    if rows >= 16384 and dtype in (mx.float16, mx.bfloat16):
        for splits in (16, 8, 32):
            if rows % splits == 0 and splits * out_m * out_n * 4 <= (16 << 20):
                partials = a.reshape(splits, rows // splits, out_m).swapaxes(1, 2) @ b.reshape(
                    splits, rows // splits, out_n
                )
                return mx.sum(partials.astype(mx.float32), axis=0).astype(dtype)
    return (a.T @ b).astype(dtype)


def _uses_up_gate_16bit(comp: mx.Dtype, rows: int, channels: int, hidden: int) -> bool:
    # Without native 16-bit tiles (BF16 on GPUs lacking dynamic caching) the fused kernel stages FP32
    # tiles and loses to Steel GEMM + gate at wide channels (~10% at C=512), so it needs native tiles.
    return (
        (comp == mx.float16 or (comp == mx.bfloat16 and _metal.gpu_capabilities().dynamic_caching))
        and channels % 32 == 0
        and hidden % 32 == 0
        and rows * 2 * hidden * comp.size >= (64 << 20)
    )


def _swiglu_metal_backward(
    x: mx.array,
    update: mx.array | None,
    nw: mx.array,
    nb: mx.array,
    eps: mx.array,
    w12: mx.array,
    w3: mx.array,
    dout: mx.array,
    *,
    residual: bool,
    comp: mx.Dtype,
) -> tuple[mx.array, mx.array | None, mx.array, mx.array, mx.array, mx.array]:
    """Fused Metal SwiGLU backward over 2D ``[M, C]`` inputs (no saved ``[M, 2H]``)."""
    rows, channels = x.shape
    hidden = w3.shape[1]
    xn, mean, rstd = ln_fwd_stats(x, nw, nb, eps, update=update, out_dtype=comp)
    dout_c = dout.astype(comp)
    dg = dout_c @ w3
    if _uses_up_gate_16bit(comp, rows, channels, hidden):
        dab, g = _run_up_gate_bwd_16bit(xn, w12, dg, comp, native_tile=True, save_g=True)
    else:
        ab = xn @ w12.T
        dab, g = _run_gate_bwd(ab, dg, save_g=True)
    dw3 = _splitk_tmm(dout_c, g, comp)
    dw12 = _splitk_tmm(dab, xn, comp)
    dxn = dab @ w12
    dout_res = dout.astype(x.dtype) if residual else None
    dx, dnw, dnb = ln_bwd(x, mean, rstd, nw, dxn, update=update, dout=dout_res)
    return dx, (dx if update is not None else None), dnw, dnb, dw12, dw3


def _make_swiglu_vjp(has_update: bool, residual: bool, comp: mx.Dtype) -> Callable:
    def vjp(primals: tuple[mx.array, ...], cotangent: mx.array, output: mx.array) -> tuple[mx.array, ...]:
        x, update, nw, nb, eps, w12, w3 = primals
        dx, du, dnw, dnb, dw12, dw3 = _swiglu_metal_backward(
            x,
            update if has_update else None,
            nw,
            nb,
            eps,
            w12,
            w3,
            cotangent,
            residual=residual,
            comp=comp,
        )
        return dx, (du if du is not None else mx.zeros_like(update)), dnw, dnb, mx.zeros_like(eps), dw12, dw3

    return vjp


def _fused_fp16_reference(
    x: mx.array,
    update: mx.array,
    nw: mx.array,
    nb: mx.array,
    eps: mx.array,
    w12: mx.array,
    w3: mx.array,
    *,
    has_update: bool,
    residual: bool,
) -> mx.array:
    stream = x + update if has_update else x
    normalized = _layer_norm_f32(stream, nw, nb, eps).astype(mx.float16)
    a, b = mx.split(normalized @ w12.T, 2, axis=-1)
    out = ((a * mx.sigmoid(a)) * b) @ w3.T
    return stream + out if residual else out


@cache
def _fused_fp16_swiglu(has_update: bool, residual: bool) -> Callable:
    def metal(
        x: mx.array,
        update: mx.array,
        nw: mx.array,
        nb: mx.array,
        eps: mx.array,
        w12: mx.array,
        w3: mx.array,
    ) -> mx.array:
        rows, channels = x.shape
        hidden = w3.shape[1]
        xn = ln_half(x, nw, nb, eps, update=update if has_update else None, out_dtype=mx.float16)
        gated = _run_up_gate_16bit(xn, w12, mx.float16, native_tile=True)
        dummy = mx.zeros((1,), dtype=mx.float16)
        return _gemm_residual_fp16_kernel()(
            inputs=[gated, w3, x if residual else dummy, update if (residual and has_update) else dummy],
            template=[
                ("K_DIM", hidden),
                ("N_DIM", channels),
                ("HasResidual", residual),
                ("HasUpdate", has_update),
            ],
            grid=(128 * (channels // 64), (rows + 63) // 64, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, channels)],
            output_dtypes=[mx.float16],
        )[0]

    return with_transforms(
        metal,
        partial(_fused_fp16_reference, has_update=has_update, residual=residual),
        vjp_fn=_make_swiglu_vjp(has_update, residual, mx.float16),
    )


@cache
def _up_gate_16bit(dtype: mx.Dtype, native_tile: bool) -> Callable:
    def metal(x: mx.array, w12: mx.array) -> mx.array:
        return _run_up_gate_16bit(x, w12, dtype, native_tile)

    def reference(x: mx.array, w12: mx.array) -> mx.array:
        return _gate_reference(x @ w12.T)

    def vjp(primals: tuple[mx.array, ...], cotangent: mx.array, output: mx.array) -> tuple[mx.array, mx.array]:
        x, w12 = primals
        dab = _run_up_gate_bwd_16bit(x, w12, cotangent.astype(dtype), dtype, native_tile, save_g=False)[0]
        return dab @ w12, _splitk_tmm(dab, x, dtype)

    return with_transforms(metal, reference, vjp_fn=vjp)


@cache
def _metal_swiglu_generic(has_update: bool, residual: bool, comp: mx.Dtype, stream_dtype: mx.Dtype) -> Callable:
    def metal(
        x: mx.array,
        u_in: mx.array,
        norm_weight: mx.array,
        norm_bias: mx.array,
        eps_arr: mx.array,
        w12_c: mx.array,
        w3_c: mx.array,
    ) -> mx.array:
        rows, channels = x.shape
        hidden = w3_c.shape[1]
        update = u_in if has_update else None
        if stream_dtype == comp and comp in (mx.float16, mx.bfloat16) and channels % 32 == 0:
            normalized = ln_half(x, norm_weight, norm_bias, eps_arr, update=update)
        else:
            norm = normalize(False, out_dtype=comp)
            args = (x.reshape(1, rows, channels), norm_weight, norm_bias, eps_arr[0])
            normalized = norm(*args) if update is None else norm(*args, update.reshape(1, rows, channels))
        norm_2d = normalized.reshape(rows, channels)
        if _uses_up_gate_16bit(comp, rows, channels, hidden):
            gated = _run_up_gate_16bit(norm_2d, w12_c, comp, native_tile=True)
        else:
            gated = _gate()(norm_2d @ w12_c.T)
        if residual and update is None and stream_dtype == comp:
            return mx.addmm(x, gated, w3_c.T)
        out = gated @ w3_c.T
        return _residual(x, out, update) if residual else out

    def reference(
        x: mx.array,
        u_in: mx.array,
        norm_weight: mx.array,
        norm_bias: mx.array,
        eps_arr: mx.array,
        w12_c: mx.array,
        w3_c: mx.array,
    ) -> mx.array:
        stream = x + u_in if has_update else x
        normalized = _layer_norm_f32(stream, norm_weight, norm_bias, eps_arr).astype(stream_dtype).astype(comp)
        out = _gate_reference(normalized @ w12_c.T) @ w3_c.T
        return (stream + out.astype(stream_dtype)) if residual else out

    return with_transforms(metal, reference, vjp_fn=_make_swiglu_vjp(has_update, residual, comp))


@mx.compile
def _residual(x: mx.array, projected: mx.array, update: mx.array | None) -> mx.array:
    stream = x if update is None else x + update
    return stream + projected.astype(stream.dtype)


def _uses_fused_fp16(comp: mx.Dtype, rows: int, channels: int, hidden: int) -> bool:
    # The fused FP16 down-GEMM tiles 64x64 without split-K; require narrow outputs
    # (<= 128) and enough output tiles, using Steel split-K GEMM for wider/smaller shapes.
    fused_tiles = ((rows + 63) // 64) * (channels // 64)
    return comp == mx.float16 and channels <= 128 and channels % 64 == 0 and hidden % 32 == 0 and fused_tiles >= 64


def _swiglu_backend(comp: mx.Dtype, rows: int, channels: int, hidden: int) -> str:
    return "metal_fused_fp16" if _uses_fused_fp16(comp, rows, channels, hidden) else "metal_gate"


def swiglu_transition(
    x: mx.array,
    norm_weight: mx.array,
    norm_bias: mx.array,
    w12: mx.array,
    w3: mx.array,
    *,
    eps: float = 1e-5,
    residual: bool = True,
    update: mx.array | None = None,
    matmul_dtype: mx.Dtype | None = None,
    fallback: bool | None = None,
) -> mx.array:
    """Run the normalized SwiGLU transition on [..., C].

    Weights are [2H, C] and [C, H]. An optional update is added to the input
    before normalization. Projections use matmul_dtype and the residual uses
    the input stream dtype.
    """
    if not x.ndim or not x.shape[-1]:
        raise ValueError("the transition requires an input with positive channel width")
    channels = x.shape[-1]
    hidden = w3.shape[1]
    if w3.ndim != 2 or w3.shape[0] != channels or not hidden or w12.shape != (2 * hidden, channels):
        raise ValueError("weights must have shapes [2H, C] and [C, H] with positive H")
    if norm_weight.shape != (channels,) or norm_bias.shape != (channels,):
        raise ValueError("normalization weight and bias must have shape [C]")
    if update is not None and update.shape != x.shape:
        raise ValueError("the residual update must have the same shape as x")

    comp = x.dtype if matmul_dtype is None else matmul_dtype
    stream_dtype = x.dtype if update is None else mx.result_type(x, update)
    shape = x.shape
    rows = prod(shape[:-1])
    x = x.reshape(rows, channels).astype(stream_dtype)
    if update is not None:
        update = update.reshape(rows, channels).astype(stream_dtype)
    norm_weight, norm_bias = norm_weight.astype(mx.float32), norm_bias.astype(mx.float32)
    reason = None
    supported = (mx.float16, mx.bfloat16, mx.float32)
    if not rows or channels > 1024 or comp not in supported:
        reason = "Metal SwiGLU requires nonempty float32, float16 or bfloat16 projections and channel width up to 1024"
    if stream_dtype not in supported:
        reason = "Metal SwiGLU requires a float32, float16 or bfloat16 input stream"
    metal = use_metal(fallback, reason)
    if metal:
        u_in = mx.zeros((1,), dtype=stream_dtype) if update is None else update
        eps_arr = mx.array([eps], mx.float32)
        if _uses_fused_fp16(comp, rows, channels, hidden):
            fuse_res = residual and stream_dtype == mx.float16
            out_h = _fused_fp16_swiglu(update is not None, fuse_res)(
                x,
                u_in,
                norm_weight,
                norm_bias,
                eps_arr,
                w12.astype(mx.float16),
                w3.astype(mx.float16),
            )
            if fuse_res:
                return out_h.reshape(shape)
            return (_residual(x, out_h, update) if residual else out_h).reshape(shape)
        out = _metal_swiglu_generic(update is not None, residual, comp, stream_dtype)(
            x,
            u_in,
            norm_weight,
            norm_bias,
            eps_arr,
            w12.astype(comp),
            w3.astype(comp),
        )
        return out.reshape(shape)

    stream = x if update is None else x + update
    normalized = mx.fast.layer_norm(stream.astype(mx.float32), norm_weight, norm_bias, eps)
    normalized = normalized.astype(stream_dtype).astype(comp)
    norm_2d = normalized.reshape(rows, channels)
    w12_c = w12.astype(comp)
    w3_c = w3.astype(comp)
    gated = _gate_reference(norm_2d @ w12_c.T)
    if residual and update is None and stream_dtype == comp:
        return mx.addmm(x, gated, w3_c.T).reshape(shape)
    out = gated @ w3_c.T
    return (_residual(x, out, update) if residual else out).reshape(shape)


@cache
def _factored_swiglu_gather_kernel() -> Callable:
    return metal_kernel(
        name="hpf_factored_swiglu_gather",
        input_names=["a", "b", "c", "hq", "ca", "cb", "ids", "inv_scale"],
        output_names=["out"],
        source=FACTORED_SWIGLU_GATHER,
    )


def _factored_swiglu_gather_reference(
    a: mx.array,
    b: mx.array,
    c: mx.array,
    hq: mx.array,
    ca: mx.array,
    cb: mx.array,
    ids: mx.array,
    inv_scale: mx.array,
    *,
    out_dtype: mx.Dtype,
) -> mx.array:
    h = (
        ca[..., None].astype(mx.float32) * mx.take(a, ids, axis=1).astype(mx.float32)
        + cb[..., None].astype(mx.float32) * mx.take(b, ids, axis=1).astype(mx.float32)
        + mx.take(c, ids, axis=1).astype(mx.float32)
        + hq.astype(mx.float32)
    )
    h1, h2 = mx.split(h, 2, axis=-1)
    return ((h1 * mx.sigmoid(h1)) * h2 * inv_scale).astype(out_dtype)


@cache
def _factored_swiglu_gather_op(out_dtype: mx.Dtype) -> Callable:
    kernel = _factored_swiglu_gather_kernel()

    def metal(
        a: mx.array,
        b: mx.array,
        c: mx.array,
        hq: mx.array,
        ca: mx.array,
        cb: mx.array,
        ids: mx.array,
        inv_scale: mx.array,
    ) -> mx.array:
        m, n_atoms, two_h = hq.shape
        hdim = two_h // 2
        vec4 = hdim % 4 == 0
        nx = hdim // 4 if vec4 else hdim
        mn = m * n_atoms
        tg_x = min(nx, 256)
        tg_y = min(mn, 256 // tg_x)
        return kernel(
            inputs=[a, b, c, hq, ca, cb, ids, inv_scale],
            template=[("OT", out_dtype), ("Vec4", vec4)],
            grid=(nx, mn, 1),
            threadgroup=(tg_x, tg_y, 1),
            output_shapes=[(m, n_atoms, hdim)],
            output_dtypes=[out_dtype],
        )[0]

    return with_transforms(metal, partial(_factored_swiglu_gather_reference, out_dtype=out_dtype))


def factored_swiglu_gather(
    a: mx.array,
    b: mx.array,
    c: mx.array,
    hq: mx.array,
    ca: mx.array,
    cb: mx.array,
    ids: mx.array,
    *,
    inv_scale: float = 1.0,
    out_dtype: mx.Dtype | None = None,
    fallback: bool | None = None,
) -> mx.array:
    """Fused token-to-atom gather + linear combine + SwiGLU activation.

    Computes ``silu(h1) * h2 * inv_scale`` where
    ``[h1 | h2] = ca * a[..., ids, :] + cb * b[..., ids, :] + c[..., ids, :] + hq``.
    """
    if hq.ndim < 2 or hq.shape[-1] % 2 or hq.shape[-1] == 0:
        raise ValueError("hq must have shape [..., N, 2H] with positive H")
    batch = hq.shape[:-2]
    n_atoms, two_h = hq.shape[-2:]
    m = prod(batch) if batch else 1
    t1 = a.shape[-2]
    if a.shape != (*batch, t1, two_h):
        raise ValueError(f"a shape {a.shape} must match {(*batch, t1, two_h)}")
    if b.shape[-2:] != (t1, two_h) or c.shape[-2:] != (t1, two_h) or b.shape != c.shape:
        raise ValueError("b and c must match with trailing shape [T1, 2H]")
    if ca.shape != (*batch, n_atoms) or cb.shape != (*batch, n_atoms):
        raise ValueError(f"ca and cb must have shape {(*batch, n_atoms)}")
    if ids.shape != (n_atoms,):
        raise ValueError(f"ids must have shape ({n_atoms},), got {ids.shape}")

    mc = prod(b.shape[:-2]) if b.ndim > 2 else 1
    if mc not in (1, m):
        raise ValueError(f"b/c batch size {mc} must be 1 or match m={m}")

    odt = hq.dtype if out_dtype is None else out_dtype
    a3 = mx.contiguous(a.reshape(m, t1, two_h))
    b3 = mx.contiguous(b.reshape(mc, t1, two_h))
    c3 = mx.contiguous(c.reshape(mc, t1, two_h))
    hq3 = mx.contiguous(hq.reshape(m, n_atoms, two_h))
    ca2 = mx.contiguous(ca.astype(mx.float32).reshape(m, n_atoms))
    cb2 = mx.contiguous(cb.astype(mx.float32).reshape(m, n_atoms))
    ids1 = mx.contiguous(ids.astype(mx.int32))
    sc1 = mx.array([float(inv_scale)], dtype=mx.float32)

    reason = None
    supported = (mx.float16, mx.bfloat16, mx.float32)
    if not hq.size or any(x.dtype not in supported for x in (a3, b3, c3, hq3)) or odt not in supported:
        reason = "Metal factored_swiglu_gather requires nonempty float32/float16/bfloat16 tensors"

    args = (a3, b3, c3, hq3, ca2, cb2, ids1, sc1)
    if use_metal(fallback, reason):
        out = _factored_swiglu_gather_op(odt)(*args)
    else:
        out = _factored_swiglu_gather_reference(*args, out_dtype=odt)
    return out.reshape(*batch, n_atoms, two_h // 2)
