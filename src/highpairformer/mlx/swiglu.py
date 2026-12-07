"""SwiGLU transitions with fused Metal FP16 and generic normalization/gate kernels."""

from collections.abc import Callable
from functools import cache
from math import prod
from typing import cast

import mlx.core as mx

from highpairformer.kernels.metal._shaders import (
    GEMM_RESIDUAL_FP16,
    LN_HALF,
    SWIGLU_UP_GATE_FP16,
)
from highpairformer.kernels.metal._shaders import (
    SWIGLU_GATE as _GATE,
)
from highpairformer.mlx import _metal
from highpairformer.mlx._metal import use_metal, with_transforms
from highpairformer.mlx._normalize import normalize

_SIMD_HEADER = "#include <metal_simdgroup_matrix>\n"


def _gate_reference(ab: mx.array) -> mx.array:
    a, b = mx.split(ab, 2, axis=-1)
    return (a * mx.sigmoid(a)) * b


@cache
def _gate() -> Callable:
    kernel = cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_swiglu_gate",
            input_names=["ab"],
            output_names=["out"],
            source=_GATE,
        ),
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

    return with_transforms(metal, _gate_reference)


@cache
def _ln_half_kernel() -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_ln_half",
            input_names=["x", "update", "nw", "nb", "eps"],
            output_names=["out"],
            source=LN_HALF,
        ),
    )


@cache
def _swiglu_up_gate_fp16_kernel() -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_swiglu_up_gate_fp16",
            input_names=["X", "W12"],
            output_names=["G"],
            header=_SIMD_HEADER,
            source=SWIGLU_UP_GATE_FP16,
        ),
    )


@cache
def _gemm_residual_fp16_kernel() -> Callable:
    return cast(
        Callable,
        mx.fast.metal_kernel(
            name="hpf_gemm_residual_fp16",
            input_names=["G", "W", "X_res", "U_res"],
            output_names=["Out"],
            header=_SIMD_HEADER,
            source=GEMM_RESIDUAL_FP16,
        ),
    )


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
    eps_val = float(cast(float, eps.item()))
    normalized = mx.fast.layer_norm(stream.astype(mx.float32), nw, nb, eps_val).astype(mx.float16)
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
        xn = _ln_half_kernel()(
            inputs=[x, update, nw, nb, eps],
            template=[("T", mx.float16), ("O", mx.float16), ("C", channels), ("HasUpdate", has_update)],
            grid=(128, (rows + 3) // 4, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, channels)],
            output_dtypes=[mx.float16],
        )[0]
        gated = _swiglu_up_gate_fp16_kernel()(
            inputs=[xn, w12],
            template=[("T", mx.float16), ("NativeTile", True), ("K_DIM", channels), ("H_DIM", hidden)],
            grid=(128 * (hidden // 32), (rows + 63) // 64, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(rows, hidden)],
            output_dtypes=[mx.float16],
        )[0]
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

    def ref(
        x: mx.array,
        update: mx.array,
        nw: mx.array,
        nb: mx.array,
        eps: mx.array,
        w12: mx.array,
        w3: mx.array,
    ) -> mx.array:
        return _fused_fp16_reference(x, update, nw, nb, eps, w12, w3, has_update=has_update, residual=residual)

    return with_transforms(metal, ref)


@cache
def _up_gate_16bit(dtype: mx.Dtype, native_tile: bool) -> Callable:
    def metal(x: mx.array, w12: mx.array) -> mx.array:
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

    def reference(x: mx.array, w12: mx.array) -> mx.array:
        return _gate_reference(x @ w12.T)

    return with_transforms(metal, reference)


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
        if _uses_fused_fp16(comp, rows, channels, hidden):
            u_in = mx.zeros((1,), dtype=stream_dtype) if update is None else update
            fuse_res = residual and stream_dtype == mx.float16
            out_h = _fused_fp16_swiglu(update is not None, fuse_res)(
                x,
                u_in,
                norm_weight,
                norm_bias,
                mx.array([eps], mx.float32),
                w12.astype(mx.float16),
                w3.astype(mx.float16),
            )
            if fuse_res:
                return out_h.reshape(shape)
            return (_residual(x, out_h, update) if residual else out_h).reshape(shape)
        if stream_dtype == comp and comp in (mx.float16, mx.bfloat16) and channels % 32 == 0 and channels <= 1024:
            from highpairformer.mlx.trimul import ln_half

            normalized = ln_half(x, norm_weight, norm_bias, mx.array([eps], mx.float32), update=update)
        else:
            norm = normalize(False, out_dtype=comp)
            args = (x.reshape(1, rows, channels), norm_weight, norm_bias, mx.array(eps, mx.float32))
            normalized = norm(*args) if update is None else norm(*args, update.reshape(1, rows, channels))
        gate = _gate()
    else:
        stream = x if update is None else x + update
        normalized = mx.fast.layer_norm(stream.astype(mx.float32), norm_weight, norm_bias, eps)
        normalized = normalized.astype(stream_dtype).astype(comp)
        gate = _gate_reference
    norm_2d = normalized.reshape(rows, channels)
    w12_c = w12.astype(comp)
    w3_c = w3.astype(comp)
    # Fuse up-projection + SiLU*gate directly into [rows, hidden] for large 16-bit pair
    # transitions so the [rows, 2*hidden] intermediate is never materialized in device memory.
    if (
        metal
        and comp in (mx.float16, mx.bfloat16)
        and channels % 32 == 0
        and hidden % 32 == 0
        and rows * 2 * hidden * comp.size >= (64 << 20)
    ):
        native_tile = comp == mx.float16 or _metal.gpu_capabilities().dynamic_caching
        gated = _up_gate_16bit(comp, native_tile)(norm_2d, w12_c)
    else:
        gated = gate(norm_2d @ w12_c.T)
    if residual and update is None and stream_dtype == comp:
        return mx.addmm(x, gated, w3_c.T).reshape(shape)
    out = gated @ w3_c.T
    return (_residual(x, out, update) if residual else out).reshape(shape)
