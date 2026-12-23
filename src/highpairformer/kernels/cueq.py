"""cuEquivariance CUDA backend for ``highpairformer.jax``.

Discovered automatically by :mod:`highpairformer.jax._runtime` whenever
``cuequivariance-jax`` and ``triton`` are installed on a CUDA GPU (and no
higher-priority ``highpairformer.kernels.cuda`` backend is active). Disable
with ``HIGHPAIRFORMER_CUEQ=0``.
"""

from __future__ import annotations

import ctypes
import functools
import inspect
import math
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import jax
import jax.core
import jax.extend.core
import jax.numpy as jnp
from jax import custom_vjp
from jax.interpreters import batching, mlir, xla

from highpairformer._precision import Precision
from highpairformer.jax import _runtime
from highpairformer.jax._ops_core import _layer_norm

__all__ = [
    "available",
    "load_cueq",
    "outer_product_mean",
    "pair_bias_projection",
    "preferred_bias_dtype",
    "prefers_cudnn_biased_attention",
    "supports_swiglu",
    "supports_swiglu_transition",
    "supports_triangle_attention",
    "supports_triangle_multiplicative_update",
    "supports_trimul",
    "supports_windowed_biased_attention",
    "swiglu_transition",
    "triangle_attention",
    "triangle_multiplicative_update",
    "windowed_biased_attention",
]

# CUDA libraries that cuequivariance's native ops link against without RPATH (cuBLASLt before cuBLAS).
_CUEQ_DEPENDENCIES = ("libnvrtc.so.[0-9]*", "libcublasLt.so.[0-9]*", "libcublas.so.[0-9]*")
_SWIGLU_CHUNK_BUDGET = 32 << 20
_OPM_CHUNK_BUDGET = 128 << 20
_PAIR_BIAS_CHUNK_BUDGET = 512 << 20
_SM100_FAST_HEAD_DIMS = frozenset({16, 32, 64, 128})


def _preload_cuda_libraries() -> None:
    """Preload pip-installed NVIDIA shared libraries globally so ``libcue_ops.so`` resolves them."""
    try:
        import nvidia
    except ImportError:
        return
    roots = [Path(root) for root in nvidia.__path__]
    lib_dirs = [d for root in roots for d in (*root.glob("*/lib"), *root.glob("*/*/lib"))]
    for pattern in _CUEQ_DEPENDENCIES:
        for path in sorted(p for d in lib_dirs for p in d.glob(pattern)):
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
            except OSError:
                continue


def _memoize_cueq_kernel_lookup() -> None:
    """Cache cuEq's Triton dual-GEMM lookup, skip its unused 1.6M-entry AOT table, and use Blackwell tiles."""
    try:
        from cuequivariance_jax.triangle import _sigmoid_gated_dual_gemm as gemm
    except ImportError:
        return
    gemm_mod: Any = gemm
    lookup = getattr(gemm_mod, "_get_autotuned_kernel", None)
    if not callable(lookup) or hasattr(lookup, "cache_info"):
        return
    if os.environ.get("CUEQ_TRITON_TUNING") == "AOT":
        gemm_mod._get_autotuned_kernel = functools.cache(lookup)
        return

    def without_table(is_forward: bool) -> Any:
        table = (32, 2048 * 2048 + 1, 32)
        gemm_mod.range = lambda *args: range(0) if args == table else range(*args)
        try:
            kernel = lookup(is_forward)
        finally:
            delattr(gemm_mod, "range")

        fwd_wrapper = getattr(gemm_mod, "fused_sigmoid_gated_dual_gemm_forward_kernel_wrapper", None)
        if is_forward and callable(fwd_wrapper) and not os.environ.get("CUEQ_TRITON_TUNING") and _cuda_sm_arch() >= 90:
            # Default cuEq Triton tile (64x32, 4 warps) underutilizes Hopper/Blackwell SMs; 128x128 (8 warps) is ~1.3x
            # faster while staying inside sigmoid_gated_dual_gemm_fwd_p (preserving vmap, grad, bias, and batching).
            def hopper_blackwell_fwd(*args: Any, **kwargs: Any) -> Any:
                x1 = args[0] if args else kwargs["x1"]
                w1 = args[2] if len(args) > 2 else kwargs["w1"]
                n_out, k = int(w1.shape[0]), int(x1.shape[1])
                if (
                    x1.dtype in (jnp.bfloat16, jnp.float16)
                    and n_out % 64 == 0
                    and k % 32 == 0
                    and "TILE_M" not in kwargs
                ):
                    return fwd_wrapper(
                        *args,
                        **kwargs,
                        TILE_M=128,
                        TILE_N=min(128, n_out),
                        TILE_K=32,
                        num_stages=4,
                        num_warps=8,
                    )
                return kernel(*args, **kwargs)

            return hopper_blackwell_fwd
        return kernel

    gemm_mod._get_autotuned_kernel = functools.cache(without_table)


@functools.cache
def load_cueq() -> ModuleType | None:
    """Import ``cuequivariance_jax`` if installed, else return ``None``."""
    _preload_cuda_libraries()
    try:
        import cuequivariance_jax
    except ImportError:
        return None
    _memoize_cueq_kernel_lookup()
    return cuequivariance_jax


@functools.cache
def _load_cueq_ops() -> ModuleType | None:
    if load_cueq() is None:
        return None
    try:
        import cuequivariance_ops_jax
    except ImportError:
        return None
    return cuequivariance_ops_jax


@functools.cache
def _layer_norm_transpose() -> Any | None:
    if load_cueq() is None:
        return None
    try:
        from cuequivariance_jax.triangle._layer_norm_transpose import layer_norm_transpose
    except ImportError:
        return None
    return layer_norm_transpose


@functools.cache
def _needs_fp32_bias(dtype_name: str, head_dim: int, s_kv: int, is_bwd: bool) -> bool:
    ops = _load_cueq_ops()
    if ops is None:
        return True
    try:
        from cuequivariance_ops_jax._common import _dtype, needs_fp32_bias_bwd, needs_fp32_bias_fwd

        dt = _dtype(jnp.dtype(dtype_name))
        if is_bwd:
            return bool(needs_fp32_bias_bwd(dt, head_dim, s_kv, True, 0))
        return bool(needs_fp32_bias_fwd(dt, head_dim, s_kv, 0))
    except Exception:
        return True


@functools.cache
def _is_blackwell() -> bool:
    """True on SM100/SM120 GPUs where cuEq's native BF16-bias Blackwell kernels are active."""
    return not _needs_fp32_bias("bfloat16", 32, 64, False)


@functools.cache
def _cuda_sm_arch() -> int:
    """Return the active CUDA SM architecture number (e.g., 90 for H100, 120 for SM120), or 0."""
    try:
        import triton

        target = triton.runtime.driver.active.get_current_target()
        if getattr(target, "backend", None) == "cuda":
            return int(target.arch)
    except Exception:
        pass
    return 100 if _is_blackwell() else 0


@functools.cache
def _supports_strided_triattn_ops() -> bool:
    ops = _load_cueq_ops()
    if ops is None or not getattr(ops, "TRIANGLE_ATTENTION_ACCEPTS_NO_MASK", False):
        return False
    fwd = getattr(ops, "triangle_attention_cuda_fwd", None)
    bwd = getattr(ops, "triangle_attention_cuda_bwd", None)
    return (
        callable(fwd)
        and callable(bwd)
        and "qo_strides" in inspect.signature(fwd).parameters
        and "qo_strides" in inspect.signature(bwd).parameters
    )


@functools.cache
def available() -> bool:
    """True when ``cuequivariance_jax`` and ``triton`` are available on a CUDA GPU."""
    if load_cueq() is None or not any(d.platform == "gpu" for d in jax.devices()):
        return False
    try:
        import triton  # noqa: F401
    except ImportError:
        return False
    return True


def preferred_bias_dtype(dtype: Any) -> Any:
    """Prefer native BF16 attention bias on Blackwell (SM100/SM120); keep FP32 for FP16 to avoid -1e6 overflow."""
    if jnp.dtype(dtype) == jnp.bfloat16 and _is_blackwell():
        return jnp.bfloat16
    return jnp.float32


def prefers_cudnn_biased_attention(dtype: Any, head_dim: int) -> bool:
    """True when cuDNN SDPA is faster than routing ``biased_attention`` through ``cueq.triangle_attention``."""
    return (
        jnp.dtype(dtype) in (jnp.bfloat16, jnp.float16)
        and 0 < head_dim <= 128
        and head_dim % 8 == 0
        and head_dim not in _SM100_FAST_HEAD_DIMS
    )


def supports_trimul(
    x: jax.Array,
    *,
    c_hidden: int | None = None,
    has_bias: bool = False,
    fast_variance: bool = False,
) -> bool:
    """Whether cuEquivariance supports fused triangle multiplication for ``x``."""
    del has_bias
    c_z = int(x.shape[-1])
    c_h = c_z if c_hidden is None else int(c_hidden)
    return (
        not fast_variance
        and c_z == c_h
        and c_z % 32 == 0
        and jnp.dtype(x.dtype) in (jnp.float16, jnp.bfloat16, jnp.float32)
    )


supports_triangle_multiplicative_update = supports_trimul


def supports_triangle_attention(dtype: Any, head_dim: int) -> bool:
    """Whether cuEquivariance supports fused triangle attention for ``(dtype, head_dim)``."""
    dt = jnp.dtype(dtype)
    if dt == jnp.float32:
        return 0 < head_dim <= 32 and head_dim % 4 == 0
    if dt in (jnp.float16, jnp.bfloat16):
        return 0 < head_dim <= 128 and head_dim % 4 == 0
    return False


def supports_swiglu_transition(dtype: Any, channels: int, w12: jax.Array, w3: jax.Array) -> bool:
    """Whether the CUDA/cuEq backend has an optimized BF16/FP16 L2-chunked SwiGLU path."""
    del channels
    return (
        jax.config.jax_default_matmul_precision is None
        and jnp.dtype(dtype) in (jnp.bfloat16, jnp.float16)
        and w12.ndim == 2
        and w3.ndim == 2
    )


supports_swiglu = supports_swiglu_transition


def supports_windowed_biased_attention(dtype: Any = jnp.bfloat16, head_dim: int = 32) -> bool:
    """Whether the CUDA/cuEq backend has a native BF16/FP16 windowed biased-attention path."""
    return (
        jax.config.jax_default_matmul_precision is None
        and jnp.dtype(dtype) in (jnp.bfloat16, jnp.float16)
        and 0 < head_dim <= 128
    )


# ---------------------------------------------------------------------------
# Triangle Multiplicative Update


def _cublas_trimul(
    x: jax.Array,
    mask: jax.Array | None,
    nw_in: jax.Array,
    nb_in: jax.Array,
    wp_in: jax.Array,
    wg_in: jax.Array,
    nw_out: jax.Array,
    nb_out: jax.Array,
    wp_out: jax.Array,
    wg_out: jax.Array,
    lnt: Any | None,
    *,
    outgoing: bool,
    eps: float,
) -> jax.Array:
    """cuBLAS/XLA TriMul for small ``N`` and wide channels (avoids ``[5, C, N, N]`` HBM peak and Triton overhead)."""
    n, _, c_z = x.shape
    zn = _layer_norm(x, nw_in, nb_in, eps)
    proj = jnp.einsum("ijc,oc->oij", zn, jnp.concatenate([wp_in, wg_in], axis=0)).reshape(4, c_z, n, n)
    a, b = proj[0] * jax.nn.sigmoid(proj[2]), proj[1] * jax.nn.sigmoid(proj[3])
    if mask is not None:
        m = mask.astype(a.dtype)[None]
        a, b = a * m, b * m
    dims = (((2,), (2,)), ((0,), (0,))) if outgoing else (((1,), (1,)), ((0,), (0,)))
    y = jax.lax.dot_general(a, b, dimension_numbers=dims)
    gate = jax.nn.sigmoid(zn @ wg_out.T)
    if lnt is not None and n > 100:
        yn = lnt(y[None], nw_out.astype(x.dtype), nb_out.astype(x.dtype), eps=eps, layout="bdij->bijd")[0]
        return (yn @ wp_out.T) * gate
    yf = y.astype(jnp.float32)
    ym = yf.mean(axis=0, keepdims=True)
    yv = jnp.mean(jnp.square(yf - ym), axis=0, keepdims=True)
    yn_cnn = (
        (yf - ym) * jax.lax.rsqrt(yv + eps) * nw_out.astype(jnp.float32)[:, None, None]
        + nb_out.astype(jnp.float32)[:, None, None]
    ).astype(x.dtype)
    return jnp.einsum("cij,oc->ijo", yn_cnn, wp_out) * gate


def triangle_multiplicative_update(
    x: jax.Array,
    direction: str = "outgoing",
    key: jax.Array | None = None,
    mask: jax.Array | None = None,
    norm_in_weight: jax.Array | None = None,
    norm_in_bias: jax.Array | None = None,
    p_in_weight: jax.Array | None = None,
    p_in_bias: jax.Array | None = None,
    g_in_weight: jax.Array | None = None,
    g_in_bias: jax.Array | None = None,
    norm_out_weight: jax.Array | None = None,
    norm_out_bias: jax.Array | None = None,
    p_out_weight: jax.Array | None = None,
    p_out_bias: jax.Array | None = None,
    g_out_weight: jax.Array | None = None,
    g_out_bias: jax.Array | None = None,
    eps: float = 1e-5,
    precision: Precision = Precision.DEFAULT,
    fallback: bool | None = None,
) -> jax.Array:
    """cuEquivariance-backed ``triangle_multiplicative_update`` with cuBLAS small-N/wide-channel dispatch."""
    cueq = load_cueq()
    if cueq is None:
        raise RuntimeError("cuequivariance_jax is not installed")
    prec = Precision(int(precision))
    has_bias = any(b is not None for b in (p_in_bias, g_in_bias, p_out_bias, g_out_bias))
    c_z = x.shape[-1] if x.ndim > 0 else 0
    is_std_half_3d = (
        fallback is not True
        and x.ndim == 3
        and x.shape[0] == x.shape[1]
        and x.dtype in (jnp.bfloat16, jnp.float16)
        and prec == Precision.DEFAULT
        and not has_bias
        and p_in_weight is not None
        and g_in_weight is not None
        and p_out_weight is not None
        and g_out_weight is not None
        and p_in_weight.shape == (2 * c_z, c_z)
        and g_in_weight.shape == (2 * c_z, c_z)
        and p_out_weight.shape == (c_z, c_z)
        and g_out_weight.shape == (c_z, c_z)
        and p_in_weight.dtype == g_in_weight.dtype == p_out_weight.dtype == g_out_weight.dtype == x.dtype
    )
    if (
        is_std_half_3d
        and c_z >= 256
        and (int(x.shape[0]) < 512 or c_z >= 384 or _runtime.is_differentiating())
        and (lnt := _layer_norm_transpose()) is not None
    ):
        nw_in = jnp.ones((c_z,), x.dtype) if norm_in_weight is None else norm_in_weight
        nb_in = jnp.zeros((c_z,), x.dtype) if norm_in_bias is None else norm_in_bias
        nw_out = jnp.ones((c_z,), x.dtype) if norm_out_weight is None else norm_out_weight
        nb_out = jnp.zeros((c_z,), x.dtype) if norm_out_bias is None else norm_out_bias
        return _cublas_trimul(
            x,
            mask,
            nw_in,
            nb_in,
            p_in_weight,
            g_in_weight,
            nw_out,
            nb_out,
            p_out_weight,
            g_out_weight,
            lnt,
            outgoing=(direction == "outgoing"),
            eps=eps,
        )

    cueq_prec = getattr(cueq, "Precision", None)
    if cueq_prec is None:
        from cuequivariance_jax.triangle._utils import Precision as cueq_prec

    def _cast_opt(a: jax.Array | None) -> jax.Array | None:
        return None if a is None else a.astype(x.dtype)

    return cueq.triangle_multiplicative_update(
        x,
        direction=direction,
        key=key,
        mask=_cast_opt(mask),
        norm_in_weight=_cast_opt(norm_in_weight),
        norm_in_bias=_cast_opt(norm_in_bias),
        p_in_weight=p_in_weight,
        p_in_bias=p_in_bias,
        g_in_weight=g_in_weight,
        g_in_bias=g_in_bias,
        norm_out_weight=_cast_opt(norm_out_weight),
        norm_out_bias=_cast_opt(norm_out_bias),
        p_out_weight=p_out_weight,
        p_out_bias=p_out_bias,
        g_out_weight=g_out_weight,
        g_out_bias=g_out_bias,
        eps=eps,
        precision=cueq_prec[prec.name],
        fallback=fallback,
    )


# ---------------------------------------------------------------------------
# Zero-copy BNSHD Strided Triangle Attention (with vmap + custom_vjp)


_strided_fwd_p = jax.extend.core.Primitive("hpf_cueq_triattn_bnshd_fwd")
_strided_fwd_p.multiple_results = True
_strided_bwd_p = jax.extend.core.Primitive("hpf_cueq_triattn_bnshd_bwd")
_strided_bwd_p.multiple_results = True


def _bnshd_strides(n: int, s: int, h: int, d: int) -> tuple[int, int, int, int, int]:
    """Element strides in logical ``[B, N, H, S, D]`` order for a contiguous ``[B, N, S, H, D]`` buffer."""
    return (n * s * h * d, s * h * d, d, h * d, 1)


def _strided_fwd_abstract_eval(
    q: jax.core.ShapedArray,
    k: jax.core.ShapedArray,
    v: jax.core.ShapedArray,
    bias: jax.core.ShapedArray,
    *mask: jax.core.ShapedArray,
    **unused_kwargs: Any,
) -> tuple[jax.core.ShapedArray, jax.core.ShapedArray, jax.core.ShapedArray]:
    del k, v, bias, mask, unused_kwargs
    b, n, sq, h, d = q.shape
    stat = jax.core.ShapedArray((b, n, h, sq, 1), jnp.float32)
    return jax.core.ShapedArray((b, n, sq, h, d), q.dtype), stat, stat


def _strided_bwd_abstract_eval(
    da: jax.core.ShapedArray,
    a: jax.core.ShapedArray,
    lse: jax.core.ShapedArray,
    q: jax.core.ShapedArray,
    k: jax.core.ShapedArray,
    v: jax.core.ShapedArray,
    bias: jax.core.ShapedArray,
    *mask: jax.core.ShapedArray,
    **unused_kwargs: Any,
) -> tuple[jax.core.ShapedArray, jax.core.ShapedArray, jax.core.ShapedArray, jax.core.ShapedArray]:
    del da, a, lse, mask, unused_kwargs
    return (
        jax.core.ShapedArray(q.shape, q.dtype),
        jax.core.ShapedArray(k.shape, k.dtype),
        jax.core.ShapedArray(v.shape, v.dtype),
        jax.core.ShapedArray(bias.shape, bias.dtype),
    )


def _strided_fwd_impl(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    *mask_operands: jax.Array,
    scale: float,
    precision: jax.lax.Precision | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    ops = _load_cueq_ops()
    assert ops is not None
    b, n, sq, h, d = q.shape
    sk = k.shape[2]
    out, lse, amax = ops.triangle_attention_cuda_fwd(
        q.reshape(b, n, h, sq, d),
        k.reshape(b, n, h, sk, d),
        v.reshape(b, n, h, sk, d),
        mask_operands[0] if mask_operands else None,
        bias,
        scale,
        precision,
        qo_strides=_bnshd_strides(n, sq, h, d),
        kv_strides=_bnshd_strides(n, sk, h, d),
    )
    return out.reshape(b, n, sq, h, d), lse, amax


def _strided_bwd_impl(
    da: jax.Array,
    a: jax.Array,
    lse: jax.Array,
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    *mask_operands: jax.Array,
    scale: float,
    precision: jax.lax.Precision | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array]:
    ops = _load_cueq_ops()
    assert ops is not None
    b, n, sq, h, d = q.shape
    sk = k.shape[2]
    dq, dk, dv, dbias = ops.triangle_attention_cuda_bwd(
        da.reshape(b, n, h, sq, d),
        a.reshape(b, n, h, sq, d),
        lse,
        q.reshape(b, n, h, sq, d),
        k.reshape(b, n, h, sk, d),
        v.reshape(b, n, h, sk, d),
        mask_operands[0] if mask_operands else None,
        bias,
        scale,
        precision,
        qo_strides=_bnshd_strides(n, sq, h, d),
        kv_strides=_bnshd_strides(n, sk, h, d),
    )
    return dq.reshape(b, n, sq, h, d), dk.reshape(b, n, sk, h, d), dv.reshape(b, n, sk, h, d), dbias.astype(bias.dtype)


def _strided_batching_rule(
    primitive: Any,
    num_outputs: int,
    batched_inputs: tuple[jax.Array, ...],
    vmapped_axes: tuple[int | None, ...],
    **kw: Any,
) -> Any:
    from cuequivariance_jax.triangle._naive_batching import naive_batching_rule

    return naive_batching_rule(
        primitive, (0,) * len(batched_inputs), (0,) * num_outputs, batched_inputs, vmapped_axes, **kw
    )


for _prim, _ae, _impl, _nout in (
    (_strided_fwd_p, _strided_fwd_abstract_eval, _strided_fwd_impl, 3),
    (_strided_bwd_p, _strided_bwd_abstract_eval, _strided_bwd_impl, 4),
):
    _prim.def_abstract_eval(_ae)
    _prim.def_impl(functools.partial(xla.apply_primitive, _prim))
    mlir.register_lowering(_prim, mlir.lower_fun(_impl, True), "cuda")
    batching.primitive_batchers[_prim] = functools.partial(_strided_batching_rule, _prim, _nout)


@functools.partial(custom_vjp, nondiff_argnums=(5, 6))
def _triattn_bnshd_strided(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None,
    scale: float,
    precision: jax.lax.Precision | None = None,
) -> list[jax.Array]:
    m_ops = () if mask is None else (mask,)
    return _strided_fwd_p.bind(q, k, v, bias, *m_ops, scale=scale, precision=precision)


def _triattn_bnshd_strided_fwd(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None,
    scale: float,
    precision: jax.lax.Precision | None = None,
) -> tuple[list[jax.Array], tuple[Any, ...]]:
    m_ops = () if mask is None else (mask,)
    a, lse, amax = _strided_fwd_p.bind(q, k, v, bias, *m_ops, scale=scale, precision=precision)
    return [a, lse, amax], (a, lse, q, k, v, bias, mask)


def _triattn_bnshd_strided_bwd(
    scale: float,
    precision: jax.lax.Precision | None,
    residuals: tuple[Any, ...],
    cotangents: tuple[jax.Array, jax.Array, jax.Array],
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array, None]:
    a, lse, q, k, v, bias, mask = residuals
    m_ops = () if mask is None else (mask,)
    dq, dk, dv, dbias = _strided_bwd_p.bind(
        cotangents[0], a, lse, q, k, v, bias, *m_ops, scale=scale, precision=precision
    )
    return dq, dk, dv, dbias, None


_triattn_bnshd_strided.defvjp(_triattn_bnshd_strided_fwd, _triattn_bnshd_strided_bwd)


def _pad_triattn_kv(
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None,
    pad: int,
    *,
    kv_axis: int,
) -> tuple[jax.Array, jax.Array, jax.Array, jax.Array | None]:
    if not pad:
        return k, v, bias, mask
    kv_pad = [(0, 0)] * 5
    kv_pad[kv_axis] = (0, pad)
    last_pad = ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad))
    pad_val = jnp.asarray(-65504.0 if bias.dtype == jnp.float16 else -1e30, bias.dtype)
    return (
        jnp.pad(k, kv_pad),
        jnp.pad(v, kv_pad),
        jnp.pad(bias, last_pad, constant_values=pad_val),
        None if mask is None else jnp.pad(mask, last_pad, constant_values=False),
    )


def triangle_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None = None,
    scale: float | None = None,
    precision: Precision | None = None,
    *,
    layout: str = "BNHSD",
    fallback: bool | None = None,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """cuEquivariance ``triangle_attention`` with zero-copy ``BNSHD`` strides and multiple-of-8 ``S_kv`` padding."""
    cueq = load_cueq()
    if cueq is None:
        raise RuntimeError("cuequivariance_jax is not installed")
    d = int(q.shape[-1])
    scale_f = 1.0 / math.sqrt(d) if scale is None else float(scale)
    prec = Precision.DEFAULT if precision is None else Precision(int(precision))
    if fallback is True or not supports_triangle_attention(q.dtype, d):
        if fallback is False:
            raise RuntimeError(f"cueq triangle_attention does not support dtype={q.dtype} with head_dim={d}")
        from highpairformer.jax._ops import _triattn_reference

        return _triattn_reference(q, k, v, bias, mask, scale=scale_f, layout=layout, precision=prec)

    prec_jax = None if precision is None else prec.to_jax()
    mask_b = None if mask is None else (mask != 0)
    real_cueq = hasattr(cueq, "triangle")
    is_half = q.dtype in (jnp.bfloat16, jnp.float16)
    sk = int(k.shape[2] if layout == "BNSHD" else k.shape[3])
    # Only SM100f/SM120f requires S_kv % 8 == 0; skip padding copies on Hopper/Ampere.
    pad = (-sk) % 8 if (is_half and (not real_cueq or _is_blackwell())) else 0
    dt_name = jnp.dtype(q.dtype).name
    native_bias = (
        real_cueq
        and is_half
        and not _needs_fp32_bias(dt_name, d, sk + pad, False)
        and (not _runtime.is_differentiating() or not _needs_fp32_bias(dt_name, d, sk + pad, True))
    )

    # Fast zero-copy BNSHD strided path on SM100f/SM120f (eliminates 4 full 5D swapaxes transposes).
    if layout == "BNSHD" and d % 8 == 0 and native_bias and _supports_strided_triattn_ops():
        k_in, v_in, bias_in, m_in = _pad_triattn_kv(k, v, bias.astype(q.dtype), mask_b, pad, kv_axis=2)
        out, lse, amax = _triattn_bnshd_strided(q, k_in, v_in, bias_in, m_in, scale_f, prec_jax)
        return out, lse, amax

    q_h = q if layout == "BNHSD" else jnp.swapaxes(q, 2, 3)
    k_h = k if layout == "BNHSD" else jnp.swapaxes(k, 2, 3)
    v_h = v if layout == "BNHSD" else jnp.swapaxes(v, 2, 3)
    bias_in = bias.astype(q_h.dtype if native_bias else jnp.float32)
    k_h, v_h, bias_in, mask_b = _pad_triattn_kv(k_h, v_h, bias_in, mask_b, pad, kv_axis=3)

    out, lse, amax = cueq.triangle_attention(
        q_h, k_h, v_h, bias=bias_in, mask=mask_b, scale=scale_f, precision=prec_jax
    )
    return (jnp.swapaxes(out, 2, 3) if layout == "BNSHD" else out), lse, amax


# ---------------------------------------------------------------------------
# Optimized CUDA/JAX SwiGLU, Windowed Attention, OPM, and Pair Bias Projection


def swiglu_transition(
    x: jax.Array,
    norm_weight: jax.Array,
    norm_bias: jax.Array,
    w12: jax.Array,
    w3: jax.Array,
    *,
    eps: float = 1e-5,
    residual: bool = True,
    update: jax.Array | None = None,
    matmul_dtype: Any = None,
    fallback: bool | None = None,
) -> jax.Array:
    """L2-chunked BF16/FP16 SwiGLU transition with fused residual update and native-dtype GEMM outputs."""
    comp = x.dtype if matmul_dtype is None else jnp.dtype(matmul_dtype)
    if (
        fallback is True
        or jax.config.jax_default_matmul_precision is not None
        or comp not in (jnp.bfloat16, jnp.float16)
        or w12.ndim != 2
        or w3.ndim != 2
    ):
        from highpairformer.jax._ops_core import _swiglu_reference

        return _swiglu_reference(
            x, norm_weight, norm_bias, w12, w3, eps=eps, residual=residual, update=update, matmul_dtype=comp
        )

    c = int(x.shape[-1])
    c_out = int(w3.shape[0])
    hid = int(w12.shape[0]) // 2
    w12_c = w12.astype(comp)
    w3_c = w3.astype(comp)
    stream_dtype = x.dtype if update is None else jnp.result_type(x.dtype, update.dtype)

    def apply_slab(xc: jax.Array, uc: jax.Array | None) -> jax.Array:
        stream = xc if uc is None else (xc.astype(stream_dtype) + uc.astype(stream_dtype))
        normed = _layer_norm(stream, norm_weight, norm_bias, eps).astype(comp)
        ab = normed @ w12_c.T
        a, b = ab[..., :hid], ab[..., hid:]
        gated = (jax.nn.silu(a.astype(jnp.float32)) * b.astype(jnp.float32)).astype(comp)
        out = (gated @ w3_c.T).astype(stream_dtype)
        return stream + out if residual else out

    rows = math.prod(x.shape[:-1])
    bytes_per_row = 2 * hid * jnp.dtype(comp).itemsize
    if rows == 0 or rows * bytes_per_row <= _SWIGLU_CHUNK_BUDGET:
        return apply_slab(x, update)

    raw = max(1, _SWIGLU_CHUNK_BUDGET // bytes_per_row)
    chunk = min(rows, 1 << (raw.bit_length() - 1))
    full = (rows // chunk) * chunk
    x_flat = x.reshape(rows, c)
    u_flat = None if update is None else jnp.broadcast_to(update, x.shape).reshape(rows, c)
    x_chunks = x_flat[:full].reshape(-1, chunk, c)
    if u_flat is None:
        parts = jax.lax.map(lambda xc: apply_slab(xc, None), x_chunks)
    else:
        u_chunks = u_flat[:full].reshape(-1, chunk, c)
        parts = jax.lax.map(lambda pair: apply_slab(pair[0], pair[1]), (x_chunks, u_chunks))
    merged = parts.reshape(full, c_out)
    if full < rows:
        tail_u = None if u_flat is None else u_flat[full:]
        merged = jnp.concatenate([merged, apply_slab(x_flat[full:], tail_u)], axis=0)
    return merged.reshape(*x.shape[:-1], c_out)


def windowed_biased_attention(
    q: jax.Array,
    k: jax.Array,
    v: jax.Array,
    bias: jax.Array,
    mask: jax.Array | None = None,
    *,
    window_queries: int,
    window_keys: int,
    scale: float,
    q_bias: jax.Array | None = None,
    gate: jax.Array | None = None,
    fallback: bool | None = None,
) -> jax.Array:
    """Native BF16/FP16 sliding-window biased attention (cuDNN SDPA for large atom counts, BF16 einsum otherwise)."""
    if (
        fallback is True
        or q.dtype not in (jnp.bfloat16, jnp.float16)
        or jax.config.jax_default_matmul_precision is not None
    ):
        from highpairformer.jax._ops_extra import _windowed_attention_reference

        return _windowed_attention_reference(
            q,
            k,
            v,
            bias,
            mask,
            window_queries=window_queries,
            window_keys=window_keys,
            scale=scale,
            q_bias=q_bias,
            gate=gate,
        )

    *batch, n_atoms, heads, width = q.shape
    nw = n_atoms // window_queries
    pad_left = (window_keys - window_queries) // 2
    idx = jnp.arange(nw)[:, None] * window_queries + jnp.arange(window_keys)[None, :] - pad_left
    inside = (idx >= 0) & (idx < n_atoms)
    clipped = jnp.clip(idx, 0, n_atoms - 1)

    q_in = q if q_bias is None else (q + q_bias.astype(q.dtype).reshape((1,) * len(batch) + (1, heads, width)))
    qw = q_in.reshape(*batch, nw, window_queries, heads, width)
    kw = jnp.take(k.astype(q.dtype), clipped, axis=-3)
    vw = jnp.take(v.astype(q.dtype), clipped, axis=-3)
    valid = inside if mask is None else (inside & jnp.take(mask != 0, clipped, axis=-1))
    valid_kv = valid[..., None, None]
    kw = jnp.where(valid_kv, kw, 0.0)
    vw = jnp.where(valid_kv, vw, 0.0)
    any_valid = jnp.any(valid, axis=-1)[..., None, None, None]

    # Use cuDNN SDPA when batch*windows is large enough to amortize launch overhead.
    out: jax.Array | None = None
    total_win = math.prod(batch) * nw
    if width % 8 == 0 and width <= 128 and total_win >= 256 and q.dtype == jnp.bfloat16:
        try:
            b_eff = jnp.where(valid[..., None, None, :], bias.astype(jnp.float32), -1e9).astype(q.dtype)
            b_eff = jnp.broadcast_to(b_eff, (*batch, nw, heads, window_queries, window_keys))
            sdpa = jax.nn.dot_product_attention(
                qw.reshape(total_win, window_queries, heads, width),
                kw.reshape(total_win, window_keys, heads, width),
                vw.reshape(total_win, window_keys, heads, width),
                bias=b_eff.reshape(total_win, heads, window_queries, window_keys),
                scale=scale,
                implementation="cudnn",
            )
            out = jnp.where(any_valid, sdpa.reshape(*batch, nw, window_queries, heads, width), 0.0)
        except (ValueError, NotImplementedError, TypeError, RuntimeError):
            out = None

    if out is None:
        logits = jnp.einsum("...wqhd,...wkhd->...whqk", qw, kw, preferred_element_type=jnp.float32) * scale
        logits = logits + bias.astype(jnp.float32)
        logits = jnp.where(valid[..., None, None, :], logits, -1e9)
        weights = jnp.where(any_valid, jax.nn.softmax(logits, axis=-1), 0.0).astype(q.dtype)
        out = jnp.einsum("...whqk,...wkhd->...wqhd", weights, vw, preferred_element_type=jnp.float32)

    out = out.reshape(*batch, n_atoms, heads, width)
    if gate is not None:
        out = out.astype(jnp.float32) * jax.nn.sigmoid(gate.astype(jnp.float32))
    return out.astype(q.dtype)


def outer_product_mean(
    a: jax.Array,
    b: jax.Array,
    denom: jax.Array,
    proj_weight: jax.Array | None = None,
    proj_bias: jax.Array | None = None,
    *,
    bias_div_num: bool = False,
    add_to: jax.Array | None = None,
    scale: jax.Array | None = None,
    chunk_size: int | None = None,
    fallback: bool | None = None,
) -> jax.Array:
    """BF16-native outer product mean avoiding FP32 intermediate HBM writes (FP16 falls back to avoid overflow)."""
    if (
        fallback is True
        or proj_weight is None
        or a.dtype != jnp.bfloat16
        or a.ndim != 3
        or b.ndim != 3
        or denom.ndim != 2
        or jax.config.jax_default_matmul_precision is not None
    ):
        from highpairformer.jax._ops_extra import outer_product_mean as ref_opm

        return ref_opm(
            a,
            b,
            denom,
            proj_weight=proj_weight,
            proj_bias=proj_bias,
            bias_div_num=bias_div_num,
            add_to=add_to,
            scale=scale,
            chunk_size=chunk_size,
            fallback=True,
        )

    from highpairformer.jax._ops_extra import _auto_chunk, _map_axis_chunks, _update_axis_chunks

    n_i, n_j = int(a.shape[1]), int(b.shape[1])
    c_a, c_b = int(a.shape[2]), int(b.shape[2])
    comp = a.dtype
    i_chunk = _auto_chunk(n_i, n_j * c_a * c_b * jnp.dtype(comp).itemsize, _OPM_CHUNK_BUDGET, chunk_size)
    out_dtype = add_to.dtype if add_to is not None else comp
    pw_c = proj_weight.astype(comp)
    pb_f32 = None if proj_bias is None else proj_bias.astype(jnp.float32)
    sc_f32 = None if scale is None else scale.astype(jnp.float32)
    b_c = b.astype(comp)

    def slab(i0: jax.Array | int, sz: int, add_sl: jax.Array | None = None) -> jax.Array:
        a_sl = jax.lax.dynamic_slice_in_dim(a, i0, sz, axis=1)
        inv_d = (1.0 / jax.lax.dynamic_slice_in_dim(denom, i0, sz, axis=0).astype(jnp.float32))[..., None]
        z_sl = jnp.einsum("sic,sjd->ijcd", a_sl, b_c).reshape(sz, n_j, c_a * c_b)
        proj = (z_sl * inv_d.astype(comp)).astype(comp) @ pw_c.T
        if pb_f32 is not None or sc_f32 is not None or out_dtype != comp:
            pf = proj.astype(jnp.float32)
            if pb_f32 is not None:
                pf = pf + (pb_f32 * inv_d if bias_div_num else pb_f32)
            if sc_f32 is not None:
                pf = pf * sc_f32
            if add_sl is not None:
                pf = add_sl.astype(jnp.float32) + pf
            return pf.astype(out_dtype)
        return proj if add_sl is None else (add_sl + proj)

    if add_to is not None:
        return _update_axis_chunks(add_to, lambda add_sl, i0, sz: slab(i0, sz, add_sl), chunk_size=i_chunk, axis=0)
    return _map_axis_chunks(n_i, slab, chunk_size=i_chunk, axis=0)


def pair_bias_projection(
    z: jax.Array,
    norm_weight: jax.Array,
    norm_bias: jax.Array | None,
    linear_weight: jax.Array,
    *,
    eps: float = 1e-5,
    out_dtype: Any = None,
    heads_first: bool = True,
    row_chunk: int | None = None,
    fallback: bool | None = None,
) -> jax.Array:
    """LayerNorm + direct ``...hij`` linear head projection avoiding FP32 output buffer and extra ``moveaxis``."""
    target_dtype = z.dtype if out_dtype is None else jnp.dtype(out_dtype)
    if (
        fallback is True
        or z.dtype not in (jnp.bfloat16, jnp.float16)
        or target_dtype not in (jnp.bfloat16, jnp.float16, jnp.float32)
        or jax.config.jax_default_matmul_precision is not None
    ):
        from highpairformer.jax._ops_extra import pair_bias_projection as ref_pbp

        return ref_pbp(
            z,
            norm_weight,
            norm_bias,
            linear_weight,
            eps=eps,
            out_dtype=target_dtype,
            heads_first=heads_first,
            row_chunk=row_chunk,
            fallback=True,
        )

    from highpairformer.jax._ops_extra import _auto_chunk, _map_axis_chunks

    nb = jnp.zeros((int(z.shape[-1]),), jnp.float32) if norm_bias is None else norm_bias
    w = linear_weight.astype(z.dtype)
    pref_dtype = jnp.float32 if target_dtype == jnp.float32 else None

    def project(z_in: jax.Array) -> jax.Array:
        ln = _layer_norm(z_in, norm_weight, nb, eps)
        spec = "...ijc,hc->...hij" if (heads_first and z_in.ndim >= 3) else "...c,hc->...h"
        return jnp.einsum(spec, ln, w, preferred_element_type=pref_dtype).astype(target_dtype)

    if z.ndim >= 3:
        n_rows = int(z.shape[-3])
        rc = _auto_chunk(
            n_rows,
            int(z.shape[-2]) * int(z.shape[-1]) * jnp.dtype(z.dtype).itemsize,
            _PAIR_BIAS_CHUNK_BUDGET,
            row_chunk,
        )
        return _map_axis_chunks(
            n_rows,
            lambda i0, sz: project(jax.lax.dynamic_slice_in_dim(z, i0, sz, axis=-3)),
            chunk_size=rc,
            axis=-2 if heads_first else -3,
        )
    out = project(z)
    return jnp.moveaxis(out, -1, -3) if heads_first else out
