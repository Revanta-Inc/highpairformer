"""cuEquivariance CUDA backend for ``highpairformer.jax``.

Discovered automatically by :mod:`highpairformer.jax._runtime` whenever
``cuequivariance-jax`` and ``triton`` are installed on a CUDA GPU (and no
higher-priority ``highpairformer.kernels.cuda`` backend is active). Disable
with ``HIGHPAIRFORMER_CUEQ=0``.
"""

from __future__ import annotations

import ctypes
import functools
import math
import os
from pathlib import Path
from types import ModuleType
from typing import Any

import jax
import jax.numpy as jnp

from highpairformer._precision import Precision

__all__ = [
    "available",
    "load_cueq",
    "supports_triangle_attention",
    "supports_trimul",
    "triangle_attention",
    "triangle_multiplicative_update",
]

# CUDA libraries that cuequivariance's native ops link against without RPATH (cuBLASLt before cuBLAS).
_CUEQ_DEPENDENCIES = ("libnvrtc.so.[0-9]*", "libcublasLt.so.[0-9]*", "libcublas.so.[0-9]*")


def _is_differentiating() -> bool:
    from jax._src import core
    from jax._src.interpreters import ad

    trace = core.trace_ctx.trace
    while trace is not None:
        if isinstance(trace, (ad.JVPTrace, ad.LinearizeTrace)):
            return True
        trace = getattr(trace, "parent_trace", None)
    return False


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
    """Cache cuEquivariance's Triton dual-GEMM lookup and skip its unused 1.6M-entry AOT table."""
    try:
        from cuequivariance_jax.triangle import _sigmoid_gated_dual_gemm as gemm
    except ImportError:
        return
    lookup = getattr(gemm, "_get_autotuned_kernel", None)
    if not callable(lookup) or hasattr(lookup, "cache_info"):
        return
    if os.environ.get("CUEQ_TRITON_TUNING") == "AOT":
        gemm._get_autotuned_kernel = functools.cache(lookup)
        return

    def without_table(is_forward: bool) -> object:
        table = (32, 2048 * 2048 + 1, 32)
        gemm.range = lambda *args: range(0) if args == table else range(*args)
        try:
            return lookup(is_forward)
        finally:
            del gemm.range

    gemm._get_autotuned_kernel = functools.cache(without_table)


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
def _layer_norm_transpose() -> Any | None:
    if load_cueq() is None:
        return None
    try:
        from cuequivariance_jax.triangle._layer_norm_transpose import layer_norm_transpose
    except ImportError:
        return None
    return layer_norm_transpose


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


def supports_triangle_attention(dtype: Any, head_dim: int) -> bool:
    """Whether cuEquivariance supports fused triangle attention for ``(dtype, head_dim)``."""
    dt = jnp.dtype(dtype)
    if dt == jnp.float32:
        return 0 < head_dim <= 32 and head_dim % 4 == 0
    if dt in (jnp.float16, jnp.bfloat16):
        return 0 < head_dim <= 128 and head_dim % 4 == 0
    return False


def _wide_trimul(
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
    lnt: Any,
    *,
    outgoing: bool,
    eps: float,
) -> jax.Array:
    """Wide-channel (c_z >= 256) BF16/FP16 TriMul via cuEq fused LayerNorm+transpose and cuBLAS [C, N, N]."""
    n, _, c_z = x.shape
    nw_in, nb_in, nw_out, nb_out = (a.astype(x.dtype) for a in (nw_in, nb_in, nw_out, nb_out))
    zn_cnn = lnt(x[None], nw_in, nb_in, eps=eps, layout="bijd->bdij")[0]
    w5 = jnp.concatenate([wp_in, wg_in, wg_out])
    # Project directly into [5, C, N, N] via w5 @ zn_cnn so the 4*C channels never need a transpose.
    proj = (w5 @ zn_cnn.reshape(c_z, n * n)).reshape(5, c_z, n, n)
    a, b = proj[0] * jax.nn.sigmoid(proj[2]), proj[1] * jax.nn.sigmoid(proj[3])
    if mask is not None:
        m = mask.astype(a.dtype)[None]
        a, b = a * m, b * m
    dims = (((2,), (2,)), ((0,), (0,))) if outgoing else (((1,), (1,)), ((0,), (0,)))
    y = jax.lax.dot_general(a, b, dimension_numbers=dims)
    yn = lnt(y[None], nw_out, nb_out, eps=eps, layout="bdij->bijd")[0]
    return (yn @ wp_out.T) * jax.nn.sigmoid(jnp.moveaxis(proj[4], 0, -1))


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
    """cuEquivariance-backed ``triangle_multiplicative_update`` with wide-channel cuBLAS acceleration."""
    cueq = load_cueq()
    if cueq is None:
        raise RuntimeError("cuequivariance_jax is not installed")
    prec = Precision(int(precision))
    has_bias = any(b is not None for b in (p_in_bias, g_in_bias, p_out_bias, g_out_bias))
    if (
        fallback is not True
        and x.ndim == 3
        and x.shape[0] == x.shape[1]
        and x.shape[-1] >= 256
        and x.dtype in (jnp.bfloat16, jnp.float16)
        and prec == Precision.DEFAULT
        and not has_bias
        and p_in_weight is not None
        and g_in_weight is not None
        and p_out_weight is not None
        and g_out_weight is not None
        and p_in_weight.shape == (2 * x.shape[-1], x.shape[-1])
        and g_in_weight.shape == (2 * x.shape[-1], x.shape[-1])
        and p_out_weight.shape == (x.shape[-1], x.shape[-1])
        and g_out_weight.shape == (x.shape[-1], x.shape[-1])
        and p_in_weight.dtype == g_in_weight.dtype == p_out_weight.dtype == g_out_weight.dtype == x.dtype
        and not _is_differentiating()
        and (lnt := _layer_norm_transpose()) is not None
    ):
        c_z = x.shape[-1]
        nw_in = jnp.ones((c_z,), x.dtype) if norm_in_weight is None else norm_in_weight
        nb_in = jnp.zeros((c_z,), x.dtype) if norm_in_bias is None else norm_in_bias
        nw_out = jnp.ones((c_z,), x.dtype) if norm_out_weight is None else norm_out_weight
        nb_out = jnp.zeros((c_z,), x.dtype) if norm_out_bias is None else norm_out_bias
        return _wide_trimul(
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
        mask=None if mask is None else mask.astype(x.dtype),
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
    """cuEquivariance-backed ``triangle_attention`` with ``BNSHD`` support and multiple-of-8 ``S_kv`` padding."""
    cueq = load_cueq()
    if cueq is None:
        raise RuntimeError("cuequivariance_jax is not installed")
    d = int(q.shape[-1])
    scale_f = 1.0 / math.sqrt(d) if scale is None else float(scale)
    prec = Precision.DEFAULT if precision is None else Precision(int(precision))
    if not supports_triangle_attention(q.dtype, d):
        if fallback is False:
            raise RuntimeError(f"cueq triangle_attention does not support dtype={q.dtype} with head_dim={d}")
        from highpairformer.jax._ops import _triattn_reference

        return _triattn_reference(q, k, v, bias, mask, scale=scale_f, layout=layout, precision=prec)

    q_h = q if layout == "BNHSD" else jnp.swapaxes(q, 2, 3)
    k_h = k if layout == "BNHSD" else jnp.swapaxes(k, 2, 3)
    v_h = v if layout == "BNHSD" else jnp.swapaxes(v, 2, 3)
    bias_f32 = bias.astype(jnp.float32)
    mask_b = None if mask is None else (mask != 0)

    # Blackwell sm100f forward kernel requires S_kv to be a multiple of 8; pad K/V/bias and mask out padded keys.
    sk = int(k_h.shape[-2])
    if (
        q_h.dtype in (jnp.bfloat16, jnp.float16)
        and not _is_differentiating()
        and (pad := (-sk) % 8)
    ):
        k_h = jnp.pad(k_h, ((0, 0), (0, 0), (0, 0), (0, pad), (0, 0)))
        v_h = jnp.pad(v_h, ((0, 0), (0, 0), (0, 0), (0, pad), (0, 0)))
        bias_f32 = jnp.pad(bias_f32, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad)), constant_values=-1e30)
        if mask_b is not None:
            mask_b = jnp.pad(mask_b, ((0, 0), (0, 0), (0, 0), (0, 0), (0, pad)), constant_values=False)

    prec_jax = None if precision is None else prec.to_jax()
    out, lse, amax = cueq.triangle_attention(
        q_h,
        k_h,
        v_h,
        bias=bias_f32,
        mask=mask_b,
        scale=scale_f,
        precision=prec_jax,
    )
    if layout == "BNSHD":
        out = jnp.swapaxes(out, 2, 3)
    return out, lse, amax
