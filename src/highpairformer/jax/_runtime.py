"""Pure-Python Jaxpr-to-MLX runtime for Apple Silicon GPU inference and gradients.

Compiles JAX functions (forward and reverse-mode autodiff) directly from their
Jaxpr to MLX and custom ``highpairformer.mlx`` Metal kernels without a PJRT
plugin or C++ patches.
"""

from __future__ import annotations

import contextlib
import functools
import math
import os
import sys
import weakref
from collections.abc import Callable, Generator, Sequence
from contextvars import ContextVar
from typing import Any

import jax
import jax.core
import jax.numpy as jnp
import numpy as np
from jax.extend.core import ClosedJaxpr, Jaxpr, Literal, Var

mx: Any
try:
    import mlx.core as mx
except ImportError:  # pragma: no cover - non-macOS or mlx extra not installed
    mx = None

__all__ = [
    "MlxStageExecutable",
    "available",
    "compile_stage",
    "filter_jit",
    "grad",
    "is_m1_gpu",
    "is_tracing",
    "jit",
    "mark",
    "mark_attention",
    "mark_layer_norm",
    "mark_swiglu",
    "mark_triattn",
    "mark_trimul",
    "register_custom",
    "supports_swiglu",
    "tracing",
    "use_fp16_compute",
    "value_and_grad",
]

_TRACING: ContextVar[bool] = ContextVar("hpf_mlx_tracing", default=False)
# jit_name -> (expected_nin, expected_nout, handler)
_CUSTOM_HANDLERS: dict[str, tuple[int, int, Callable[..., Any]]] = {}


def is_tracing() -> bool:
    """Whether a stage is currently being traced into a Jaxpr for MLX execution."""
    return _TRACING.get()


@contextlib.contextmanager
def tracing() -> Generator[None]:
    """Mark the current trace as targeting the MLX runtime."""
    token = _TRACING.set(True)
    try:
        yield
    finally:
        _TRACING.reset(token)


@functools.cache
def _mlx_gpu_available() -> bool:
    if sys.platform != "darwin" or mx is None:
        return False
    try:
        return bool(mx.metal.is_available() and mx.default_device() == mx.gpu)
    except Exception:
        return False


@functools.cache
def is_m1_gpu() -> bool:
    """True on Apple7 (M1 family, G13), which lacks native hardware BF16."""
    if not _mlx_gpu_available():
        return False
    return str(mx.device_info().get("architecture", "")).startswith("applegpu_g13")


def use_fp16_compute() -> bool:
    """Whether BF16 matmul/kernel ops should run in FP16 with FP32 accumulation.

    On Apple M1 (G13), BF16 is software-emulated while FP16 ``simdgroup_half8x8``
    with FP32 accumulation runs ~2x faster with higher mantissa precision.
    Override with ``HIGHPAIRFORMER_MLX_FP16=0`` or ``1``.
    """
    env = os.environ.get("HIGHPAIRFORMER_MLX_FP16")
    if env is not None:
        return env != "0"
    return is_m1_gpu()


def available() -> bool:
    """Whether JAX execution should target the Apple GPU via MLX.

    Active when running on macOS with an Apple GPU, JAX is on the CPU backend
    (no CUDA/MPS PJRT), ``HIGHPAIRFORMER_MLX`` is not ``"0"``, and the caller
    has not pinned execution to CPU via ``jax.default_device(cpu)``.
    """
    if os.environ.get("HIGHPAIRFORMER_MLX", "1") == "0":
        return False
    if not _mlx_gpu_available():
        return False
    if jax.default_backend() != "cpu":
        return False
    return jax.config.jax_default_device is None


def register_custom(name: str, handler: Callable[..., Any], *, nin: int, nout: int = 1) -> None:
    """Register an MLX implementation for a marked ``jit`` call name."""
    _CUSTOM_HANDLERS[name] = (nin, nout, handler)


def _has_ad_tracer(args: Sequence[Any]) -> bool:
    """True when any argument is a JAX forward/reverse AD tracer (possibly inside vmap)."""
    from jax.interpreters.ad import JVPTracer

    for arg in args:
        cur = arg
        while isinstance(cur, jax.core.Tracer):
            if isinstance(cur, JVPTracer):
                return True
            cur = getattr(cur, "val", None)
    return False


def mark(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    """Wrap `fn` as a named ``jax.jit`` boundary recognized by the MLX runtime."""
    return _named_jit(name, fn)


def _named_jit(name: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    def raw_call(*args: Any) -> Any:
        token = _TRACING.set(False)
        try:
            return fn(*args)
        finally:
            _TRACING.reset(token)

    raw_call.__name__ = name
    jitted = jax.jit(raw_call, inline=False)

    def dispatch(*args: Any) -> Any:
        # Let JAX differentiate through the pure fallback body during grad/VJP/JVP
        # while still firing fused Metal kernels on non-differentiated calls.
        if _has_ad_tracer(args):
            return raw_call(*args)
        return jitted(*args)

    return dispatch


# ---------------------------------------------------------------------------
# High-level custom Metal kernel markers and MLX handlers


def supports_swiglu(dtype: Any, channels: int, w12: Any, w3: Any) -> bool:
    """Whether our fused Metal SwiGLU kernel handles this shape during MLX tracing."""
    if not is_tracing() or jax.config.jax_default_matmul_precision is not None:
        return False
    dt = jnp.dtype(dtype)
    if dt not in (jnp.bfloat16, jnp.float16):
        return False
    hidden = int(w3.shape[-1])
    return (
        channels % 64 == 0
        and channels <= 512
        and hidden > 0
        and hidden % 32 == 0
        and w3.shape == (channels, hidden)
        and w12.shape == (2 * hidden, channels)
    )


def _encode_eps(eps: float) -> str:
    return repr(float(eps)).replace(".", "p").replace("-", "m")


def mark_swiglu(
    x: Any,
    norm_weight: Any,
    norm_bias: Any,
    w12: Any,
    w3: Any,
    *,
    eps: float,
    residual: bool,
    update: Any | None,
    matmul_dtype: Any,
    fallback: Callable[..., Any],
) -> Any:
    """Emit a named ``jit`` node for SwiGLU that lowers to ``highpairformer.mlx``."""
    has_update = update is not None
    comp = jnp.dtype(matmul_dtype)
    name = f"hpf_mlx_swiglu_{int(residual)}_{int(has_update)}_{comp.name}_{_encode_eps(eps)}"

    if name not in _CUSTOM_HANDLERS:
        _register_swiglu_handler(name, residual=residual, has_update=has_update, comp_name=comp.name, eps=float(eps))
    if has_update:
        no_update_name = f"hpf_mlx_swiglu_{int(residual)}_0_{comp.name}_{_encode_eps(eps)}"
        if no_update_name not in _CUSTOM_HANDLERS:
            _register_swiglu_handler(
                no_update_name, residual=residual, has_update=False, comp_name=comp.name, eps=float(eps)
            )

    if has_update:
        return _named_jit(name, lambda a, u, nw, nb, m12, m3: fallback(a, nw, nb, m12, m3, update=u))(
            x, update, norm_weight, norm_bias, w12, w3
        )
    return _named_jit(name, lambda a, nw, nb, m12, m3: fallback(a, nw, nb, m12, m3, update=None))(
        x, norm_weight, norm_bias, w12, w3
    )


def _register_swiglu_handler(name: str, *, residual: bool, has_update: bool, comp_name: str, eps: float) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf

        if has_update:
            x, update, nw, nb, w12, w3 = args
        else:
            x, nw, nb, w12, w3 = args
            update = None
        orig_dtype = x.dtype if update is None else mx.result_type(x, update)
        comp = _to_mx_dtype(comp_name)
        if use_fp16_compute() and comp == mx.bfloat16:
            comp = mx.float16
        # Avoid software BF16 emulation on M1 by keeping fused FP16 inputs/outputs in float16
        # and casting back to the stream dtype once on exit.
        if comp == mx.float16 and orig_dtype == mx.bfloat16:
            out = hpf.swiglu_transition(
                x.astype(mx.float16),
                nw,
                nb,
                w12,
                w3,
                eps=eps,
                residual=residual,
                update=None if update is None else update.astype(mx.float16),
                matmul_dtype=mx.float16,
            )
            return out.astype(orig_dtype)
        return hpf.swiglu_transition(
            x, nw, nb, w12, w3, eps=eps, residual=residual, update=update, matmul_dtype=comp
        )

    register_custom(name, handler, nin=6 if has_update else 5, nout=1)


def mark_trimul(
    z: Any,
    mask: Any | None,
    weights: Any,
    *,
    outgoing: bool,
    eps: float,
    fallback: Callable[..., Any],
) -> Any:
    """Emit a named ``jit`` node for triangle multiplication that lowers to ``highpairformer.mlx``."""
    direction = "outgoing" if outgoing else "incoming"
    has_mask = mask is not None
    name = f"hpf_mlx_trimul_{direction}_{int(has_mask)}_{_encode_eps(eps)}"
    res_name = f"{name}_res"

    if name not in _CUSTOM_HANDLERS:
        _register_trimul_handler(name, direction=direction, has_mask=has_mask, eps=float(eps), residual=False)
        _register_trimul_handler(res_name, direction=direction, has_mask=has_mask, eps=float(eps), residual=True)

    w_args = weights[:8]
    if has_mask:
        return _named_jit(name, fallback)(z, mask, *w_args)
    return _named_jit(name, lambda za, *ws: fallback(za, None, *ws))(z, *w_args)


def _register_trimul_handler(
    name: str, *, direction: str, has_mask: bool, eps: float, residual: bool = False
) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf

        if has_mask:
            z, mask, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out = args
        else:
            z, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out = args
            mask = None
        if z.ndim != 3 or wp_in.ndim != 2 or wp_out.ndim != 2:
            return None
        orig_dtype = z.dtype
        work = mx.float16 if (use_fp16_compute() and orig_dtype in (mx.bfloat16, mx.float16)) else orig_dtype
        z_w = z.astype(work) if z.dtype != work else z
        out = hpf.triangle_multiplicative_update(
            z_w,
            direction=direction,
            mask=mask,
            norm_in_weight=nw_in,
            norm_in_bias=nb_in,
            p_in_weight=wp_in,
            g_in_weight=wg_in,
            norm_out_weight=nw_out,
            norm_out_bias=nb_out,
            p_out_weight=wp_out,
            g_out_weight=wg_out,
            eps=eps,
            residual=residual,
        )
        return out.astype(orig_dtype) if out.dtype != orig_dtype else out

    register_custom(name, handler, nin=10 if has_mask else 9, nout=1)


def mark_attention(
    q: Any,
    k: Any,
    v: Any,
    bias: Any,
    mask: Any | None,
    *,
    scale: float = 1.0,
    fallback: Callable[..., Any],
) -> Any:
    """Emit a named ``jit`` node for biased attention that lowers to ``highpairformer.mlx``."""
    has_mask = mask is not None
    name = f"hpf_mlx_biased_attn_{int(has_mask)}_{_encode_eps(scale)}"

    if name not in _CUSTOM_HANDLERS:
        _register_attention_handler(name, has_mask=has_mask, scale=float(scale))

    if has_mask:
        return _named_jit(name, lambda qa, ka, va, ba, ma: fallback(qa, ka, va, ba, ma))(q, k, v, bias, mask)
    return _named_jit(name, lambda qa, ka, va, ba: fallback(qa, ka, va, ba, None))(q, k, v, bias)


def _register_attention_handler(name: str, *, has_mask: bool, scale: float) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf

        if has_mask:
            q, k, v, bias, mask = args
        else:
            q, k, v, bias = args
            mask = None
        # Only dispatch shapes compatible with highpairformer.mlx.biased_attention
        if q.ndim != 4 or q.shape[-1] > 128 or q.size == 0 or k.size == 0:
            return None
        if mask is not None and (
            mask.ndim < 3 or mask.shape[-3] != 1 or mask.shape[-2] != 1 or mask.shape[-1] != k.shape[1]
        ):
            return None
        orig_dtype = q.dtype
        work = mx.float16 if (use_fp16_compute() and orig_dtype == mx.bfloat16) else orig_dtype
        out = hpf.biased_attention(
            q.astype(work),
            k.astype(work),
            v.astype(work),
            bias,
            mask,
            scale=scale,
        )
        return out.astype(orig_dtype) if out.dtype != orig_dtype else out

    register_custom(name, handler, nin=5 if has_mask else 4, nout=1)


def mark_triattn(
    q: Any,
    k: Any,
    v: Any,
    bias: Any,
    mask: Any | None,
    *,
    scale: float,
    layout: str,
    fallback: Callable[..., Any],
) -> Any:
    """Emit a named ``jit`` node for triangle attention that lowers to ``highpairformer.mlx``."""
    has_mask = mask is not None
    name = f"hpf_mlx_triattn_{int(has_mask)}_{layout}_{_encode_eps(scale)}"

    if name not in _CUSTOM_HANDLERS:
        _register_triattn_handler(name, has_mask=has_mask, scale=float(scale), layout=layout)

    if has_mask:
        return _named_jit(name, lambda qa, ka, va, ba, ma: fallback(qa, ka, va, ba, ma))(q, k, v, bias, mask)
    return _named_jit(name, lambda qa, ka, va, ba: fallback(qa, ka, va, ba, None))(q, k, v, bias)


def _register_triattn_handler(name: str, *, has_mask: bool, scale: float, layout: str) -> None:
    def handler(*args: Any) -> Any:
        from highpairformer import mlx as hpf

        if has_mask:
            q, k, v, bias, mask = args
        else:
            q, k, v, bias = args
            mask = None
        if q.ndim != 5 or q.shape[-1] > 128 or q.size == 0 or k.size == 0:
            return None
        orig_dtype = q.dtype
        work = mx.float16 if (use_fp16_compute() and orig_dtype == mx.bfloat16) else orig_dtype
        out, lse, amax = hpf.triangle_attention(
            q.astype(work),
            k.astype(work),
            v.astype(work),
            bias,
            mask,
            scale=scale,
            layout=layout,
        )
        return (out.astype(orig_dtype) if out.dtype != orig_dtype else out), lse, amax

    register_custom(name, handler, nin=5 if has_mask else 4, nout=3)


def mark_layer_norm(
    x: Any,
    weight: Any | None,
    bias: Any | None,
    *,
    eps: float,
    fallback: Callable[..., Any],
) -> Any:
    """Emit a named ``jit`` node for last-axis LayerNorm that lowers to ``mx.fast.layer_norm``."""
    has_w, has_b = weight is not None, bias is not None
    name = f"hpf_mlx_ln_{int(has_w)}_{int(has_b)}_{_encode_eps(eps)}"

    if name not in _CUSTOM_HANDLERS:
        _register_ln_handler(name, has_w=has_w, has_b=has_b, eps=float(eps))

    extra = [a for a in (weight, bias) if a is not None]

    def call(xa: Any, *wb: Any) -> Any:
        it = iter(wb)
        w = next(it) if has_w else None
        b = next(it) if has_b else None
        return fallback(xa, w, b)

    return _named_jit(name, call)(x, *extra)


def _register_ln_handler(name: str, *, has_w: bool, has_b: bool, eps: float) -> None:
    def handler(x: Any, *wb: Any) -> Any:
        it = iter(wb)
        w = next(it).astype(mx.float32) if has_w else None
        b = next(it).astype(mx.float32) if has_b else None
        return mx.fast.layer_norm(x.astype(mx.float32), w, b, eps).astype(x.dtype)

    register_custom(name, handler, nin=1 + int(has_w) + int(has_b), nout=1)


# ---------------------------------------------------------------------------
# Dtypes and JAX <-> MLX array conversion with weak weight cache

_NP_TO_MX: dict[np.dtype, Any] = {}
_MX_TO_NP: dict[Any, np.dtype] = {}
if mx is not None:
    _NP_TO_MX = {
        np.dtype(np.bool_): mx.bool_,
        np.dtype(np.int8): mx.int8,
        np.dtype(np.int16): mx.int16,
        np.dtype(np.int32): mx.int32,
        np.dtype(np.int64): mx.int64,
        np.dtype(np.uint8): mx.uint8,
        np.dtype(np.uint16): mx.uint16,
        np.dtype(np.uint32): mx.uint32,
        np.dtype(np.uint64): mx.uint64,
        np.dtype(np.float16): mx.float16,
        np.dtype(np.float32): mx.float32,
        np.dtype(np.float64): mx.float32,
        np.dtype(jnp.bfloat16): mx.bfloat16,
    }
    _MX_TO_NP = {
        mx.bool_: np.dtype(np.bool_),
        mx.int8: np.dtype(np.int8),
        mx.int16: np.dtype(np.int16),
        mx.int32: np.dtype(np.int32),
        mx.int64: np.dtype(np.int64),
        mx.uint8: np.dtype(np.uint8),
        mx.uint16: np.dtype(np.uint16),
        mx.uint32: np.dtype(np.uint32),
        mx.uint64: np.dtype(np.uint64),
        mx.float16: np.dtype(np.float16),
        mx.float32: np.dtype(np.float32),
        mx.bfloat16: np.dtype(jnp.bfloat16),
    }

# Cache id(jax_array) -> (weakref, mx.array) so model weights transfer once.
_ARRAY_CACHE: dict[int, tuple[weakref.ref[Any], Any]] = {}


def _to_mx_dtype(dtype: Any) -> Any:
    if dtype == jax.float0:
        return mx.bool_
    dt = np.dtype(dtype)
    if dt in _NP_TO_MX:
        return _NP_TO_MX[dt]
    raise TypeError(f"unsupported dtype for MLX: {dtype!r}")


def _to_mx(value: Any, *, cache: bool = True) -> Any:
    if isinstance(value, mx.array):
        return value
    if jax.dtypes.issubdtype(getattr(value, "dtype", None), jax.dtypes.prng_key):
        raw = np.asarray(jax.random.key_data(value), dtype=np.uint32)
        return mx.array(raw)
    if cache and isinstance(value, jax.Array):
        key = id(value)
        entry = _ARRAY_CACHE.get(key)
        if entry is not None and entry[0]() is value:
            return entry[1]
        arr = _np_to_mx(np.asarray(value))
        try:
            ref = weakref.ref(value, lambda _, k=key: _ARRAY_CACHE.pop(k, None))
            _ARRAY_CACHE[key] = (ref, arr)
        except TypeError:
            pass
        return arr
    return _np_to_mx(np.asarray(value))


def _np_to_mx(arr: np.ndarray) -> Any:
    dt = arr.dtype
    if dt == jax.float0:
        return mx.zeros(arr.shape, dtype=mx.bool_)
    if dt == np.dtype(jnp.bfloat16):
        shape = arr.shape
        return mx.array(np.ascontiguousarray(arr).view(np.uint16)).view(mx.bfloat16).reshape(shape)
    if dt == np.float64:
        return mx.array(arr.astype(np.float32))
    return mx.array(arr)


def _to_jax(arr: Any, aval: Any) -> Any:
    if aval.dtype == jax.float0:
        return jnp.zeros(aval.shape, dtype=jax.float0)
    if jax.dtypes.issubdtype(aval.dtype, jax.dtypes.prng_key):
        data = np.asarray(arr, dtype=np.uint32)
        return jax.random.wrap_key_data(jnp.asarray(data))
    if arr.dtype == mx.bfloat16:
        raw = np.asarray(arr.view(mx.uint16))
        out = jnp.asarray(raw.view(jnp.bfloat16))
    else:
        out = jnp.asarray(np.asarray(arr))
    if out.dtype != aval.dtype:
        out = out.astype(aval.dtype)
    return out


# ---------------------------------------------------------------------------
# Bit-exact JAX Threefry2x32 PRNG in MLX

_THREEFRY_ROTATIONS = (13, 15, 26, 6, 17, 29, 16, 24)
_THREEFRY_CONST = 0x1BD11BDA


@functools.cache
def _threefry_compiled() -> Callable[[Any, Any, Any, Any], tuple[Any, Any]]:
    def _threefry2x32(k0: Any, k1: Any, x0: Any, x1: Any) -> tuple[Any, Any]:
        c = mx.array(_THREEFRY_CONST, dtype=mx.uint32)
        ks = (k0, k1, mx.bitwise_xor(mx.bitwise_xor(k0, k1), c))
        x0 = x0 + ks[0]
        x1 = x1 + ks[1]
        for r in range(20):
            rot = _THREEFRY_ROTATIONS[r & 7]
            x0 = x0 + x1
            x1 = mx.bitwise_or(mx.left_shift(x1, rot), mx.right_shift(x1, 32 - rot))
            x1 = mx.bitwise_xor(x1, x0)
            if (r & 3) == 3:
                s = (r + 1) // 4
                x0 = x0 + ks[s % 3]
                x1 = x1 + ks[(s + 1) % 3] + mx.array(s, dtype=mx.uint32)
        return x0, x1

    return mx.compile(_threefry2x32)


def _threefry_2x32_apply(key: Any, count: Any) -> Any:
    """Apply Threefry2x32 to key ``[..., 2]`` and uint32 counter ``[..., n]`` -> ``[..., n]``."""
    n = count.shape[-1]
    pad = n & 1
    if pad:
        count = mx.concatenate([count, mx.zeros((*count.shape[:-1], 1), dtype=mx.uint32)], axis=-1)
    half = count.shape[-1] // 2
    x0 = count[..., :half]
    x1 = count[..., half:]
    k0 = key[..., 0:1]
    k1 = key[..., 1:2]
    # Broadcast key over extra dims if needed
    while k0.ndim < x0.ndim:
        k0 = mx.expand_dims(k0, axis=-2)
        k1 = mx.expand_dims(k1, axis=-2)
    y0, y1 = _threefry_compiled()(k0, k1, x0, x1)
    out = mx.concatenate([y0, y1], axis=-1)
    return out[..., :n] if pad else out


def _prng_split(key: Any, shape: tuple[int, ...]) -> Any:
    # Matches JAX's default ``threefry_partitionable=True`` (``_threefry_split_foldlike``).
    num = math.prod(shape)
    c0 = mx.zeros((num,), dtype=mx.uint32)
    c1 = mx.arange(num, dtype=mx.uint32)
    lead = key.shape[:-1]
    k0, k1 = key[..., 0:1], key[..., 1:2]
    y0, y1 = _threefry_compiled()(k0, k1, c0, c1)
    return mx.stack([y0, y1], axis=-1).reshape(*lead, *shape, 2)


def _prng_fold_in(key: Any, data: Any) -> Any:
    d = data.astype(mx.uint32)
    z = mx.zeros_like(d)
    y0, y1 = _threefry_compiled()(key[..., 0], key[..., 1], z, d)
    return mx.stack([y0, y1], axis=-1)


def _prng_bits(key: Any, bit_width: int, shape: tuple[int, ...]) -> Any:
    # Matches JAX's default ``threefry_partitionable=True`` (``_raw_bits_to_random_bits``):
    # raw_bits computes (y0, y1) for each element; 64-bit combines (y0 << 32) | y1,
    # while <=32-bit XORs the two streams (y0 ^ y1) and truncates to bit_width.
    size = math.prod(shape)
    lead = key.shape[:-1]
    k0, k1 = key[..., 0:1], key[..., 1:2]
    c0 = mx.zeros((size,), dtype=mx.uint32)
    c1 = mx.arange(size, dtype=mx.uint32)
    y0, y1 = _threefry_compiled()(k0, k1, c0, c1)
    if bit_width == 64:
        out = mx.bitwise_or(mx.left_shift(y0.astype(mx.uint64), 32), y1.astype(mx.uint64))
    else:
        word = mx.bitwise_xor(y0, y1)
        if bit_width == 32:
            out = word
        elif bit_width == 16:
            out = word.astype(mx.uint16)
        elif bit_width == 8:
            out = word.astype(mx.uint8)
        else:
            raise ValueError(f"unsupported random_bits width: {bit_width}")
    return out.reshape(*lead, *shape)


# ---------------------------------------------------------------------------
# Primitive lowering helpers


def _dot_general(lhs: Any, rhs: Any, *, dimension_numbers: Any, preferred_element_type: Any = None, **_: Any) -> Any:
    (lhs_c, rhs_c), (lhs_b, rhs_b) = dimension_numbers
    lhs_c, rhs_c = tuple(lhs_c), tuple(rhs_c)
    lhs_b, rhs_b = tuple(lhs_b), tuple(rhs_b)

    orig_dtype = lhs.dtype
    target_dtype = _to_mx_dtype(preferred_element_type) if preferred_element_type is not None else orig_dtype
    if preferred_element_type is not None and lhs.dtype != target_dtype:
        lhs = lhs.astype(target_dtype)
        rhs = rhs.astype(target_dtype)

    lhs_free = tuple(i for i in range(lhs.ndim) if i not in lhs_b and i not in lhs_c)
    rhs_free = tuple(i for i in range(rhs.ndim) if i not in rhs_b and i not in rhs_c)
    b_shape = tuple(lhs.shape[i] for i in lhs_b)
    m_shape = tuple(lhs.shape[i] for i in lhs_free)
    n_shape = tuple(rhs.shape[i] for i in rhs_free)
    k_size = math.prod(lhs.shape[i] for i in lhs_c)
    m_size = math.prod(m_shape)
    n_size = math.prod(n_shape)

    # Fast path: preserve NT / TN / NN transpose views without copying!
    lhs_perm = lhs_b + lhs_free + lhs_c
    if lhs_perm != tuple(range(lhs.ndim)):
        lhs = mx.transpose(lhs, lhs_perm)
    lhs_2d = lhs.reshape(*b_shape, m_size, k_size)

    rhs_nt_perm = rhs_b + rhs_free + rhs_c
    rhs_nn_perm = rhs_b + rhs_c + rhs_free
    if rhs_nt_perm == tuple(range(rhs.ndim)):
        rhs_2d = mx.swapaxes(rhs.reshape(*b_shape, n_size, k_size), -1, -2)
    else:
        if rhs_nn_perm != tuple(range(rhs.ndim)):
            rhs = mx.transpose(rhs, rhs_nn_perm)
        rhs_2d = rhs.reshape(*b_shape, k_size, n_size)

    out = mx.matmul(lhs_2d, rhs_2d).reshape(*b_shape, *m_shape, *n_shape)
    if out.dtype != target_dtype:
        out = out.astype(target_dtype)
    return out


def _is_key_var(atom: Any) -> bool:
    aval = getattr(atom, "aval", None)
    return aval is not None and jax.dtypes.issubdtype(aval.dtype, jax.dtypes.prng_key)


def _broadcast_in_dim(
    x: Any, *, shape: tuple[int, ...], broadcast_dimensions: tuple[int, ...], is_key: bool = False, **_: Any
) -> Any:
    if is_key:
        shape = (*shape, 2)
        broadcast_dimensions = (*broadcast_dimensions, len(shape) - 1)
    if not shape:
        return x.reshape(())
    if len(broadcast_dimensions) != x.ndim:
        raise ValueError(f"broadcast_dimensions {broadcast_dimensions} does not match ndim {x.ndim}")
    new_shape = [1] * len(shape)
    for src_axis, dst_axis in enumerate(broadcast_dimensions):
        new_shape[dst_axis] = x.shape[src_axis]
    return mx.broadcast_to(x.reshape(tuple(new_shape)), shape)


def _slice(
    x: Any, *, start_indices: tuple[int, ...], limit_indices: tuple[int, ...], strides: tuple[int, ...] | None = None
) -> Any:
    if strides is None:
        strides = (1,) * x.ndim
    slices = tuple(slice(s, e, st) for s, e, st in zip(start_indices, limit_indices, strides, strict=True))
    return x[slices]


def _dynamic_slice(x: Any, *starts: Any, slice_sizes: tuple[int, ...]) -> Any:
    slices = []
    for axis, (start, size) in enumerate(zip(starts, slice_sizes, strict=True)):
        dim = x.shape[axis]
        # Clamp start to [0, dim - size] per XLA dynamic_slice semantics.
        s = int(start.item()) if isinstance(start, mx.array) else int(start)
        s = max(0, min(s, dim - size))
        slices.append(slice(s, s + size))
    return x[tuple(slices)]


def _pad(x: Any, pad_value: Any, *, padding_config: Sequence[tuple[int, int, int]]) -> Any:
    lo_hi = [(lo, hi) for lo, hi, _ in padding_config]
    interiors = [inner for _, _, inner in padding_config]
    if any(inner != 0 for inner in interiors):
        raise NotImplementedError(f"interior padding not supported: {padding_config}")
    if any(lo < 0 or hi < 0 for lo, hi in lo_hi):
        # Negative padding is slicing in XLA.
        slices = []
        pos_pad = []
        for dim, (lo, hi) in zip(x.shape, lo_hi, strict=True):
            s = -lo if lo < 0 else 0
            e = dim + hi if hi < 0 else dim
            slices.append(slice(s, e))
            pos_pad.append((max(0, lo), max(0, hi)))
        x = x[tuple(slices)]
        lo_hi = pos_pad
    if all(lo == 0 and hi == 0 for lo, hi in lo_hi):
        return x
    return mx.pad(x, lo_hi, constant_values=pad_value.astype(x.dtype))


def _gather(
    operand: Any,
    start_indices: Any,
    *,
    dimension_numbers: Any,
    slice_sizes: tuple[int, ...],
    mode: Any = None,
    fill_value: Any = None,
    **_: Any,
) -> Any:
    offset_dims = tuple(dimension_numbers.offset_dims)
    collapsed = tuple(dimension_numbers.collapsed_slice_dims)
    start_map = tuple(dimension_numbers.start_index_map)
    op_batch = tuple(dimension_numbers.operand_batching_dims)
    idx_batch = tuple(dimension_numbers.start_indices_batching_dims)

    # Fast path: single-axis take (covers embeddings, atom_to_token, window gathers!)
    if (
        not op_batch
        and not idx_batch
        and len(start_map) == 1
        and len(collapsed) == 1
        and start_map[0] == collapsed[0]
        and slice_sizes[start_map[0]] == 1
        and all(slice_sizes[i] == operand.shape[i] for i in range(operand.ndim) if i != start_map[0])
    ):
        axis = start_map[0]
        idx = start_indices[..., 0]
        idx_shape = idx.shape
        out = mx.take(operand, idx.reshape(-1), axis=axis)
        # out shape: operand[:axis] + (idx.size,) + operand[axis+1:]
        # Expand idx_shape into axis position
        reshaped = out.reshape(*operand.shape[:axis], *idx_shape, *operand.shape[axis + 1 :])
        # Build target axis order matching offset_dims
        n_idx = len(idx_shape)
        out_ndim = len(offset_dims) + n_idx
        batch_out_dims = [d for d in range(out_ndim) if d not in offset_dims]
        # Current axes in `reshaped`:
        #   0..axis-1 -> first `axis` offset dims
        #   axis..axis+n_idx-1 -> batch_out_dims
        #   axis+n_idx.. -> remaining offset dims
        cur_offset_axes = list(range(axis)) + list(range(axis + n_idx, out_ndim))
        cur_batch_axes = list(range(axis, axis + n_idx))
        perm = [0] * out_ndim
        for dst, src in zip(offset_dims, cur_offset_axes, strict=True):
            perm[dst] = src
        for dst, src in zip(batch_out_dims, cur_batch_axes, strict=True):
            perm[dst] = src
        if perm != list(range(out_ndim)):
            reshaped = mx.transpose(reshaped, tuple(perm))
        return reshaped

    # General path: supports multi-axis fancy indexing and batched gathers (e.g. take_along_axis)
    idx_shape = start_indices.shape[:-1]
    n_idx = len(idx_shape)
    out_ndim = len(offset_dims) + n_idx
    batch_out_dims = [d for d in range(out_ndim) if d not in offset_dims]
    # Verify slice_sizes on indexed dims are 1 (true for all indexing gathers)
    indexed_set = set(start_map) | set(op_batch)
    if all(slice_sizes[d] == (1 if d in indexed_set else operand.shape[d]) for d in range(operand.ndim)):
        # Build per-operand-dim index arrays broadcast to idx_shape
        indices: list[Any] = [slice(None)] * operand.ndim
        for k, op_dim in enumerate(start_map):
            indices[op_dim] = start_indices[..., k]
        for op_dim, idx_dim in zip(op_batch, idx_batch, strict=True):
            dim_sz = operand.shape[op_dim]
            shape_b = [1] * n_idx
            shape_b[idx_dim] = dim_sz
            indices[op_dim] = mx.broadcast_to(mx.arange(dim_sz, dtype=mx.int32).reshape(tuple(shape_b)), idx_shape)
        # Replace non-indexed dims with slice(None) — MLX puts fancy-indexed dims at the front if non-contiguous
        fancy_dims = sorted(i for i, ix in enumerate(indices) if not isinstance(ix, slice))
        # Transpose operand so fancy_dims come first, followed by non_collapsed dims!
        other_dims = [i for i in range(operand.ndim) if i not in fancy_dims]
        if fancy_dims + other_dims != list(range(operand.ndim)):
            operand = mx.transpose(operand, tuple(fancy_dims + other_dims))
        fancy_idx = tuple(indices[d] for d in fancy_dims)
        gathered = operand[fancy_idx]  # shape: (*idx_shape, *(operand.shape[d] for d in other_dims))
        # Now permute axes to match (batch_out_dims, offset_dims)
        # Note: `other_dims` corresponds to `non_collapsed` in order
        perm = [0] * out_ndim
        for dst, src in zip(batch_out_dims, range(n_idx), strict=True):
            perm[dst] = src
        for dst, src in zip(offset_dims, range(n_idx, out_ndim), strict=True):
            perm[dst] = src
        if perm != list(range(out_ndim)):
            gathered = mx.transpose(gathered, tuple(perm))
        return gathered

    raise NotImplementedError(f"unsupported gather config: {dimension_numbers}, slice_sizes={slice_sizes}")


def _scatter(
    operand: Any,
    scatter_indices: Any,
    updates: Any,
    *,
    kind: str,
    dimension_numbers: Any,
    **_: Any,
) -> Any:
    update_window = tuple(dimension_numbers.update_window_dims)
    inserted = tuple(dimension_numbers.inserted_window_dims)
    scatter_map = tuple(dimension_numbers.scatter_dims_to_operand_dims)
    op_batch = tuple(dimension_numbers.operand_batching_dims)
    idx_batch = tuple(dimension_numbers.scatter_indices_batching_dims)

    if set(scatter_map) == set(inserted) and len(op_batch) == len(idx_batch):
        # Transpose operand so scatter_map + op_batch dims come first, followed by window dims.
        indexed_op_dims = scatter_map + op_batch
        window_op_dims = tuple(i for i in range(operand.ndim) if i not in indexed_op_dims)
        perm_to_front = indexed_op_dims + window_op_dims
        operand_f = mx.transpose(operand, perm_to_front) if perm_to_front != tuple(range(operand.ndim)) else operand

        # Permute updates so batch dims come first, followed by window dims.
        update_batch_dims = tuple(d for d in range(updates.ndim) if d not in update_window)
        upd_perm = update_batch_dims + update_window
        upd_f = mx.transpose(updates, upd_perm) if upd_perm != tuple(range(updates.ndim)) else updates

        idx_shape = scatter_indices.shape[:-1]
        n_idx_dims = len(idx_shape)
        n_flat = math.prod(idx_shape)
        idx_list = [scatter_indices[..., k].reshape(n_flat) for k in range(len(scatter_map))]
        for op_dim, idx_dim in zip(op_batch, idx_batch, strict=True):
            dim_sz = operand.shape[op_dim]
            bshape = [1] * n_idx_dims
            bshape[idx_dim] = dim_sz
            idx_list.append(
                mx.broadcast_to(mx.arange(dim_sz, dtype=mx.int32).reshape(tuple(bshape)), idx_shape).reshape(n_flat)
            )
        window_shape = tuple(operand.shape[d] for d in window_op_dims)
        upd_flat = upd_f.reshape(n_flat, *window_shape)
        key_idx: Any = idx_list[0] if len(idx_list) == 1 else tuple(idx_list)

        if kind == "add":
            res_f = operand_f.at[key_idx].add(upd_flat)
        elif kind == "set":
            res_f = mx.array(operand_f)
            res_f[key_idx] = upd_flat
        elif kind == "max":
            res_f = operand_f.at[key_idx].maximum(upd_flat)
        elif kind == "min":
            res_f = operand_f.at[key_idx].minimum(upd_flat)
        elif kind == "mul":
            res_f = operand_f.at[key_idx].multiply(upd_flat)
        else:
            raise NotImplementedError(f"scatter kind={kind}")

        if perm_to_front != tuple(range(operand.ndim)):
            inv = [0] * operand.ndim
            for new_i, old_i in enumerate(perm_to_front):
                inv[old_i] = new_i
            return mx.transpose(res_f, tuple(inv))
        return res_f

    raise NotImplementedError(f"unsupported scatter: kind={kind}, dnums={dimension_numbers}")


def _sort(vals: list[Any], *, dimension: int, is_stable: bool = False, num_keys: int = 1) -> list[Any]:
    axis = dimension
    if num_keys == 1:
        if len(vals) == 1:
            return [mx.sort(vals[0], axis=axis)]
        order = mx.argsort(vals[0], axis=axis)
        return [mx.take_along_axis(v, order, axis=axis) for v in vals]
    # Multi-key lexicographic sort (keys are vals[:num_keys], highest priority first).
    # Iteratively permute from lowest-priority key to highest-priority key.
    n_ax = vals[0].shape[axis]
    order_shape = [1] * vals[0].ndim
    order_shape[axis] = n_ax
    order = mx.broadcast_to(mx.arange(n_ax, dtype=mx.int32).reshape(tuple(order_shape)), vals[0].shape)
    for k in range(num_keys - 1, -1, -1):
        key_k = mx.take_along_axis(vals[k], order, axis=axis)
        step = mx.argsort(key_k, axis=axis)
        order = mx.take_along_axis(order, step, axis=axis)
    return [mx.take_along_axis(v, order, axis=axis) for v in vals]


def _top_k(x: Any, *, k: int) -> list[Any]:
    # JAX top_k returns (values, indices) of the k largest elements along the last axis, sorted descending.
    if mx.issubdtype(x.dtype, mx.unsignedinteger):
        order = mx.argsort(x, axis=-1)[..., -k:]
        idx = order[..., ::-1].astype(mx.int32)
    else:
        idx = mx.argsort(mx.negative(x), axis=-1)[..., :k].astype(mx.int32)
    return [mx.take_along_axis(x, idx, axis=-1), idx]


def _svd(x: Any, *, compute_uv: bool = True, full_matrices: bool = True) -> list[Any]:
    # MLX implements LAPACK SVD on the CPU stream; JAX's svd primitive returns (s, u, vt) or (s,).
    xf = x.astype(mx.float32)
    if not compute_uv:
        s = mx.linalg.svd(xf, compute_uv=False, stream=mx.cpu)
        return [s.astype(x.dtype)]
    u, s, vt = mx.linalg.svd(xf, compute_uv=True, stream=mx.cpu)
    if not full_matrices:
        k = min(x.shape[-2], x.shape[-1])
        u = u[..., :k]
        vt = vt[..., :k, :]
    return [s.astype(x.dtype), u.astype(x.dtype), vt.astype(x.dtype)]


def _lu_pivots_to_permutation(pivots: Any, permutation_size: int) -> Any:
    piv_np = np.asarray(pivots, dtype=np.int32)
    perm = np.broadcast_to(np.arange(permutation_size, dtype=np.int32), (*piv_np.shape[:-1], permutation_size)).copy()
    flat_piv = piv_np.reshape(-1, piv_np.shape[-1])
    flat_perm = perm.reshape(-1, permutation_size)
    for b in range(flat_piv.shape[0]):
        row = flat_perm[b]
        for i in range(flat_piv.shape[1]):
            j = int(flat_piv[b, i])
            row[i], row[j] = row[j], row[i]
    return mx.array(perm, dtype=mx.int32)


def _lu(x: Any) -> list[Any]:
    # JAX's lu primitive returns (lu, pivots, permutation) with 0-based int32 pivots/permutation.
    xf = x.astype(mx.float32)
    lu, piv = mx.linalg.lu_factor(xf, stream=mx.cpu)
    piv_mx = mx.array(np.asarray(piv, dtype=np.int32))
    return [lu.astype(x.dtype), piv_mx, _lu_pivots_to_permutation(piv_mx, x.shape[-2])]


def _triangular_solve(
    a: Any,
    b: Any,
    *,
    left_side: bool = False,
    lower: bool = False,
    transpose_a: bool = False,
    unit_diagonal: bool = False,
    **_: Any,
) -> Any:
    af = a.astype(mx.float32)
    bf = b.astype(mx.float32)
    if unit_diagonal:
        n = af.shape[-1]
        eye = mx.eye(n, dtype=mx.float32)
        af = mx.where(eye == 1.0, eye, af)
    if not left_side:
        # X @ op(A) = B  <=>  op(A)^T @ X^T = B^T
        af = af if transpose_a else mx.swapaxes(af, -1, -2)
        bf = mx.swapaxes(bf, -1, -2)
        upper = lower if not transpose_a else not lower
        xf = mx.linalg.solve_triangular(af, bf, upper=upper, stream=mx.cpu)
        return mx.swapaxes(xf, -1, -2).astype(b.dtype)
    if transpose_a:
        af = mx.swapaxes(af, -1, -2)
        upper = lower
    else:
        upper = not lower
    return mx.linalg.solve_triangular(af, bf, upper=upper, stream=mx.cpu).astype(b.dtype)


def _dynamic_update_slice(operand: Any, update: Any, *start_indices: Any) -> Any:
    starts = [
        max(0, min(int(s.item()), operand.shape[ax] - update.shape[ax])) for ax, s in enumerate(start_indices)
    ]
    slices = tuple(slice(st, st + sz) for st, sz in zip(starts, update.shape, strict=True))
    out = mx.array(operand)
    out[slices] = update
    return out


def _searchsorted(a: Any, v: Any, *, side: str = "left") -> Any:
    # a: [..., N], v: [...] or [..., K] (same leading batch dims or broadcastable)
    if v.ndim == a.ndim and a.ndim >= 2:
        a_exp = mx.expand_dims(a, axis=-2)
        v_exp = mx.expand_dims(v, axis=-1)
    else:
        a_exp = a
        v_exp = mx.expand_dims(v, axis=-1)
    cmp = (a_exp < v_exp) if side == "left" else (a_exp <= v_exp)
    return mx.sum(cmp, axis=-1).astype(mx.int32)


def _nextafter(x: Any, y: Any) -> Any:
    # IEEE 754 float32 nextafter in MLX
    xf = x.astype(mx.float32)
    yf = y.astype(mx.float32)
    xi = xf.view(mx.uint32)
    neg = mx.bitwise_and(xi, mx.array(0x80000000, dtype=mx.uint32)) != 0
    is_zero = xf == 0.0
    inc = mx.where(neg, xi - mx.array(1, dtype=mx.uint32), xi + mx.array(1, dtype=mx.uint32))
    dec = mx.where(neg, xi + mx.array(1, dtype=mx.uint32), xi - mx.array(1, dtype=mx.uint32))
    step_up = mx.where(is_zero, mx.array(1, dtype=mx.uint32), inc)
    step_dn = mx.where(is_zero, mx.array(0x80000001, dtype=mx.uint32), dec)
    res_i = mx.where(yf > xf, step_up, mx.where(yf < xf, step_dn, xi))
    return res_i.view(mx.float32).astype(x.dtype)


# ---------------------------------------------------------------------------
# Built-in fast overrides for common JAX named jit blocks


def _fast_silu(x: Any) -> Any:
    return x * mx.sigmoid(x)


def _fast_relu(x: Any) -> Any:
    return mx.maximum(x, mx.array(0, dtype=x.dtype))


def _fast_softplus(x: Any) -> Any:
    return mx.logaddexp(x, mx.array(0, dtype=x.dtype))


_BUILTIN_JIT_OVERRIDES: dict[str, Callable[..., Any]] = {
    "silu": _fast_silu,
    "relu": _fast_relu,
    "softplus": _fast_softplus,
}


# ---------------------------------------------------------------------------
# Core Jaxpr evaluator


def _eval_eqn(
    eqn: Any, vals: list[Any], *, scan_depth: int, in_compile: bool = False, cache: _ExecCache | None = None
) -> list[Any]:
    name = eqn.primitive.name
    p = eqn.params

    # Unary math
    if name == "neg":
        return [mx.negative(vals[0])]
    if name == "abs":
        return [mx.abs(vals[0])]
    if name == "exp":
        return [mx.exp(vals[0])]
    if name == "expm1":
        return [mx.expm1(vals[0])]
    if name == "log":
        return [mx.log(vals[0])]
    if name == "log1p":
        return [mx.log1p(vals[0])]
    if name == "sqrt":
        return [mx.sqrt(vals[0])]
    if name == "rsqrt":
        return [mx.rsqrt(vals[0])]
    if name == "square":
        return [mx.square(vals[0])]
    if name == "sin":
        return [mx.sin(vals[0])]
    if name == "cos":
        return [mx.cos(vals[0])]
    if name == "tan":
        return [mx.tan(vals[0])]
    if name == "asin":
        return [mx.arcsin(vals[0])]
    if name == "acos":
        return [mx.arccos(vals[0])]
    if name == "atan":
        return [mx.arctan(vals[0])]
    if name == "sinh":
        return [mx.sinh(vals[0])]
    if name == "cosh":
        return [mx.cosh(vals[0])]
    if name == "tanh":
        return [mx.tanh(vals[0])]
    if name == "cbrt":
        return [mx.sign(vals[0]) * mx.power(mx.abs(vals[0]), mx.array(1.0 / 3.0, dtype=vals[0].dtype))]
    if name == "zeros_like":
        return [mx.zeros_like(vals[0])]
    if name == "logistic":
        return [mx.sigmoid(vals[0])]
    if name == "erf":
        return [mx.erf(vals[0])]
    if name == "erf_inv":
        return [mx.erfinv(vals[0])]
    if name == "erfc":
        return [mx.array(1.0, dtype=vals[0].dtype) - mx.erf(vals[0])]
    if name == "floor":
        return [mx.floor(vals[0])]
    if name == "ceil":
        return [mx.ceil(vals[0])]
    if name == "round":
        return [mx.round(vals[0])]
    if name == "sign":
        return [mx.sign(vals[0])]
    if name == "is_finite":
        return [mx.isfinite(vals[0])]
    if name == "not":
        if vals[0].dtype == mx.bool_:
            return [mx.logical_not(vals[0])]
        return [mx.bitwise_invert(vals[0])]
    if name == "copy" or name == "stop_gradient":
        return [vals[0]]

    # Binary math & comparisons
    if name == "add" or name == "add_any":
        return [mx.add(vals[0], vals[1])]
    if name == "sub":
        return [mx.subtract(vals[0], vals[1])]
    if name == "mul":
        return [mx.multiply(vals[0], vals[1])]
    if name == "div":
        if mx.issubdtype(vals[0].dtype, mx.signedinteger):
            # XLA integer division truncates toward zero (unlike floor_divide).
            q = mx.floor_divide(mx.abs(vals[0]), mx.abs(vals[1]))
            neg = (vals[0] < 0) != (vals[1] < 0)
            return [mx.where(neg, -q, q).astype(vals[0].dtype)]
        if mx.issubdtype(vals[0].dtype, mx.unsignedinteger):
            return [mx.floor_divide(vals[0], vals[1])]
        return [mx.divide(vals[0], vals[1])]
    if name == "rem":
        return [mx.remainder(vals[0], vals[1])]
    if name == "pow":
        return [mx.power(vals[0], vals[1])]
    if name == "integer_pow":
        y = p["y"]
        if y == 2:
            return [mx.square(vals[0])]
        return [mx.power(vals[0], mx.array(y, dtype=vals[0].dtype))]
    if name == "max":
        return [mx.maximum(vals[0], vals[1])]
    if name == "min":
        return [mx.minimum(vals[0], vals[1])]
    if name == "atan2":
        return [mx.arctan2(vals[0], vals[1])]
    if name == "eq":
        return [mx.equal(vals[0], vals[1])]
    if name == "ne":
        return [mx.not_equal(vals[0], vals[1])]
    if name == "lt":
        return [mx.less(vals[0], vals[1])]
    if name == "le":
        return [mx.less_equal(vals[0], vals[1])]
    if name == "gt":
        return [mx.greater(vals[0], vals[1])]
    if name == "ge":
        return [mx.greater_equal(vals[0], vals[1])]
    if name == "and":
        if vals[0].dtype == mx.bool_:
            return [mx.logical_and(vals[0], vals[1])]
        return [mx.bitwise_and(vals[0], vals[1])]
    if name == "or":
        if vals[0].dtype == mx.bool_:
            return [mx.logical_or(vals[0], vals[1])]
        return [mx.bitwise_or(vals[0], vals[1])]
    if name == "xor":
        if vals[0].dtype == mx.bool_:
            return [mx.not_equal(vals[0], vals[1])]
        return [mx.bitwise_xor(vals[0], vals[1])]
    if name == "shift_left":
        return [mx.left_shift(vals[0], vals[1])]
    if name == "shift_right_logical":
        signed_to_unsigned = {
            mx.int8: mx.uint8,
            mx.int16: mx.uint16,
            mx.int32: mx.uint32,
            mx.int64: mx.uint64,
        }
        udt = signed_to_unsigned.get(vals[0].dtype)
        if udt is not None:
            return [mx.right_shift(vals[0].view(udt), vals[1].astype(udt)).view(vals[0].dtype)]
        return [mx.right_shift(vals[0], vals[1])]
    if name == "shift_right_arithmetic":
        return [mx.right_shift(vals[0], vals[1])]
    if name == "nextafter":
        return [_nextafter(vals[0], vals[1])]
    if name == "fmuladd":
        return [vals[0] * vals[1] + vals[2]]
    if name == "polynomial":
        x = vals[0]
        coeffs = vals[1:]
        acc = mx.broadcast_to(coeffs[-1], x.shape) if coeffs[-1].ndim < x.ndim else coeffs[-1]
        for c in reversed(coeffs[:-1]):
            acc = acc * x + c
        return [acc]

    # Selection
    if name == "select_n":
        cond = vals[0]
        if len(vals) == 3:
            return [mx.where(cond, vals[2], vals[1])]
        out = vals[1]
        for idx, branch in enumerate(vals[2:], start=1):
            out = mx.where(cond == idx, branch, out)
        return [out]

    # Type casts & bitcasts
    if name == "convert_element_type":
        dt = _to_mx_dtype(p["new_dtype"])
        return [vals[0] if vals[0].dtype == dt else vals[0].astype(dt)]
    if name == "bitcast_convert_type":
        return [vals[0].view(_to_mx_dtype(p["new_dtype"]))]

    # Shape & layout
    if name == "reshape":
        x = vals[0]
        is_key = _is_key_var(eqn.invars[0])
        dims = p.get("dimensions")
        if dims is not None:
            perm = (*dims, x.ndim - 1) if is_key else tuple(dims)
            if perm != tuple(range(x.ndim)):
                x = mx.transpose(x, perm)
        new_sizes = (*p["new_sizes"], 2) if is_key else p["new_sizes"]
        return [x.reshape(new_sizes)]
    if name == "transpose":
        perm = p["permutation"]
        if _is_key_var(eqn.invars[0]):
            perm = (*perm, vals[0].ndim - 1)
        return [mx.transpose(vals[0], perm)]
    if name == "broadcast_in_dim":
        return [_broadcast_in_dim(vals[0], is_key=_is_key_var(eqn.invars[0]), **p)]
    if name == "squeeze":
        return [mx.squeeze(vals[0], axis=p["dimensions"])]
    if name == "concatenate":
        return [mx.concatenate(vals, axis=p["dimension"])]
    if name == "stack":
        return [mx.stack(vals, axis=p["axis"])]
    if name == "unstack":
        x = vals[0]
        axis = p["axis"]
        n = x.shape[axis]
        return [mx.squeeze(part, axis=axis) for part in mx.split(x, n, axis=axis)]
    if name == "split":
        sizes = p["sizes"]
        axis = p["axis"]
        if len(set(sizes)) == 1 and sizes[0] > 0:
            return list(mx.split(vals[0], len(sizes), axis=axis))
        indices = []
        acc = 0
        for s in sizes[:-1]:
            acc += s
            indices.append(acc)
        return list(mx.split(vals[0], indices, axis=axis))
    if name == "slice":
        if _is_key_var(eqn.invars[0]):
            return [
                _slice(
                    vals[0],
                    start_indices=(*p["start_indices"], 0),
                    limit_indices=(*p["limit_indices"], 2),
                    strides=None if p.get("strides") is None else (*p["strides"], 1),
                )
            ]
        return [_slice(vals[0], **p)]
    if name == "dynamic_slice":
        return [_dynamic_slice(vals[0], *vals[1:], slice_sizes=p["slice_sizes"])]
    if name == "dynamic_update_slice":
        return [_dynamic_update_slice(vals[0], vals[1], *vals[2:])]
    if name == "pad":
        return [_pad(vals[0], vals[1], padding_config=p["padding_config"])]
    if name == "tile":
        return [mx.tile(vals[0], p["reps"])]
    if name == "rev":
        x = vals[0]
        for ax in p["dimensions"]:
            sl = [slice(None)] * x.ndim
            sl[ax] = slice(None, None, -1)
            x = x[tuple(sl)]
        return [x]
    if name == "iota":
        dt = _to_mx_dtype(p["dtype"])
        dim = p["dimension"]
        shape = p["shape"]
        vec = mx.arange(shape[dim], dtype=dt)
        bshape = [1] * len(shape)
        bshape[dim] = shape[dim]
        return [mx.broadcast_to(vec.reshape(tuple(bshape)), shape)]

    # Reductions & cumulative
    if name == "reduce_sum":
        return [mx.sum(vals[0], axis=p["axes"])]
    if name == "reduce_prod":
        return [mx.prod(vals[0], axis=p["axes"])]
    if name == "reduce_max":
        return [mx.max(vals[0], axis=p["axes"])]
    if name == "reduce_min":
        return [mx.min(vals[0], axis=p["axes"])]
    if name == "reduce_or":
        return [mx.any(vals[0], axis=p["axes"])]
    if name == "reduce_and":
        return [mx.all(vals[0], axis=p["axes"])]
    if name == "cumsum":
        return [mx.cumsum(vals[0], axis=p["axis"], reverse=p.get("reverse", False))]
    if name == "cumprod":
        return [mx.cumprod(vals[0], axis=p["axis"], reverse=p.get("reverse", False))]
    if name == "argmax":
        return [mx.argmax(vals[0], axis=p["axes"][0]).astype(_to_mx_dtype(p["index_dtype"]))]
    if name == "argmin":
        return [mx.argmin(vals[0], axis=p["axes"][0]).astype(_to_mx_dtype(p["index_dtype"]))]
    if name == "sort":
        return _sort(vals, dimension=p["dimension"], is_stable=p.get("is_stable", False), num_keys=p.get("num_keys", 1))
    if name == "top_k":
        return _top_k(vals[0], k=p["k"])
    if name == "unvmap_any":
        return [vals[0] if vals[0].ndim == 0 else mx.any(vals[0])]
    if name == "unvmap_max":
        return [vals[0] if vals[0].ndim == 0 else mx.max(vals[0])]

    # Linear algebra
    if name == "dot_general":
        return [_dot_general(vals[0], vals[1], **p)]
    if name == "svd":
        return _svd(vals[0], compute_uv=p.get("compute_uv", True), full_matrices=p.get("full_matrices", True))
    if name == "lu":
        return _lu(vals[0])
    if name == "lu_pivots_to_permutation":
        return [_lu_pivots_to_permutation(vals[0], p["permutation_size"])]
    if name == "triangular_solve":
        return [_triangular_solve(vals[0], vals[1], **p)]

    # Indexing
    if name == "gather":
        return [_gather(vals[0], vals[1], **p)]
    if name == "scatter":
        return [_scatter(vals[0], vals[1], vals[2], kind="set", **p)]
    if name == "scatter-add":
        return [_scatter(vals[0], vals[1], vals[2], kind="add", **p)]
    if name == "scatter-max":
        return [_scatter(vals[0], vals[1], vals[2], kind="max", **p)]
    if name == "scatter-min":
        return [_scatter(vals[0], vals[1], vals[2], kind="min", **p)]
    if name == "scatter-mul":
        return [_scatter(vals[0], vals[1], vals[2], kind="mul", **p)]

    # PRNG (bit-exact Threefry2x32)
    if name == "random_wrap" or name == "random_unwrap":
        return [vals[0]]
    if name == "random_split":
        return [_prng_split(vals[0], p["shape"])]
    if name == "random_fold_in":
        return [_prng_fold_in(vals[0], vals[1])]
    if name == "random_bits":
        return [_prng_bits(vals[0], p["bit_width"], p["shape"])]

    # Host callbacks (e.g. eqx.error_if assertions inside dead cond branches)
    if name == "pure_callback":
        cb = p["callback"]
        np_args = [np.asarray(v) for v in vals]
        res = cb(*np_args)
        res_list = list(res) if isinstance(res, tuple) else [res]
        return [_to_mx(r, cache=False) for r in res_list]

    # Higher-order & nested jaxprs
    if name == "call_hi_primitive":
        prim = p.get("_prim")
        if prim is not None and type(prim).__name__ == "SearchSorted":
            return [_searchsorted(vals[0], vals[1], side=prim.side)]
        raise NotImplementedError(f"unsupported call_hi_primitive: {prim!r}")

    if name == "jit":
        matched = _matches_custom(eqn)
        if matched is not None:
            result = _CUSTOM_HANDLERS[matched][2](*vals)
            if result is not None:
                return list(result) if isinstance(result, tuple) else [result]
        jit_name = p.get("name", "")
        builtin = _BUILTIN_JIT_OVERRIDES.get(jit_name)
        if builtin is not None and len(vals) == 1 and len(eqn.outvars) == 1 and _is_primal_builtin(jit_name, eqn):
            return [builtin(vals[0])]
        sub = p["jaxpr"]
        return _eval_jaxpr(sub.jaxpr, sub.consts, vals, scan_depth=scan_depth, in_compile=in_compile, cache=cache)

    if name in ("custom_jvp_call", "custom_vjp_call", "remat2", "eval_jaxpr", "closed_call"):
        sub = p.get("call_jaxpr") or p.get("jaxpr")
        consts = sub.consts if isinstance(sub, ClosedJaxpr) else ()
        inner = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
        return _eval_jaxpr(inner, consts, vals, scan_depth=scan_depth, in_compile=in_compile, cache=cache)

    if name == "scan":
        return _eval_scan(p, vals, scan_depth=scan_depth, in_compile=in_compile, cache=cache)

    if name == "platform_index":
        platforms = p["platforms"]
        if "cpu" in platforms:
            idx = platforms.index("cpu")
        elif "default" in platforms:
            idx = platforms.index("default")
        else:
            idx = len(platforms) - 1
        return [mx.array(idx, dtype=mx.int32)]

    if name == "cond":
        branches = p["branches"]
        idx = max(0, min(int(vals[0].item()), len(branches) - 1))
        branch = branches[idx]
        return _eval_jaxpr(
            branch.jaxpr, branch.consts, vals[1:], scan_depth=scan_depth, in_compile=in_compile, cache=cache
        )

    raise NotImplementedError(f"MLX runtime does not implement JAX primitive {name!r} (params={list(p.keys())})")


# ---------------------------------------------------------------------------
# Jaxpr optimization passes (peephole fusion, scan weight-cast LICM, FP16 carry)

_LAYOUT_OPS = frozenset(
    {"slice", "squeeze", "reshape", "transpose", "broadcast_in_dim", "split", "unstack", "copy"}
)


class _JaxprPlan:
    __slots__ = ("cast_overrides", "overrides", "skip")

    def __init__(
        self,
        skip: set[int],
        overrides: dict[int, tuple[str, list[Any], list[Var]]],
        cast_overrides: dict[int, Any],
    ) -> None:
        self.skip = skip
        self.overrides = overrides
        self.cast_overrides = cast_overrides


class _ScanPlan:
    __slots__ = ("const_casts", "fp16_carries", "xs_casts")

    def __init__(
        self,
        const_casts: list[tuple[int, Any]],
        xs_casts: list[tuple[int, Any]],
        fp16_carries: tuple[int, ...],
    ) -> None:
        self.const_casts = const_casts
        self.xs_casts = xs_casts
        self.fp16_carries = fp16_carries


class _ExecCache:
    """Per-stage cache for compiled scan bodies and Jaxpr optimization plans."""

    __slots__ = ("compiled_bodies", "jaxpr_plans", "scan_plans")

    def __init__(self) -> None:
        self.compiled_bodies: dict[tuple[int, bool], Callable[..., Any]] = {}
        self.jaxpr_plans: dict[tuple[int, bool], _JaxprPlan] = {}
        self.scan_plans: dict[tuple[int, int, int, int, bool], _ScanPlan] = {}


def _unpack_scan_vars(params: dict[str, Any], seq: Sequence[Any]) -> tuple[list[Any], list[Any], list[Any]]:
    if "ft_in" in params:
        consts_t, carry_t, xs_t = params["ft_in"].update(seq).unpack()
        return list(consts_t), list(carry_t), list(xs_t)
    num_consts = params["num_consts"]
    num_carry = params["num_carry"]
    return list(seq[:num_consts]), list(seq[num_consts : num_consts + num_carry]), list(seq[num_consts + num_carry :])


def _custom_slot_dtype(jit_name: str, slot: int, fp16_compute: bool) -> Any | None:
    if not fp16_compute:
        return None
    if jit_name.startswith("hpf_mlx_trimul_"):
        # (z, mask, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out)
        return mx.float16 if slot in (4, 5, 8, 9) else None
    if jit_name.startswith("hpf_mlx_swiglu_"):
        # hpf_mlx_swiglu_{residual}_{has_update}_{comp}_{eps}
        parts = jit_name.split("_")
        if len(parts) >= 6 and parts[5] in ("bfloat16", "float16"):
            has_update = parts[4] == "1"
            w12_slot = 4 if has_update else 3
            if slot in (w12_slot, w12_slot + 1):
                return mx.float16
    return None


def _subjaxpr_has_prim(jaxpr: Jaxpr, prim_name: str) -> bool:
    for e in jaxpr.eqns:
        n = e.primitive.name
        if n == prim_name:
            return True
        if n == "jit" and _subjaxpr_has_prim(e.params["jaxpr"].jaxpr, prim_name):
            return True
    return False


def _is_primal_builtin(jit_name: str, eqn: Any) -> bool:
    sub = eqn.params["jaxpr"].jaxpr
    if jit_name == "silu":
        return _subjaxpr_has_prim(sub, "logistic")
    if jit_name == "relu":
        return _subjaxpr_has_prim(sub, "max")
    if jit_name == "softplus":
        return _subjaxpr_has_prim(sub, "log1p") or _subjaxpr_has_prim(sub, "exp")
    return False


def _matches_custom(eqn: Any) -> str | None:
    if eqn.primitive.name != "jit":
        return None
    jname = eqn.params.get("name", "")
    entry = _CUSTOM_HANDLERS.get(jname)
    if entry is None:
        return None
    nin, nout, _ = entry
    if len(eqn.invars) != nin or len(eqn.outvars) != nout:
        return None
    # Guard against AD-transposed jit nodes that kept the primal function name:
    # linear transposes never contain the nonlinear forward primitive (rsqrt/logistic/exp).
    sub = eqn.params["jaxpr"].jaxpr
    if jname.startswith("hpf_mlx_ln_"):
        x_aval = getattr(eqn.invars[0], "aval", None)
        if x_aval is None or getattr(eqn.outvars[0], "aval", None) != x_aval:
            return None
        if any(getattr(getattr(v, "aval", None), "ndim", -1) != 1 for v in eqn.invars[1:]):
            return None
        return jname if _subjaxpr_has_prim(sub, "rsqrt") else None
    if jname.startswith("hpf_mlx_trimul_"):
        z_aval = getattr(eqn.invars[0], "aval", None)
        wp_aval = getattr(eqn.invars[-2], "aval", None)
        if getattr(z_aval, "ndim", -1) != 3 or getattr(wp_aval, "ndim", -1) != 2:
            return None
        return jname if _subjaxpr_has_prim(sub, "logistic") else None
    if jname.startswith("hpf_mlx_swiglu_"):
        w12_aval = getattr(eqn.invars[-2], "aval", None)
        w3_aval = getattr(eqn.invars[-1], "aval", None)
        if getattr(w12_aval, "ndim", -1) != 2 or getattr(w3_aval, "ndim", -1) != 2:
            return None
        return jname if _subjaxpr_has_prim(sub, "logistic") else None
    if jname.startswith("hpf_mlx_biased_attn_") or jname.startswith("hpf_mlx_triattn_"):
        return jname if _subjaxpr_has_prim(sub, "exp") else None
    return jname


def _build_jaxpr_plan(jaxpr: Jaxpr, fp16_compute: bool) -> _JaxprPlan:
    eqns = jaxpr.eqns
    uses: dict[Var, list[tuple[int, int]]] = {}
    for idx, eqn in enumerate(eqns):
        for slot, atom in enumerate(eqn.invars):
            if isinstance(atom, Var):
                uses.setdefault(atom, []).append((idx, slot))
    outvar_set = {atom for atom in jaxpr.outvars if isinstance(atom, Var)}

    skip: set[int] = set()
    overrides: dict[int, tuple[str, list[Any], list[Var]]] = {}
    cast_overrides: dict[int, Any] = {}

    # 1. Peephole residual fusion for triangle multiplication:
    #    (a) y = trimul(z, ...); z_out = add(z, y)       -> z_out = trimul_res(z, ...)
    #    (b) y = trimul(z, ...); z_out = swiglu(z, y, .) -> y = trimul_res(z, ...); z_out = swiglu(y, ...)
    for idx, eqn in enumerate(eqns):
        jname = _matches_custom(eqn)
        if jname is None or not jname.startswith("hpf_mlx_trimul_") or jname.endswith("_res"):
            continue
        res_name = f"{jname}_res"
        if res_name not in _CUSTOM_HANDLERS:
            continue
        z_var = eqn.invars[0]
        y_var = eqn.outvars[0]
        if y_var in outvar_set:
            continue
        y_uses = uses.get(y_var, ())
        if len(y_uses) != 1:
            continue
        c_idx, c_slot = y_uses[0]
        consumer = eqns[c_idx]
        cname = consumer.primitive.name
        if cname == "add":
            other = consumer.invars[1 - c_slot]
            if other is z_var:
                overrides[idx] = (res_name, list(eqn.invars), list(consumer.outvars))
                skip.add(c_idx)
        elif cname == "jit":
            cjname = _matches_custom(consumer) or ""
            if cjname.startswith("hpf_mlx_swiglu_") and c_slot == 1 and consumer.invars[0] is z_var:
                parts = cjname.split("_")
                if len(parts) >= 6 and parts[4] == "1":
                    z_dt = getattr(getattr(z_var, "aval", None), "dtype", None)
                    y_dt = getattr(getattr(y_var, "aval", None), "dtype", None)
                    no_upd_name = "_".join([*parts[:4], "0", *parts[5:]])
                    if z_dt is not None and z_dt == y_dt and no_upd_name in _CUSTOM_HANDLERS:
                        overrides[idx] = (res_name, list(eqn.invars), [y_var])
                        overrides[c_idx] = (
                            no_upd_name,
                            [y_var, *consumer.invars[2:]],
                            list(consumer.outvars),
                        )

    # 2. Direct FP16 cast for convert_element_type feeding only FP16 custom-kernel weight slots.
    if fp16_compute:
        for idx, eqn in enumerate(eqns):
            if eqn.primitive.name != "convert_element_type":
                continue
            if _to_mx_dtype(eqn.params["new_dtype"]) != mx.bfloat16:
                continue
            out_var = eqn.outvars[0]
            if out_var in outvar_set:
                continue
            out_uses = uses.get(out_var, ())
            if not out_uses:
                continue
            all_fp16 = True
            for c_idx, c_slot in out_uses:
                cjname = _matches_custom(eqns[c_idx])
                if cjname is None:
                    all_fp16 = False
                    break
                slot_dt = _custom_slot_dtype(cjname, c_slot, True)
                if slot_dt is None or slot_dt != mx.float16:
                    all_fp16 = False
                    break
            if all_fp16:
                cast_overrides[idx] = mx.float16

    return _JaxprPlan(skip, overrides, cast_overrides)


def _get_jaxpr_plan(jaxpr: Jaxpr, fp16_compute: bool, cache: _ExecCache | None) -> _JaxprPlan:
    if cache is None:
        return _build_jaxpr_plan(jaxpr, fp16_compute)
    key = (id(jaxpr), fp16_compute)
    plan = cache.jaxpr_plans.get(key)
    if plan is None:
        plan = _build_jaxpr_plan(jaxpr, fp16_compute)
        cache.jaxpr_plans[key] = plan
    return plan


def _infer_var_cast_target(
    jaxpr: Jaxpr, var: Var, fp16_compute: bool, cache: _ExecCache | None, depth: int = 0
) -> Any | None:
    """If every downstream use of `var` only casts it to a single floating dtype, return that dtype."""
    if depth > 8:
        return None
    aval = getattr(var, "aval", None)
    if aval is None or not jnp.issubdtype(aval.dtype, jnp.floating):
        return None
    if var in jaxpr.outvars:
        return None

    plan = _get_jaxpr_plan(jaxpr, fp16_compute, cache)
    target: Any | None = None
    found_use = False

    for idx, eqn in enumerate(jaxpr.eqns):
        for slot, atom in enumerate(eqn.invars):
            if atom is not var:
                continue
            found_use = True
            pname = eqn.primitive.name
            dt: Any | None = None
            if pname == "convert_element_type":
                cand = plan.cast_overrides.get(idx, _to_mx_dtype(eqn.params["new_dtype"]))
                if cand in (mx.float16, mx.bfloat16, mx.float32):
                    dt = cand
            elif pname in _LAYOUT_OPS:
                for out_v in eqn.outvars:
                    sub_dt = _infer_var_cast_target(jaxpr, out_v, fp16_compute, cache, depth + 1)
                    if sub_dt is None:
                        return None
                    if dt is None:
                        dt = sub_dt
                    elif dt != sub_dt:
                        return None
            elif pname == "jit":
                matched = _matches_custom(eqn)
                jname = eqn.params.get("name", "")
                if matched is not None:
                    dt = _custom_slot_dtype(matched, slot, fp16_compute)
                elif not (jname in _BUILTIN_JIT_OVERRIDES and len(eqn.invars) == 1 and len(eqn.outvars) == 1):
                    sub = eqn.params["jaxpr"].jaxpr
                    dt = _infer_var_cast_target(sub, sub.invars[slot], fp16_compute, cache, depth + 1)
            elif pname in ("custom_jvp_call", "custom_vjp_call", "remat2", "eval_jaxpr", "closed_call"):
                sub = eqn.params.get("call_jaxpr") or eqn.params.get("jaxpr")
                inner = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
                if inner is None:
                    return None
                dt = _infer_var_cast_target(inner, inner.invars[slot], fp16_compute, cache, depth + 1)
            elif pname == "scan":
                sub = eqn.params["jaxpr"]
                inner = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
                c_vars, ca_vars, _ = _unpack_scan_vars(eqn.params, inner.invars)
                n_c = len(c_vars)
                n_ca = len(ca_vars)
                if slot < n_c or slot >= n_c + n_ca:
                    dt = _infer_var_cast_target(inner, inner.invars[slot], fp16_compute, cache, depth + 1)
                else:
                    return None
            else:
                return None

            if dt is None:
                return None
            if target is None:
                target = dt
            elif target != dt:
                return None

    return target if found_use else None


def _detect_fp16_carries(
    jaxpr: Jaxpr, num_consts: int, num_carry: int, length: int, fp16_compute: bool
) -> tuple[int, ...]:
    """Identify bfloat16 scan carries touched only by FP16-capable trimul/swiglu/add ops."""
    if not fp16_compute or length < 2 or num_carry == 0:
        return ()

    promoted: list[int] = []
    ys_outvars = set(jaxpr.outvars[num_carry:])
    for ci in range(num_carry):
        c_var = jaxpr.invars[num_consts + ci]
        if getattr(getattr(c_var, "aval", None), "dtype", None) != jnp.bfloat16:
            continue
        fp16_vars: set[Var] = {c_var}
        ok = True
        for eqn in jaxpr.eqns:
            touched = [slot for slot, a in enumerate(eqn.invars) if isinstance(a, Var) and a in fp16_vars]
            if not touched:
                continue
            pname = eqn.primitive.name
            if pname == "add" and len(touched) == len(eqn.invars):
                fp16_vars.update(eqn.outvars)
            elif pname == "jit":
                jname = _matches_custom(eqn) or ""
                if jname.startswith("hpf_mlx_trimul_") and touched == [0]:
                    fp16_vars.update(eqn.outvars)
                elif jname.startswith("hpf_mlx_swiglu_"):
                    parts = jname.split("_")
                    has_update = len(parts) >= 6 and parts[4] == "1"
                    # Require both x and update to be promoted when has_update is True,
                    # otherwise mx.result_type(float16, bfloat16) promotes to float32.
                    valid_touch = (set(touched) == {0, 1}) if has_update else (touched == [0])
                    if len(parts) >= 6 and parts[5] in ("bfloat16", "float16") and valid_touch:
                        fp16_vars.update(eqn.outvars)
                    else:
                        ok = False
                        break
                else:
                    ok = False
                    break
            else:
                ok = False
                break
        if ok and jaxpr.outvars[ci] in fp16_vars and not (fp16_vars & ys_outvars):
            promoted.append(ci)
    return tuple(promoted)


def _get_scan_plan(
    jaxpr: Jaxpr, num_consts: int, num_carry: int, length: int, fp16_compute: bool, cache: _ExecCache | None
) -> _ScanPlan:
    key = (id(jaxpr), num_consts, num_carry, length, fp16_compute)
    if cache is not None and key in cache.scan_plans:
        return cache.scan_plans[key]

    const_casts: list[tuple[int, Any]] = []
    xs_casts: list[tuple[int, Any]] = []
    if length >= 2:
        for idx in range(num_consts):
            dt = _infer_var_cast_target(jaxpr, jaxpr.invars[idx], fp16_compute, cache)
            if dt is not None:
                const_casts.append((idx, dt))
        xs_offset = num_consts + num_carry
        for idx in range(len(jaxpr.invars) - xs_offset):
            dt = _infer_var_cast_target(jaxpr, jaxpr.invars[xs_offset + idx], fp16_compute, cache)
            if dt is not None:
                xs_casts.append((idx, dt))

    fp16_carries = _detect_fp16_carries(jaxpr, num_consts, num_carry, length, fp16_compute)
    plan = _ScanPlan(const_casts, xs_casts, fp16_carries)
    if cache is not None:
        cache.scan_plans[key] = plan
    return plan


def _compilable_scan_cost(jaxpr: Jaxpr) -> int | None:
    """Return total inner scan step count if `jaxpr` is safe for ``mx.compile``, else None."""
    cost = 0
    for eqn in jaxpr.eqns:
        name = eqn.primitive.name
        if name in (
            "cond",
            "while",
            "dynamic_slice",
            "dynamic_update_slice",
            "pure_callback",
            "svd",
            "lu",
            "triangular_solve",
        ):
            return None
        if name == "scan":
            sub = eqn.params["jaxpr"]
            inner = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
            inner_cost = _compilable_scan_cost(inner)
            if inner_cost is None:
                return None
            cost += eqn.params["length"] * max(1, inner_cost)
            if cost > 20:
                return None
        elif name == "jit":
            if _matches_custom(eqn) is not None:
                continue
            inner_cost = _compilable_scan_cost(eqn.params["jaxpr"].jaxpr)
            if inner_cost is None:
                return None
            cost += inner_cost
        elif name in ("custom_jvp_call", "custom_vjp_call", "remat2", "eval_jaxpr", "closed_call"):
            sub = eqn.params.get("call_jaxpr") or eqn.params.get("jaxpr")
            inner = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
            if inner is None:
                return None
            inner_cost = _compilable_scan_cost(inner)
            if inner_cost is None:
                return None
            cost += inner_cost
    return cost


def _eval_scan(
    params: dict[str, Any],
    vals: list[Any],
    *,
    scan_depth: int,
    in_compile: bool = False,
    cache: _ExecCache | None = None,
) -> list[Any]:
    sub = params["jaxpr"]
    consts_sub = sub.consts if isinstance(sub, ClosedJaxpr) else ()
    jaxpr = sub.jaxpr if isinstance(sub, ClosedJaxpr) else sub
    length = params["length"]
    reverse = params.get("reverse", False)

    consts, carry, xs = _unpack_scan_vars(params, vals)
    num_consts = len(consts)
    num_carry = len(carry)

    fp16 = use_fp16_compute()
    scan_plan = _get_scan_plan(jaxpr, num_consts, num_carry, length, fp16, cache)

    # Hoist loop-invariant weight casts out of the scan loop (LICM).
    for idx, dt in scan_plan.const_casts:
        if consts[idx].dtype != dt:
            consts[idx] = consts[idx].astype(dt)
    for idx, dt in scan_plan.xs_casts:
        if xs[idx].dtype != dt:
            xs[idx] = xs[idx].astype(dt)

    # Promote pair-block BF16 carries to FP16 across the scan to avoid per-block casts.
    restore_bf16: list[int] = []
    for ci in scan_plan.fp16_carries:
        if carry[ci].dtype == mx.bfloat16:
            carry[ci] = carry[ci].astype(mx.float16)
            restore_bf16.append(ci)

    if in_compile:

        def step_fn(*step_args: Any) -> tuple[Any, ...]:
            return tuple(
                _eval_jaxpr(jaxpr, consts_sub, list(step_args), scan_depth=scan_depth + 1, in_compile=True, cache=cache)
            )
    else:
        body_key = (id(jaxpr), fp16)
        step_fn = cache.compiled_bodies.get(body_key) if cache is not None else None  # type: ignore[assignment]
        if step_fn is None:
            can_compile = _compilable_scan_cost(jaxpr) is not None

            def raw_step(*step_args: Any) -> tuple[Any, ...]:
                return tuple(
                    _eval_jaxpr(
                        jaxpr,
                        consts_sub,
                        list(step_args),
                        scan_depth=scan_depth + 1,
                        in_compile=can_compile,
                        cache=cache,
                    )
                )

            step_fn = mx.compile(raw_step) if can_compile else raw_step
            if cache is not None:
                cache.compiled_bodies[body_key] = step_fn

    indices = range(length - 1, -1, -1) if reverse else range(length)
    ys_lists: list[list[Any]] | None = None

    # Async-pipeline GPU command buffers on long scans to bound peak memory and saturate Metal.
    eval_stride = 0 if in_compile else (1 if (scan_depth == 0 and length >= 4) else (4 if length >= 16 else 0))

    for step_idx, i in enumerate(indices):
        x_i = [x[i] for x in xs]
        res = step_fn(*consts, *carry, *x_i)
        carry = list(res[:num_carry])
        y_i = res[num_carry:]
        if y_i:
            if ys_lists is None:
                ys_lists = [[] for _ in range(len(y_i))]
            for slot, item in zip(ys_lists, y_i, strict=True):
                slot.append(item)
        if eval_stride and (step_idx + 1) % eval_stride == 0 and step_idx + 1 < length:
            mx.async_eval(*carry, *(y_i or ()))

    for ci in restore_bf16:
        carry[ci] = carry[ci].astype(mx.bfloat16)

    if ys_lists is None:
        ys_out: list[Any] = []
    else:
        ys_out = [mx.stack(list(reversed(slot)) if reverse else slot, axis=0) for slot in ys_lists]
    return carry + ys_out


def _eval_jaxpr(
    jaxpr: Jaxpr,
    consts: Sequence[Any],
    args: list[Any],
    *,
    scan_depth: int = 0,
    in_compile: bool = False,
    cache: _ExecCache | None = None,
) -> list[Any]:
    env: dict[Var, Any] = {}
    for var, val in zip(jaxpr.constvars, consts, strict=True):
        env[var] = _to_mx(val, cache=False)
    for var, val in zip(jaxpr.invars, args, strict=True):
        env[var] = val

    def read(atom: Any) -> Any:
        if isinstance(atom, Literal):
            return _np_to_mx(np.asarray(atom.val))
        return env[atom]

    plan = _get_jaxpr_plan(jaxpr, use_fp16_compute(), cache)

    for idx, eqn in enumerate(jaxpr.eqns):
        if idx in plan.skip:
            continue
        override = plan.overrides.get(idx)
        if override is not None:
            handler_name, in_atoms, out_vars = override
            in_vals = [read(atom) for atom in in_atoms]
            result = _CUSTOM_HANDLERS[handler_name][2](*in_vals)
            out_vals = list(result) if isinstance(result, tuple) else [result]
            for var, val in zip(out_vars, out_vals, strict=True):
                env[var] = val
            continue
        cast_dt = plan.cast_overrides.get(idx)
        if cast_dt is not None:
            v = read(eqn.invars[0])
            env[eqn.outvars[0]] = v if v.dtype == cast_dt else v.astype(cast_dt)
            continue
        in_vals = [read(atom) for atom in eqn.invars]
        out_vals = _eval_eqn(eqn, in_vals, scan_depth=scan_depth, in_compile=in_compile, cache=cache)
        for var, val in zip(eqn.outvars, out_vals, strict=True):
            env[var] = val

    return [read(atom) for atom in jaxpr.outvars]


# ---------------------------------------------------------------------------
# Stage compilation entry point


class MlxStageExecutable:
    """A traced JAX stage compiled for Apple Silicon GPU execution via MLX."""

    def __init__(
        self,
        closed_jaxpr: ClosedJaxpr,
        in_tree: Any,
        out_tree: Any,
        out_avals: tuple[Any, ...],
        out_info: Any,
    ) -> None:
        self._closed = closed_jaxpr
        self._in_tree = in_tree
        self._out_tree = out_tree
        self._out_avals = out_avals
        self.out_info = out_info
        # Pre-convert jaxpr literal/const arrays once on compile.
        self._mx_consts = [_to_mx(c, cache=False) for c in closed_jaxpr.consts]
        self._cache = _ExecCache()

    def __call__(self, *args: Any) -> Any:
        leaves = jax.tree.leaves(args)
        mx_args = [_to_mx(leaf, cache=True) for leaf in leaves]
        mx_outs = _eval_jaxpr(self._closed.jaxpr, self._mx_consts, mx_args, scan_depth=0, cache=self._cache)
        if mx_outs:
            mx.eval(*mx_outs)
        jax_outs = [_to_jax(arr, aval) for arr, aval in zip(mx_outs, self._out_avals, strict=True)]
        return jax.tree.unflatten(self._out_tree, jax_outs)


def compile_stage(fn: Callable[..., Any], stage_args: tuple[Any, ...]) -> MlxStageExecutable:
    """Trace `fn(*stage_args)` to a Jaxpr and wrap it as an :class:`MlxStageExecutable`."""
    in_leaves, in_tree = jax.tree.flatten(stage_args)
    avals = [
        jax.ShapeDtypeStruct(
            leaf.shape, jax.dtypes.canonicalize_dtype(leaf.dtype) if isinstance(leaf, np.ndarray) else leaf.dtype
        )
        if isinstance(leaf, (jax.Array, np.ndarray, jax.ShapeDtypeStruct))
        else leaf
        for leaf in in_leaves
    ]

    def flat_fn(*flat_args: Any) -> Any:
        return fn(*jax.tree.unflatten(in_tree, flat_args))

    with tracing():
        closed, out_struct = jax.make_jaxpr(flat_fn, return_shape=True)(*avals)
    out_avals, out_tree = jax.tree.flatten(out_struct)
    return MlxStageExecutable(closed, in_tree, out_tree, tuple(out_avals), out_struct)


# ---------------------------------------------------------------------------
# General JIT and autodiff entry points for Apple Silicon GPU execution


def _has_any_tracer(tree: Any) -> bool:
    return any(isinstance(leaf, jax.core.Tracer) for leaf in jax.tree.leaves(tree))


def _hashable_leaf(leaf: Any) -> Any:
    try:
        hash(leaf)
    except TypeError:
        return ("__id__", id(leaf))
    return leaf


def _leaf_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    try:
        return bool(a == b)
    except Exception:
        return False


def _static_equal(a: Any, b: Any) -> bool:
    if a is b:
        return True
    al, at = jax.tree.flatten(a)
    bl, bt = jax.tree.flatten(b)
    return at == bt and len(al) == len(bl) and all(_leaf_equal(x, y) for x, y in zip(al, bl, strict=True))


def _cache_key(static: Any, dyn_leaves: Sequence[Any]) -> tuple[Any, ...]:
    static_leaves, static_tree = jax.tree.flatten(static)
    static_key = (static_tree, tuple(_hashable_leaf(leaf) for leaf in static_leaves))
    dyn_key = tuple((a.shape, a.dtype) for a in dyn_leaves)
    return (static_key, dyn_key)


def filter_jit(fn: Callable[..., Any] | None = None, *, compiler_options: Any = None) -> Any:
    """Equinox-compatible JIT that executes on Apple Silicon GPU via MLX when available.

    Supports arbitrary Equinox pytrees and JAX autodiff transforms (``jax.grad``,
    ``jax.value_and_grad``, ``jax.checkpoint``, ``jax.vmap``). Falls back cleanly
    to ``eqx.filter_jit`` when MLX is unavailable, when nested inside an outer JAX
    trace, or when execution is pinned to CPU via ``jax.default_device``.
    """
    import equinox as eqx

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        eqx_jitted = (
            eqx.filter_jit(compiler_options=compiler_options)(target)  # ty: ignore[no-matching-overload]
            if compiler_options is not None
            else eqx.filter_jit(target)
        )
        compiled_cache: dict[tuple[Any, ...], tuple[Any, MlxStageExecutable]] = {}

        @functools.wraps(target)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            if not available() or is_tracing() or _has_any_tracer((args, kwargs)):
                return eqx_jitted(*args, **kwargs)
            dyn, static = eqx.partition((args, kwargs), eqx.is_array)
            dyn_leaves = jax.tree.leaves(dyn)
            key = _cache_key(static, dyn_leaves)
            entry = compiled_cache.get(key)
            if entry is not None:
                cached_static, executable = entry
                if _static_equal(cached_static, static):
                    return executable(dyn)
            if len(compiled_cache) >= 64:
                compiled_cache.clear()

            def call_flat(dynamic_part: Any) -> Any:
                c_args, c_kwargs = eqx.combine(dynamic_part, static)
                return target(*c_args, **c_kwargs)

            executable = compile_stage(call_flat, (dyn,))
            compiled_cache[key] = (static, executable)
            return executable(dyn)

        return wrapped

    return decorate if fn is None else decorate(fn)


def _is_array_leaf(x: Any) -> bool:
    return isinstance(x, (jax.Array, np.ndarray, jax.ShapeDtypeStruct))


def _partition_arrays(tree: Any) -> tuple[Any, Any]:
    leaves, treedef = jax.tree_util.tree_flatten(tree)
    dyn_leaves = [leaf if _is_array_leaf(leaf) else None for leaf in leaves]
    static_leaves = [None if _is_array_leaf(leaf) else leaf for leaf in leaves]
    return jax.tree_util.tree_unflatten(treedef, dyn_leaves), jax.tree_util.tree_unflatten(treedef, static_leaves)


def _combine_arrays(dyn: Any, static: Any) -> Any:
    return jax.tree_util.tree_map(
        lambda d, s: s if d is None else d, dyn, static, is_leaf=lambda x: x is None
    )


def _mlx_jit(target: Callable[..., Any]) -> Callable[..., Any]:
    """Pure-JAX JIT backed by MLX on Apple GPU without requiring Equinox."""
    compiled_cache: dict[tuple[Any, ...], tuple[Any, MlxStageExecutable]] = {}
    fallback_cache: dict[tuple[Any, ...], tuple[Any, Callable[..., Any]]] = {}

    @functools.wraps(target)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        if not available() or is_tracing() or _has_any_tracer((args, kwargs)):
            dyn, static = _partition_arrays((args, kwargs))
            dyn_leaves = jax.tree.leaves(dyn)
            key = _cache_key(static, dyn_leaves)
            fb_entry = fallback_cache.get(key)
            if fb_entry is not None and _static_equal(fb_entry[0], static):
                return fb_entry[1](dyn)
            if len(fallback_cache) >= 64:
                fallback_cache.clear()

            def _call_jax(dynamic_part: Any) -> Any:
                c_args, c_kwargs = _combine_arrays(dynamic_part, static)
                return target(*c_args, **c_kwargs)

            jitted_fb = jax.jit(_call_jax)
            fallback_cache[key] = (static, jitted_fb)
            return jitted_fb(dyn)

        dyn, static = _partition_arrays((args, kwargs))
        dyn_leaves = jax.tree.leaves(dyn)
        key = _cache_key(static, dyn_leaves)
        entry = compiled_cache.get(key)
        if entry is not None:
            cached_static, executable = entry
            if _static_equal(cached_static, static):
                return executable(dyn)
        if len(compiled_cache) >= 64:
            compiled_cache.clear()

        def call_flat(dynamic_part: Any) -> Any:
            c_args, c_kwargs = _combine_arrays(dynamic_part, static)
            return target(*c_args, **c_kwargs)

        executable = compile_stage(call_flat, (dyn,))
        compiled_cache[key] = (static, executable)
        return executable(dyn)

    return wrapped


def jit(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Compile and run `fn` (forward or differentiated) on Apple Silicon GPU via MLX when available."""
    return _mlx_jit(fn)


def value_and_grad(
    fn: Callable[..., Any], *, argnums: int | Sequence[int] = 0, has_aux: bool = False
) -> Callable[..., Any]:
    """Differentiate `fn` with JAX autodiff and execute forward + backward on Apple Silicon GPU via MLX."""
    return _mlx_jit(jax.value_and_grad(fn, argnums=argnums, has_aux=has_aux))


def grad(fn: Callable[..., Any], *, argnums: int | Sequence[int] = 0, has_aux: bool = False) -> Callable[..., Any]:
    """Differentiate `fn` with JAX autodiff and execute on Apple Silicon GPU via MLX."""
    return _mlx_jit(jax.grad(fn, argnums=argnums, has_aux=has_aux))
