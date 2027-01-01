"""Backend-agnostic JAX runtime and JIT/autodiff dispatch for highpairformer.

Discovers native JAX kernel backends under ``highpairformer.kernels`` (when
installed), falls back on Apple Silicon to the pure-Python Jaxpr-to-MLX
runtime (or a registered stage runtime plugin), and delegates to standard
JAX/XLA otherwise.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import os
import pkgutil
import sys
from collections.abc import Callable, Generator, Hashable, Sequence
from contextvars import ContextVar
from typing import Any, Protocol, runtime_checkable

import jax
import jax.core
import jax.numpy as jnp
import numpy as np

__all__ = [
    "KernelBackend",
    "StageRuntime",
    "active_backend",
    "active_kernel_backend",
    "allow_fp8",
    "available",
    "cache_key",
    "cast_array",
    "concat_arrays",
    "device_mem_info",
    "evict_cached_arrays",
    "evict_stage_graphs",
    "filter_jit",
    "fp8_allowed",
    "grad",
    "is_differentiating",
    "is_mlx_array",
    "is_mlx_tracing",
    "is_stage_array",
    "is_stage_backend",
    "is_stage_tracing",
    "is_vmap_tracing",
    "jit",
    "preferred_bias_dtype",
    "register_stage_runtime",
    "tensorferry_backend",
    "to_abstract",
    "to_jax",
    "to_numpy",
    "trimul_workspace_bytes",
    "value_and_grad",
]


@runtime_checkable
class KernelBackend(Protocol):
    """Plugin interface for native JAX kernel backends under ``highpairformer.kernels``."""

    def available(self) -> bool: ...


@runtime_checkable
class StageRuntime(Protocol):
    """Plugin interface for lazy whole-stage execution runtimes (e.g. MLX, ``cuda_rt``).

    A compiled stage may also define ``call_stage_arrays``, which ``jit(..., materialize_jax=False)`` calls to get
    outputs as the runtime's own arrays.
    """

    def available(self) -> bool: ...
    def is_tracing(self) -> bool: ...
    def is_array(self, x: Any) -> bool: ...
    def to_jax_aval(self, leaf: Any) -> Any: ...
    def compile_stage(self, fn: Callable[..., Any], stage_args: tuple[Any, ...]) -> Any: ...


_ALLOW_FP8: ContextVar[bool | None] = ContextVar("hpf_allow_fp8", default=None)
_STAGE_RUNTIMES: dict[str, Any] = {}


def register_stage_runtime(name: str, runtime: Any) -> None:
    """Register a lazy whole-stage runtime plugin (e.g. ``'cuda_rt'``)."""
    _STAGE_RUNTIMES[name] = runtime


def is_differentiating() -> bool:
    """Whether execution is currently inside a JAX forward/reverse AD trace."""
    from jax._src import core
    from jax._src.interpreters import ad

    trace = core.trace_ctx.trace
    while trace is not None:
        if isinstance(trace, (ad.JVPTrace, ad.LinearizeTrace)):
            return True
        trace = getattr(trace, "parent_trace", None)
    return False


def is_vmap_tracing() -> bool:
    """Whether execution is currently inside a JAX ``vmap`` trace."""
    from jax._src import core
    from jax._src.interpreters import batching

    trace = core.trace_ctx.trace
    while trace is not None:
        if isinstance(trace, batching.BatchTrace):
            return True
        trace = getattr(trace, "parent_trace", None)
    return False


@contextlib.contextmanager
def allow_fp8(enabled: bool | None) -> Generator[None]:
    """Control FP8 quantization (``None`` enables FP8 outside AD, ``False`` disables FP8)."""
    token = _ALLOW_FP8.set(enabled)
    try:
        yield
    finally:
        _ALLOW_FP8.reset(token)


def fp8_allowed() -> bool:
    """Whether FP8 quantization is allowed in the current scope."""
    override = _ALLOW_FP8.get()
    return not is_differentiating() if override is None else override


def is_mlx_array(x: Any) -> bool:
    """Whether ``x`` is an ``mlx.core.array`` (without importing ``mlx`` on non-MLX hosts)."""
    mod = sys.modules.get("mlx.core")
    arr_type = getattr(mod, "array", None)
    return arr_type is not None and isinstance(x, arr_type)


def _stage_runtime_for_array(x: Any) -> Any | None:
    if is_mlx_array(x):
        from highpairformer.jax import _mlx

        return _mlx
    for rt in _STAGE_RUNTIMES.values():
        is_arr = getattr(rt, "is_array", None)
        if callable(is_arr) and is_arr(x):
            return rt
    return None


def is_stage_array(x: Any) -> bool:
    """Whether ``x`` is a backend-resident stage array (e.g. ``mlx.core.array`` or registered stage array)."""
    if _stage_runtime_for_array(x) is not None:
        return True
    cuda_mod = sys.modules.get("highpairformer.jax._cuda_array")
    cuda_cls = getattr(cuda_mod, "CudaArray", None)
    return cuda_cls is not None and isinstance(x, cuda_cls)


def _is_convertible_stage_leaf(leaf: Any) -> bool:
    if is_stage_array(leaf):
        return True
    if leaf is None or isinstance(leaf, (jax.Array, np.ndarray, np.generic, bool, int, float, str, bytes)):
        return False
    return callable(getattr(leaf, "to_numpy", None))


def _map_stage_leaves(tree: Any, convert: Callable[[Any], Any]) -> Any:
    leaves, treedef = jax.tree.flatten(tree)
    if not any(_is_convertible_stage_leaf(leaf) for leaf in leaves):
        return tree
    return jax.tree.unflatten(
        treedef, [convert(leaf) if _is_convertible_stage_leaf(leaf) else leaf for leaf in leaves]
    )


def _to_abstract_leaf(leaf: Any) -> Any:
    rt = _stage_runtime_for_array(leaf)
    if rt is not None:
        return rt.to_jax_aval(leaf)
    if _is_convertible_stage_leaf(leaf) and hasattr(leaf, "shape") and hasattr(leaf, "dtype"):
        return jax.ShapeDtypeStruct(tuple(leaf.shape), jnp.dtype(leaf.dtype))
    return leaf


def to_abstract(tree: Any) -> Any:
    """Replace any stage-array leaves in ``tree`` with ``jax.ShapeDtypeStruct`` for JAX tracing/``eval_shape``."""
    return _map_stage_leaves(tree, _to_abstract_leaf)


def _to_jax_leaf(leaf: Any) -> Any:
    rt = _stage_runtime_for_array(leaf)
    if rt is not None:
        conv = getattr(rt, "to_jax", None) or getattr(rt, "mx_to_jax", None) or getattr(rt, "cuda_to_jax", None)
        if callable(conv):
            return conv(leaf)
    to_np = getattr(leaf, "to_numpy", None)
    if callable(to_np):
        return jnp.asarray(np.asarray(to_np()))
    return leaf


def to_jax(tree: Any) -> Any:
    """Convert any stage-array leaves in ``tree`` to ``jax.Array`` (no-op when none are present)."""
    return _map_stage_leaves(tree, _to_jax_leaf)


_materialize_jax = to_jax


def _to_numpy_leaf(leaf: Any) -> Any:
    if leaf is None or isinstance(leaf, (bool, int, float, str, bytes, np.ndarray, np.generic)):
        return leaf
    rt = _stage_runtime_for_array(leaf)
    if rt is not None:
        conv = getattr(rt, "to_numpy", None)
        if callable(conv):
            return np.asarray(conv(leaf))
    to_np = getattr(leaf, "to_numpy", None)
    if callable(to_np):
        return np.asarray(to_np())
    if isinstance(leaf, jax.Array):
        return np.asarray(jax.device_get(leaf))
    return leaf


def to_numpy(tree: Any) -> Any:
    """Convert JAX or stage-array leaves in ``tree`` to host NumPy (leaving ``np.ndarray`` and non-arrays as-is)."""
    return jax.tree.map(_to_numpy_leaf, tree)


def cast_array(x: Any, dtype: Any) -> Any:
    """Cast an array or ``ShapeDtypeStruct`` leaf to ``dtype``, preserving its backend."""
    if x is None:
        return None
    target = jnp.dtype(dtype)
    if isinstance(x, jax.ShapeDtypeStruct):
        return x if x.dtype == target else jax.ShapeDtypeStruct(x.shape, target, sharding=x.sharding)
    rt = _stage_runtime_for_array(x)
    if rt is not None:
        cast_fn = getattr(rt, "cast_array", None)
        if callable(cast_fn):
            return cast_fn(x, target)
    if is_stage_array(x) and hasattr(x, "astype"):
        return x if getattr(x, "dtype", None) == target else x.astype(target)
    if isinstance(x, jax.Array):
        return x if x.dtype == target else x.astype(target)
    if isinstance(x, np.ndarray):
        np_target = np.dtype(target)
        return x if x.dtype == np_target else x.astype(np_target)
    return x


def concat_arrays(xs: Sequence[Any], axis: int = 0) -> Any:
    """Concatenate a non-empty sequence of arrays along ``axis``, preserving the active backend."""
    items = list(xs)
    if not items:
        raise ValueError("concat_arrays requires a non-empty sequence")
    if len(items) == 1:
        return items[0]
    if all(isinstance(x, jax.ShapeDtypeStruct) for x in items):
        ndim = len(items[0].shape)
        ax = axis + ndim if axis < 0 else axis
        if not 0 <= ax < ndim:
            raise ValueError(f"axis {axis} out of bounds for array of dimension {ndim}")
        shape = list(items[0].shape)
        shape[ax] = sum(int(x.shape[ax]) for x in items)
        dt = jnp.result_type(*(x.dtype for x in items))
        return jax.ShapeDtypeStruct(tuple(shape), dt)
    for x in items:
        rt = _stage_runtime_for_array(x)
        if rt is not None:
            cat_fn = getattr(rt, "concat_arrays", None)
            if callable(cat_fn):
                return cat_fn(items, axis=axis)
    if all(isinstance(x, np.ndarray) for x in items):
        return np.concatenate(items, axis=axis)
    return jnp.concatenate(to_jax(items), axis=axis)


def _jax_targets_cpu() -> bool:
    dev = jax.config.jax_default_device
    if dev is not None:
        return getattr(dev, "platform", None) == "cpu"
    return jax.default_backend() == "cpu"


@functools.cache
def _kernel_backend_modules() -> tuple[tuple[str, Any], ...]:
    import highpairformer.kernels as kernels_pkg

    backends: list[tuple[str, Any]] = []
    for info in sorted(pkgutil.iter_modules(kernels_pkg.__path__), key=lambda m: m.name):
        if info.name.startswith("_"):
            continue
        try:
            mod = importlib.import_module(f"highpairformer.kernels.{info.name}")
        except (ImportError, OSError):
            continue
        if callable(getattr(mod, "available", None)):
            backends.append((info.name, mod))
    return tuple(backends)


def active_kernel_backend() -> Any | None:
    """Return the active native JAX kernel backend module under ``highpairformer.kernels``, or ``None``."""
    if _jax_targets_cpu():
        return None
    for name, mod in _kernel_backend_modules():
        if os.environ.get(f"HIGHPAIRFORMER_{name.upper()}", "1") == "0":
            continue
        try:
            if mod.available():
                return mod
        except Exception:
            continue
    return None


def _mlx_backend() -> Any | None:
    if sys.platform != "darwin" or os.environ.get("HIGHPAIRFORMER_MLX", "1") == "0":
        return None
    if jax.default_backend() != "cpu" or jax.config.jax_default_device is not None:
        return None
    from highpairformer.jax import _mlx

    return _mlx if _mlx.available() else None


def _active_stage_runtime() -> tuple[str, Any] | None:
    mlx = _mlx_backend()
    if mlx is not None:
        return "mlx", mlx
    for name, rt in _STAGE_RUNTIMES.items():
        if os.environ.get(f"HIGHPAIRFORMER_{name.upper()}", "1") == "0":
            continue
        try:
            if rt.available():
                return name, rt
        except Exception:
            continue
    return None


def _stage_backend() -> Any | None:
    pair = _active_stage_runtime()
    return None if pair is None else pair[1]


def active_backend() -> str | None:
    """Return the name of the active accelerated JAX backend (e.g. ``'mlx'``, ``'cuda_rt'``, or plugin), or ``None``."""
    backend = active_kernel_backend()
    if backend is not None:
        return str(backend.__name__).rsplit(".", 1)[-1]
    pair = _active_stage_runtime()
    return None if pair is None else pair[0]


def is_stage_backend() -> bool:
    """Whether the active backend executes whole stages lazily (e.g. ``mlx`` or ``cuda_rt``)."""
    return active_kernel_backend() is None and _active_stage_runtime() is not None


def available() -> bool:
    """Whether an accelerated highpairformer backend is available for JAX in the current context."""
    return active_backend() is not None


def cache_key() -> tuple[Hashable, ...]:
    """Hashable tuple encoding active backend, FP8, and precision settings for stage caches."""
    return (
        active_backend(),
        is_stage_backend(),
        fp8_allowed(),
        jax.config.jax_default_matmul_precision,
        bool(jax.config.jax_enable_x64),
    )


def tensorferry_backend() -> Any | None:
    """Return the TensorFerry backend matching the active stage runtime (e.g. ``MlxBackend()``), or ``None``."""
    if not is_stage_backend():
        return None
    stage = _stage_backend()
    fn = getattr(stage, "tensorferry_backend", None)
    return fn() if callable(fn) else None


def is_mlx_tracing() -> bool:
    """Whether a stage is currently being traced into a Jaxpr for MLX execution."""
    mlx = sys.modules.get("highpairformer.jax._mlx")
    return bool(mlx is not None and mlx.is_tracing())


def is_stage_tracing() -> bool:
    """Whether a stage is currently being traced into a Jaxpr for stage-backend execution."""
    if is_mlx_tracing():
        return True
    return any(bool(rt.is_tracing()) for rt in _STAGE_RUNTIMES.values())


def evict_cached_arrays(tree: Any) -> int:
    """Evict cached backend mirrors for leaves in ``tree`` and return total device bytes evicted."""
    evicted = 0
    mlx = sys.modules.get("highpairformer.jax._mlx")
    if mlx is not None:
        evicted += int(mlx.evict_cached_arrays(tree))
    for rt in _STAGE_RUNTIMES.values():
        fn = getattr(rt, "evict_cached_arrays", None)
        if callable(fn):
            evicted += int(fn(tree))
    return evicted


def evict_stage_graphs() -> None:
    """Release captured backend stage graphs while preserving cached weights (no-op when unused)."""
    for rt in _STAGE_RUNTIMES.values():
        fn = getattr(rt, "evict_stage_graphs", None)
        if callable(fn):
            fn()


def device_mem_info() -> tuple[int, int] | None:
    """Return ``(free_bytes, total_bytes)`` for the active accelerator device, or ``None`` on unified memory / CPU."""
    for provider in (active_kernel_backend(), _stage_backend()):
        fn = getattr(provider, "device_mem_info", None)
        if callable(fn):
            info = fn()
            if info is not None:
                return (int(info[0]), int(info[1]))
    if jax.default_backend() == "gpu":
        try:
            stats = jax.local_devices()[0].memory_stats() or {}
        except Exception:
            stats = {}
        limit = stats.get("bytes_limit")
        if limit is not None and int(limit) > 0:
            total = int(limit)
            in_use = int(stats.get("bytes_in_use", 0))
            return (max(0, total - in_use), total)
    return None


def preferred_bias_dtype(dtype: Any) -> Any:
    """Return the active backend's preferred attention-bias dtype (default: unchanged ``dtype``)."""
    for provider in (active_kernel_backend(), _stage_backend()):
        fn = getattr(provider, "preferred_bias_dtype", None)
        if callable(fn):
            return jnp.dtype(fn(dtype))
    return jnp.dtype(dtype)


def trimul_workspace_bytes(n: int, c: int, dtype: Any) -> int | None:
    """Device bytes the forward ``triangle_multiplicative_update`` needs besides the ``[n, n, c]`` pair it updates.

    XLA's own buffer assignment for the compiled update (scratch plus output), so it holds for whichever kernel the
    active backend dispatches, cuEquivariance included. It depends only on the shape, so callers can plan memory at
    trace time. ``None`` if the backend reports no memory analysis.
    """
    return _xla_trimul_workspace_bytes(n, c, np.dtype(dtype).name)


@functools.cache
def _xla_trimul_workspace_bytes(n: int, c: int, dtype: str) -> int | None:
    from highpairformer.jax._ops import triangle_multiplicative_update

    def update(x: jax.Array, norm: jax.Array, w_in: jax.Array, w_out: jax.Array) -> jax.Array:
        return triangle_multiplicative_update(
            x,
            norm_in_weight=norm,
            norm_in_bias=norm,
            p_in_weight=w_in,
            g_in_weight=w_in,
            norm_out_weight=norm,
            norm_out_bias=norm,
            p_out_weight=w_out,
            g_out_weight=w_out,
        )

    shapes = [(n, n, c), (c,), (2 * c, c), (c, c)]
    stats = jax.jit(update).lower(*(jax.ShapeDtypeStruct(s, dtype) for s in shapes)).compile().memory_analysis()
    return None if stats is None else int(stats.temp_size_in_bytes + stats.output_size_in_bytes)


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
    return at == bt and all(_leaf_equal(x, y) for x, y in zip(al, bl, strict=True))


def _leaf_dtype_key(a: Any) -> Any:
    if is_stage_array(a):
        return _to_abstract_leaf(a).dtype
    if isinstance(a, np.ndarray):
        return jax.dtypes.canonicalize_dtype(a.dtype)
    return a.dtype


def _cache_key(static: Any, dyn: Any) -> tuple[Any, ...]:
    static_leaves, static_tree = jax.tree.flatten(static)
    dyn_leaves, dyn_tree = jax.tree.flatten(dyn)
    static_key = (static_tree, tuple(_hashable_leaf(leaf) for leaf in static_leaves))
    dyn_key = (dyn_tree, tuple((tuple(a.shape), _leaf_dtype_key(a)) for a in dyn_leaves))
    return (
        static_key,
        dyn_key,
        bool(jax.config.jax_enable_x64),
        fp8_allowed(),
        jax.config.jax_default_matmul_precision,
    )


def _run_cached(
    cache: dict[tuple[Any, ...], tuple[Any, Callable[..., Any]]],
    target: Callable[..., Any],
    combine: Callable[[Any, Any], Any],
    compile_fn: Callable[[Callable[..., Any]], Callable[..., Any]],
    dyn_box: list[Any],
    static: Any,
    *,
    consuming: bool = False,
    materialize_jax: bool = True,
) -> Any:
    key = _cache_key(static, dyn_box[0])
    entry = cache.get(key)
    if entry is not None and _static_equal(entry[0], static):
        runner = entry[1]
    else:
        if len(cache) >= 64:
            cache.clear()

        def call_flat(dynamic_part: Any) -> Any:
            c_args, c_kwargs = combine(dynamic_part, static)
            return target(*c_args, **c_kwargs)

        runner = compile_fn(call_flat)
        cache[key] = (static, runner)
    if consuming:
        consume = getattr(runner, "call_consuming" if materialize_jax else "call_consuming_stage_arrays", None)
        if consume is not None:
            return consume(dyn_box)
    dyn = dyn_box[0]
    dyn_box.clear()
    if not materialize_jax:
        runner = getattr(runner, "call_stage_arrays", runner)
    return runner(dyn)


def _lower_partitioned(
    target: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    partition: Callable[[Any], tuple[Any, Any]],
    combine: Callable[[Any, Any], Any],
    xla_jit: Callable[[Callable[..., Any]], Any],
) -> Any:
    dyn, static = partition((args, kwargs))
    dyn_abs = to_abstract(dyn)

    def call_flat(dynamic_part: Any) -> Any:
        c_args, c_kwargs = combine(dynamic_part, static)
        return target(*c_args, **c_kwargs)

    return xla_jit(call_flat).lower(dyn_abs)


def filter_jit(
    fn: Callable[..., Any] | None = None,
    *,
    compiler_options: Any = None,
    materialize_jax: bool = True,
) -> Any:
    """Equinox-compatible JIT that runs on the active GPU backend when available.

    Supports ``materialize_jax=False`` with the same stage-array semantics as :func:`jit`.
    """
    import equinox as eqx

    def is_dynamic(leaf: Any) -> bool:
        return eqx.is_array(leaf) or is_stage_array(leaf)

    def is_lower_dynamic(leaf: Any) -> bool:
        return eqx.is_array(leaf) or isinstance(leaf, jax.ShapeDtypeStruct) or is_stage_array(leaf)

    xla_jit = (
        functools.partial(jax.jit, compiler_options=compiler_options) if compiler_options is not None else jax.jit
    )

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        def _eqx_target(_fp8: bool, *a: Any, **kw: Any) -> Any:
            return target(*a, **kw)

        eqx_jitted = (
            eqx.filter_jit(compiler_options=compiler_options)(_eqx_target)  # ty: ignore[no-matching-overload]
            if compiler_options is not None
            else eqx.filter_jit(_eqx_target)
        )
        compiled_cache: dict[tuple[Any, ...], tuple[Any, Callable[..., Any]]] = {}

        def _invoke(args_box: list[Any], kw: dict[str, Any], *, consuming: bool) -> Any:
            args_tuple = tuple(args_box)
            if consuming:
                args_box.clear()
            stage = _stage_backend()
            if (
                stage is None
                or stage.is_tracing()
                or bool(jax.config.jax_disable_jit)
                or _has_any_tracer((args_tuple, kw))
            ):
                args_tuple, kw = to_jax((args_tuple, kw))
                return eqx_jitted(fp8_allowed(), *args_tuple, **kw)
            dyn, static = eqx.partition((args_tuple, kw), is_dynamic)
            args_tuple = ()
            kw = {}
            dyn_box = [dyn]
            dyn = None
            return _run_cached(
                compiled_cache,
                target,
                eqx.combine,
                lambda fn_: stage.compile_stage(fn_, (dyn_box[0],)),
                dyn_box,
                static,
                consuming=consuming,
                materialize_jax=materialize_jax,
            )

        @functools.wraps(target)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            return _invoke(list(args), kwargs, consuming=False)

        def call_consuming(args_list: list[Any], kwargs: dict[str, Any] | None = None) -> Any:
            return _invoke(args_list, {} if kwargs is None else kwargs, consuming=True)

        def lower(*args: Any, **kwargs: Any) -> Any:
            return _lower_partitioned(
                target, args, kwargs, lambda t: eqx.partition(t, is_lower_dynamic), eqx.combine, xla_jit
            )

        wrapped_fn: Any = wrapped
        wrapped_fn.call_consuming = call_consuming
        wrapped_fn.lower = lower
        return wrapped_fn

    return decorate if fn is None else decorate(fn)


def _is_array_leaf(x: Any) -> bool:
    return isinstance(x, (jax.Array, np.ndarray, jax.ShapeDtypeStruct)) or is_stage_array(x)


def _partition_arrays(tree: Any) -> tuple[Any, Any]:
    leaves, treedef = jax.tree.flatten(tree)
    dyn_leaves = [leaf if _is_array_leaf(leaf) else None for leaf in leaves]
    static_leaves = [None if _is_array_leaf(leaf) else leaf for leaf in leaves]
    return jax.tree.unflatten(treedef, dyn_leaves), jax.tree.unflatten(treedef, static_leaves)


def _combine_arrays(dyn: Any, static: Any) -> Any:
    return jax.tree.map(lambda d, s: s if d is None else d, dyn, static, is_leaf=lambda x: x is None)


def _dispatch_jit(
    target: Callable[..., Any],
    *,
    compiler_options: Any = None,
    force_no_fp8: bool = False,
    materialize_jax: bool = True,
) -> Callable[..., Any]:
    """Pure-JAX JIT that compiles for the active stage runtime or delegates to ``jax.jit``."""
    compiled_cache: dict[tuple[Any, ...], tuple[Any, Callable[..., Any]]] = {}
    fallback_cache: dict[tuple[Any, ...], tuple[Any, Callable[..., Any]]] = {}
    xla_jit = (
        functools.partial(jax.jit, compiler_options=compiler_options) if compiler_options is not None else jax.jit
    )
    plain_jitted = xla_jit(lambda _fp8, *a, **kw: target(*a, **kw), static_argnums=(0,))

    def _invoke(args_box: list[Any], kw: dict[str, Any], *, consuming: bool) -> Any:
        cm = allow_fp8(False) if (force_no_fp8 and _ALLOW_FP8.get() is None) else contextlib.nullcontext()
        with cm:
            args_tuple = tuple(args_box)
            if consuming:
                args_box.clear()
            stage = _stage_backend()
            use_stage = (
                stage is not None
                and not stage.is_tracing()
                and not bool(jax.config.jax_disable_jit)
                and not _has_any_tracer((args_tuple, kw))
            )
            if not use_stage:
                args_tuple, kw = to_jax((args_tuple, kw))
                if bool(jax.config.jax_disable_jit):
                    return target(*args_tuple, **kw)
                leaves = jax.tree.leaves((args_tuple, kw))
                if all(isinstance(leaf, (jax.Array, np.ndarray)) for leaf in leaves):
                    return plain_jitted(fp8_allowed(), *args_tuple, **kw)
            dyn, static = _partition_arrays((args_tuple, kw))
            args_tuple = ()
            kw = {}
            cache = compiled_cache if use_stage else fallback_cache
            dyn_box = [dyn]
            dyn = None
            compile_fn = (lambda fn_: stage.compile_stage(fn_, (dyn_box[0],))) if use_stage else xla_jit
            return _run_cached(
                cache,
                target,
                _combine_arrays,
                compile_fn,
                dyn_box,
                static,
                consuming=consuming,
                materialize_jax=materialize_jax,
            )

    @functools.wraps(target)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        return _invoke(list(args), kwargs, consuming=False)

    def call_consuming(args_list: list[Any], kwargs: dict[str, Any] | None = None) -> Any:
        return _invoke(args_list, {} if kwargs is None else kwargs, consuming=True)

    def lower(*args: Any, **kwargs: Any) -> Any:
        cm = allow_fp8(False) if (force_no_fp8 and _ALLOW_FP8.get() is None) else contextlib.nullcontext()
        with cm:
            return _lower_partitioned(target, args, kwargs, _partition_arrays, _combine_arrays, xla_jit)

    wrapped_fn: Any = wrapped
    wrapped_fn.call_consuming = call_consuming
    wrapped_fn.lower = lower
    return wrapped_fn


def jit(fn: Callable[..., Any] | None = None, *, compiler_options: Any = None, materialize_jax: bool = True) -> Any:
    """Compile and run ``fn`` (forward or differentiated) on GPU when available.

    With ``materialize_jax=False``, a stage runtime may return its own arrays (e.g. ``mlx.core.array``) instead of
    copying each output into a ``jax.Array``. Pass them to another ``jit`` stage, or convert them with ``to_jax`` or
    ``to_numpy``. Outputs are still ``jax.Array`` on XLA, and wherever the runtime has no equivalent dtype.
    """

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        return _dispatch_jit(target, compiler_options=compiler_options, materialize_jax=materialize_jax)

    return decorate if fn is None else decorate(fn)


def value_and_grad(
    fn: Callable[..., Any], *, argnums: int | Sequence[int] = 0, has_aux: bool = False
) -> Callable[..., Any]:
    """Differentiate ``fn`` with JAX autodiff and execute forward + backward on GPU when available."""
    return _dispatch_jit(jax.value_and_grad(fn, argnums=argnums, has_aux=has_aux), force_no_fp8=True)


def grad(fn: Callable[..., Any], *, argnums: int | Sequence[int] = 0, has_aux: bool = False) -> Callable[..., Any]:
    """Differentiate ``fn`` with JAX autodiff and execute on GPU when available."""
    return _dispatch_jit(jax.grad(fn, argnums=argnums, has_aux=has_aux), force_no_fp8=True)
