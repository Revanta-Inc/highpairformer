"""Backend-agnostic JAX runtime and JIT/autodiff dispatch for highpairformer.

Discovers native JAX kernel backends under ``highpairformer.kernels`` (when
installed), falls back on Apple Silicon to the pure-Python Jaxpr-to-MLX
runtime when active, and delegates to standard JAX/XLA otherwise.
"""

from __future__ import annotations

import functools
import importlib
import os
import pkgutil
import sys
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.core
import numpy as np

__all__ = [
    "active_backend",
    "active_kernel_backend",
    "available",
    "device_mem_info",
    "evict_cached_arrays",
    "evict_stage_graphs",
    "filter_jit",
    "grad",
    "is_mlx_array",
    "is_mlx_tracing",
    "is_stage_array",
    "is_stage_tracing",
    "jit",
    "to_abstract",
    "trimul_workspace_bytes",
    "value_and_grad",
]


def is_mlx_array(x: Any) -> bool:
    """Whether ``x`` is an ``mlx.core.array`` (without importing ``mlx`` on non-MLX hosts)."""
    mod = sys.modules.get("mlx.core")
    arr_type = getattr(mod, "array", None)
    return arr_type is not None and isinstance(x, arr_type)


def is_stage_array(x: Any) -> bool:
    """Whether ``x`` is a backend-resident stage array (e.g. ``mlx.core.array``)."""
    return is_mlx_array(x)


def _map_mlx_leaves(tree: Any, attr: str) -> Any:
    if sys.modules.get("mlx.core") is None:
        return tree
    leaves, treedef = jax.tree.flatten(tree)
    if not any(is_mlx_array(leaf) for leaf in leaves):
        return tree
    from highpairformer.jax import _mlx

    convert = getattr(_mlx, attr)
    return jax.tree.unflatten(treedef, [convert(leaf) if is_mlx_array(leaf) else leaf for leaf in leaves])


def to_abstract(tree: Any) -> Any:
    """Replace any ``mx.array`` leaves in ``tree`` with ``jax.ShapeDtypeStruct`` for JAX tracing/``eval_shape``."""
    return _map_mlx_leaves(tree, "to_jax_aval")


def _materialize_jax(tree: Any) -> Any:
    """Convert any ``mx.array`` leaves in ``tree`` to ``jax.Array`` for XLA/CPU fallback."""
    return _map_mlx_leaves(tree, "mx_to_jax")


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


def active_backend() -> str | None:
    """Return the name of the active accelerated JAX backend (e.g. ``'mlx'`` or a plugin name), or ``None``."""
    backend = active_kernel_backend()
    if backend is not None:
        return str(backend.__name__).rsplit(".", 1)[-1]
    if _mlx_backend() is not None:
        return "mlx"
    return None


def available() -> bool:
    """Whether an accelerated highpairformer backend is available for JAX in the current context."""
    return active_backend() is not None


def is_mlx_tracing() -> bool:
    """Whether a stage is currently being traced into a Jaxpr for MLX execution."""
    mlx = sys.modules.get("highpairformer.jax._mlx")
    return bool(mlx is not None and mlx.is_tracing())


def is_stage_tracing() -> bool:
    """Whether a stage is currently being traced into a Jaxpr for stage-backend execution."""
    return is_mlx_tracing()


def evict_cached_arrays(tree: Any) -> int:
    """Evict cached backend mirrors for leaves in ``tree`` and return total device bytes evicted."""
    mlx = sys.modules.get("highpairformer.jax._mlx")
    if mlx is not None:
        return int(mlx.evict_cached_arrays(tree))
    return 0


def evict_stage_graphs() -> None:
    """Release captured backend stage graphs while preserving cached weights (no-op when unused)."""
    return None


def device_mem_info() -> tuple[int, int] | None:
    """Return ``(free_bytes, total_bytes)`` for the active accelerator device, or ``None`` if unavailable."""
    return None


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
    if is_mlx_array(a):
        from highpairformer.jax import _mlx

        return _mlx.to_jax_aval(a).dtype
    if isinstance(a, np.ndarray):
        return jax.dtypes.canonicalize_dtype(a.dtype)
    return a.dtype


def _cache_key(static: Any, dyn: Any) -> tuple[Any, ...]:
    static_leaves, static_tree = jax.tree.flatten(static)
    dyn_leaves, dyn_tree = jax.tree.flatten(dyn)
    static_key = (static_tree, tuple(_hashable_leaf(leaf) for leaf in static_leaves))
    dyn_key = (dyn_tree, tuple((tuple(a.shape), _leaf_dtype_key(a)) for a in dyn_leaves))
    return (static_key, dyn_key, bool(jax.config.jax_enable_x64))


def _run_cached(
    cache: dict[tuple[Any, ...], tuple[Any, Callable[..., Any]]],
    target: Callable[..., Any],
    combine: Callable[[Any, Any], Any],
    compile_fn: Callable[[Callable[..., Any]], Callable[..., Any]],
    dyn: Any,
    static: Any,
) -> Any:
    key = _cache_key(static, dyn)
    entry = cache.get(key)
    if entry is not None and _static_equal(entry[0], static):
        return entry[1](dyn)
    if len(cache) >= 64:
        cache.clear()

    def call_flat(dynamic_part: Any) -> Any:
        c_args, c_kwargs = combine(dynamic_part, static)
        return target(*c_args, **c_kwargs)

    runner = compile_fn(call_flat)
    cache[key] = (static, runner)
    return runner(dyn)


def filter_jit(fn: Callable[..., Any] | None = None, *, compiler_options: Any = None) -> Any:
    """Equinox-compatible JIT that runs on the active GPU backend when available."""
    import equinox as eqx

    def is_dynamic(leaf: Any) -> bool:
        return eqx.is_array(leaf) or is_stage_array(leaf)

    def decorate(target: Callable[..., Any]) -> Callable[..., Any]:
        eqx_jitted = (
            eqx.filter_jit(compiler_options=compiler_options)(target)  # ty: ignore[no-matching-overload]
            if compiler_options is not None
            else eqx.filter_jit(target)
        )
        compiled_cache: dict[tuple[Any, ...], tuple[Any, Callable[..., Any]]] = {}

        @functools.wraps(target)
        def wrapped(*args: Any, **kwargs: Any) -> Any:
            mlx = _mlx_backend()
            if mlx is None or mlx.is_tracing() or bool(jax.config.jax_disable_jit) or _has_any_tracer((args, kwargs)):
                args, kwargs = _materialize_jax((args, kwargs))
                return eqx_jitted(*args, **kwargs)
            dyn, static = eqx.partition((args, kwargs), is_dynamic)
            return _run_cached(
                compiled_cache, target, eqx.combine, lambda fn_: mlx.compile_stage(fn_, (dyn,)), dyn, static
            )

        return wrapped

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


def _dispatch_jit(target: Callable[..., Any]) -> Callable[..., Any]:
    """Pure-JAX JIT that compiles for MLX when active or delegates to ``jax.jit``."""
    compiled_cache: dict[tuple[Any, ...], tuple[Any, Callable[..., Any]]] = {}
    fallback_cache: dict[tuple[Any, ...], tuple[Any, Callable[..., Any]]] = {}
    plain_jitted = jax.jit(target)

    @functools.wraps(target)
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        mlx = _mlx_backend()
        use_mlx = (
            mlx is not None
            and not mlx.is_tracing()
            and not bool(jax.config.jax_disable_jit)
            and not _has_any_tracer((args, kwargs))
        )
        if not use_mlx:
            args, kwargs = _materialize_jax((args, kwargs))
            if bool(jax.config.jax_disable_jit):
                return target(*args, **kwargs)
            leaves = jax.tree.leaves((args, kwargs))
            if all(isinstance(leaf, (jax.Array, np.ndarray)) for leaf in leaves):
                return plain_jitted(*args, **kwargs)
        dyn, static = _partition_arrays((args, kwargs))
        cache = compiled_cache if use_mlx else fallback_cache
        compile_fn = (lambda fn_: mlx.compile_stage(fn_, (dyn,))) if use_mlx else jax.jit
        return _run_cached(cache, target, _combine_arrays, compile_fn, dyn, static)

    return wrapped


def jit(fn: Callable[..., Any]) -> Callable[..., Any]:
    """Compile and run `fn` (forward or differentiated) on GPU when available."""
    return _dispatch_jit(fn)


def value_and_grad(
    fn: Callable[..., Any], *, argnums: int | Sequence[int] = 0, has_aux: bool = False
) -> Callable[..., Any]:
    """Differentiate `fn` with JAX autodiff and execute forward + backward on GPU when available."""
    return _dispatch_jit(jax.value_and_grad(fn, argnums=argnums, has_aux=has_aux))


def grad(fn: Callable[..., Any], *, argnums: int | Sequence[int] = 0, has_aux: bool = False) -> Callable[..., Any]:
    """Differentiate `fn` with JAX autodiff and execute on GPU when available."""
    return _dispatch_jit(jax.grad(fn, argnums=argnums, has_aux=has_aux))
