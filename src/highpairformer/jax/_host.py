"""Residuals whose input waits in host memory while their branch runs."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp

from highpairformer.jax import _runtime

__all__ = ["host_residual"]


def host_residual[T](
    x: T,
    fn: Callable[..., jax.Array],
    combine: Callable[[T, jax.Array, jax.Array | int, int], jax.Array],
    *args: Any,
    chunk_size: int = 128,
) -> jax.Array:
    """``combine(x[r], y[r], i0, size)`` for every row slab ``r`` of ``y = fn(*args)``, with ``x`` in host memory.

    ``x`` is an array or pytree of arrays sharing ``y``'s leading dimension. It moves to host memory before ``fn`` runs
    (``jax.device_put`` to the host memory space, which XLA GPU and the CUDA stage runtime implement natively), so its
    device buffer is free while ``fn`` runs unless ``x`` is also one of ``args``. Its rows come back one slab at a time
    while ``combine``'s output is cast to ``y.dtype`` and written into ``y``'s buffer. Under the MLX stage runtime
    memory is unified and nothing moves.

    Forward-only (incompatible with ``jax.grad`` and ``jax.vmap`` when offloading to host); ``*args`` must be JAX
    array/pytree operands because they pass through ``optimization_barrier``.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    unified = _runtime.is_mlx_tracing()
    held = x if unified else jax.device_put(x, jax.memory.Space.Host)
    # Only the held copy and `args` pass the barrier, so `fn` runs after `x` left the device.
    held, args = jax.lax.optimization_barrier((held, args))
    y = fn(*args)
    n = int(y.shape[0])
    if n == 0:
        return y

    def update(acc: jax.Array, i0: jax.Array | int, size: int) -> jax.Array:
        rows = jax.tree.map(lambda a: jax.lax.dynamic_slice_in_dim(a, i0, size), held)
        if not unified:
            rows = jax.device_put(rows, jax.memory.Space.Device)
        out = combine(rows, jax.lax.dynamic_slice_in_dim(acc, i0, size), i0, size).astype(acc.dtype)
        return jax.lax.dynamic_update_slice_in_dim(acc, out, i0, axis=0)

    rc = min(n, chunk_size)
    full = (n // rc) * rc
    y, _ = jax.lax.scan(lambda acc, i0: (update(acc, i0, rc), None), y, jnp.arange(0, full, rc, dtype=jnp.int32))
    return y if full == n else update(y, full, n - full)
