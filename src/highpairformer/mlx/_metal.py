"""Metal dispatch and MLX transforms for custom forward kernels."""

from collections.abc import Callable
from functools import cache
from typing import Any, cast

import mlx.core as mx

from highpairformer.kernels.metal._device import AppleGPUCapabilities, apple_gpu_capabilities

SIMD_HEADER = "#include <metal_simdgroup_matrix>\n"


class Unavailable(RuntimeError):
    """A requested Metal implementation cannot run."""


def metal_kernel(**kwargs: Any) -> Callable:
    """Typed wrapper around ``mx.fast.metal_kernel``."""
    return cast(Callable, mx.fast.metal_kernel(**kwargs))


@cache
def _metal_gpu_capabilities() -> AppleGPUCapabilities:
    return apple_gpu_capabilities(str(mx.device_info(mx.gpu).get("architecture", "")))


def gpu_capabilities() -> AppleGPUCapabilities:
    """Return hardware capability flags for the active MLX Metal GPU."""
    if not mx.metal.is_available():
        return apple_gpu_capabilities(None)
    return _metal_gpu_capabilities()


def available() -> bool:
    """Return whether the process can dispatch MLX Metal kernels."""
    return mx.metal.is_available() and mx.default_device() == mx.gpu


def use_metal(fallback: bool | None, unsupported: str | None = None) -> bool:
    if fallback is True:
        return False
    if not available():
        unsupported = "MLX Metal requires an active Apple GPU"
    if unsupported and fallback is False:
        raise Unavailable(unsupported)
    return unsupported is None


def with_transforms(
    forward: Callable[..., Any],
    reference: Callable[..., Any],
    *,
    outputs: int = 1,
    vjp_fn: Callable[[Any, Any, Any], Any] | None = None,
) -> Callable[..., Any]:
    """Use the MLX reference (or custom ``vjp_fn``) of a Metal kernel for autodiff and vectorization."""
    custom = mx.custom_function(forward)

    @custom.vjp
    def vjp(primals: mx.array | tuple, cotangents: Any, output: Any) -> Any:
        if vjp_fn is not None:
            return vjp_fn(primals, cotangents, output)
        unary = isinstance(primals, mx.array)
        inputs = [primals] if unary else list(primals)
        _, gradients = mx.vjp(reference, inputs, list(cotangents) if outputs > 1 else [cotangents])
        return gradients[0] if unary else tuple(gradients)

    @custom.jvp
    def jvp(primals: mx.array | tuple, tangents: Any) -> Any:
        unary = isinstance(primals, mx.array)
        inputs = [primals] if unary else list(primals)
        tangents = [tangents] if unary else tangents
        directions = [mx.zeros_like(x) if t is None else t for x, t in zip(inputs, tangents, strict=True)]
        _, output_tangents = mx.jvp(reference, inputs, directions)
        return tuple(output_tangents) if outputs > 1 else output_tangents[0]

    @custom.vmap
    def vmap(primals: mx.array | tuple, axes: int | tuple) -> tuple[Any, int | tuple[int, ...]]:
        inputs = (primals,) if isinstance(primals, mx.array) else primals
        result = mx.vmap(reference, in_axes=axes)(*inputs)
        return result, (0,) * outputs if outputs > 1 else 0

    return custom
