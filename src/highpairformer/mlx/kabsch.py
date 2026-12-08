"""Single-kernel Metal weighted Kabsch rigid alignment."""

from collections.abc import Callable
from functools import cache
from math import prod

import mlx.core as mx

from highpairformer.kernels.metal._shaders import WEIGHTED_RIGID_ALIGN
from highpairformer.mlx._metal import metal_kernel, use_metal, with_transforms


@cache
def _weighted_rigid_align_kernel() -> Callable:
    return metal_kernel(
        name="hpf_weighted_rigid_align",
        input_names=["src", "dst", "weights", "min_weight"],
        output_names=["out"],
        source=WEIGHTED_RIGID_ALIGN,
    )


def _weighted_rigid_align_reference(
    src: mx.array,
    dst: mx.array,
    weights: mx.array,
    min_weight: mx.array,
) -> mx.array:
    out_dtype = src.dtype
    s = src.astype(mx.float32)
    d = dst.astype(mx.float32)
    w = weights.astype(mx.float32)[..., None]
    denom = mx.maximum(mx.sum(w, axis=-2, keepdims=True), min_weight)
    inv = mx.where(denom > 0.0, 1.0 / denom, 0.0)
    sc = mx.sum(s * w, axis=-2, keepdims=True) * inv
    dc = mx.sum(d * w, axis=-2, keepdims=True) * inv
    s0 = s - sc
    d0 = d - dc
    cov = mx.swapaxes(w * d0, -1, -2) @ s0  # [B, 3, 3]
    cov_scale = mx.max(mx.abs(cov), axis=(-2, -1))
    degenerate = cov_scale < 1e-30
    safe_scale = mx.where(degenerate, 1.0, cov_scale)
    cs = mx.where(degenerate[..., None, None], 0.0, cov / safe_scale[..., None, None])
    c00, c01, c02 = cs[..., 0, 0], cs[..., 0, 1], cs[..., 0, 2]
    c10, c11, c12 = cs[..., 1, 0], cs[..., 1, 1], cs[..., 1, 2]
    c20, c21, c22 = cs[..., 2, 0], cs[..., 2, 1], cs[..., 2, 2]
    mat = mx.stack(
        [
            mx.stack([c00 + c11 + c22, c21 - c12, c02 - c20, c10 - c01], axis=-1),
            mx.stack([c21 - c12, c00 - c11 - c22, c01 + c10, c02 + c20], axis=-1),
            mx.stack([c02 - c20, c01 + c10, -c00 + c11 - c22, c12 + c21], axis=-1),
            mx.stack([c10 - c01, c02 + c20, c12 + c21, -c00 - c11 + c22], axis=-1),
        ],
        axis=-2,
    )
    eye4 = mx.broadcast_to(mx.eye(4, dtype=mx.float32), mat.shape)
    _, vecs = mx.linalg.eigh(mx.where(degenerate[..., None, None], eye4, mat), stream=mx.cpu)
    q = vecs[..., :, -1]
    q0, q1, q2, q3 = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    inv_n = mx.rsqrt(mx.maximum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, 1e-30))
    qw, qx, qy, qz = q0 * inv_n, q1 * inv_n, q2 * inv_n, q3 * inv_n
    rot = mx.stack(
        [
            1.0 - 2.0 * (qy * qy + qz * qz),
            2.0 * (qx * qy - qw * qz),
            2.0 * (qx * qz + qw * qy),
            2.0 * (qx * qy + qw * qz),
            1.0 - 2.0 * (qx * qx + qz * qz),
            2.0 * (qy * qz - qw * qx),
            2.0 * (qx * qz - qw * qy),
            2.0 * (qy * qz + qw * qx),
            1.0 - 2.0 * (qx * qx + qy * qy),
        ],
        axis=-1,
    ).reshape(*cov.shape[:-2], 3, 3)
    eye3 = mx.broadcast_to(mx.eye(3, dtype=mx.float32), rot.shape)
    rot = mx.where(degenerate[..., None, None], eye3, rot)
    return (s0 @ mx.swapaxes(rot, -1, -2) + dc).astype(out_dtype)


@cache
def _weighted_rigid_align_op() -> Callable:
    kernel = _weighted_rigid_align_kernel()

    def metal(src: mx.array, dst: mx.array, weights: mx.array, min_weight: mx.array) -> mx.array:
        b_total = src.shape[0]
        return kernel(
            inputs=[src, dst, weights, min_weight],
            template=[("T", src.dtype)],
            grid=(128, b_total, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[src.shape],
            output_dtypes=[src.dtype],
        )[0]

    return with_transforms(metal, _weighted_rigid_align_reference)


def weighted_rigid_align(
    src: mx.array,
    dst: mx.array,
    weights: mx.array,
    *,
    min_weight: float = 0.0,
    fallback: bool | None = None,
) -> mx.array:
    """Align ``src`` onto ``dst`` (``[..., N, 3]``) under nonnegative per-atom ``weights`` (``[..., N]``)."""
    if src.ndim < 2 or src.shape != dst.shape or src.shape[-1] != 3:
        raise ValueError("src and dst must have matching [..., N, 3] shapes")
    batch = src.shape[:-2]
    n_atoms = src.shape[-2]
    if weights.ndim < 1 or weights.shape[-1] != n_atoms or weights.ndim > len(batch) + 1:
        raise ValueError(f"weights shape {weights.shape} cannot broadcast to {(*batch, n_atoms)}")

    out_dtype = src.dtype
    b_total = prod(batch) if batch else 1
    w_prefix = weights.shape[:-1]
    if all(d == 1 for d in w_prefix):
        w2 = mx.contiguous(weights.astype(mx.float32).reshape(1, n_atoms))
    else:
        w2 = mx.contiguous(mx.broadcast_to(weights.astype(mx.float32), (*batch, n_atoms)).reshape(b_total, n_atoms))

    # Avoid downcasting higher-precision dst when src/dst dtypes differ.
    in_dtype = out_dtype if dst.dtype == out_dtype else mx.float32
    src3 = mx.contiguous(src.astype(in_dtype).reshape(b_total, n_atoms, 3))
    dst3 = mx.contiguous(dst.astype(in_dtype).reshape(b_total, n_atoms, 3))
    mw = mx.array([float(min_weight)], dtype=mx.float32)

    reason = None
    if in_dtype not in (mx.float32, mx.float16, mx.bfloat16) or not src.size:
        reason = "Metal weighted_rigid_align requires nonempty float32/float16/bfloat16 inputs"

    if use_metal(fallback, reason):
        out = _weighted_rigid_align_op()(src3, dst3, w2, mw)
    else:
        out = _weighted_rigid_align_reference(src3, dst3, w2, mw)
    return out.astype(out_dtype).reshape(src.shape)
