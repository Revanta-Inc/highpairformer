"""Triangle attention with tiled online softmax and shared pair bias."""

from collections.abc import Callable
from functools import cache, partial
from typing import NamedTuple, cast

import mlx.core as mx

from highpairformer.kernels.metal._shaders import ATTENTION as _ATTENTION
from highpairformer.mlx import _tensorops
from highpairformer.mlx._metal import Unavailable, is_m1, use_metal, with_transforms


@cache
def _attention_kernel(*, stats: bool = True) -> Callable:
    kernel = mx.fast.metal_kernel(
        name="hpf_triangle_attention" if stats else "hpf_biased_attention",
        input_names=["q", "k", "v", "bias", "keep", "scale"],
        output_names=["out", "lse", "amax"] if stats else ["out"],
        header=("" if stats else "#define HPF_OUTPUT_ONLY 1\n") + "#include <metal_simdgroup_matrix>\n",
        source=_ATTENTION,
    )
    return cast(Callable, kernel)


class _AttentionTile(NamedTuple):
    queries_per_simdgroup: int
    keys_per_tile: int
    padded_head_width: int
    simdgroups_per_threadgroup: int
    register_q: bool = False

    @property
    def queries_per_threadgroup(self) -> int:
        return self.queries_per_simdgroup * self.simdgroups_per_threadgroup

    def full_tiles(self, width: int, sq: int, sk: int) -> bool:
        return width == self.padded_head_width and sq % self.queries_per_simdgroup == 0 and sk % self.keys_per_tile == 0


def _attention_tile(width: int, dtype: mx.Dtype, *, tensorops: bool, stats: bool = True) -> _AttentionTile:
    if tensorops:
        dp = (width + 15) // 16 * 16
        nax = mx.metal.is_nax_available()
        return _AttentionTile(32 if nax and dp <= 32 else 16, 32, dp, 4 if nax and dp <= 64 else 2)

    dp = (width + 7) // 8 * 8
    # Keep the query and K/V tiles within 32 KiB of threadgroup memory while
    # limiting BK=16 for DP>=48 in half/bfloat16 to avoid register spilling on M1.
    register_q = width == 32 and is_m1()
    if register_q:
        bq, bk = (32, 16) if dtype == mx.float16 else (64, 32)
    elif not stats and dp <= 48:
        bq, bk = (32, 16) if dtype == mx.bfloat16 and dp > 32 else (64, 32)
    elif dp <= 32:
        bq, bk = (64, 32) if dtype == mx.float32 else (32, 16)
    elif dp <= 48:
        bq, bk = (32, 16) if dtype != mx.float32 else (32, 32)
    elif dp <= 64:
        if dtype == mx.float16:
            bq, bk = 32, 16
        elif dtype == mx.bfloat16:
            bq, bk = 32, 32
        else:
            bq, bk = 16, 32
    else:
        bq, bk = 16, 16
    return _AttentionTile(8, bk, dp, bq // 8, register_q)


def _simd_forward(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    keep: mx.array,
    scale: mx.array,
    *,
    sequence_major: bool,
    has_mask: bool,
    stats: bool = True,
) -> list[mx.array]:
    batch, rows = q.shape[:2]
    sq, heads = (q.shape[2], q.shape[3]) if sequence_major else (q.shape[3], q.shape[2])
    tile = _attention_tile(q.shape[-1], q.dtype, tensorops=False, stats=stats)
    bq = tile.queries_per_threadgroup
    threads = tile.simdgroups_per_threadgroup * 32
    shape = (batch, rows, heads, sq, 1)
    return _attention_kernel(stats=stats)(
        inputs=[q, k, v, bias, keep, scale],
        template=[
            ("T", q.dtype),
            ("DP", tile.padded_head_width),
            ("BQ", bq),
            ("BK", tile.keys_per_tile),
            ("SequenceMajor", sequence_major),
            ("HasMask", has_mask),
            ("RegisterQ", tile.register_q),
        ],
        grid=(threads * ((sq + bq - 1) // bq), batch * rows, heads),
        threadgroup=(threads, 1, 1),
        output_shapes=[q.shape, shape, shape] if stats else [q.shape],
        output_dtypes=[q.dtype, mx.float32, mx.float32] if stats else [q.dtype],
    )


@mx.custom_function
def _mask_logits(logits: mx.array, keep: mx.array) -> mx.array:
    return mx.where(keep, logits, -1e9)


@_mask_logits.vjp
def _mask_logits_vjp(
    primals: tuple[mx.array, mx.array], cotangent: mx.array, output: mx.array
) -> tuple[mx.array, mx.array]:
    # HighPairFormer's backward treats the mask as additive, including on fully masked rows.
    return cotangent, mx.zeros_like(primals[1])


@_mask_logits.jvp
def _mask_logits_jvp(primals: tuple[mx.array, mx.array], tangents: tuple[mx.array | None, mx.array | None]) -> mx.array:
    return mx.zeros_like(primals[0]) if tangents[0] is None else tangents[0]


def _reference(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    keep: mx.array,
    scale: mx.array,
    *,
    sequence_major: bool,
    has_mask: bool,
) -> tuple[mx.array, mx.array, mx.array]:
    dtype = q.dtype
    if sequence_major:
        q, k, v = (x.swapaxes(2, 3) for x in (q, k, v))
    _, rows, heads, sq, _ = q.shape
    sk = k.shape[-2]
    bias = bias[:, None]
    # Bound the size of any individual logits tensor for the reference and its pullback.
    row_chunk = max(1, (1 << 20) // max(1, q.shape[0] * heads * sq * sk))
    chunks = []
    for start in range(0, rows, row_chunk):
        stop = start + row_chunk
        qi, ki, vi = (x[:, start:stop].astype(mx.float32) for x in (q, k, v))
        logits = (qi @ ki.swapaxes(-1, -2)) * scale + bias
        if has_mask:
            logits = cast(mx.array, _mask_logits(logits, keep[:, start:stop, None, None, :]))
        amax = mx.stop_gradient(logits.max(axis=-1, keepdims=True))
        shifted = mx.exp(logits - amax)
        total = shifted.sum(axis=-1, keepdims=True)
        out = ((shifted / total) @ vi).astype(dtype)
        chunks.append((out, amax + mx.log(total), amax))
    if chunks:
        out, lse, amax = (mx.concatenate(list(items), axis=1) for items in zip(*chunks, strict=True))
    else:
        out = q
        lse = amax = mx.zeros((*q.shape[:-1], 1), mx.float32)
    return (out.swapaxes(2, 3) if sequence_major else out), lse, amax


def _tensorops_forward(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    keep: mx.array,
    scale: mx.array,
    *,
    sequence_major: bool,
    has_mask: bool,
    probe: bool = False,
) -> list[mx.array]:
    batch, rows = q.shape[:2]
    sq, heads = (q.shape[2], q.shape[3]) if sequence_major else (q.shape[3], q.shape[2])
    sk = k.shape[2 if sequence_major else 3]
    tile = _attention_tile(q.shape[-1], q.dtype, tensorops=True)
    threads = tile.simdgroups_per_threadgroup * 32
    queries = tile.queries_per_threadgroup
    stats = (batch, rows, heads, sq, 1)
    return _tensorops.kernel(probe=probe)(
        inputs=[q, k, v, bias, keep, scale],
        template=[
            ("T", q.dtype),
            ("DP", tile.padded_head_width),
            ("BQ", tile.queries_per_simdgroup),
            ("BK", tile.keys_per_tile),
            ("Groups", tile.simdgroups_per_threadgroup),
            ("FullTiles", tile.full_tiles(q.shape[-1], sq, sk)),
            ("SequenceMajor", sequence_major),
            ("HasMask", has_mask),
        ],
        grid=(threads, 1, 1) if probe else (threads * ((sq + queries - 1) // queries), batch * rows, heads),
        threadgroup=(threads, 1, 1),
        output_shapes=[(6,)] if probe else [q.shape, stats, stats],
        output_dtypes=[mx.int32] if probe else [q.dtype, mx.float32, mx.float32],
    )


@cache
def _forward(sequence_major: bool, has_mask: bool, tensorops: bool) -> Callable:
    def metal(
        q: mx.array, k: mx.array, v: mx.array, bias: mx.array, keep: mx.array, scale: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        if tensorops:
            out, lse, amax = _tensorops_forward(
                q, k, v, bias, keep, scale, sequence_major=sequence_major, has_mask=has_mask
            )
            return out, lse, amax
        out, lse, amax = _simd_forward(q, k, v, bias, keep, scale, sequence_major=sequence_major, has_mask=has_mask)
        return out, lse, amax

    return with_transforms(metal, partial(_reference, sequence_major=sequence_major, has_mask=has_mask), outputs=3)


def _use_tensorops(dtype: mx.Dtype, backend: str) -> bool:
    supported = dtype in (mx.float16, mx.bfloat16) and _tensorops.supported_os()
    if backend == "tensorops" and not supported:
        raise Unavailable("TensorOps triangle attention requires FP16 or BF16 inputs and macOS 26.3 or later")
    return backend == "tensorops" or (backend == "auto" and supported and mx.metal.is_nax_available())


def triangle_attention(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None = None,
    scale: float | None = None,
    *,
    layout: str = "BNHSD",
    fallback: bool | None = None,
    backend: str = "auto",
) -> tuple[mx.array, mx.array, mx.array]:
    """Return attention, log-sum-exp and max logits for each query.

    The default Q/K/V layout is [B, N, H, S, D]. For BNSHD only the attention
    output follows that layout. Statistics are float32 [B, N, H, S_q, 1].
    Bias broadcasts to [B, 1, H, S_q, S_k] and the optional keep mask to
    [B, N, 1, 1, S_k]. Masked logits are -1e9.

    Select a Metal implementation with backend="simd" or backend="tensorops".
    The default selects TensorOps on GPUs with neural accelerators where supported.
    """
    if layout not in ("BNHSD", "BNSHD"):
        raise ValueError(f"layout must be BNHSD or BNSHD, got {layout!r}")
    if backend not in ("auto", "simd", "tensorops"):
        raise ValueError(f"backend must be auto, simd or tensorops, got {backend!r}")
    sequence_major = layout == "BNSHD"
    if q.ndim != 5 or k.ndim != 5 or k.shape != v.shape:
        raise ValueError("q, k and v must be rank five, and k and v must have the same shape")
    batch, rows = q.shape[:2]
    seq_axis, head_axis = (2, 3) if sequence_major else (3, 2)
    heads, sq, sk, width = q.shape[head_axis], q.shape[seq_axis], k.shape[seq_axis], q.shape[-1]
    if k.shape[:2] != (batch, rows) or k.shape[head_axis] != heads or k.shape[-1] != width:
        raise ValueError("q, k and v must have the same batch, pair rows, heads and head width")
    if not width or not sk:
        raise ValueError("head width and key length must be positive")

    has_mask = mask is not None
    bias = mx.broadcast_to(bias.astype(mx.float32), (batch, 1, heads, sq, sk))[:, 0]
    if mask is None:
        keep = mx.array([[[True]]])
    else:
        keep = mx.broadcast_to(mask != 0, (batch, rows, 1, 1, sk)).reshape(batch, rows, sk)
    logit_scale = mx.array(width**-0.5 if scale is None else scale, mx.float32)
    reason = None
    if q.dtype not in (mx.float32, mx.float16, mx.bfloat16) or width > 128 or q.size == 0:
        reason = "Metal attention requires nonempty float32, float16 or bfloat16 inputs with head width at most 128"
    elif max(q.size, k.size, bias.size) >= 2**32:
        reason = "attention tensor too large for Metal's 32-bit offsets"
    args = (q, k.astype(q.dtype), v.astype(q.dtype), bias, keep, logit_scale)
    if use_metal(False if backend != "auto" and fallback is None else fallback, reason):
        tensorops = _use_tensorops(q.dtype, backend)
        return _forward(sequence_major, has_mask, tensorops)(*args)
    return _reference(*args, sequence_major=sequence_major, has_mask=has_mask)
