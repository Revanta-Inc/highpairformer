"""Triangle attention with tiled online softmax and shared pair bias."""

from collections.abc import Callable
from functools import cache, partial
from typing import cast

import mlx.core as mx

from highpairformer.kernels.metal._attention import (
    AttentionTile,
    attention_bwd_groups,
    simd_attention_bwd_dkdv_tile,
    simd_attention_bwd_dq_tile,
    simd_attention_tile,
)
from highpairformer.kernels.metal._shaders import (
    ATTENTION,
    ATTENTION_BWD_DELTA,
    ATTENTION_BWD_DKDV,
    ATTENTION_BWD_DKDV_D32,
    ATTENTION_BWD_DKDV_D64,
    ATTENTION_BWD_DQ,
    ATTENTION_BWD_DQ_D32,
    ATTENTION_BWD_DQ_D64,
    ATTENTION_D32_16Q,
    ATTENTION_D32_16Q_HEADER,
    ATTENTION_D64_8Q,
)
from highpairformer.mlx import _metal, _tensorops
from highpairformer.mlx._metal import SIMD_HEADER, Unavailable, metal_kernel, use_metal, with_transforms

_MSL_DTYPE = {mx.float32: "float", mx.float16: "half", mx.bfloat16: "bfloat"}


@cache
def _attention_kernel(*, stats: bool = True) -> Callable:
    return metal_kernel(
        name="hpf_triangle_attention" if stats else "hpf_biased_attention",
        input_names=["q", "k", "v", "bias", "keep", "scale"],
        output_names=["out", "lse", "amax"] if stats else ["out"],
        header=("" if stats else "#define HPF_OUTPUT_ONLY 1\n") + SIMD_HEADER,
        source=ATTENTION,
    )


@cache
def _attention_d32_16q_kernel(*, stats: bool = True) -> Callable:
    return metal_kernel(
        name="hpf_triangle_attention_d32_16q" if stats else "hpf_biased_attention_d32_16q",
        input_names=["q", "k", "v", "bias", "keep", "scale"],
        output_names=["out", "lse", "amax"] if stats else ["out"],
        header=("" if stats else "#define HPF_OUTPUT_ONLY 1\n") + SIMD_HEADER + ATTENTION_D32_16Q_HEADER,
        source=ATTENTION_D32_16Q,
    )


@cache
def _attention_d64_8q_kernel(*, stats: bool = True) -> Callable:
    return metal_kernel(
        name="hpf_triangle_attention_d64_8q" if stats else "hpf_biased_attention_d64_8q",
        input_names=["q", "k", "v", "bias", "keep", "scale"],
        output_names=["out", "lse", "amax"] if stats else ["out"],
        header=("" if stats else "#define HPF_OUTPUT_ONLY 1\n") + SIMD_HEADER,
        source=ATTENTION_D64_8Q,
    )


@cache
def _attention_lse_kernel() -> Callable:
    return metal_kernel(
        name="hpf_attention_lse",
        input_names=["q", "k", "bias", "keep", "scale"],
        output_names=["lse"],
        header="#define HPF_LSE_ONLY 1\n" + SIMD_HEADER,
        source=ATTENTION,
    )


@cache
def _attention_bwd_delta_kernel() -> Callable:
    return metal_kernel(
        name="hpf_attention_bwd_delta",
        input_names=["out", "dout"],
        output_names=["delta"],
        header=SIMD_HEADER,
        source=ATTENTION_BWD_DELTA,
    )


@cache
def _attention_bwd_dq_kernel() -> Callable:
    return metal_kernel(
        name="hpf_attention_bwd_dq",
        input_names=["q", "k", "v", "bias", "lse", "delta", "dout", "keep", "any_mask", "scale"],
        output_names=["dq"],
        header=SIMD_HEADER,
        source=ATTENTION_BWD_DQ,
    )


@cache
def _attention_bwd_dq_d32_kernel() -> Callable:
    return metal_kernel(
        name="hpf_attention_bwd_dq_d32",
        input_names=["q", "k", "v", "bias", "lse", "delta", "dout", "keep", "any_mask", "scale"],
        output_names=["dq"],
        header=SIMD_HEADER,
        source=ATTENTION_BWD_DQ_D32,
    )


@cache
def _attention_bwd_dkdv_kernel() -> Callable:
    return metal_kernel(
        name="hpf_attention_bwd_dkdv",
        input_names=["q", "k", "v", "bias", "lse", "delta", "dout", "keep", "any_mask", "scale", "groups"],
        output_names=["dk", "dv", "db"],
        header=SIMD_HEADER,
        source=ATTENTION_BWD_DKDV,
    )


@cache
def _attention_bwd_dq_d64_kernel() -> Callable:
    return metal_kernel(
        name="hpf_attention_bwd_dq_d64",
        input_names=["q", "k", "v", "bias", "lse", "delta", "dout", "keep", "any_mask", "scale"],
        output_names=["dq"],
        header=SIMD_HEADER,
        source=ATTENTION_BWD_DQ_D64,
    )


@cache
def _attention_bwd_dkdv_d32_kernel() -> Callable:
    return metal_kernel(
        name="hpf_attention_bwd_dkdv_d32",
        input_names=["q", "k", "v", "bias", "lse", "delta", "dout", "keep", "any_mask", "scale", "groups"],
        output_names=["dk", "dv", "db"],
        header=SIMD_HEADER,
        source=ATTENTION_BWD_DKDV_D32,
    )


@cache
def _attention_bwd_dkdv_d64_kernel() -> Callable:
    return metal_kernel(
        name="hpf_attention_bwd_dkdv_d64",
        input_names=["q", "k", "v", "bias", "lse", "delta", "dout", "keep", "any_mask", "scale", "groups"],
        output_names=["dk", "dv", "db"],
        header=SIMD_HEADER,
        source=ATTENTION_BWD_DKDV_D64,
    )


def _simd_lse(
    q: mx.array,
    k: mx.array,
    bias: mx.array,
    keep: mx.array,
    scale: mx.array,
    *,
    sequence_major: bool,
    has_mask: bool,
) -> mx.array:
    batch, rows = q.shape[:2]
    sq, heads = (q.shape[2], q.shape[3]) if sequence_major else (q.shape[3], q.shape[2])
    tile = _attention_tile(q.shape[-1], q.dtype, sq, tensorops=False, stats=True)
    bq = tile.queries_per_threadgroup
    threads = tile.simdgroups_per_threadgroup * 32
    shape = (batch, rows, heads, sq, 1)
    return _attention_lse_kernel()(
        inputs=[q, k, bias, keep, scale],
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
        output_shapes=[shape],
        output_dtypes=[mx.float32],
    )[0]


def _simd_backward(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    keep: mx.array,
    scale: mx.array,
    out: mx.array,
    lse: mx.array,
    dout: mx.array,
    dlse: mx.array | None = None,
    *,
    sequence_major: bool,
    has_mask: bool,
    additive_mask: bool,
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    batch, rows = q.shape[:2]
    sq, heads = (q.shape[2], q.shape[3]) if sequence_major else (q.shape[3], q.shape[2])
    sk = k.shape[2] if sequence_major else k.shape[3]
    width = q.shape[-1]

    dout_t = dout.astype(q.dtype)
    total_rows = batch * rows * heads * sq
    d32 = width == 32
    if total_rows == 0:
        delta = mx.zeros((batch, rows, heads, sq), mx.float32)
    else:
        rows_per_tg = 16 if (d32 and not sequence_major) else 4
        delta = _attention_bwd_delta_kernel()(
            inputs=[out, dout_t],
            template=[("T", q.dtype), ("SequenceMajor", sequence_major), ("D32", d32)],
            grid=(128 * ((total_rows + rows_per_tg - 1) // rows_per_tg), 1, 1),
            threadgroup=(128, 1, 1),
            output_shapes=[(batch, rows, heads, sq)],
            output_dtypes=[mx.float32],
        )[0]
    if dlse is not None:
        delta = delta - dlse.astype(mx.float32)[..., 0]
    lse32 = lse.astype(mx.float32)
    any_mask = mx.any(keep, axis=-1) if has_mask else mx.array([[True]])

    if d32:
        dq_full_tiles = sq % 64 == 0 and sk % 32 == 0
        dq = _attention_bwd_dq_d32_kernel()(
            inputs=[q, k, v, bias, lse32, delta, dout_t, keep, any_mask, scale],
            template=[
                ("T", q.dtype),
                ("SequenceMajor", sequence_major),
                ("HasMask", has_mask),
                ("AdditiveMask", additive_mask),
                ("FullTiles", dq_full_tiles),
            ],
            grid=(128 * ((sq + 63) // 64), batch * rows, heads),
            threadgroup=(128, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )[0]

        groups = attention_bwd_groups(batch, rows, heads, sq, sk)
        dkdv_bq = 32 if q.dtype == mx.float16 else 16
        dkdv_full_tiles = sq % dkdv_bq == 0 and sk % 64 == 0
        dk, dv, db_partial = _attention_bwd_dkdv_d32_kernel()(
            inputs=[q, k, v, bias, lse32, delta, dout_t, keep, any_mask, scale, mx.array(groups, mx.uint32)],
            template=[
                ("T", q.dtype),
                ("BQ", dkdv_bq),
                ("SequenceMajor", sequence_major),
                ("HasMask", has_mask),
                ("AdditiveMask", additive_mask),
                ("FullTiles", dkdv_full_tiles),
            ],
            grid=(128 * ((sk + 63) // 64), batch * groups, heads),
            threadgroup=(128, 1, 1),
            output_shapes=[k.shape, v.shape, (batch, groups, heads, sq, sk)],
            output_dtypes=[k.dtype, v.dtype, mx.float32],
        )
    elif width == 64:
        dq_full_tiles = sq % 32 == 0 and sk % 16 == 0
        dq = _attention_bwd_dq_d64_kernel()(
            inputs=[q, k, v, bias, lse32, delta, dout_t, keep, any_mask, scale],
            template=[
                ("T", q.dtype),
                ("SequenceMajor", sequence_major),
                ("HasMask", has_mask),
                ("AdditiveMask", additive_mask),
                ("FullTiles", dq_full_tiles),
            ],
            grid=(128 * ((sq + 31) // 32), batch * rows, heads),
            threadgroup=(128, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )[0]

        groups = attention_bwd_groups(batch, rows, heads, sq, sk)
        dkdv_full_tiles = sq % 16 == 0 and sk % 32 == 0
        dk, dv, db_partial = _attention_bwd_dkdv_d64_kernel()(
            inputs=[q, k, v, bias, lse32, delta, dout_t, keep, any_mask, scale, mx.array(groups, mx.uint32)],
            template=[
                ("T", q.dtype),
                ("SequenceMajor", sequence_major),
                ("HasMask", has_mask),
                ("AdditiveMask", additive_mask),
                ("FullTiles", dkdv_full_tiles),
            ],
            grid=(128 * ((sk + 31) // 32), batch * groups, heads),
            threadgroup=(128, 1, 1),
            output_shapes=[k.shape, v.shape, (batch, groups, heads, sq, sk)],
            output_dtypes=[k.dtype, v.dtype, mx.float32],
        )
    else:
        dq_tile = simd_attention_bwd_dq_tile(width)
        dq_bq = dq_tile.queries_per_tile
        dq_threads = dq_tile.simdgroups_per_threadgroup * 32
        dq = _attention_bwd_dq_kernel()(
            inputs=[q, k, v, bias, lse32, delta, dout_t, keep, any_mask, scale],
            template=[
                ("T", q.dtype),
                ("DP", dq_tile.padded_head_width),
                ("BQ", dq_bq),
                ("BK", dq_tile.keys_per_tile),
                ("SequenceMajor", sequence_major),
                ("HasMask", has_mask),
                ("AdditiveMask", additive_mask),
                ("RegisterQ", dq_tile.register_tile),
            ],
            grid=(dq_threads * ((sq + dq_bq - 1) // dq_bq), batch * rows, heads),
            threadgroup=(dq_threads, 1, 1),
            output_shapes=[q.shape],
            output_dtypes=[q.dtype],
        )[0]

        dkdv_tile = simd_attention_bwd_dkdv_tile(width, _MSL_DTYPE[q.dtype])
        dkdv_bk = dkdv_tile.keys_per_tile
        dkdv_threads = dkdv_tile.simdgroups_per_threadgroup * 32
        groups = attention_bwd_groups(batch, rows, heads, sq, sk)
        dk, dv, db_partial = _attention_bwd_dkdv_kernel()(
            inputs=[q, k, v, bias, lse32, delta, dout_t, keep, any_mask, scale, mx.array(groups, mx.uint32)],
            template=[
                ("T", q.dtype),
                ("DP", dkdv_tile.padded_head_width),
                ("BQ", dkdv_tile.queries_per_tile),
                ("BK", dkdv_bk),
                ("SequenceMajor", sequence_major),
                ("HasMask", has_mask),
                ("AdditiveMask", additive_mask),
                ("RegisterKV", dkdv_tile.register_tile),
            ],
            grid=(dkdv_threads * ((sk + dkdv_bk - 1) // dkdv_bk), batch * groups, heads),
            threadgroup=(dkdv_threads, 1, 1),
            output_shapes=[k.shape, v.shape, (batch, groups, heads, sq, sk)],
            output_dtypes=[k.dtype, v.dtype, mx.float32],
        )
    db = db_partial.sum(axis=1)
    return dq, dk, dv, db


def _attention_tile(width: int, dtype: mx.Dtype, sq: int, *, tensorops: bool, stats: bool = True) -> AttentionTile:
    if tensorops:
        dp = (width + 15) // 16 * 16
        nax = mx.metal.is_nax_available()
        return AttentionTile(32 if nax and dp <= 32 else 16, 32, dp, 4 if nax and dp <= 64 else 2)
    return simd_attention_tile(
        width,
        _MSL_DTYPE[dtype],
        sq,
        stats=stats,
        register_q=width == 32 and _metal.gpu_capabilities().static_registers,
    )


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
    tile: AttentionTile | None = None,
) -> list[mx.array]:
    batch, rows = q.shape[:2]
    sq, heads = (q.shape[2], q.shape[3]) if sequence_major else (q.shape[3], q.shape[2])
    sk = k.shape[2] if sequence_major else k.shape[3]
    if tile is None and q.shape[-1] == 32:
        caps = _metal.gpu_capabilities()
        widen_bf16 = q.dtype == mx.bfloat16 and not caps.dynamic_caching
        nsg = 8 if (q.dtype != mx.float16 and sq >= 128 and sq % 128 == 0) else 4
        bq = nsg * 16
        threads = nsg * 32
        full_tiles = sq % bq == 0 and sk % 16 == 0
        shape = (batch, rows, heads, sq, 1)
        return _attention_d32_16q_kernel(stats=stats)(
            inputs=[q, k, v, bias, keep, scale],
            template=[
                ("T", q.dtype),
                ("SequenceMajor", sequence_major),
                ("HasMask", has_mask),
                ("WidenBF16", widen_bf16),
                ("FullTiles", full_tiles),
                ("NSG", nsg),
            ],
            grid=(threads * ((sq + bq - 1) // bq), batch * rows, heads),
            threadgroup=(threads, 1, 1),
            output_shapes=[q.shape, shape, shape] if stats else [q.shape],
            output_dtypes=[q.dtype, mx.float32, mx.float32] if stats else [q.dtype],
        )
    if tile is None and q.shape[-1] in (48, 64):
        caps = _metal.gpu_capabilities()
        widen_bf16 = q.dtype == mx.bfloat16 and not caps.dynamic_caching
        full_tiles = sq % 32 == 0 and sk % 16 == 0
        shape = (batch, rows, heads, sq, 1)
        return _attention_d64_8q_kernel(stats=stats)(
            inputs=[q, k, v, bias, keep, scale],
            template=[
                ("T", q.dtype),
                ("D", q.shape[-1]),
                ("SequenceMajor", sequence_major),
                ("HasMask", has_mask),
                ("WidenBF16", widen_bf16),
                ("FullTiles", full_tiles),
            ],
            grid=(128 * ((sq + 31) // 32), batch * rows, heads),
            threadgroup=(128, 1, 1),
            output_shapes=[q.shape, shape, shape] if stats else [q.shape],
            output_dtypes=[q.dtype, mx.float32, mx.float32] if stats else [q.dtype],
        )
    if tile is None:
        tile = _attention_tile(q.shape[-1], q.dtype, sq, tensorops=False, stats=stats)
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
    tile = _attention_tile(q.shape[-1], q.dtype, sq, tensorops=True)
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
    dispatch = _tensorops_forward if tensorops else _simd_forward

    def metal(
        q: mx.array, k: mx.array, v: mx.array, bias: mx.array, keep: mx.array, scale: mx.array
    ) -> tuple[mx.array, mx.array, mx.array]:
        out, lse, amax = dispatch(q, k, v, bias, keep, scale, sequence_major=sequence_major, has_mask=has_mask)
        return out, lse, amax

    def vjp(
        primals: tuple[mx.array, ...],
        cotangents: tuple[mx.array, ...],
        output: tuple[mx.array, mx.array, mx.array],
    ) -> tuple[mx.array, ...]:
        q, k, v, bias, keep, scale = primals
        dout, dlse, _ = cotangents
        out, lse, _ = output
        dq, dk, dv, db = _simd_backward(
            q,
            k,
            v,
            bias,
            keep,
            scale,
            out,
            lse,
            dout,
            dlse,
            sequence_major=sequence_major,
            has_mask=has_mask,
            additive_mask=True,
        )
        return dq, dk, dv, db, mx.zeros_like(keep), mx.zeros_like(scale)

    return with_transforms(
        metal, partial(_reference, sequence_major=sequence_major, has_mask=has_mask), outputs=3, vjp_fn=vjp
    )


def _use_tensorops(dtype: mx.Dtype, backend: str, width: int) -> bool:
    supported = dtype in (mx.float16, mx.bfloat16) and _tensorops.supported_os()
    if backend == "tensorops" and not supported:
        raise Unavailable("TensorOps triangle attention requires FP16 or BF16 inputs and macOS 26.3 or later")
    return backend == "tensorops" or (backend == "auto" and supported and mx.metal.is_nax_available() and width > 32)


@cache
def _forward_output_only(sequence_major: bool, has_mask: bool) -> Callable:
    def metal(
        q: mx.array, k: mx.array, v: mx.array, bias: mx.array, keep: mx.array, scale: mx.array
    ) -> mx.array:
        return _simd_forward(q, k, v, bias, keep, scale, sequence_major=sequence_major, has_mask=has_mask, stats=False)[
            0
        ]

    def ref(
        q: mx.array, k: mx.array, v: mx.array, bias: mx.array, keep: mx.array, scale: mx.array
    ) -> mx.array:
        return _reference(q, k, v, bias, keep, scale, sequence_major=sequence_major, has_mask=has_mask)[0]

    def vjp(primals: tuple[mx.array, ...], cotangent: mx.array, output: mx.array) -> tuple[mx.array, ...]:
        q, k, v, bias, keep, scale = primals
        lse = _simd_lse(q, k, bias, keep, scale, sequence_major=sequence_major, has_mask=has_mask)
        dq, dk, dv, db = _simd_backward(
            q,
            k,
            v,
            bias,
            keep,
            scale,
            output,
            lse,
            cotangent,
            None,
            sequence_major=sequence_major,
            has_mask=has_mask,
            additive_mask=True,
        )
        return dq, dk, dv, db, mx.zeros_like(keep), mx.zeros_like(scale)

    return with_transforms(metal, ref, vjp_fn=vjp)


def _triangle_attention_impl(
    q: mx.array,
    k: mx.array,
    v: mx.array,
    bias: mx.array,
    mask: mx.array | None,
    scale: float | None,
    *,
    layout: str,
    fallback: bool | None,
    backend: str,
    stats: bool,
) -> tuple[mx.array, mx.array, mx.array] | mx.array:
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
    keep = (
        mx.array([[[True]]])
        if mask is None
        else mx.broadcast_to(mask != 0, (batch, rows, 1, 1, sk)).reshape(batch, rows, sk)
    )
    logit_scale = mx.array(width**-0.5 if scale is None else scale, mx.float32)
    reason = None
    if q.dtype not in (mx.float32, mx.float16, mx.bfloat16) or width > 128 or q.size == 0:
        reason = "Metal attention requires nonempty float32, float16 or bfloat16 inputs with head width at most 128"
    elif batch * rows >= 2**31 or sq >= 2**29:
        reason = "attention grid dimensions exceed Metal limits"
    args = (q, k.astype(q.dtype), v.astype(q.dtype), bias, keep, logit_scale)
    if use_metal(False if backend != "auto" and fallback is None else fallback, reason):
        tensorops = _use_tensorops(q.dtype, backend, width)
        if not stats and not tensorops:
            return _forward_output_only(sequence_major, has_mask)(*args)
        result = _forward(sequence_major, has_mask, tensorops)(*args)
        return result if stats else result[0]
    result = _reference(*args, sequence_major=sequence_major, has_mask=has_mask)
    return result if stats else result[0]


def _triangle_attention_output_only(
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
) -> mx.array:
    """Output-only triangle attention avoiding float32 ``lse``/``amax`` allocations."""
    return cast(
        mx.array,
        _triangle_attention_impl(
            q, k, v, bias, mask, scale, layout=layout, fallback=fallback, backend=backend, stats=False
        ),
    )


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
    The default selects TensorOps for wider heads (width > 32) on GPUs with neural accelerators where supported.
    """
    return cast(
        tuple[mx.array, mx.array, mx.array],
        _triangle_attention_impl(
            q, k, v, bias, mask, scale, layout=layout, fallback=fallback, backend=backend, stats=True
        ),
    )
