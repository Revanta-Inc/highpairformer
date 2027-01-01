"""In-process Metal shader compilation and dispatch for PyTorch MPS.

Reuses the exact MSL kernel bodies from :mod:`highpairformer.kernels.metal._shaders`
via :func:`torch.mps.compile_shader` — no Xcode installation, no C++ build step,
and zero duplicated Metal math.
"""

from __future__ import annotations

from functools import cache
from typing import Any

import torch

from highpairformer.kernels.metal._attention import (
    attention_bwd_groups,
    simd_attention_bwd_dkdv_tile,
    simd_attention_bwd_dq_tile,
    simd_attention_tile,
)
from highpairformer.kernels.metal._device import apple_gpu_capabilities
from highpairformer.kernels.metal._shaders import (
    ATTENTION,
    ATTENTION_BWD_DELTA,
    ATTENTION_BWD_DKDV,
    ATTENTION_BWD_DKDV_D32,
    ATTENTION_BWD_DKDV_D64,
    ATTENTION_BWD_DQ,
    ATTENTION_BWD_DQ_D32,
    ATTENTION_BWD_DQ_D64,
    GEMM_RESIDUAL_FP16,
    LN_BWD,
    LN_CHFIRST_BWD,
    LN_CHFIRST_HALF,
    LN_HALF,
    SWIGLU_GATE_BWD,
    SWIGLU_UP_GATE_FP16,
    TRIMUL_BMM_FP16_TO_FP32,
    TRIMUL_IN_GATE_BWD_FROM_AB,
    TRIMUL_IN_PACK_FP16,
    TRIMUL_OUT_GATE_BWD_FROM_OUT,
    TRIMUL_OUT_GATE_FP16,
)

_DTYPE_TO_MSL: dict[torch.dtype, str] = {
    torch.float32: "float",
    torch.float16: "half",
    torch.bfloat16: "bfloat",
}

_ATTR_TID = "uint thread_index_in_threadgroup [[thread_index_in_threadgroup]]"
_ATTR_SIMD = "uint simdgroup_index_in_threadgroup [[simdgroup_index_in_threadgroup]]"
_ATTR_LANE = "uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]"
_ATTR_TGID = "uint3 threadgroup_position_in_grid [[threadgroup_position_in_grid]]"
_ATTR_NTG = "uint3 threadgroups_per_grid [[threadgroups_per_grid]]"
_ATTR_TPOS = "uint3 thread_position_in_grid [[thread_position_in_grid]]"
_ATTR_LTID = "uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]]"

_ATTN_ATTRS = (_ATTR_LANE, _ATTR_SIMD, _ATTR_TID, _ATTR_TGID)
_GEMM_ATTRS = (_ATTR_TID, _ATTR_SIMD, _ATTR_TGID)
_GEMM_LANE_ATTRS = (_ATTR_TID, _ATTR_SIMD, _ATTR_LANE, _ATTR_TGID)

_ATTN_5D_DIMS = (
    "constant uint& B",
    "constant uint& N",
    "constant uint& Q2",
    "constant uint& Q3",
    "constant uint& K2",
    "constant uint& K3",
    "constant uint& W",
)
_ATTN_SHAPES = ("const uint q_shape[5] = {B, N, Q2, Q3, W};", "const uint k_shape[5] = {B, N, K2, K3, W};")
_ATTN_BWD_COMMON_IN = (
    "device const T* q",
    "device const T* k",
    "device const T* v",
    "device const float* bias",
    "device const float* lse",
    "device const float* delta",
    "device const T* dout",
    "device const bool* keep",
    "device const bool* any_mask",
    "constant float& scale",
)
_ATTN_BWD_DQ_BUFS = (*_ATTN_BWD_COMMON_IN, "device T* dq", *_ATTN_5D_DIMS)
_ATTN_BWD_DKDV_BUFS = (
    *_ATTN_BWD_COMMON_IN,
    "constant uint& groups",
    "device T* dk",
    "device T* dv",
    "device float* db",
    *_ATTN_5D_DIMS,
)


def available() -> bool:
    """Return True when PyTorch MPS and ``torch.mps.compile_shader`` are available."""
    return bool(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"))


def _msl_bool(flag: bool) -> str:
    return "true" if flag else "false"


@cache
def _compile_msl(
    name: str,
    body: str,
    bufs: tuple[str, ...],
    attrs: tuple[str, ...],
    decls: tuple[str, ...],
    *,
    simd: bool = False,
    header: str = "",
    preamble: str = "",
) -> Any:
    inc = "#include <metal_simdgroup_matrix>\n" if simd else ""
    params = ",\n".join(
        [*(f"    {b} [[buffer({i})]]" for i, b in enumerate(bufs)), *(f"    {a}" for a in attrs)]
    )
    body_decls = "\n".join(f"    {d}" for d in decls)
    src = (
        f"\n{header}#include <metal_stdlib>\n{inc}using namespace metal;\n{preamble}\n"
        f"kernel void {name}(\n{params}\n) {{\n{body_decls}\n{body}\n}}\n"
    )
    return getattr(torch.mps.compile_shader(src), name)


def _attn_bwd_decls(
    sequence_major: bool, has_mask: bool, additive_mask: bool, *extra: str
) -> tuple[str, ...]:
    return (
        f"constexpr bool SequenceMajor = {_msl_bool(sequence_major)};",
        f"constexpr bool HasMask = {_msl_bool(has_mask)};",
        f"constexpr bool AdditiveMask = {_msl_bool(additive_mask)};",
        *extra,
        *_ATTN_SHAPES,
    )


def _compile_attention(
    dtype_name: str,
    dp: int,
    bq: int,
    bk: int,
    sequence_major: bool,
    has_mask: bool,
    stats: bool,
    register_q: bool,
) -> Any:
    bufs = (
        "device const T* q",
        "device const T* k",
        "device const T* v",
        "device const float* bias",
        "device const bool* keep",
        "constant float& scale",
        "device T* out",
        *(("device float* lse", "device float* amax") if stats else ()),
        *_ATTN_5D_DIMS,
    )
    decls = (
        f"constexpr uint DP = {dp};",
        f"constexpr uint BQ = {bq};",
        f"constexpr uint BK = {bk};",
        f"constexpr bool SequenceMajor = {_msl_bool(sequence_major)};",
        f"constexpr bool HasMask = {_msl_bool(has_mask)};",
        f"constexpr bool RegisterQ = {_msl_bool(register_q)};",
        *_ATTN_SHAPES,
    )
    return _compile_msl(
        "hpf_attention",
        ATTENTION,
        bufs,
        _ATTN_ATTRS,
        decls,
        simd=True,
        header="#define HPF_OUTPUT_ONLY 1\n" if not stats else "",
        preamble=f"\nusing T = {dtype_name};\n",
    )


def _compile_attn_bwd(
    name: str,
    body: str,
    bufs: tuple[str, ...],
    dtype_name: str,
    sequence_major: bool,
    has_mask: bool,
    additive_mask: bool,
    *,
    prefix_decls: tuple[str, ...] = (),
    suffix_decl: str,
) -> Any:
    decls = (*prefix_decls, *_attn_bwd_decls(sequence_major, has_mask, additive_mask, suffix_decl))
    return _compile_msl(name, body, bufs, _ATTN_ATTRS, decls, simd=True, preamble=f"\nusing T = {dtype_name};\n")


def _compile_attention_bwd_dq(
    dtype_name: str,
    dp: int,
    bq: int,
    bk: int,
    sequence_major: bool,
    has_mask: bool,
    additive_mask: bool,
    register_q: bool,
) -> Any:
    return _compile_attn_bwd(
        "hpf_attention_bwd_dq",
        ATTENTION_BWD_DQ,
        _ATTN_BWD_DQ_BUFS,
        dtype_name,
        sequence_major,
        has_mask,
        additive_mask,
        prefix_decls=(f"constexpr uint DP = {dp};", f"constexpr uint BQ = {bq};", f"constexpr uint BK = {bk};"),
        suffix_decl=f"constexpr bool RegisterQ = {_msl_bool(register_q)};",
    )


def _compile_attention_bwd_dkdv(
    dtype_name: str,
    dp: int,
    bq: int,
    bk: int,
    sequence_major: bool,
    has_mask: bool,
    additive_mask: bool,
    register_kv: bool,
) -> Any:
    return _compile_attn_bwd(
        "hpf_attention_bwd_dkdv",
        ATTENTION_BWD_DKDV,
        _ATTN_BWD_DKDV_BUFS,
        dtype_name,
        sequence_major,
        has_mask,
        additive_mask,
        prefix_decls=(f"constexpr uint DP = {dp};", f"constexpr uint BQ = {bq};", f"constexpr uint BK = {bk};"),
        suffix_decl=f"constexpr bool RegisterKV = {_msl_bool(register_kv)};",
    )


def _compile_attention_bwd_delta(dtype_name: str, sequence_major: bool, d32: bool) -> Any:
    bufs = ("device const T* out", "device const T* dout", "device float* delta", *_ATTN_5D_DIMS[:4], _ATTN_5D_DIMS[-1])
    decls = (
        f"constexpr bool SequenceMajor = {_msl_bool(sequence_major)};",
        f"constexpr bool D32 = {_msl_bool(d32)};",
        "const uint out_shape[5] = {B, N, Q2, Q3, W};",
    )
    return _compile_msl(
        "hpf_attention_bwd_delta",
        ATTENTION_BWD_DELTA,
        bufs,
        (_ATTR_SIMD, _ATTR_LANE, _ATTR_TGID),
        decls,
        preamble=f"\nusing T = {dtype_name};\n",
    )


def _compile_attention_bwd_dq_d32(
    dtype_name: str, sequence_major: bool, has_mask: bool, additive_mask: bool, full_tiles: bool
) -> Any:
    return _compile_attn_bwd(
        "hpf_attention_bwd_dq_d32",
        ATTENTION_BWD_DQ_D32,
        _ATTN_BWD_DQ_BUFS,
        dtype_name,
        sequence_major,
        has_mask,
        additive_mask,
        suffix_decl=f"constexpr bool FullTiles = {_msl_bool(full_tiles)};",
    )


def _compile_attention_bwd_dq_d64(
    dtype_name: str, sequence_major: bool, has_mask: bool, additive_mask: bool, full_tiles: bool
) -> Any:
    return _compile_attn_bwd(
        "hpf_attention_bwd_dq_d64",
        ATTENTION_BWD_DQ_D64,
        _ATTN_BWD_DQ_BUFS,
        dtype_name,
        sequence_major,
        has_mask,
        additive_mask,
        suffix_decl=f"constexpr bool FullTiles = {_msl_bool(full_tiles)};",
    )


def _compile_attention_bwd_dkdv_d32(
    dtype_name: str, bq: int, sequence_major: bool, has_mask: bool, additive_mask: bool, full_tiles: bool
) -> Any:
    return _compile_attn_bwd(
        "hpf_attention_bwd_dkdv_d32",
        ATTENTION_BWD_DKDV_D32,
        _ATTN_BWD_DKDV_BUFS,
        dtype_name,
        sequence_major,
        has_mask,
        additive_mask,
        prefix_decls=(f"constexpr uint BQ = {bq};",),
        suffix_decl=f"constexpr bool FullTiles = {_msl_bool(full_tiles)};",
    )


def _compile_attention_bwd_dkdv_d64(
    dtype_name: str, sequence_major: bool, has_mask: bool, additive_mask: bool, full_tiles: bool
) -> Any:
    return _compile_attn_bwd(
        "hpf_attention_bwd_dkdv_d64",
        ATTENTION_BWD_DKDV_D64,
        _ATTN_BWD_DKDV_BUFS,
        dtype_name,
        sequence_major,
        has_mask,
        additive_mask,
        suffix_decl=f"constexpr bool FullTiles = {_msl_bool(full_tiles)};",
    )


def _compile_ln_half(in_dtype_name: str, c: int, has_update: bool, *, stats: bool = False) -> Any:
    bufs = (
        f"device const {in_dtype_name}* x",
        f"device const {in_dtype_name}* update",
        "device const float* nw",
        "device const float* nb",
        "device half* out",
        *(("device float* mean_out", "device float* rstd_out") if stats else ()),
        "constant uint& M_dim",
        "constant float& eps_val",
    )
    decls = (
        f"constexpr uint C = {c};",
        f"constexpr bool HasUpdate = {_msl_bool(has_update)};",
        "using O = half;",
        "const uint x_shape[2] = {M_dim, C};",
        "const float eps[1] = {eps_val};",
    )
    return _compile_msl(
        "hpf_ln_half",
        LN_HALF,
        bufs,
        (_ATTR_SIMD, _ATTR_LANE, _ATTR_TGID),
        decls,
        preamble="#define HPF_LN_STATS 1\n" if stats else "",
    )


def _compile_ln_bwd(stream_dtype_name: str, c: int, has_update: bool, has_residual: bool) -> Any:
    bufs = (
        f"device const {stream_dtype_name}* x",
        f"device const {stream_dtype_name}* update",
        "device const float* mean",
        "device const float* rstd",
        "device const float* nw",
        "device const half* dxn",
        f"device const {stream_dtype_name}* dout",
        f"device {stream_dtype_name}* dx",
        "device float* dnw_partial",
        "device float* dnb_partial",
        "constant uint& M_dim",
    )
    decls = (
        f"constexpr uint C = {c};",
        f"constexpr bool HasUpdate = {_msl_bool(has_update)};",
        f"constexpr bool HasResidual = {_msl_bool(has_residual)};",
        f"using T = {stream_dtype_name};",
        "const uint x_shape[2] = {M_dim, C};",
    )
    return _compile_msl("hpf_ln_bwd", LN_BWD, bufs, (_ATTR_SIMD, _ATTR_LANE, _ATTR_TGID, _ATTR_NTG), decls)


def _compile_swiglu_gate_bwd(vec4: bool) -> Any:
    bufs = (
        "device const half* ab",
        "device const half* dg",
        "device half* dab",
        "device half* g_out",
        "constant uint& M_dim",
        "constant uint& H_dim",
    )
    decls = (f"constexpr bool Vec4 = {_msl_bool(vec4)};", "using T = half;", "const uint dg_shape[2] = {M_dim, H_dim};")
    return _compile_msl(
        "hpf_swiglu_gate_bwd", SWIGLU_GATE_BWD, bufs, (_ATTR_TPOS,), decls, preamble="#define HPF_SAVE_G 1\n"
    )


def _compile_ln_chfirst_half(c: int, *, stats: bool = False) -> Any:
    bufs = (
        "device const float* x",
        "device const float* nw",
        "device const float* nb",
        "device half* out",
        *(("device float* mean_out", "device float* rstd_out") if stats else ()),
        "constant uint& M_dim",
        "constant float& eps_val",
    )
    decls = (
        f"constexpr uint C = {c};",
        "using T = half;",
        "const uint x_shape[2] = {C, M_dim};",
        "const float eps[1] = {eps_val};",
    )
    return _compile_msl(
        "hpf_ln_chfirst_half",
        LN_CHFIRST_HALF,
        bufs,
        (_ATTR_TGID, _ATTR_LTID),
        decls,
        preamble="#define HPF_LN_STATS 1\n" if stats else "",
    )


def _compile_ln_chfirst_bwd(c: int) -> Any:
    bufs = (
        "device const float* x",
        "device const float* mean",
        "device const float* rstd",
        "device const float* nw",
        "device const half* dmn",
        "device half* dx",
        "device float* dnw_partial",
        "device float* dnb_partial",
        "constant uint& M_dim",
    )
    decls = (
        f"constexpr uint C = {c};",
        "using InT = float;",
        "using T = half;",
        "using OutT = half;",
        "const uint x_shape[2] = {C, M_dim};",
    )
    return _compile_msl(
        "hpf_ln_chfirst_bwd", LN_CHFIRST_BWD, bufs, (_ATTR_TID, _ATTR_SIMD, _ATTR_LANE, _ATTR_TGID, _ATTR_NTG), decls
    )


def _compile_trimul_out_gate_bwd_from_out() -> Any:
    bufs = (
        "device const half* out_no_res",
        "device const half* g_out",
        "device const half* dout",
        "device half* dp_out",
        "device half* dg_out",
        "constant uint& M_dim",
        "constant uint& C_dim",
    )
    return _compile_msl(
        "hpf_trimul_out_gate_bwd_from_out",
        TRIMUL_OUT_GATE_BWD_FROM_OUT,
        bufs,
        (_ATTR_TPOS,),
        ("using T = half;", "const uint dout_shape[2] = {M_dim, C_dim};"),
    )


def _compile_trimul_in_gate_bwd_from_ab(has_mask: bool) -> Any:
    bufs = (
        "device const half* da",
        "device const half* db",
        "device const half* packed",
        "device const half* g_in",
        "device const half* mask",
        "device half* dpg_in",
        "constant uint& M_dim",
        "constant uint& C2_dim",
    )
    decls = (
        f"constexpr bool HasMask = {_msl_bool(has_mask)};",
        "using T = half;",
        "const uint g_in_shape[2] = {M_dim, C2_dim};",
    )
    return _compile_msl(
        "hpf_trimul_in_gate_bwd_from_ab", TRIMUL_IN_GATE_BWD_FROM_AB, bufs, (_ATTR_TID, _ATTR_TGID), decls
    )


def _compile_trimul_in_pack(k_dim: int, has_mask: bool) -> Any:
    bufs = (
        "device const half* X",
        "device const half* Wp",
        "device const half* Wg",
        "device const half* mask",
        "device half* packed",
        "constant uint& M_dim",
    )
    decls = (
        f"constexpr uint K_DIM = {k_dim};",
        f"constexpr bool HasMask = {_msl_bool(has_mask)};",
        "constexpr bool NativeTile = true;",
        "using T = half;",
        "const uint X_shape[2] = {M_dim, K_DIM};",
    )
    return _compile_msl("hpf_trimul_in_pack", TRIMUL_IN_PACK_FP16, bufs, _GEMM_ATTRS, decls, simd=True)


def _compile_trimul_bmm(outgoing: bool) -> Any:
    bufs = ("device const half* packed", "device float* out", "constant uint& C2_dim", "constant uint& N_dim")
    decls = (
        f"constexpr bool Outgoing = {_msl_bool(outgoing)};",
        "using T = half;",
        "using OutT = float;",
        "const uint packed_shape[3] = {C2_dim, N_dim, N_dim};",
    )
    return _compile_msl("hpf_trimul_bmm", TRIMUL_BMM_FP16_TO_FP32, bufs, _GEMM_ATTRS, decls, simd=True)


def _compile_trimul_out_gate(k_dim: int, has_residual: bool) -> Any:
    bufs = (
        "device const half* Mn",
        "device const half* Xn",
        "device const half* Wp",
        "device const half* Wg",
        "device const half* X_res",
        "device half* out",
        "constant uint& M_dim",
    )
    decls = (
        f"constexpr uint K_DIM = {k_dim};",
        f"constexpr bool HasResidual = {_msl_bool(has_residual)};",
        "using T = half;",
        "const uint Mn_shape[2] = {M_dim, K_DIM};",
    )
    return _compile_msl("hpf_trimul_out_gate", TRIMUL_OUT_GATE_FP16, bufs, _GEMM_LANE_ATTRS, decls, simd=True)


def _compile_swiglu_up_gate(k_dim: int, h_dim: int) -> Any:
    bufs = ("device const half* X", "device const half* W12", "device half* G", "constant uint& M_dim")
    decls = (
        f"constexpr uint K_DIM = {k_dim};",
        f"constexpr uint H_DIM = {h_dim};",
        "constexpr bool NativeTile = true;",
        "using T = half;",
        "const uint X_shape[2] = {M_dim, K_DIM};",
    )
    return _compile_msl("hpf_swiglu_up_gate", SWIGLU_UP_GATE_FP16, bufs, _GEMM_ATTRS, decls, simd=True)


def _compile_gemm_residual(k_dim: int, n_dim: int, has_residual: bool, has_update: bool) -> Any:
    bufs = (
        "device const half* G",
        "device const half* W",
        "device const half* X_res",
        "device const half* U_res",
        "device half* Out",
        "constant uint& M_dim",
    )
    decls = (
        f"constexpr uint K_DIM = {k_dim};",
        f"constexpr uint N_DIM = {n_dim};",
        f"constexpr bool HasResidual = {_msl_bool(has_residual)};",
        f"constexpr bool HasUpdate = {_msl_bool(has_update)};",
        "const uint G_shape[2] = {M_dim, K_DIM};",
    )
    return _compile_msl("hpf_gemm_residual", GEMM_RESIDUAL_FP16, bufs, _GEMM_LANE_ATTRS, decls, simd=True)


def mps_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    keep: torch.Tensor,
    scale: float,
    *,
    sequence_major: bool,
    has_mask: bool,
    stats: bool,
) -> tuple[torch.Tensor, ...]:
    """Run tiled SIMD-group Metal attention on MPS."""
    q = q.contiguous()
    k = k.to(dtype=q.dtype).contiguous()
    v = v.to(dtype=q.dtype).contiguous()
    bias = bias.to(dtype=torch.float32).contiguous()
    keep = keep.to(dtype=torch.bool).contiguous()

    batch, rows, q2, q3, width = q.shape
    _, _, k2, k3, _ = k.shape
    sq, heads = (q2, q3) if sequence_major else (q3, q2)
    dtype_name = _DTYPE_TO_MSL[q.dtype]
    get_name = getattr(torch.backends.mps, "get_name", None)
    register_q = width == 32 and apple_gpu_capabilities(get_name() if get_name is not None else None).static_registers
    tile = simd_attention_tile(width, dtype_name, sq, stats=stats, register_q=register_q)
    bq, bk, dp = tile.queries_per_threadgroup, tile.keys_per_tile, tile.padded_head_width
    threads = tile.simdgroups_per_threadgroup * 32
    grid = (threads * ((sq + bq - 1) // bq), batch * rows, heads)
    group = (threads, 1, 1)

    out = torch.empty_like(q)
    kernel = _compile_attention(dtype_name, dp, bq, bk, sequence_major, has_mask, stats, tile.register_q)
    extra = (
        (
            torch.empty((batch, rows, heads, sq, 1), device=q.device, dtype=torch.float32),
            torch.empty((batch, rows, heads, sq, 1), device=q.device, dtype=torch.float32),
        )
        if stats
        else ()
    )
    kernel(
        q, k, v, bias, keep, float(scale), out, *extra,
        batch, rows, q2, q3, k2, k3, width,
        threads=grid, group_size=group,
    )
    return (out, *extra)


def mps_attention_backward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    keep: torch.Tensor | None,
    scale: float,
    out: torch.Tensor,
    lse: torch.Tensor,
    dout: torch.Tensor | None,
    dlse: torch.Tensor | None,
    *,
    sequence_major: bool,
    has_mask: bool,
    additive_mask: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run fused Metal attention backward (``dQ``, ``dK``, ``dV``, ``dBias``) on MPS."""
    q = q.contiguous()
    k = k.to(dtype=q.dtype).contiguous()
    v = v.to(dtype=q.dtype).contiguous()
    bias_f = bias.to(dtype=torch.float32).contiguous()
    out = out.to(dtype=q.dtype).contiguous()
    lse_f = lse.to(dtype=torch.float32).contiguous()
    dout_t = torch.zeros_like(q) if dout is None else dout.to(dtype=q.dtype).contiguous()

    batch, rows, q2, q3, width = q.shape
    _, _, k2, k3, _ = k.shape
    sq, heads = (q2, q3) if sequence_major else (q3, q2)
    sk = k2 if sequence_major else k3
    dtype_name = _DTYPE_TO_MSL[q.dtype]

    d32 = width == 32
    total_rows = batch * rows * heads * sq
    delta = torch.empty((batch, rows, heads, sq), device=q.device, dtype=torch.float32)
    if total_rows > 0:
        rows_per_tg = 16 if (d32 and not sequence_major) else 4
        _compile_attention_bwd_delta(dtype_name, sequence_major, d32)(
            out, dout_t, delta, batch, rows, q2, q3, width,
            threads=(128 * ((total_rows + rows_per_tg - 1) // rows_per_tg), 1, 1),
            group_size=(128, 1, 1),
        )
    if dlse is not None:
        delta = (delta - dlse.float()[..., 0]).contiguous()

    if has_mask:
        assert keep is not None
        keep_b = keep.to(dtype=torch.bool).contiguous()
        any_mask = keep_b.any(dim=-1).contiguous()
    else:
        keep_b = torch.ones((1, 1, 1), device=q.device, dtype=torch.bool)
        any_mask = torch.ones((1, 1), device=q.device, dtype=torch.bool)

    dq = torch.empty_like(q)
    groups = attention_bwd_groups(batch, rows, heads, sq, sk)
    dk = torch.empty_like(k)
    dv = torch.empty_like(v)
    db_partial = torch.empty((batch, groups, heads, sq, sk), device=q.device, dtype=torch.float32)

    if d32:
        dq_bq, dq_threads = 64, 128
        dq_kernel = _compile_attention_bwd_dq_d32(
            dtype_name, sequence_major, has_mask, additive_mask, sq % 64 == 0 and sk % 32 == 0
        )
        dkdv_bq = 32 if q.dtype == torch.float16 else 16
        dkdv_bk, dkdv_threads = 64, 128
        dkdv_kernel = _compile_attention_bwd_dkdv_d32(
            dtype_name, dkdv_bq, sequence_major, has_mask, additive_mask, sq % dkdv_bq == 0 and sk % 64 == 0
        )
    elif width == 64:
        dq_bq, dq_threads = 32, 128
        dq_kernel = _compile_attention_bwd_dq_d64(
            dtype_name, sequence_major, has_mask, additive_mask, sq % 32 == 0 and sk % 16 == 0
        )
        dkdv_bk, dkdv_threads = 32, 128
        dkdv_kernel = _compile_attention_bwd_dkdv_d64(
            dtype_name, sequence_major, has_mask, additive_mask, sq % 16 == 0 and sk % 32 == 0
        )
    else:
        dq_tile = simd_attention_bwd_dq_tile(width)
        dq_bq, dq_threads = dq_tile.queries_per_tile, dq_tile.simdgroups_per_threadgroup * 32
        dq_kernel = _compile_attention_bwd_dq(
            dtype_name,
            dq_tile.padded_head_width,
            dq_bq,
            dq_tile.keys_per_tile,
            sequence_major,
            has_mask,
            additive_mask,
            dq_tile.register_tile,
        )
        dkdv_tile = simd_attention_bwd_dkdv_tile(width, dtype_name)
        dkdv_bk, dkdv_threads = dkdv_tile.keys_per_tile, dkdv_tile.simdgroups_per_threadgroup * 32
        dkdv_kernel = _compile_attention_bwd_dkdv(
            dtype_name,
            dkdv_tile.padded_head_width,
            dkdv_tile.queries_per_tile,
            dkdv_bk,
            sequence_major,
            has_mask,
            additive_mask,
            dkdv_tile.register_tile,
        )

    common_in = (q, k, v, bias_f, lse_f, delta, dout_t, keep_b, any_mask, float(scale))
    dims_5d = (batch, rows, q2, q3, k2, k3, width)
    dq_kernel(
        *common_in, dq, *dims_5d,
        threads=(dq_threads * ((sq + dq_bq - 1) // dq_bq), batch * rows, heads),
        group_size=(dq_threads, 1, 1),
    )
    dkdv_kernel(
        *common_in, groups, dk, dv, db_partial, *dims_5d,
        threads=(dkdv_threads * ((sk + dkdv_bk - 1) // dkdv_bk), batch * groups, heads),
        group_size=(dkdv_threads, 1, 1),
    )
    db = db_partial.sum(dim=1).to(dtype=bias.dtype)
    return dq, dk, dv, db


def _mps_trimul_fp16_trunk(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    nw_in: torch.Tensor,
    nb_in: torch.Tensor,
    wp_in: torch.Tensor,
    wg_in: torch.Tensor,
    nw_out: torch.Tensor,
    nb_out: torch.Tensor,
    wp_out: torch.Tensor,
    wg_out: torch.Tensor,
    eps: float,
    *,
    outgoing: bool,
    save_stats: bool,
) -> tuple[Any, ...]:
    n, _, c = x.shape
    rows = n * n
    dev = x.device
    x2d = x.reshape(rows, c).to(dtype=torch.float16).contiguous()
    dummy = torch.zeros((1,), device=dev, dtype=torch.float16)
    nw_in_f, nb_in_f, nw_out_f, nb_out_f = (
        t.to(dtype=torch.float32).contiguous() for t in (nw_in, nb_in, nw_out, nb_out)
    )
    wp_in_h, wg_in_h, wp_out_h, wg_out_h = (
        t.to(dtype=torch.float16).contiguous() for t in (wp_in, wg_in, wp_out, wg_out)
    )
    has_mask = mask is not None
    mask_h = mask.reshape(rows).to(dtype=torch.float16).contiguous() if mask is not None else dummy

    xn = torch.empty((rows, c), device=dev, dtype=torch.float16)
    in_stats = (
        (torch.empty((rows,), device=dev, dtype=torch.float32), torch.empty((rows,), device=dev, dtype=torch.float32))
        if save_stats
        else ()
    )
    _compile_ln_half("half", c, False, stats=save_stats)(
        x2d, dummy, nw_in_f, nb_in_f, xn, *in_stats, rows, float(eps),
        threads=(128, (rows + 3) // 4, 1),
        group_size=(128, 1, 1),
    )

    packed = torch.empty((2 * c, n, n), device=dev, dtype=torch.float16)
    _compile_trimul_in_pack(c, has_mask)(
        xn, wp_in_h, wg_in_h, mask_h, packed, rows,
        threads=(128 * ((rows + 63) // 64), 2 * c // 32, 1),
        group_size=(128, 1, 1),
    )

    mixed = torch.empty((c, n, n), device=dev, dtype=torch.float32)
    _compile_trimul_bmm(outgoing)(
        packed, mixed, 2 * c, n,
        threads=(128 * ((n + 63) // 64), (n + 63) // 64, c),
        group_size=(128, 1, 1),
    )

    mn = torch.empty((rows, c), device=dev, dtype=torch.float16)
    out_stats = (
        (torch.empty((rows,), device=dev, dtype=torch.float32), torch.empty((rows,), device=dev, dtype=torch.float32))
        if save_stats
        else ()
    )
    _compile_ln_chfirst_half(c, stats=save_stats)(
        mixed.reshape(c, rows), nw_out_f, nb_out_f, mn, *out_stats, rows, float(eps),
        threads=(((rows + 31) // 32) * 32, 4, 1),
        group_size=(32, 4, 1),
    )
    return n, c, rows, dev, x2d, dummy, wp_out_h, wg_out_h, xn, in_stats, packed, mixed, mn, out_stats


def mps_fused_fp16_trimul_forward(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    nw_in: torch.Tensor,
    nb_in: torch.Tensor,
    wp_in: torch.Tensor,
    wg_in: torch.Tensor,
    nw_out: torch.Tensor,
    nb_out: torch.Tensor,
    wp_out: torch.Tensor,
    wg_out: torch.Tensor,
    eps: float,
    *,
    outgoing: bool,
    residual: bool,
) -> torch.Tensor:
    """Run the 5-kernel fused FP16 triangle multiplicative update on MPS.

    The triangle contraction accumulates and stores in FP32 before the
    channel-first LayerNorm so sums over N cannot overflow FP16.
    """
    n, c, rows, dev, x2d, dummy, wp_out_h, wg_out_h, xn, _, _, _, mn, _ = _mps_trimul_fp16_trunk(
        x, mask, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out, eps, outgoing=outgoing, save_stats=False
    )
    out = torch.empty((rows, c), device=dev, dtype=torch.float16)
    _compile_trimul_out_gate(c, residual)(
        mn, xn, wp_out_h, wg_out_h, x2d if residual else dummy, out, rows,
        threads=(128 * ((rows + 63) // 64), c // 64, 1),
        group_size=(128, 1, 1),
    )
    return out.reshape(n, n, c)


def mps_fused_fp16_trimul_forward_with_states(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    nw_in: torch.Tensor,
    nb_in: torch.Tensor,
    wp_in: torch.Tensor,
    wg_in: torch.Tensor,
    nw_out: torch.Tensor,
    nb_out: torch.Tensor,
    wp_out: torch.Tensor,
    wg_out: torch.Tensor,
    eps: float,
    *,
    outgoing: bool,
    residual: bool,
) -> tuple[torch.Tensor, ...]:
    """Run fused FP16 TriMul forward and return intermediate states for zero-recompute backward."""
    n, c, _, _, x2d, _, wp_out_h, wg_out_h, xn, in_stats, packed, mixed, mn, out_stats = _mps_trimul_fp16_trunk(
        x, mask, nw_in, nb_in, wp_in, wg_in, nw_out, nb_out, wp_out, wg_out, eps, outgoing=outgoing, save_stats=True
    )
    mean_in, rstd_in = in_stats
    mean_out, rstd_out = out_stats
    p_out = torch.mm(mn, wp_out_h.t())
    g_out = torch.mm(xn, wg_out_h.t()).contiguous()
    out_no_res = (p_out * torch.sigmoid(g_out)).contiguous()
    out = (x2d + out_no_res) if residual else out_no_res
    return out.reshape(n, n, c), xn, mean_in, rstd_in, packed, mixed, mn, mean_out, rstd_out, g_out, out_no_res


def mps_fused_fp16_trimul_backward(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    nw_in: torch.Tensor,
    nb_in: torch.Tensor,
    wp_in: torch.Tensor,
    wg_in: torch.Tensor,
    nw_out: torch.Tensor,
    nb_out: torch.Tensor,
    wp_out: torch.Tensor,
    wg_out: torch.Tensor,
    xn: torch.Tensor,
    mean_in: torch.Tensor,
    rstd_in: torch.Tensor,
    packed: torch.Tensor,
    mixed: torch.Tensor,
    mn: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    g_out: torch.Tensor,
    out_no_res: torch.Tensor,
    dout: torch.Tensor,
    eps: float,
    *,
    outgoing: bool,
    residual: bool,
    needs_grad: tuple[bool, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Run zero-recompute fused Metal FP16 triangle multiplicative update backward on MPS."""
    n, _, c = x.shape
    rows = n * n
    dev = x.device
    x2d = x.reshape(rows, c).to(dtype=torch.float16).contiguous()
    dout2d = dout.reshape(rows, c).to(dtype=torch.float16).contiguous()
    dummy = torch.zeros((1,), device=dev, dtype=torch.float16)
    nw_in_f, nw_out_f = nw_in.to(dtype=torch.float32).contiguous(), nw_out.to(dtype=torch.float32).contiguous()
    wp_in_h, wg_in_h, wp_out_h, wg_out_h = (
        t.to(dtype=torch.float16).contiguous() for t in (wp_in, wg_in, wp_out, wg_out)
    )
    has_mask = mask is not None
    mask_h = mask.reshape(rows).to(dtype=torch.float16).contiguous() if mask is not None else dummy

    # 1. Output projection + gate backward from saved (out_no_res, g_out) — skips p_out.
    dp_out = torch.empty((rows, c), device=dev, dtype=torch.float16)
    dg_out = torch.empty((rows, c), device=dev, dtype=torch.float16)
    nvec = (rows * c + 3) // 4
    gx = min(nvec, 65536)
    gy = (nvec + 65535) // 65536
    _compile_trimul_out_gate_bwd_from_out()(
        out_no_res, g_out, dout2d, dp_out, dg_out, rows, c,
        threads=(gx, gy, 1),
        group_size=(min(gx, 256), 1, 1),
    )
    dwp_out = _mps_splitk_tmm(dp_out, mn, wp_out.dtype) if needs_grad[8] else None
    dwg_out = _mps_splitk_tmm(dg_out, xn, wg_out.dtype) if needs_grad[9] else None

    if not any(needs_grad[:8]):
        return None, None, None, None, None, None, None, None, dwp_out, dwg_out

    dmn = torch.mm(dp_out, wp_out_h).contiguous()
    p_tile = 32 if c <= 128 else (16 if c <= 256 else 8)
    cf_groups = min(256, max(1, (rows + p_tile - 1) // p_tile))
    dmixed = torch.empty((c, rows), device=dev, dtype=torch.float16)
    dnw_out_p = torch.empty((cf_groups, c), device=dev, dtype=torch.float32)
    dnb_out_p = torch.empty((cf_groups, c), device=dev, dtype=torch.float32)
    _compile_ln_chfirst_bwd(c)(
        mixed.reshape(c, rows), mean_out, rstd_out, nw_out_f, dmn, dmixed, dnw_out_p, dnb_out_p, rows,
        threads=(128, cf_groups, 1),
        group_size=(128, 1, 1),
    )
    dnw_out = dnw_out_p.sum(dim=0).to(dtype=nw_out.dtype) if needs_grad[6] else None
    dnb_out = dnb_out_p.sum(dim=0).to(dtype=nb_out.dtype) if needs_grad[7] else None

    if not any(needs_grad[:6]):
        return None, None, None, None, None, None, dnw_out, dnb_out, dwp_out, dwg_out

    # 2. Triangle contraction backward.
    a, b = packed[:c], packed[c:]
    dm = dmixed.reshape(c, n, n)
    if outgoing:
        da = torch.bmm(dm, b).contiguous()
        db = torch.bmm(dm.transpose(1, 2), a).contiguous()
    else:
        da = torch.bmm(b, dm.transpose(1, 2)).contiguous()
        db = torch.bmm(a, dm).contiguous()

    # 3. Input gate + unpack backward from saved packed — computes only g_in (no p_in).
    g_in = torch.mm(xn, wg_in_h.t()).contiguous()
    dpg_in = torch.empty((rows, 4 * c), device=dev, dtype=torch.float16)
    _compile_trimul_in_gate_bwd_from_ab(has_mask)(
        da.reshape(c, rows), db.reshape(c, rows), packed.reshape(2 * c, rows), g_in, mask_h, dpg_in, rows, 2 * c,
        threads=(128 * ((rows + 31) // 32), (2 * c) // 32, 1),
        group_size=(128, 1, 1),
    )
    if needs_grad[4] or needs_grad[5]:
        dw_in = _mps_splitk_tmm(dpg_in, xn, torch.float32)
        dwp_in = dw_in[: 2 * c].to(dtype=wp_in.dtype) if needs_grad[4] else None
        dwg_in = dw_in[2 * c :].to(dtype=wg_in.dtype) if needs_grad[5] else None
    else:
        dwp_in = dwg_in = None

    # 4. Input LayerNorm (+ optional residual) backward.
    if any(needs_grad[:4]):
        w_in = torch.cat([wp_in_h, wg_in_h], dim=0).contiguous()
        dxn = (torch.mm(dpg_in, w_in) + torch.mm(dg_out, wg_out_h)).contiguous()
        in_groups = min(256, max(1, (rows + 3) // 4))
        dx2d = torch.empty((rows, c), device=dev, dtype=torch.float16)
        dnw_in_p = torch.empty((in_groups, c), device=dev, dtype=torch.float32)
        dnb_in_p = torch.empty((in_groups, c), device=dev, dtype=torch.float32)
        _compile_ln_bwd("half", c, False, residual)(
            x2d, dummy, mean_in, rstd_in, nw_in_f, dxn, dout2d if residual else dummy, dx2d, dnw_in_p, dnb_in_p, rows,
            threads=(128, in_groups, 1),
            group_size=(128, 1, 1),
        )
        dx = dx2d.reshape(n, n, c).to(dtype=x.dtype) if needs_grad[0] else None
        dnw_in = dnw_in_p.sum(dim=0).to(dtype=nw_in.dtype) if needs_grad[2] else None
        dnb_in = dnb_in_p.sum(dim=0).to(dtype=nb_in.dtype) if needs_grad[3] else None
    else:
        dx = dnw_in = dnb_in = None

    return dx, None, dnw_in, dnb_in, dwp_in, dwg_in, dnw_out, dnb_out, dwp_out, dwg_out


def mps_fused_fp16_swiglu_forward(
    x: torch.Tensor,
    update: torch.Tensor | None,
    nw: torch.Tensor,
    nb: torch.Tensor,
    w12: torch.Tensor,
    w3: torch.Tensor,
    eps: float,
    *,
    residual: bool,
) -> torch.Tensor:
    """Run the 3-kernel fused FP16 SwiGLU transition on MPS."""
    rows, channels = x.shape
    hidden = w3.shape[1]
    dev = x.device
    has_update = update is not None
    stream_dtype = x.dtype if update is None else torch.promote_types(x.dtype, update.dtype)
    x_s = x.to(dtype=stream_dtype).contiguous()
    u_s = (
        update.to(dtype=stream_dtype).contiguous()
        if update is not None
        else torch.zeros((1,), device=dev, dtype=stream_dtype)
    )
    nw_f, nb_f = (t.to(dtype=torch.float32).contiguous() for t in (nw, nb))
    w12_h, w3_h = (t.to(dtype=torch.float16).contiguous() for t in (w12, w3))

    xn = torch.empty((rows, channels), device=dev, dtype=torch.float16)
    _compile_ln_half(_DTYPE_TO_MSL[stream_dtype], channels, has_update)(
        x_s, u_s, nw_f, nb_f, xn, rows, float(eps),
        threads=(128, (rows + 3) // 4, 1),
        group_size=(128, 1, 1),
    )

    gated = torch.empty((rows, hidden), device=dev, dtype=torch.float16)
    _compile_swiglu_up_gate(channels, hidden)(
        xn, w12_h, gated, rows,
        threads=(128 * (hidden // 32), (rows + 63) // 64, 1),
        group_size=(128, 1, 1),
    )

    out = torch.empty((rows, channels), device=dev, dtype=torch.float16)
    if residual and has_update:
        dummy_h = None
    elif not has_update and stream_dtype == torch.float16:
        dummy_h = u_s
    else:
        dummy_h = torch.zeros((1,), device=dev, dtype=torch.float16)
    x_res = x_s if residual else dummy_h
    u_res = u_s if (residual and has_update) else dummy_h
    _compile_gemm_residual(hidden, channels, residual, has_update)(
        gated, w3_h, x_res, u_res, out, rows,
        threads=(128 * (channels // 64), (rows + 63) // 64, 1),
        group_size=(128, 1, 1),
    )
    return out


def _mps_splitk_tmm(a: torch.Tensor, b: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Compute ``a.T @ b`` with batched split-K on MPS when ``a.shape[0]`` is large."""
    rows, out_m = a.shape
    out_n = b.shape[1]
    if rows >= 8192:
        for splits in (16, 8, 32):
            if rows % splits == 0 and splits * out_m * out_n * 4 <= (32 << 20):
                partials = torch.bmm(
                    a.view(splits, rows // splits, out_m).transpose(1, 2),
                    b.view(splits, rows // splits, out_n),
                )
                return partials.float().sum(dim=0).to(dtype=out_dtype)
    return torch.mm(a.t(), b).to(dtype=out_dtype)


def mps_fused_fp16_swiglu_backward(
    x: torch.Tensor,
    update: torch.Tensor | None,
    nw: torch.Tensor,
    nb: torch.Tensor,
    w12: torch.Tensor,
    w3: torch.Tensor,
    dout: torch.Tensor,
    eps: float,
    *,
    residual: bool,
    needs_grad: tuple[bool, ...],
) -> tuple[torch.Tensor | None, ...]:
    """Run fused Metal FP16 SwiGLU backward on MPS."""
    rows, channels = x.shape
    hidden = w3.shape[1]
    dev = x.device
    has_update = update is not None
    stream_dtype = x.dtype if update is None else torch.promote_types(x.dtype, update.dtype)
    stream_msl = _DTYPE_TO_MSL[stream_dtype]
    x_s = x.to(dtype=stream_dtype).contiguous()
    u_s = (
        update.to(dtype=stream_dtype).contiguous()
        if update is not None
        else torch.zeros((1,), device=dev, dtype=stream_dtype)
    )
    nw_f, nb_f = (t.to(dtype=torch.float32).contiguous() for t in (nw, nb))
    w12_h, w3_h = (t.to(dtype=torch.float16).contiguous() for t in (w12, w3))
    dout_h = dout.to(dtype=torch.float16).contiguous()

    xn = torch.empty((rows, channels), device=dev, dtype=torch.float16)
    mean = torch.empty((rows,), device=dev, dtype=torch.float32)
    rstd = torch.empty((rows,), device=dev, dtype=torch.float32)
    _compile_ln_half(stream_msl, channels, has_update, stats=True)(
        x_s, u_s, nw_f, nb_f, xn, mean, rstd, rows, float(eps),
        threads=(128, (rows + 3) // 4, 1),
        group_size=(128, 1, 1),
    )

    dg = torch.mm(dout_h, w3_h).contiguous()
    ab = torch.mm(xn, w12_h.t()).contiguous()
    dab = torch.empty((rows, 2 * hidden), device=dev, dtype=torch.float16)
    gated = torch.empty((rows, hidden), device=dev, dtype=torch.float16)
    vec4 = hidden % 4 == 0
    nx = hidden // 4 if vec4 else hidden
    tg_x = min(nx, 256)
    tg_y = min(rows, 256 // tg_x)
    _compile_swiglu_gate_bwd(vec4)(
        ab, dg, dab, gated, rows, hidden,
        threads=(nx, rows, 1),
        group_size=(tg_x, tg_y, 1),
    )

    dw3 = _mps_splitk_tmm(dout_h, gated, w3.dtype) if needs_grad[5] else None
    dw12 = _mps_splitk_tmm(dab, xn, w12.dtype) if needs_grad[4] else None

    if any(needs_grad[:4]):
        dxn = torch.mm(dab, w12_h).contiguous()
        groups = min(256, max(1, (rows + 3) // 4))
        dout_s = (
            dout.to(dtype=stream_dtype).contiguous()
            if residual
            else torch.zeros((1,), device=dev, dtype=stream_dtype)
        )
        dx_s = torch.empty((rows, channels), device=dev, dtype=stream_dtype)
        dnw_p = torch.empty((groups, channels), device=dev, dtype=torch.float32)
        dnb_p = torch.empty((groups, channels), device=dev, dtype=torch.float32)
        _compile_ln_bwd(stream_msl, channels, has_update, residual)(
            x_s, u_s, mean, rstd, nw_f, dxn, dout_s, dx_s, dnw_p, dnb_p, rows,
            threads=(128, groups, 1),
            group_size=(128, 1, 1),
        )
        dx = dx_s.to(dtype=x.dtype) if needs_grad[0] else None
        du = dx_s.to(dtype=update.dtype) if (update is not None and needs_grad[1]) else None
        dnw = dnw_p.sum(dim=0).to(dtype=nw.dtype) if needs_grad[2] else None
        dnb = dnb_p.sum(dim=0).to(dtype=nb.dtype) if needs_grad[3] else None
    else:
        dx = du = dnw = dnb = None

    return dx, du, dnw, dnb, dw12, dw3
