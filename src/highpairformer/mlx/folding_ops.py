"""Fused Metal/MLX kernels for diffusion transformers, SWA/indexed atom blocks, OPM, and token-atom mean."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import suppress
from functools import cache
from math import prod

import mlx.core as mx

from highpairformer.kernels.metal._shaders_extra import (
    ADALN_COMMON_HEADER,
    ADALN_SHADER,
    GATED_RES_ADALN_SHADER,
    GATED_RES_ADD_SHADER,
    INDEXED_READOUT_SHADER,
    OPM_EPILOGUE_SHADER,
    RMSNORM_ROPE_3D_QKVG_SHADER,
    SPLIT_QKVG_SHADER,
    SWIGLU3_GATE_SHADER,
    TOKEN_ATOM_MEAN_SHADER,
)
from highpairformer.mlx import _metal
from highpairformer.mlx._metal import metal_kernel
from highpairformer.mlx.swiglu import _gate, _run_up_gate_16bit

_OPM_CHUNK_BYTES = 128 << 20


def _tg_for_width(c_dim: int) -> int:
    if c_dim <= 128:
        return 32
    if c_dim <= 256:
        return 64
    if c_dim <= 512:
        return 128
    return 256


def _tg_2d(x_dim: int, y_dim: int) -> tuple[int, int, int]:
    tx = min(x_dim, 64) if x_dim >= 32 else max(1, x_dim)
    return (tx, max(1, min(y_dim, 256 // tx)), 1)


@cache
def _dummy_f32() -> mx.array:
    return mx.zeros((1,), dtype=mx.float32)


@cache
def _dummy_i32() -> mx.array:
    return mx.zeros((1,), dtype=mx.int32)


# ---------------------------------------------------------------------------
# Cached Metal kernel handles
# ---------------------------------------------------------------------------


@cache
def _adaln_kernel() -> Callable:
    return metal_kernel(
        name="hpf_adaln",
        input_names=["a", "cond_a", "cond_b", "ids", "lns_scale"],
        output_names=["out"],
        header=ADALN_COMMON_HEADER,
        source=ADALN_SHADER,
    )


@cache
def _gated_res_adaln_kernel() -> Callable:
    return metal_kernel(
        name="hpf_gated_res_adaln",
        input_names=["a", "proj", "gate1", "sc2", "sh2", "ids", "lns_scale"],
        output_names=["a_mid", "h_out"],
        header=ADALN_COMMON_HEADER,
        source=GATED_RES_ADALN_SHADER,
    )


@cache
def _gated_res_add_kernel() -> Callable:
    return metal_kernel(
        name="hpf_gated_res_add",
        input_names=["a_mid", "ffn_out", "gate2", "ids"],
        output_names=["res"],
        header=ADALN_COMMON_HEADER,
        source=GATED_RES_ADD_SHADER,
    )


@cache
def _split_qkvg_kernel() -> Callable:
    return metal_kernel(
        name="hpf_split_qkvg",
        input_names=["qkvg", "q_bias", "mask"],
        output_names=["q_out", "k_out", "v_out", "g_out"],
        header=ADALN_COMMON_HEADER,
        source=SPLIT_QKVG_SHADER,
    )


@cache
def _swiglu3_gate_kernel() -> Callable:
    return metal_kernel(
        name="hpf_swiglu3_gate",
        input_names=["up"],
        output_names=["out"],
        header=ADALN_COMMON_HEADER,
        source=SWIGLU3_GATE_SHADER,
    )


@cache
def _rmsnorm_rope_3d_kernel() -> Callable:
    return metal_kernel(
        name="hpf_rmsnorm_rope_3d_qkvg",
        input_names=["qkvg", "cos_t", "sin_t"],
        output_names=["q_out", "k_out", "v_out", "g_out"],
        source=RMSNORM_ROPE_3D_QKVG_SHADER,
    )


@cache
def _indexed_readout_kernel() -> Callable:
    return metal_kernel(
        name="hpf_indexed_readout",
        input_names=["h", "ah", "atom_tok", "atom_pad", "norm_w", "w_out"],
        output_names=["out"],
        header=ADALN_COMMON_HEADER,
        source=INDEXED_READOUT_SHADER,
    )


@cache
def _token_atom_mean_kernel() -> Callable:
    return metal_kernel(
        name="hpf_token_atom_mean",
        input_names=["q", "index", "mask", "eps_arr"],
        output_names=["out"],
        source=TOKEN_ATOM_MEAN_SHADER,
    )


@cache
def _opm_epilogue_kernel() -> Callable:
    return metal_kernel(
        name="hpf_opm_epilogue",
        input_names=["proj", "denom", "proj_bias", "scale_arr", "add_to"],
        output_names=["out"],
        source=OPM_EPILOGUE_SHADER,
    )


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _cond_3d(x: mx.array, a_shape: tuple[int, ...], width: int) -> mx.array:
    """Normalize direct/packed conditioning to 3D ``[1, M_cond, width]`` without redundant broadcasts."""
    lead_a = a_shape[:-1]
    lead_x = x.shape[:-1]
    # Strip leading singleton dims from x; modulo-wrap is exact iff the remainder is a suffix of lead_a.
    stripped = lead_x
    while stripped and stripped[0] == 1:
        stripped = stripped[1:]
    if not stripped:
        return x.reshape(1, 1, width)
    if len(stripped) <= len(lead_a) and stripped == lead_a[-len(stripped) :]:
        return x.reshape(1, prod(stripped), width)
    return mx.broadcast_to(x, (*lead_a, width)).reshape(1, prod(lead_a), width)


def _mod_tok_3d(mod_tok: mx.array, s_a: int) -> mx.array:
    n_tok, c6 = mod_tok.shape[-2], mod_tok.shape[-1]
    s_mod = prod(mod_tok.shape[:-2]) if mod_tok.ndim > 2 else 1
    if s_mod not in (1, s_a):
        mod_tok = mx.broadcast_to(mod_tok, (s_a, n_tok, c6))
        s_mod = s_a
    return mod_tok.reshape(s_mod, n_tok, c6)


def _run_adaln(
    a2: mx.array,
    cond_a: mx.array,
    cond_b: mx.array,
    out_dtype: mx.Dtype,
    *,
    indexed: bool = False,
    ids: mx.array | None = None,
    pre_sigmoid: bool = False,
    use_rms: bool = False,
    add_one: bool = False,
    sc_off: int = 0,
    sh_off: int = 0,
    lns_scale: mx.array | None = None,
) -> mx.array:
    rows, c_dim = a2.shape
    tg = _tg_for_width(c_dim)
    has_lns = lns_scale is not None
    lns = lns_scale.astype(mx.float32).reshape(1) if has_lns else _dummy_f32()
    ids1 = ids.astype(mx.int32).reshape(-1) if (indexed and ids is not None) else _dummy_i32()
    return _adaln_kernel()(
        inputs=[a2, cond_a, cond_b, ids1, lns],
        template=[
            ("StreamT", a2.dtype),
            ("OutT", out_dtype),
            ("Indexed", indexed),
            ("PreSigmoid", pre_sigmoid),
            ("UseRMS", use_rms),
            ("AddOne", add_one),
            ("HasLns", has_lns),
            ("ScOff", sc_off),
            ("ShOff", sh_off),
        ],
        grid=(tg, rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, c_dim)],
        output_dtypes=[out_dtype],
    )[0]


def _run_swiglu_ffn(h: mx.array, wup: mx.array, wdn: mx.array, *, ffn_mode: int) -> mx.array:
    if ffn_mode == 0:
        c_dim, h_dim = h.shape[1], wup.shape[0] // 2
        if (
            h.dtype in (mx.float16, mx.bfloat16)
            and c_dim % 64 == 0
            and c_dim <= 1024
            and h_dim >= 512
            and h_dim % 32 == 0
        ):
            native_tile = h.dtype == mx.float16 or _metal.gpu_capabilities().dynamic_caching
            mid = _run_up_gate_16bit(h, wup, h.dtype, native_tile)
        else:
            mid = _gate()(h @ wup.T)
    else:
        up = h @ wup.T
        rows, h_dim = up.shape[0], up.shape[1] // 3
        mid = _swiglu3_gate_kernel()(
            inputs=[up],
            template=[("T", up.dtype)],
            grid=(h_dim, rows, 1),
            threadgroup=_tg_2d(h_dim, rows),
            output_shapes=[(rows, h_dim)],
            output_dtypes=[up.dtype],
        )[0]
    return mid.astype(wdn.dtype) @ wdn.T


def _post_block(
    a: mx.array,
    proj: mx.array,
    g1: mx.array,
    sc2: mx.array,
    sh2: mx.array,
    g2: mx.array,
    wup: mx.array,
    wdn: mx.array,
    *,
    ffn_mode: int = 0,
    indexed: bool = False,
    ids: mx.array | None = None,
    pre_sigmoid: bool = False,
    use_rms: bool = False,
    add_one: bool = False,
    g1_off: int = 0,
    sc_off: int = 0,
    sh_off: int = 0,
    g2_off: int = 0,
    lns_scale: mx.array | None = None,
) -> mx.array:
    a_shape = a.shape
    c_dim = a_shape[-1]
    rows = prod(a_shape[:-1])
    a2 = a.reshape(rows, c_dim)
    tg = _tg_for_width(c_dim)
    has_lns = lns_scale is not None
    lns = lns_scale.astype(mx.float32).reshape(1) if has_lns else _dummy_f32()
    ids1 = ids.astype(mx.int32).reshape(-1) if (indexed and ids is not None) else _dummy_i32()
    a_mid, h = _gated_res_adaln_kernel()(
        inputs=[a2, proj, g1, sc2, sh2, ids1, lns],
        template=[
            ("StreamT", a2.dtype),
            ("OutT", wup.dtype),
            ("Indexed", indexed),
            ("PreSigmoid", pre_sigmoid),
            ("UseRMS", use_rms),
            ("AddOne", add_one),
            ("HasLns", has_lns),
            ("G1Off", g1_off),
            ("ScOff", sc_off),
            ("ShOff", sh_off),
        ],
        grid=(tg, rows, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(rows, c_dim), (rows, c_dim)],
        output_dtypes=[a2.dtype, wup.dtype],
    )
    ffn_out = _run_swiglu_ffn(h, wup, wdn, ffn_mode=ffn_mode)
    res = _gated_res_add_kernel()(
        inputs=[a_mid, ffn_out, g2, ids1],
        template=[("StreamT", a2.dtype), ("Indexed", indexed), ("PreSigmoid", pre_sigmoid), ("G2Off", g2_off)],
        grid=(c_dim, rows, 1),
        threadgroup=_tg_2d(c_dim, rows),
        output_shapes=[(rows, c_dim)],
        output_dtypes=[a2.dtype],
    )[0]
    return res.reshape(a_shape)


def _run_split_qkvg(qkvg2: mx.array, q_bias: mx.array, mask: mx.array | None = None) -> list[mx.array]:
    rows, c_dim = qkvg2.shape[0], q_bias.shape[0]
    has_mask = mask is not None
    m1 = mask.astype(mx.float32).reshape(-1) if has_mask else _dummy_f32()
    return list(
        _split_qkvg_kernel()(
            inputs=[qkvg2, q_bias.astype(qkvg2.dtype).reshape(c_dim), m1],
            template=[("T", qkvg2.dtype), ("HasMask", has_mask)],
            grid=(c_dim, rows, 1),
            threadgroup=_tg_2d(c_dim, rows),
            output_shapes=[(rows, c_dim)] * 4,
            output_dtypes=[qkvg2.dtype] * 4,
        )
    )


# ---------------------------------------------------------------------------
# 1. DiffusionTransformer pre/post fused AdaLN + QKVG / GateRes+FFN
# ---------------------------------------------------------------------------


def dt_pre_attn(
    a: mx.array, sc1: mx.array, sh1: mx.array, wqkvg: mx.array, q_bias: mx.array, *, pre_sigmoid: bool = False
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused AdaLN + QKVG projection + split(Q+bias, K, V, sigmoid(G))."""
    a_shape = a.shape
    rows, c_dim = prod(a_shape[:-1]), a_shape[-1]
    if rows == 0:
        z = mx.zeros(a_shape, dtype=wqkvg.dtype)
        return z, z, z, z
    b = _run_adaln(
        a.reshape(rows, c_dim),
        _cond_3d(sc1, a_shape, c_dim),
        _cond_3d(sh1, a_shape, c_dim),
        wqkvg.dtype,
        pre_sigmoid=pre_sigmoid,
    )
    q, k, v, g = _run_split_qkvg(b @ wqkvg.T, q_bias)
    return q.reshape(a_shape), k.reshape(a_shape), v.reshape(a_shape), g.reshape(a_shape)


def dt_post_attn_ffn(
    attn_out: mx.array,
    g_sig: mx.array,
    a: mx.array,
    g1: mx.array,
    sc2: mx.array,
    sh2: mx.array,
    g2: mx.array,
    wo: mx.array,
    wup: mx.array,
    wdn: mx.array,
    *,
    ffn_mode: int = 0,
    pre_sigmoid: bool = False,
) -> mx.array:
    """Fused gated-out + GatedRes+AdaLN + SwiGLU/SwiGLU3 FFN + GatedResAdd."""
    a_shape = a.shape
    rows, c_dim = prod(a_shape[:-1]), a_shape[-1]
    if rows == 0:
        return a
    comp = wo.dtype
    proj = (g_sig.astype(comp) * attn_out.astype(comp)).reshape(rows, c_dim) @ wo.T
    return _post_block(
        a,
        proj,
        _cond_3d(g1, a_shape, c_dim),
        _cond_3d(sc2, a_shape, c_dim),
        _cond_3d(sh2, a_shape, c_dim),
        _cond_3d(g2, a_shape, c_dim),
        wup,
        wdn,
        ffn_mode=ffn_mode,
        pre_sigmoid=pre_sigmoid,
    )


# ---------------------------------------------------------------------------
# 2. ESMFold2 SWA AtomTransformer + 3D RoPE
# ---------------------------------------------------------------------------


def rmsnorm_rope_3d_qkvg(
    qkvg: mx.array, cos_t: mx.array, sin_t: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Single-pass Metal RMSNorm(Q, K) + 3D NeoX RoPE(Q, K) + split V, G for head_dim == 32."""
    sh = qkvg.shape
    n_len, n_heads, head_dim = sh[-4], sh[-2], sh[-1]
    out_sh = (*sh[:-3], n_heads, head_dim)
    b_prod = prod(sh[:-4]) if len(sh) > 4 else 1
    if b_prod == 0 or n_len == 0:
        z = mx.zeros(out_sh, dtype=qkvg.dtype)
        return z, z, z, z
    q, k, v, g = _rmsnorm_rope_3d_kernel()(
        inputs=[qkvg.reshape(b_prod, n_len, 4, n_heads, head_dim), cos_t.reshape(n_len, 16), sin_t.reshape(n_len, 16)],
        template=[("T", qkvg.dtype)],
        grid=(32, n_heads, b_prod * n_len),
        threadgroup=(32, 1, 1),
        output_shapes=[(b_prod, n_len, n_heads, 32)] * 4,
        output_dtypes=[qkvg.dtype] * 4,
    )
    return q.reshape(out_sh), k.reshape(out_sh), v.reshape(out_sh), g.reshape(out_sh)


def swa_atom_pre(
    a: mx.array, mod: mx.array, wqkvg: mx.array, cos_t: mx.array, sin_t: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused RMSNorm-AdaLN + QKVG matmul + RMSNorm/3D-RoPE split for ESMFold2 SWAAtomBlock."""
    a_shape = a.shape
    rows, c_dim = prod(a_shape[:-1]), a_shape[-1]
    head_dim = 2 * cos_t.shape[-1]
    n_heads = c_dim // head_dim
    out_sh = (*a_shape[:-1], n_heads, head_dim)
    if rows == 0:
        z = mx.zeros(out_sh, dtype=wqkvg.dtype)
        return z, z, z, z
    mod3 = _cond_3d(mod, a_shape, 6 * c_dim)
    x = _run_adaln(a.reshape(rows, c_dim), mod3, mod3, wqkvg.dtype, use_rms=True, add_one=True, sc_off=c_dim, sh_off=0)
    return rmsnorm_rope_3d_qkvg((x @ wqkvg.T).reshape(*a_shape[:-1], 4, n_heads, head_dim), cos_t, sin_t)


def swa_atom_post(
    attn_out: mx.array,
    a: mx.array,
    mod: mx.array,
    valid_mask: mx.array,
    wo: mx.array,
    wup: mx.array,
    wdn: mx.array,
) -> mx.array:
    """Fused masked out-proj + GatedRes-RMSNorm-AdaLN + SwiGLU + GatedResAdd for SWAAtomBlock."""
    a_shape = a.shape
    rows, c_dim = prod(a_shape[:-1]), a_shape[-1]
    if rows == 0:
        return a
    mask_1d = valid_mask.reshape(-1)
    n_len = mask_1d.shape[0]
    masked = mx.where(mask_1d[:, None], attn_out.reshape(-1, n_len, c_dim), mx.zeros((), dtype=attn_out.dtype))
    proj = masked.reshape(rows, c_dim).astype(wo.dtype) @ wo.T
    mod3 = _cond_3d(mod, a_shape, 6 * c_dim)
    return _post_block(
        a,
        proj,
        mod3,
        mod3,
        mod3,
        mod3,
        wup,
        wdn,
        pre_sigmoid=True,
        use_rms=True,
        add_one=True,
        g1_off=2 * c_dim,
        sc_off=4 * c_dim,
        sh_off=3 * c_dim,
        g2_off=5 * c_dim,
    )


# ---------------------------------------------------------------------------
# 3. BioEmu-2 Indexed Atom / Token Blocks & Readout
# ---------------------------------------------------------------------------


def indexed_atom_pre(
    a: mx.array, mod_tok: mx.array, ids: mx.array, wqkvg: mx.array, lns_scale: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused on-the-fly indexed AdaLN + QKVG projection for BioEmu-2 atom blocks."""
    a_shape = a.shape
    rows, c_dim = prod(a_shape[:-1]), a_shape[-1]
    out_sh = (*a_shape[:-1], 4, 32)
    if rows == 0:
        z = mx.zeros(out_sh, dtype=wqkvg.dtype)
        return z, z, z, z
    s_a = prod(a_shape[:-2]) if a.ndim > 2 else 1
    mt3 = _mod_tok_3d(mod_tok, s_a)
    x = _run_adaln(
        a.reshape(rows, c_dim),
        mt3,
        mt3,
        wqkvg.dtype,
        indexed=True,
        ids=ids,
        add_one=True,
        sc_off=0,
        sh_off=c_dim,
        lns_scale=lns_scale,
    )
    qkvg = (x @ wqkvg.T).reshape(*a_shape[:-1], 4, 4, 32)
    return qkvg[..., 0, :, :], qkvg[..., 1, :, :], qkvg[..., 2, :, :], qkvg[..., 3, :, :]


def indexed_atom_post(
    attn_out: mx.array,
    a: mx.array,
    mod_tok: mx.array,
    ids: mx.array,
    wo: mx.array,
    wup: mx.array,
    wdn: mx.array,
    lns_scale: mx.array,
) -> mx.array:
    """Fused on-the-fly indexed GatedRes+AdaLN + SwiGLU + GatedResAdd for BioEmu-2 atom blocks."""
    a_shape = a.shape
    rows, c_dim = prod(a_shape[:-1]), a_shape[-1]
    if rows == 0:
        return a
    s_a = prod(a_shape[:-2]) if a.ndim > 2 else 1
    mt3 = _mod_tok_3d(mod_tok, s_a)
    proj = attn_out.reshape(rows, c_dim).astype(wo.dtype) @ wo.T
    return _post_block(
        a,
        proj,
        mt3,
        mt3,
        mt3,
        mt3,
        wup,
        wdn,
        indexed=True,
        ids=ids,
        pre_sigmoid=True,
        add_one=True,
        g1_off=2 * c_dim,
        sc_off=3 * c_dim,
        sh_off=4 * c_dim,
        g2_off=5 * c_dim,
        lns_scale=lns_scale,
    )


def indexed_token_pre(
    a: mx.array, mod: mx.array, mask: mx.array, wqkvg: mx.array, q_bias: mx.array, lns_scale: mx.array
) -> tuple[mx.array, mx.array, mx.array, mx.array]:
    """Fused AdaLN + QKVG matmul + masked split for BioEmu-2 token blocks."""
    a_shape = a.shape
    rows, c_dim = prod(a_shape[:-1]), a_shape[-1]
    qkv_sh = (*a_shape[:-1], 16, 48)
    if rows == 0:
        zq = mx.zeros(qkv_sh, dtype=wqkvg.dtype)
        return zq, zq, zq, mx.zeros(a_shape, dtype=wqkvg.dtype)
    mod3 = _cond_3d(mod, a_shape, 6 * c_dim)
    x = _run_adaln(
        a.reshape(rows, c_dim), mod3, mod3, wqkvg.dtype, add_one=True, sc_off=0, sh_off=c_dim, lns_scale=lns_scale
    )
    q, k, v, g = _run_split_qkvg(x @ wqkvg.T, q_bias, mask)
    return q.reshape(qkv_sh), k.reshape(qkv_sh), v.reshape(qkv_sh), g.reshape(a_shape)


def indexed_token_post(
    attn_out: mx.array,
    g_sig: mx.array,
    a: mx.array,
    mod: mx.array,
    wo: mx.array,
    wup: mx.array,
    wdn: mx.array,
    lns_scale: mx.array,
) -> mx.array:
    """Fused gated out-proj + GatedRes+AdaLN + SwiGLU + GatedResAdd for BioEmu-2 token blocks."""
    a_shape = a.shape
    rows, c_dim = prod(a_shape[:-1]), a_shape[-1]
    if rows == 0:
        return a
    proj = (g_sig * attn_out).reshape(rows, c_dim).astype(wo.dtype) @ wo.T
    mod3 = _cond_3d(mod, a_shape, 6 * c_dim)
    return _post_block(
        a,
        proj,
        mod3,
        mod3,
        mod3,
        mod3,
        wup,
        wdn,
        pre_sigmoid=True,
        add_one=True,
        g1_off=2 * c_dim,
        sc_off=3 * c_dim,
        sh_off=4 * c_dim,
        g2_off=5 * c_dim,
        lns_scale=lns_scale,
    )


def indexed_readout(
    h: mx.array, ah: mx.array, atom_tok: mx.array, atom_pad: mx.array, norm_w: mx.array, w_out: mx.array
) -> mx.array:
    """Single-pass BioEmu-2 gather+add -> LayerNorm -> linear(3) readout (float32)."""
    h_shape = h.shape
    n_atom, c_dim = h_shape[-2], h_shape[-1]
    b_prod = prod(h_shape[:-2]) if h.ndim > 2 else 1
    out_sh = (*h_shape[:-1], 3)
    if b_prod == 0 or n_atom == 0:
        return mx.zeros(out_sh, dtype=mx.float32)
    n_tok = ah.shape[-2]
    b_ah = prod(ah.shape[:-2]) if ah.ndim > 2 else 1
    if b_ah not in (1, b_prod):
        ah = mx.broadcast_to(ah, (*h_shape[:-2], n_tok, c_dim))
        b_ah = b_prod
    tg = _tg_for_width(c_dim)
    out = _indexed_readout_kernel()(
        inputs=[
            h.reshape(b_prod, n_atom, c_dim),
            ah.reshape(b_ah, n_tok, c_dim),
            atom_tok.astype(mx.int32).reshape(n_atom),
            atom_pad.astype(mx.float32).reshape(n_atom),
            norm_w.astype(mx.float32).reshape(c_dim),
            w_out.astype(mx.float32).reshape(3, c_dim),
        ],
        template=[],
        grid=(tg, b_prod * n_atom, 1),
        threadgroup=(tg, 1, 1),
        output_shapes=[(b_prod * n_atom, 3)],
        output_dtypes=[mx.float32],
    )[0]
    return out.reshape(out_sh)


# ---------------------------------------------------------------------------
# 4. General Folding Ops: token_atom_mean & outer_product_mean
# ---------------------------------------------------------------------------


def token_atom_mean(q: mx.array, index: mx.array, mask: mx.array, *, eps: float = 1e-6) -> mx.array:
    """Single-pass Metal masked gather-mean of atom features ``[..., N, D]`` into tokens via ``[M, A]``."""
    lead = q.shape[:-2]
    n_atom, d_dim = q.shape[-2], q.shape[-1]
    m_dim, a_dim = index.shape
    out_sh = (*lead, m_dim, d_dim)
    b_prod = prod(lead) if lead else 1
    if b_prod == 0 or m_dim == 0 or d_dim == 0:
        return mx.zeros(out_sh, dtype=q.dtype)
    if n_atom == 0 or a_dim == 0:
        return mx.zeros(out_sh, dtype=q.dtype)
    tx, ty, _ = _tg_2d(d_dim, m_dim)
    out = _token_atom_mean_kernel()(
        inputs=[
            q.reshape(b_prod, n_atom, d_dim),
            index.astype(mx.int32),
            mask.astype(mx.float32),
            mx.array([float(eps)], dtype=mx.float32),
        ],
        template=[("T", q.dtype)],
        grid=(d_dim, m_dim, b_prod),
        threadgroup=(tx, ty, 1),
        output_shapes=[(b_prod, m_dim, d_dim)],
        output_dtypes=[q.dtype],
    )[0]
    return out.reshape(out_sh)


def outer_product_mean(
    a: mx.array,
    b: mx.array,
    denom: mx.array,
    proj_weight: mx.array | None = None,
    proj_bias: mx.array | None = None,
    *,
    bias_div_num: bool = False,
    add_to: mx.array | None = None,
    scale: mx.array | None = None,
    chunk_size: int | None = None,
) -> mx.array:
    """Chunked GEMM outer-product mean with fused post-projection Metal epilogue (zero scan/DUS)."""
    s_len, n_i, c_a = a.shape
    _, n_j, c_b = b.shape
    cd = c_a * c_b
    out_dtype = add_to.dtype if add_to is not None else a.dtype
    if n_i == 0 or n_j == 0:
        c_out = cd if proj_weight is None else proj_weight.shape[0]
        return mx.zeros((n_i, n_j, c_out), dtype=out_dtype)

    if proj_weight is None:
        a_t = a.transpose(1, 2, 0).reshape(n_i * c_a, s_len).astype(mx.float32)
        b_f = b.reshape(s_len, n_j * c_b).astype(mx.float32)
        ab = (a_t @ b_f).reshape(n_i, c_a, n_j, c_b).transpose(0, 2, 1, 3).reshape(n_i, n_j, cd)
        out = (ab / denom.astype(mx.float32)[..., None]).astype(a.dtype)
        if scale is not None:
            out = (out.astype(mx.float32) * scale.astype(mx.float32)).astype(out.dtype)
        if add_to is not None:
            return (add_to.astype(mx.float32) + out.astype(mx.float32)).astype(add_to.dtype)
        return out

    c_z = proj_weight.shape[0]
    row_bytes = max(1, n_j * cd * 4)
    i_chunk = max(1, min(n_i, chunk_size if (chunk_size and chunk_size > 0) else max(1, _OPM_CHUNK_BYTES // row_bytes)))

    # Pre-scale float16 activations by 1/S (and compensate denom / bias_div_num) so unnormalized
    # sums never overflow float16 (65504) at large MSA depth S.
    pre_scale = (1.0 / float(max(1, s_len))) if a.dtype == mx.float16 else 1.0
    b_mat = b.reshape(s_len, n_j * c_b)
    w_t = proj_weight.astype(a.dtype).T
    has_bias = proj_bias is not None
    has_scale = scale is not None
    has_add = add_to is not None
    pb1 = proj_bias.astype(mx.float32).reshape(c_z) if has_bias else _dummy_f32()
    if has_bias and bias_div_num and pre_scale != 1.0:
        pb1 = pb1 * pre_scale
    sc1 = scale.astype(mx.float32).reshape(1) if has_scale else _dummy_f32()
    denom_f32 = denom.astype(mx.float32) * pre_scale if pre_scale != 1.0 else denom.astype(mx.float32)

    chunks: list[mx.array] = []
    flush_chunks = i_chunk < n_i and n_i * n_j * cd * 4 >= _OPM_CHUNK_BYTES
    for i0 in range(0, n_i, i_chunk):
        bi = min(i_chunk, n_i - i0)
        a_sl = a[:, i0 : i0 + bi, :].transpose(1, 2, 0).reshape(bi * c_a, s_len)
        if pre_scale != 1.0:
            a_sl = (a_sl.astype(mx.float32) * pre_scale).astype(a.dtype)
        ab = (a_sl @ b_mat).reshape(bi, c_a, n_j, c_b).transpose(0, 2, 1, 3).reshape(bi, n_j, cd)
        proj = ab.astype(a.dtype) @ w_t
        add_sl = (
            add_to[i0 : i0 + bi, :, :] if (has_add and add_to is not None) else mx.zeros((1, 1, 1), dtype=out_dtype)
        )
        slab = _opm_epilogue_kernel()(
            inputs=[proj, denom_f32[i0 : i0 + bi, :], pb1, sc1, add_sl],
            template=[
                ("OutT", out_dtype),
                ("HasBias", has_bias),
                ("BiasDivNum", bias_div_num),
                ("HasScale", has_scale),
                ("HasAdd", has_add),
            ],
            grid=(c_z, bi * n_j, 1),
            threadgroup=_tg_2d(c_z, bi * n_j),
            output_shapes=[(bi, n_j, c_z)],
            output_dtypes=[out_dtype],
        )[0]
        chunks.append(slab)
        if flush_chunks:
            with suppress(RuntimeError):
                mx.eval(slab)

    return chunks[0] if len(chunks) == 1 else mx.concatenate(chunks, axis=0)
