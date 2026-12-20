"""Metal shader sources for fused diffusion, MSA, token-atom, readout, and windowed-attention backward kernels."""

from __future__ import annotations

# ---------------------------------------------------------------------------
# Shared Metal helpers (exact 2-pass centered variance + safe index clamping)
# ---------------------------------------------------------------------------

ADALN_COMMON_HEADER = """
inline float _hpf_sigmoid(float x) {
    return 1.0f / (1.0f + metal::exp(-x));
}

inline float _hpf_tg_sum(float val, uint lane, uint sg, uint n_sg, threadgroup float* scratch) {
    val = simd_sum(val);
    if (lane == 0u) scratch[sg] = val;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        float s = simd_sum((lane < n_sg) ? scratch[lane] : 0.0f);
        if (lane == 0u) scratch[0] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return scratch[0];
}

inline size_t _hpf_indexed_row(uint row, uint n_atom, uint s_mod_dim, uint n_tok, int tok) {
    uint s_idx = row / n_atom;
    uint s_mod = (s_mod_dim == 1u) ? 0u : s_idx;
    if (tok < 0) tok += int(n_tok);
    tok = metal::clamp(tok, 0, int(n_tok) - 1);
    return size_t(s_mod) * size_t(n_tok) + size_t(tok);
}
"""

# ---------------------------------------------------------------------------
# 1. Fused AdaLN / RMSNorm-AdaLN (direct, packed-mod, and indexed-mod)
# ---------------------------------------------------------------------------
# Inputs: a[M, C], cond_a[S_c, M_c, stride], cond_b[S_c, M_c, stride], ids[N_atom|1], lns_scale[1].
# Grid: (TG, M, 1), Threadgroup: (TG, 1, 1) with TG in {32, 64, 128, 256}.

ADALN_SHADER = """
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threads_per_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint n_sg = (tg + 31u) >> 5;

    uint c_dim = a_shape[1];
    size_t a_base = size_t(row) * size_t(c_dim);
    size_t cond_row;
    if constexpr (Indexed) {
        cond_row = _hpf_indexed_row(row, ids_shape[0], cond_a_shape[0], cond_a_shape[1], int(ids[row % ids_shape[0]]));
    } else {
        uint cond_rows = cond_a_shape[1];
        cond_row = size_t((cond_rows == 1u) ? 0u : (row % cond_rows));
    }
    size_t cond_stride = size_t(cond_a_shape[2]);
    size_t sc_base = cond_row * cond_stride + size_t(ScOff);
    size_t sh_base = cond_row * cond_stride + size_t(ShOff);

    threadgroup float scratch[8];
    float r_v[8];
    float inv_c = 1.0f / float(c_dim);
    float mean = 0.0f;
    float inv_std = 1.0f;

    if constexpr (UseRMS) {
        float l_sq = 0.0f;
        uint it = 0u;
        for (uint col = tid; col < c_dim; col += tg) {
            float v = float(a[a_base + col]);
            if (it < 8u) r_v[it] = v;
            ++it;
            l_sq += v * v;
        }
        float sq_sum = _hpf_tg_sum(l_sq, lane, sg, n_sg, scratch);
        inv_std = metal::rsqrt(sq_sum * inv_c + 1.1920928955078125e-7f);
    } else {
        float l_sum = 0.0f;
        uint it = 0u;
        for (uint col = tid; col < c_dim; col += tg) {
            float v = float(a[a_base + col]);
            if (it < 8u) r_v[it] = v;
            ++it;
            l_sum += v;
        }
        mean = _hpf_tg_sum(l_sum, lane, sg, n_sg, scratch) * inv_c;
        float l_var = 0.0f;
        it = 0u;
        for (uint col = tid; col < c_dim; col += tg) {
            float v = (it < 8u) ? r_v[it] : float(a[a_base + col]);
            ++it;
            float d = v - mean;
            l_var += d * d;
        }
        float var = _hpf_tg_sum(l_var, lane, sg, n_sg, scratch) * inv_c;
        inv_std = metal::rsqrt(var + 1e-5f);
    }

    float lns = HasLns ? float(lns_scale[0]) : 1.0f;
    uint it = 0u;
    for (uint col = tid; col < c_dim; col += tg) {
        float v = (it < 8u) ? r_v[it] : float(a[a_base + col]);
        ++it;
        float x = (v - mean) * inv_std;
        float sc_raw = float(cond_a[sc_base + col]);
        float sh = float(cond_b[sh_base + col]);
        float sc = AddOne ? (1.0f + sc_raw) : (PreSigmoid ? sc_raw : _hpf_sigmoid(sc_raw));
        float y = x * sc + sh;
        if (HasLns) y = float(StreamT(y)) * lns;
        out[a_base + col] = OutT(y);
    }
"""

# ---------------------------------------------------------------------------
# 2. Fused Gated Residual + AdaLN (a_mid = a + gate1 * proj; h = AdaLN(a_mid))
# ---------------------------------------------------------------------------
# Inputs: a[M, C], proj[M, C], gate1/sc2/sh2[S_c, M_c, stride], ids[N_atom|1], lns_scale[1].

GATED_RES_ADALN_SHADER = """
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threads_per_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint n_sg = (tg + 31u) >> 5;

    uint c_dim = a_shape[1];
    size_t a_base = size_t(row) * size_t(c_dim);
    size_t cond_row;
    if constexpr (Indexed) {
        cond_row = _hpf_indexed_row(row, ids_shape[0], gate1_shape[0], gate1_shape[1], int(ids[row % ids_shape[0]]));
    } else {
        uint cond_rows = gate1_shape[1];
        cond_row = size_t((cond_rows == 1u) ? 0u : (row % cond_rows));
    }
    size_t cond_stride = size_t(gate1_shape[2]);
    size_t g1_base = cond_row * cond_stride + size_t(G1Off);
    size_t sc_base = cond_row * cond_stride + size_t(ScOff);
    size_t sh_base = cond_row * cond_stride + size_t(ShOff);

    threadgroup float scratch[8];
    float r_mid[8];
    float inv_c = 1.0f / float(c_dim);
    float l_acc = 0.0f;
    uint it = 0u;
    for (uint col = tid; col < c_dim; col += tg) {
        float g1_raw = float(gate1[g1_base + col]);
        float g1 = PreSigmoid ? g1_raw : _hpf_sigmoid(g1_raw);
        float upd = g1 * float(proj[a_base + col]);
        StreamT mid_t = StreamT(float(a[a_base + col]) + float(StreamT(upd)));
        a_mid[a_base + col] = mid_t;
        float v = float(mid_t);
        if (it < 8u) r_mid[it] = v;
        ++it;
        l_acc += UseRMS ? (v * v) : v;
    }

    float mean = 0.0f;
    float inv_std = 1.0f;
    if constexpr (UseRMS) {
        float sq_sum = _hpf_tg_sum(l_acc, lane, sg, n_sg, scratch);
        inv_std = metal::rsqrt(sq_sum * inv_c + 1.1920928955078125e-7f);
    } else {
        mean = _hpf_tg_sum(l_acc, lane, sg, n_sg, scratch) * inv_c;
        float l_var = 0.0f;
        it = 0u;
        for (uint col = tid; col < c_dim; col += tg) {
            float v = (it < 8u) ? r_mid[it] : float(a_mid[a_base + col]);
            ++it;
            float d = v - mean;
            l_var += d * d;
        }
        float var = _hpf_tg_sum(l_var, lane, sg, n_sg, scratch) * inv_c;
        inv_std = metal::rsqrt(var + 1e-5f);
    }

    float lns = HasLns ? float(lns_scale[0]) : 1.0f;
    it = 0u;
    for (uint col = tid; col < c_dim; col += tg) {
        float mv = (it < 8u) ? r_mid[it] : float(a_mid[a_base + col]);
        ++it;
        float x = (mv - mean) * inv_std;
        float sc_raw = float(sc2[sc_base + col]);
        float sh = float(sh2[sh_base + col]);
        float sc = AddOne ? (1.0f + sc_raw) : (PreSigmoid ? sc_raw : _hpf_sigmoid(sc_raw));
        float y = x * sc + sh;
        if (HasLns) y = float(StreamT(y)) * lns;
        h_out[a_base + col] = OutT(y);
    }
"""

# ---------------------------------------------------------------------------
# 3. Fused Gated Residual Add (res = a_mid + gate2 * ffn_out)
# ---------------------------------------------------------------------------
# Inputs: a_mid[M, C], ffn_out[M, C], gate2[S_c, M_c, stride], ids[N_atom|1].
# Grid: (C, M, 1)

GATED_RES_ADD_SHADER = """
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint c_dim = a_mid_shape[1];
    size_t cond_row;
    if constexpr (Indexed) {
        cond_row = _hpf_indexed_row(row, ids_shape[0], gate2_shape[0], gate2_shape[1], int(ids[row % ids_shape[0]]));
    } else {
        uint cond_rows = gate2_shape[1];
        cond_row = size_t((cond_rows == 1u) ? 0u : (row % cond_rows));
    }
    size_t a_idx = size_t(row) * size_t(c_dim) + size_t(col);
    size_t g_idx = cond_row * size_t(gate2_shape[2]) + size_t(G2Off) + size_t(col);
    float g2_raw = float(gate2[g_idx]);
    float g2 = PreSigmoid ? g2_raw : _hpf_sigmoid(g2_raw);
    float upd = g2 * float(ffn_out[a_idx]);
    res[a_idx] = StreamT(float(a_mid[a_idx]) + float(StreamT(upd)));
"""

# ---------------------------------------------------------------------------
# 4. Fused QKVG Split (+ q_bias, optional k/v mask, sigmoid(g))
# ---------------------------------------------------------------------------
# Grid: (C, M, 1)

SPLIT_QKVG_SHADER = """
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint c_dim = q_bias_shape[0];
    size_t in_base = size_t(row) * size_t(4u * c_dim) + size_t(col);
    size_t out_idx = size_t(row) * size_t(c_dim) + size_t(col);

    float qv = float(qkvg[in_base]) + float(q_bias[col]);
    float kv = float(qkvg[in_base + size_t(c_dim)]);
    float vv = float(qkvg[in_base + size_t(2u * c_dim)]);
    float gv = float(qkvg[in_base + size_t(3u * c_dim)]);

    if constexpr (HasMask) {
        bool keep = float(mask[row % mask_shape[0]]) != 0.0f;
        kv = keep ? kv : 0.0f;
        vv = keep ? vv : 0.0f;
    }

    q_out[out_idx] = T(qv);
    k_out[out_idx] = T(kv);
    v_out[out_idx] = T(vv);
    g_out[out_idx] = T(_hpf_sigmoid(gv));
"""

# ---------------------------------------------------------------------------
# 5. Fused 3-way Gated SwiGLU Epilogue: (silu(h1) * h0) * h2
# ---------------------------------------------------------------------------
# Grid: (H, M, 1)

SWIGLU3_GATE_SHADER = """
    uint col = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint h_dim = up_shape[1] / 3u;
    size_t in_base = size_t(row) * size_t(3u * h_dim) + size_t(col);
    float h0 = float(up[in_base]);
    float h1 = float(up[in_base + size_t(h_dim)]);
    float h2 = float(up[in_base + size_t(2u * h_dim)]);
    out[size_t(row) * size_t(h_dim) + size_t(col)] = T(((h1 * _hpf_sigmoid(h1)) * h0) * h2);
"""

# ---------------------------------------------------------------------------
# 6. Fused RMSNorm(Q, K) + 3D NeoX RoPE(Q, K) + Split V, G (D == 32)
# ---------------------------------------------------------------------------
# Input qkvg: [B, N, 4, H, 32], cos_t / sin_t: [N, 16].
# Grid: (32, H, B * N), Threadgroup: (32, 1, 1) -> 1 SIMD group per (b, n, h).

RMSNORM_ROPE_3D_QKVG_SHADER = """
    uint lane = thread_index_in_simdgroup;
    uint h = threadgroup_position_in_grid.y;
    uint bn = threadgroup_position_in_grid.z;
    uint n_len = cos_t_shape[0];
    uint n_heads = qkvg_shape[3];
    uint n_idx = bn % n_len;

    size_t slot_stride = size_t(n_heads) * 32u;
    size_t in_base = size_t(bn) * 4u * slot_stride + size_t(h) * 32u + size_t(lane);
    size_t out_idx = size_t(bn) * slot_stride + size_t(h) * 32u + size_t(lane);

    float qv = float(qkvg[in_base]);
    float kv = float(qkvg[in_base + slot_stride]);
    T vv = qkvg[in_base + 2u * slot_stride];
    T gv = qkvg[in_base + 3u * slot_stride];

    float q_rms = metal::rsqrt(simd_sum(qv * qv) * (1.0f / 32.0f) + 1.1920928955078125e-7f);
    float k_rms = metal::rsqrt(simd_sum(kv * kv) * (1.0f / 32.0f) + 1.1920928955078125e-7f);
    float qn = float(T(qv * q_rms));
    float kn = float(T(kv * k_rms));

    size_t cs_idx = size_t(n_idx) * 16u + size_t(lane & 15u);
    float c = float(cos_t[cs_idx]);
    float s = float(sin_t[cs_idx]);
    float q_other = simd_shuffle_xor(qn, 16);
    float k_other = simd_shuffle_xor(kn, 16);

    q_out[out_idx] = T((lane < 16u) ? (qn * c - q_other * s) : (qn * c + q_other * s));
    k_out[out_idx] = T((lane < 16u) ? (kn * c - k_other * s) : (kn * c + k_other * s));
    v_out[out_idx] = vv;
    g_out[out_idx] = gv;
"""

# ---------------------------------------------------------------------------
# 7. Fused BioEmu-2 Indexed Readout (gather+add -> LayerNorm -> linear(3))
# ---------------------------------------------------------------------------
# h: [B, N_atom, C], ah: [B, N_tok, C], atom_tok: [N_atom], atom_pad: [N_atom],
# norm_w: [C], w_out: [3, C] -> out: [B, N_atom, 3] (float32).
# Grid: (TG, B * N_atom, 1), Threadgroup: (TG, 1, 1).

INDEXED_READOUT_SHADER = """
    uint row = threadgroup_position_in_grid.y;
    uint tid = thread_position_in_threadgroup.x;
    uint tg = threads_per_threadgroup.x;
    uint lane = thread_index_in_simdgroup;
    uint sg = simdgroup_index_in_threadgroup;
    uint n_sg = (tg + 31u) >> 5;

    uint n_atom = h_shape[1];
    uint c_dim = h_shape[2];
    uint a_idx = row % n_atom;
    bool valid = float(atom_pad[a_idx]) != 0.0f;

    size_t h_base = size_t(row) * size_t(c_dim);
    size_t ah_row = _hpf_indexed_row(row, n_atom, ah_shape[0], ah_shape[1], int(atom_tok[a_idx]));
    size_t ah_base = ah_row * size_t(c_dim);

    threadgroup float scratch[8];
    float r_q[8];
    float inv_c = 1.0f / float(c_dim);

    float l_sum = 0.0f;
    uint it = 0u;
    for (uint col = tid; col < c_dim; col += tg) {
        float q = float(h[h_base + col]) + (valid ? float(ah[ah_base + col]) : 0.0f);
        if (it < 8u) r_q[it] = q;
        ++it;
        l_sum += q;
    }
    float mean = _hpf_tg_sum(l_sum, lane, sg, n_sg, scratch) * inv_c;

    float l_var = 0.0f;
    it = 0u;
    for (uint col = tid; col < c_dim; col += tg) {
        float q = (it < 8u) ? r_q[it] : (float(h[h_base + col]) + (valid ? float(ah[ah_base + col]) : 0.0f));
        ++it;
        float d = q - mean;
        l_var += d * d;
    }
    float inv_std = metal::rsqrt(_hpf_tg_sum(l_var, lane, sg, n_sg, scratch) * inv_c + 1e-5f);

    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f;
    it = 0u;
    for (uint col = tid; col < c_dim; col += tg) {
        float q = (it < 8u) ? r_q[it] : (float(h[h_base + col]) + (valid ? float(ah[ah_base + col]) : 0.0f));
        ++it;
        float y = (q - mean) * inv_std * float(norm_w[col]);
        d0 += y * float(w_out[col]);
        d1 += y * float(w_out[size_t(c_dim) + col]);
        d2 += y * float(w_out[size_t(2u * c_dim) + col]);
    }
    float r0 = _hpf_tg_sum(d0, lane, sg, n_sg, scratch);
    float r1 = _hpf_tg_sum(d1, lane, sg, n_sg, scratch);
    float r2 = _hpf_tg_sum(d2, lane, sg, n_sg, scratch);
    if (tid == 0u) {
        size_t o_base = size_t(row) * 3u;
        out[o_base] = r0;
        out[o_base + 1u] = r1;
        out[o_base + 2u] = r2;
    }
"""

# ---------------------------------------------------------------------------
# 8. Fused Token-Atom Masked Gather-Mean (zero [B, M, A, D] intermediate)
# ---------------------------------------------------------------------------
# q: [B, N_atom, D], index: [M, A], mask: [M, A], eps: [1] -> out: [B, M, D].
# Grid: (D, M, B)

TOKEN_ATOM_MEAN_SHADER = """
    uint d = thread_position_in_grid.x;
    uint m = thread_position_in_grid.y;
    uint b = thread_position_in_grid.z;

    uint n_atom = q_shape[1];
    uint d_dim = q_shape[2];
    uint a_dim = index_shape[1];
    size_t idx_base = size_t(m) * size_t(a_dim);
    size_t q_batch_base = size_t(b) * size_t(n_atom) * size_t(d_dim);

    float acc = 0.0f;
    float w_sum = 0.0f;
    for (uint a = 0u; a < a_dim; ++a) {
        float w = float(mask[idx_base + a]);
        w_sum += w;
        if (w != 0.0f) {
            int atom = int(index[idx_base + a]);
            if (atom < 0) atom += int(n_atom);
            atom = metal::clamp(atom, 0, int(n_atom) - 1);
            acc += float(q[q_batch_base + size_t(atom) * size_t(d_dim) + size_t(d)]) * w;
        }
    }
    size_t o_idx = (size_t(b) * size_t(index_shape[0]) + size_t(m)) * size_t(d_dim) + size_t(d);
    out[o_idx] = T(acc / (w_sum + float(eps_arr[0])));
"""

# ---------------------------------------------------------------------------
# 9. Fused Outer Product Mean Post-Projection Epilogue
# ---------------------------------------------------------------------------
# proj: [BI, N, C_z], denom: [BI, N], bias: [C_z], scale: [1], add_to: [BI, N, C_z].
# Grid: (C_z, BI * N, 1)

OPM_EPILOGUE_SHADER = """
    uint c = thread_position_in_grid.x;
    uint row = thread_position_in_grid.y;
    uint c_dim = proj_shape[2];
    size_t idx = size_t(row) * size_t(c_dim) + size_t(c);

    float inv_d = 1.0f / float(denom[row]);
    float val = float(proj[idx]);
    if constexpr (HasBias) {
        float bv = float(proj_bias[c]);
        val = BiasDivNum ? ((val + bv) * inv_d) : (val * inv_d + bv);
    } else {
        val *= inv_d;
    }
    if constexpr (HasScale) val *= float(scale_arr[0]);
    if constexpr (HasAdd) val += float(add_to[idx]);
    out[idx] = OutT(val);
"""

# ---------------------------------------------------------------------------
# 10. Fused Windowed Biased Attention Backward (D == 32, sliding window)
# ---------------------------------------------------------------------------
# Operates directly on ungathered [Bo, R, N, H, 32] tensors (zero [NW, WK, H, 32] copy).

WINDOWED_ATTN_BWD_DELTA_SHADER = """
    uint row_idx = thread_position_in_grid.y;
    uint lane = thread_index_in_simdgroup;
    size_t base = size_t(row_idx) * 32u + size_t(lane);
    float s = simd_sum(float(dout[base]) * float(out[base]));
    if (lane == 0u) delta[row_idx] = s;
"""

# 1 simdgroup (32 lanes = d in 0..31) per (q_abs, br, h); recomputes p_qk from saved lse.
WINDOWED_ATTN_BWD_DQ_D32_SHADER = """
    uint lane = thread_index_in_simdgroup;
    uint q_abs = thread_position_in_grid.x >> 5;
    uint br = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;

    uint rows = q_shape[1];
    uint n_atoms = q_shape[2];
    uint n_heads = q_shape[3];
    uint nw = bias_shape[1];
    uint wq = bias_shape[3];
    uint wk = bias_shape[4];
    int pad_left = int((wk - wq) >> 1);

    uint bo = br / rows;
    uint win = q_abs / wq;
    uint q_in = q_abs - win * wq;

    size_t q_off = ((size_t(br) * size_t(n_atoms) + size_t(q_abs)) * size_t(n_heads) + size_t(h)) * 32u;
    size_t lse_idx = (size_t(br) * size_t(n_atoms) + size_t(q_abs)) * size_t(n_heads) + size_t(h);
    size_t bias_row = (((size_t(bo) * size_t(nw) + size_t(win)) * size_t(n_heads) + size_t(h))
        * size_t(wq) + size_t(q_in)) * size_t(wk);
    size_t ds_row = (((size_t(br) * size_t(nw) + size_t(win)) * size_t(n_heads) + size_t(h))
        * size_t(wq) + size_t(q_in)) * size_t(wk);
    size_t kv_batch_base = size_t(br) * size_t(n_atoms) * size_t(n_heads) * 32u;
    size_t mask_batch_base = size_t(br) * size_t(n_atoms);

    float q_val = float(q[q_off + lane]);
    if constexpr (HasQBias) q_val += float(q_bias[size_t(h) * 32u + lane]);
    float do_val = float(dout[q_off + lane]);
    float lse_val = lse[lse_idx];
    float delta_val = delta[lse_idx];
    float sc = scale[0];
    constexpr float LOG2E = 1.4426950408889634f;
    float q_sc = q_val * sc;
    float lse_log2 = lse_val * LOG2E;
    bool finite_lse = metal::isfinite(lse_val);

    float dq_acc = 0.0f;
    int k_start = int(win * wq) - pad_left;
    for (uint j = 0u; j < wk; ++j) {
        int k_abs = k_start + int(j);
        bool valid = finite_lse && (k_abs >= 0) && (k_abs < int(n_atoms));
        if (valid && HasMask) valid = bool(keep[mask_batch_base + size_t(k_abs)]);
        float ds = 0.0f;
        if (valid) {
            size_t kv_off = kv_batch_base + (size_t(k_abs) * size_t(n_heads) + size_t(h)) * 32u + lane;
            float k_val = float(k[kv_off]);
            float v_val = float(v[kv_off]);
            float qk = simd_sum(q_sc * k_val) + float(bias[bias_row + j]);
            float p = metal::fast::exp2(qk * LOG2E - lse_log2);
            ds = p * (simd_sum(do_val * v_val) - delta_val);
            dq_acc += (ds * sc) * k_val;
        }
        if (lane == 0u) ds_out[ds_row + j] = ds;
    }
    dq[q_off + lane] = T(dq_acc);
"""

# 1 simdgroup (32 lanes = d in 0..31) per (k_abs, br, h), up to 8 simdgroups per threadgroup.
WINDOWED_ATTN_BWD_DKDV_D32_SHADER = """
    uint lane = thread_index_in_simdgroup;
    uint k_abs = thread_position_in_grid.x >> 5;
    uint br = thread_position_in_grid.y;
    uint h = thread_position_in_grid.z;

    uint rows = q_shape[1];
    uint n_atoms = q_shape[2];
    uint n_heads = q_shape[3];
    uint nw = bias_shape[1];
    uint wq = bias_shape[3];
    uint wk = bias_shape[4];
    int pad_left = int((wk - wq) >> 1);

    uint bo = br / rows;
    size_t kv_off = ((size_t(br) * size_t(n_atoms) + size_t(k_abs)) * size_t(n_heads) + size_t(h)) * 32u;
    size_t mask_batch_base = size_t(br) * size_t(n_atoms);
    if (HasMask && !bool(keep[mask_batch_base + size_t(k_abs)])) {
        dk[kv_off + lane] = T(0.0f);
        dv[kv_off + lane] = T(0.0f);
        return;
    }

    float k_sc = float(k[kv_off + lane]) * scale[0];
    float qb_val = HasQBias ? float(q_bias[size_t(h) * 32u + lane]) : 0.0f;
    float sc = scale[0];
    constexpr float LOG2E = 1.4426950408889634f;

    int w_lo_num = int(k_abs) + pad_left - int(wk) + 1;
    int w_lo = (w_lo_num <= 0) ? 0 : ((w_lo_num + int(wq) - 1) / int(wq));
    int w_hi = metal::min((int(k_abs) + pad_left) / int(wq), int(nw) - 1);

    float dk_acc = 0.0f;
    float dv_acc = 0.0f;
    size_t q_batch_base = size_t(br) * size_t(n_atoms) * size_t(n_heads) * 32u;
    size_t lse_batch_base = size_t(br) * size_t(n_atoms) * size_t(n_heads);

    for (int win = w_lo; win <= w_hi; ++win) {
        int j = int(k_abs) - (win * int(wq) - pad_left);
        if (j < 0 || j >= int(wk)) continue;
        size_t bias_win = ((size_t(bo) * size_t(nw) + size_t(win)) * size_t(n_heads) + size_t(h))
            * size_t(wq) * size_t(wk);
        size_t ds_win = ((size_t(br) * size_t(nw) + size_t(win)) * size_t(n_heads) + size_t(h))
            * size_t(wq) * size_t(wk);
        for (uint q_in = 0u; q_in < wq; ++q_in) {
            uint q_abs = uint(win) * wq + q_in;
            size_t lse_idx = lse_batch_base + size_t(q_abs) * size_t(n_heads) + size_t(h);
            float lse_val = lse[lse_idx];
            if (!metal::isfinite(lse_val)) continue;
            size_t q_off = q_batch_base + (size_t(q_abs) * size_t(n_heads) + size_t(h)) * 32u + lane;
            float q_val = float(q[q_off]) + qb_val;
            float do_val = float(dout[q_off]);
            float qk = simd_sum(q_val * k_sc) + float(bias[bias_win + size_t(q_in) * size_t(wk) + size_t(j)]);
            float p = metal::fast::exp2((qk - lse_val) * LOG2E);
            float ds = ds_in[ds_win + size_t(q_in) * size_t(wk) + size_t(j)];
            dv_acc += p * do_val;
            dk_acc += (ds * sc) * q_val;
        }
    }
    dk[kv_off + lane] = T(dk_acc);
    dv[kv_off + lane] = T(dv_acc);
"""
