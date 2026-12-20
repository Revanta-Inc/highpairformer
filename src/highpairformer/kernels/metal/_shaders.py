"""Shared Metal shader sources for MLX and PyTorch MPS custom kernels."""

NORMALIZE = """
    constexpr uint parts = ChannelFirst ? 4 : 32;
    const ulong batch = thread_position_in_grid.z;
    const ulong pos = ChannelFirst ? thread_position_in_grid.x : thread_position_in_grid.y;
    const uint lane = ChannelFirst ? thread_position_in_threadgroup.y : thread_index_in_simdgroup;
    const ulong positions = x_shape[ChannelFirst ? 2 : 1];
    const uint local = thread_position_in_threadgroup.x;
    threadgroup float partial[4][32];
    float samples[(C + parts - 1) / parts];
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < (C + parts - 1) / parts; ++i) {
        uint c = lane + i * parts;
        ulong offset = ChannelFirst ? (batch * C + c) * positions + pos : (batch * positions + pos) * C + c;
        float value = 0.0f;
        if (c < C && pos < positions) {
            value = float(x[offset]);
            if (HasUpdate) value = float(T(value + float(update[offset])));
        }
        samples[i] = value;
        sum += samples[i];
    }
    if (ChannelFirst) {
        partial[lane][local] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = partial[0][local] + partial[1][local] + partial[2][local] + partial[3][local];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        sum = simd_sum(sum);
    }
    float mean = sum / C;
    float squares = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < (C + parts - 1) / parts; ++i) {
        samples[i] = lane + i * parts < C ? samples[i] - mean : 0.0f;
        squares += samples[i] * samples[i];
    }
    if (ChannelFirst) {
        partial[lane][local] = squares;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        squares = partial[0][local] + partial[1][local] + partial[2][local] + partial[3][local];
    } else {
        squares = simd_sum(squares);
    }
    float scale = rsqrt(squares / C + eps);
    if (pos < positions) {
        const ulong out_base = (batch * positions + pos) * C;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < (C + parts - 1) / parts; ++i) {
            uint c = lane + i * parts;
            if (c < C)
                out[out_base + c] = O(T(samples[i] * scale * weight[c] + bias[c]));
        }
    }
"""

SWIGLU_GATE = """
    const ulong col = thread_position_in_grid.x;
    const ulong row = thread_position_in_grid.y;
    const ulong hidden = ab_shape[1] / 2;
    if (row >= ulong(ab_shape[0]) || col >= hidden) return;
    const ulong base = row * (2 * hidden) + col;
    float a = float(ab[base]);
    T sigma = T(1.0f / (1.0f + exp(-a)));
    T silu = T(a * float(sigma));
    out[row * hidden + col] = T(float(silu) * float(ab[base + hidden]));
"""

# Fast LayerNorm (exact FP32 statistics) with optional fused residual update and saved stats.
# Supports any 0 < C <= 1024 (4 simdgroups = 128 threads, 4 rows per threadgroup).
LN_HALF = """
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint r = threadgroup_position_in_grid.y * 4 + sg;
    const uint M = x_shape[0];
    if (r >= M) return;
    const ulong base = ulong(r) * C;
    constexpr uint K = (C + 31) / 32;
    constexpr bool Aligned = (C % 32) == 0;
    float vals[K];
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32;
        float v = 0.0f;
        if (Aligned || c < C) {
            if constexpr (HasUpdate) {
                v = float(x[base + c] + update[base + c]);
            } else {
                v = float(x[base + c]);
            }
        }
        vals[i] = v;
        sum += v;
    }
    float mean = simd_sum(sum) * (1.0f / float(C));
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32;
        float d = (Aligned || c < C) ? vals[i] - mean : 0.0f;
        vals[i] = d;
        sq += d * d;
    }
    float inv = rsqrt(simd_sum(sq) * (1.0f / float(C)) + eps[0]);
#ifdef HPF_LN_STATS
    if (lane == 0) {
        mean_out[r] = mean;
        rstd_out[r] = inv;
    }
#endif
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32;
        if (Aligned || c < C) out[base + c] = O(vals[i] * inv * nw[c] + nb[c]);
    }
"""

# Fused LayerNorm (+ optional residual add) backward with atomic-free grouped partial dNw/dNb.
# Grid: (128, groups, 1), threadgroup: (128, 1, 1). Supports any 0 < C <= 1024.
LN_BWD = """
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.y;
    const uint M = x_shape[0];
    const uint groups = threadgroups_per_grid.y;
    const uint base_r = M / groups;
    const uint rem_r = M % groups;
    const uint r0 = g * base_r + min(g, rem_r);
    const uint r1 = r0 + base_r + (g < rem_r ? 1u : 0u);

    constexpr uint K = (C + 31) / 32;
    constexpr bool Aligned = (C % 32) == 0;
    float nw_reg[K];
    float dnw_acc[K];
    float dnb_acc[K];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32;
        nw_reg[i] = (Aligned || c < C) ? nw[c] : 0.0f;
        dnw_acc[i] = 0.0f;
        dnb_acc[i] = 0.0f;
    }

    for (uint r = r0 + sg; r < r1; r += 4) {
        const ulong base = ulong(r) * C;
        const float m = mean[r];
        const float inv = rstd[r];
        float xhat[K];
        float dyw[K];
        float s1 = 0.0f;
        float s2 = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) {
            uint c = lane + i * 32;
            if (Aligned || c < C) {
                float v;
                if constexpr (HasUpdate) {
                    v = float(x[base + c] + update[base + c]);
                } else {
                    v = float(x[base + c]);
                }
                float xh = (v - m) * inv;
                float dy = float(dxn[base + c]);
                float dw = dy * nw_reg[i];
                xhat[i] = xh;
                dyw[i] = dw;
                dnw_acc[i] += dy * xh;
                dnb_acc[i] += dy;
                s1 += dw;
                s2 += dw * xh;
            }
        }
        float c1 = simd_sum(s1) * (1.0f / float(C));
        float c2 = simd_sum(s2) * (1.0f / float(C));
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) {
            uint c = lane + i * 32;
            if (Aligned || c < C) {
                float ds = (dyw[i] - c1 - xhat[i] * c2) * inv;
                if constexpr (HasResidual) ds += float(dout[base + c]);
                dx[base + c] = T(ds);
            }
        }
    }

    threadgroup float tg_red[4][C];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32;
        if (Aligned || c < C) tg_red[sg][c] = dnw_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) {
            uint c = lane + i * 32;
            if (Aligned || c < C) {
                dnw_partial[ulong(g) * C + c] = tg_red[0][c] + tg_red[1][c] + tg_red[2][c] + tg_red[3][c];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32;
        if (Aligned || c < C) tg_red[sg][c] = dnb_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) {
            uint c = lane + i * 32;
            if (Aligned || c < C) {
                dnb_partial[ulong(g) * C + c] = tg_red[0][c] + tg_red[1][c] + tg_red[2][c] + tg_red[3][c];
            }
        }
    }
"""

# Fused SwiGLU gate backward: (ab [M, 2H], dg [M, H]) -> dab [M, 2H] (and optionally g_out [M, H]).
SWIGLU_GATE_BWD = """
    const ulong row = thread_position_in_grid.y;
    const ulong hidden = dg_shape[1];
    if (row >= ulong(dg_shape[0])) return;
    if constexpr (Vec4) {
        const ulong col = thread_position_in_grid.x * 4;
        if (col >= hidden) return;
        const ulong base = row * (2 * hidden) + col;
        vec<T, 4> av = *reinterpret_cast<const device vec<T, 4>*>(ab + base);
        vec<T, 4> bv = *reinterpret_cast<const device vec<T, 4>*>(ab + base + hidden);
        vec<T, 4> dgv = *reinterpret_cast<const device vec<T, 4>*>(dg + row * hidden + col);
        vec<T, 4> dav, dbv;
#ifdef HPF_SAVE_G
        vec<T, 4> gv;
#endif
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            float a = float(av[i]);
            float b = float(bv[i]);
            float gg = float(dgv[i]);
            float s = 1.0f / (1.0f + exp(-a));
            float silu = a * s;
            dav[i] = T(gg * b * (s + silu * (1.0f - s)));
            dbv[i] = T(gg * silu);
#ifdef HPF_SAVE_G
            gv[i] = T(silu * b);
#endif
        }
        *reinterpret_cast<device vec<T, 4>*>(dab + base) = dav;
        *reinterpret_cast<device vec<T, 4>*>(dab + base + hidden) = dbv;
#ifdef HPF_SAVE_G
        *reinterpret_cast<device vec<T, 4>*>(g_out + row * hidden + col) = gv;
#endif
    } else {
        const ulong col = thread_position_in_grid.x;
        if (col >= hidden) return;
        const ulong base = row * (2 * hidden) + col;
        float a = float(ab[base]);
        float b = float(ab[base + hidden]);
        float gg = float(dg[row * hidden + col]);
        float s = 1.0f / (1.0f + exp(-a));
        float silu = a * s;
        dab[base] = T(gg * b * (s + silu * (1.0f - s)));
        dab[base + hidden] = T(gg * silu);
#ifdef HPF_SAVE_G
        g_out[row * hidden + col] = T(silu * b);
#endif
    }
"""

# Coalesced channel-first LayerNorm ([C, M] InT -> [M, C] T) using a 32x32 threadgroup transpose.
LN_CHFIRST_HALF = """
    const uint pos0 = threadgroup_position_in_grid.x * 32;
    const uint lx = thread_position_in_threadgroup.x;
    const uint ly = thread_position_in_threadgroup.y;
    const uint tid = ly * 32 + lx;
    const ulong M = x_shape[1];
    const uint pos = pos0 + lx;
    constexpr uint K = C / 4;
    threadgroup float partial[4][32];
    alignas(16) threadgroup T tile[32][36];
    float vals[K];
    float sum = 0.0f;
    if (pos < M) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) {
            uint c = ly + i * 4;
            float v = float(x[c * M + pos]);
            vals[i] = v;
            sum += v;
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) vals[i] = 0.0f;
    }
    partial[ly][lx] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = partial[0][lx] + partial[1][lx] + partial[2][lx] + partial[3][lx];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float mean = sum * (1.0f / float(C));
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        vals[i] -= mean;
        sq += vals[i] * vals[i];
    }
    partial[ly][lx] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = partial[0][lx] + partial[1][lx] + partial[2][lx] + partial[3][lx];
    float inv = rsqrt(sq * (1.0f / float(C)) + eps[0]);
#ifdef HPF_LN_STATS
    if (ly == 0 && pos < M) {
        mean_out[pos] = mean;
        rstd_out[pos] = inv;
    }
#endif

    for (uint cb = 0; cb < C; cb += 32) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            uint i = (cb / 4) + j;
            uint c = cb + ly + j * 4;
            tile[lx][ly + j * 4] = T(vals[i] * inv * nw[c] + nb[c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 2; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / 32, c = idx % 32;
            ulong gp = pos0 + r;
            if (gp < M)
                *reinterpret_cast<device vec<T, 4>*>(out + gp * C + cb + c) =
                    *reinterpret_cast<threadgroup vec<T, 4>*>(tile[r] + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# Register-lean channel-first LayerNorm backward: x [C, M], dmn [M, C] -> dx [C, M] + partial dNw/dNb.
# Transposes P positions at a time in threadgroup memory so each simdgroup reduces 1 row across 32 lanes
# (K = ceil(C/32) registers per thread, zero register spill) with coalesced DRAM access on both layouts.
LN_CHFIRST_BWD = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint g = threadgroup_position_in_grid.y;
    const uint groups = threadgroups_per_grid.y;
    const ulong M = x_shape[1];
    constexpr uint P = (C <= 128) ? 32u : ((C <= 256) ? 16u : 8u);
    constexpr uint PITCH = C + 4u;
    constexpr uint K = (C + 31u) / 32u;
    constexpr bool Aligned = (C % 32u) == 0u;
    const uint ntiles = uint((M + P - 1UL) / P);
    const uint base_t = ntiles / groups;
    const uint rem_t = ntiles % groups;
    const uint t0 = g * base_t + min(g, rem_t);
    const uint t1 = t0 + base_t + (g < rem_t ? 1u : 0u);

    float nw_reg[K];
    float dnw_acc[K];
    float dnb_acc[K];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32u;
        nw_reg[i] = (Aligned || c < C) ? nw[c] : 0.0f;
        dnw_acc[i] = 0.0f;
        dnb_acc[i] = 0.0f;
    }

    alignas(16) threadgroup float x_tile[P * PITCH];

    for (uint tb = t0; tb < t1; ++tb) {
        const ulong pos0 = ulong(tb) * P;
        if ((M & 3UL) == 0UL && pos0 + P <= M) {
            constexpr uint P4 = P >> 2;
            for (uint idx = tid; idx < C * P4; idx += 128u) {
                uint c = idx / P4;
                uint p = (idx % P4) << 2;
                vec<InT, 4> xv = *reinterpret_cast<const device vec<InT, 4>*>(x + ulong(c) * M + pos0 + p);
                x_tile[(p + 0u) * PITCH + c] = float(xv[0]);
                x_tile[(p + 1u) * PITCH + c] = float(xv[1]);
                x_tile[(p + 2u) * PITCH + c] = float(xv[2]);
                x_tile[(p + 3u) * PITCH + c] = float(xv[3]);
            }
        } else {
            for (uint idx = tid; idx < C * P; idx += 128u) {
                uint c = idx / P;
                uint p = idx % P;
                ulong gp = pos0 + p;
                x_tile[p * PITCH + c] = gp < M ? float(x[ulong(c) * M + gp]) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint r = sg; r < P; r += 4u) {
            ulong gp = pos0 + r;
            if (gp < M) {
                const ulong dmn_base = gp * C;
                const float m = mean[gp];
                const float inv = rstd[gp];
                float xhat[K];
                float dyw[K];
                float s1 = 0.0f;
                float s2 = 0.0f;
                #pragma clang loop unroll(full)
                for (uint i = 0; i < K; ++i) {
                    uint c = lane + i * 32u;
                    if (Aligned || c < C) {
                        float xh = (x_tile[r * PITCH + c] - m) * inv;
                        float dy = float(dmn[dmn_base + c]);
                        float dw = dy * nw_reg[i];
                        xhat[i] = xh;
                        dyw[i] = dw;
                        dnw_acc[i] += dy * xh;
                        dnb_acc[i] += dy;
                        s1 += dw;
                        s2 += dw * xh;
                    }
                }
                float c1 = simd_sum(s1) * (1.0f / float(C));
                float c2 = simd_sum(s2) * (1.0f / float(C));
                #pragma clang loop unroll(full)
                for (uint i = 0; i < K; ++i) {
                    uint c = lane + i * 32u;
                    if (Aligned || c < C) {
                        x_tile[r * PITCH + c] = (dyw[i] - c1 - xhat[i] * c2) * inv;
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if ((M & 3UL) == 0UL && pos0 + P <= M) {
            constexpr uint P4 = P >> 2;
            for (uint idx = tid; idx < C * P4; idx += 128u) {
                uint c = idx / P4;
                uint p = (idx % P4) << 2;
                *reinterpret_cast<device vec<OutT, 4>*>(dx + ulong(c) * M + pos0 + p) = vec<OutT, 4>(
                    OutT(x_tile[(p + 0u) * PITCH + c]),
                    OutT(x_tile[(p + 1u) * PITCH + c]),
                    OutT(x_tile[(p + 2u) * PITCH + c]),
                    OutT(x_tile[(p + 3u) * PITCH + c])
                );
            }
        } else {
            for (uint idx = tid; idx < C * P; idx += 128u) {
                uint c = idx / P;
                uint p = idx % P;
                ulong gp = pos0 + p;
                if (gp < M) dx[ulong(c) * M + gp] = OutT(x_tile[p * PITCH + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32u;
        if (Aligned || c < C) x_tile[sg * PITCH + c] = dnw_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) {
            uint c = lane + i * 32u;
            if (Aligned || c < C) {
                dnw_partial[ulong(g) * C + c] =
                    x_tile[0 * PITCH + c] + x_tile[1 * PITCH + c] + x_tile[2 * PITCH + c] + x_tile[3 * PITCH + c];
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32u;
        if (Aligned || c < C) x_tile[sg * PITCH + c] = dnb_acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < K; ++i) {
            uint c = lane + i * 32u;
            if (Aligned || c < C) {
                dnb_partial[ulong(g) * C + c] =
                    x_tile[0 * PITCH + c] + x_tile[1 * PITCH + c] + x_tile[2 * PITCH + c] + x_tile[3 * PITCH + c];
            }
        }
    }
"""

# Fused vectorized TriMul output gate backward using out_no_res = p_out * sigmoid(g_out):
# dp_out = dout * s, dg_out = dout * out_no_res * (1 - s). Eliminates recomputing p_out.
TRIMUL_OUT_GATE_BWD_FROM_OUT = """
    const ulong idx = (ulong(thread_position_in_grid.y) * 65536UL + ulong(thread_position_in_grid.x)) * 4UL;
    const ulong total = ulong(dout_shape[0]) * ulong(dout_shape[1]);
    if (idx >= total) return;
    if (idx + 4UL <= total) {
        vec<T, 4> ov = *reinterpret_cast<const device vec<T, 4>*>(out_no_res + idx);
        vec<T, 4> gv = *reinterpret_cast<const device vec<T, 4>*>(g_out + idx);
        vec<T, 4> dv = *reinterpret_cast<const device vec<T, 4>*>(dout + idx);
        vec<T, 4> dpv, dgv;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            float o = float(ov[i]);
            float g = float(gv[i]);
            float d = float(dv[i]);
            float s = 1.0f / (1.0f + exp(-g));
            dpv[i] = T(d * s);
            dgv[i] = T(d * o * (1.0f - s));
        }
        *reinterpret_cast<device vec<T, 4>*>(dp_out + idx) = dpv;
        *reinterpret_cast<device vec<T, 4>*>(dg_out + idx) = dgv;
    } else {
        for (ulong k = idx; k < total; ++k) {
            float o = float(out_no_res[k]);
            float g = float(g_out[k]);
            float d = float(dout[k]);
            float s = 1.0f / (1.0f + exp(-g));
            dp_out[k] = T(d * s);
            dg_out[k] = T(d * o * (1.0f - s));
        }
    }
"""

# Coalesced TriMul input gate + unpack backward using packed = p_in * sigmoid(g_in) * mask:
# dp_in = dab * s * m, dg_in = dab * ab * (1 - s). Eliminates recomputing p_in completely!
# Requires 2*C % 32 == 0 (C % 16 == 0). Grid: (128 * ceil(M/32), 2C/32, 1), threadgroup: (128, 1, 1).
TRIMUL_IN_GATE_BWD_FROM_AB = """
    const uint tid = thread_index_in_threadgroup;
    const ulong pos0 = ulong(threadgroup_position_in_grid.x) * 32UL;
    const uint c0 = threadgroup_position_in_grid.y * 32u;
    const ulong M = g_in_shape[0];
    const uint C2 = g_in_shape[1];
    const uint C4 = C2 << 1;
    const uint C_HALF = C2 >> 1;

    alignas(16) threadgroup T tile_d[32][36];
    alignas(16) threadgroup T tile_ab[32][36];
    if ((M & 3UL) == 0UL && pos0 + 32UL <= M) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 2u; ++t) {
            uint idx = tid + t * 128u;
            uint c = idx >> 3;
            uint p = (idx & 7u) << 2;
            uint ch_abs = c0 + c;
            bool is_b = ch_abs >= C_HALF;
            uint ch = is_b ? (ch_abs - C_HALF) : ch_abs;
            const device T* src = is_b ? db : da;
            vec<T, 4> dv = *reinterpret_cast<const device vec<T, 4>*>(src + ulong(ch) * M + pos0 + p);
            vec<T, 4> av = *reinterpret_cast<const device vec<T, 4>*>(packed + ulong(ch_abs) * M + pos0 + p);
            tile_d[p + 0u][c] = dv[0];
            tile_d[p + 1u][c] = dv[1];
            tile_d[p + 2u][c] = dv[2];
            tile_d[p + 3u][c] = dv[3];
            tile_ab[p + 0u][c] = av[0];
            tile_ab[p + 1u][c] = av[1];
            tile_ab[p + 2u][c] = av[2];
            tile_ab[p + 3u][c] = av[3];
        }
    } else {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 8u; ++t) {
            uint idx = tid + t * 128u;
            uint c = idx >> 5;
            uint p = idx & 31u;
            ulong gp = pos0 + p;
            uint ch_abs = c0 + c;
            bool is_b = ch_abs >= C_HALF;
            uint ch = is_b ? (ch_abs - C_HALF) : ch_abs;
            const device T* src = is_b ? db : da;
            tile_d[p][c] = gp < M ? src[ulong(ch) * M + gp] : T(0);
            tile_ab[p][c] = gp < M ? packed[ulong(ch_abs) * M + gp] : T(0);
        }
    }
    threadgroup float mask_s[32];
    if constexpr (HasMask) {
        if (tid < 32u) {
            ulong gp = pos0 + tid;
            mask_s[tid] = gp < M ? float(mask[gp]) : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 2u; ++t) {
        uint idx = (tid + t * 128u) * 4u;
        uint p = idx >> 5;
        uint c = idx & 31u;
        ulong gp = pos0 + p;
        if (gp < M) {
            vec<T, 4> dab = *reinterpret_cast<threadgroup vec<T, 4>*>(tile_d[p] + c);
            vec<T, 4> ab = *reinterpret_cast<threadgroup vec<T, 4>*>(tile_ab[p] + c);
            vec<T, 4> gv = *reinterpret_cast<const device vec<T, 4>*>(g_in + gp * C2 + c0 + c);
            float m = HasMask ? mask_s[p] : 1.0f;
            vec<T, 4> dpv, dgv;
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                float d = float(dab[i]);
                float a = float(ab[i]);
                float gf = float(gv[i]);
                float s = 1.0f / (1.0f + exp(-gf));
                dpv[i] = T(d * s * m);
                dgv[i] = T(d * a * (1.0f - s));
            }
            ulong base = gp * C4 + c0 + c;
            *reinterpret_cast<device vec<T, 4>*>(dpg_in + base) = dpv;
            *reinterpret_cast<device vec<T, 4>*>(dpg_in + base + C2) = dgv;
        }
    }
"""

# Batched 16-bit triangle contraction: A[C, N, N] @ B[C, N, N]^T (outgoing) or A^T @ B (incoming).
# Accumulates in FP32 and writes OutT (FP32 for FP16 inputs so sums over N cannot overflow before LayerNorm).
TRIMUL_BMM_FP16_TO_FP32 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ch = threadgroup_position_in_grid.z;
    const uint tg_r = threadgroup_position_in_grid.y * 64;
    const uint tg_c = threadgroup_position_in_grid.x * 64;
    const ulong N = packed_shape[1];
    const uint C_HALF = packed_shape[0] / 2;
    const uint sg_r = (sg / 2) * 32;
    const uint sg_c = (sg % 2) * 32;
    const ulong plane = N * N;
    const device T* A = packed + ch * plane;
    const device T* B = packed + (C_HALF + ch) * plane;
    device OutT* O = out + ch * plane;

    constexpr uint BK = 32;
    constexpr uint PITCH = Outgoing ? (BK + 8) : (64 + 8);
    constexpr uint SMEM_ELEMS = Outgoing ? (64 * PITCH) : (BK * PITCH);
    alignas(16) threadgroup T As[SMEM_ELEMS];
    alignas(16) threadgroup T Bs[SMEM_ELEMS];

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool full_r = (tg_r + 64 <= N);
    const bool full_c = (tg_c + 64 <= N);
    const bool n_div4 = ((N & 3) == 0);

    for (uint k = 0; k < N; k += BK) {
        const bool full_k = (k + BK <= N);
        if (full_r && full_c && full_k && n_div4) {
            if constexpr (Outgoing) {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; ++t) {
                    uint idx = (tid + t * 128) * 4;
                    uint r = idx / BK, c = idx % BK;
                    *reinterpret_cast<threadgroup vec<T, 4>*>(As + r * PITCH + c) =
                        *reinterpret_cast<const device vec<T, 4>*>(A + (tg_r + r) * N + k + c);
                    *reinterpret_cast<threadgroup vec<T, 4>*>(Bs + r * PITCH + c) =
                        *reinterpret_cast<const device vec<T, 4>*>(B + (tg_c + r) * N + k + c);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 4; ++t) {
                    uint idx = (tid + t * 128) * 4;
                    uint r = idx / 64, c = idx % 64;
                    *reinterpret_cast<threadgroup vec<T, 4>*>(As + r * PITCH + c) =
                        *reinterpret_cast<const device vec<T, 4>*>(A + (k + r) * N + tg_r + c);
                    *reinterpret_cast<threadgroup vec<T, 4>*>(Bs + r * PITCH + c) =
                        *reinterpret_cast<const device vec<T, 4>*>(B + (k + r) * N + tg_c + c);
                }
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 16; ++t) {
                uint idx = tid + t * 128;
                if constexpr (Outgoing) {
                    uint r = idx / BK, c = idx % BK;
                    uint ar = tg_r + r, ac = k + c;
                    As[r * PITCH + c] = (ar < N && ac < N) ? A[ar * N + ac] : T(0);
                    uint br = tg_c + r, bc = k + c;
                    Bs[r * PITCH + c] = (br < N && bc < N) ? B[br * N + bc] : T(0);
                } else {
                    uint r = idx / 64, c = idx % 64;
                    uint ar = k + r, ac = tg_r + c;
                    As[r * PITCH + c] = (ar < N && ac < N) ? A[ar * N + ac] : T(0);
                    uint br = k + r, bc = tg_c + c;
                    Bs[r * PITCH + c] = (br < N && bc < N) ? B[br * N + bc] : T(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<T, 8, 8> a_m[4], b_m[4];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                if constexpr (Outgoing) {
                    simdgroup_load(a_m[i], As + (sg_r + i * 8) * PITCH + kk, PITCH);
                    simdgroup_load(b_m[i], Bs + (sg_c + i * 8) * PITCH + kk, PITCH, ulong2(0), true);
                } else {
                    simdgroup_load(a_m[i], As + kk * PITCH + (sg_r + i * 8), PITCH, ulong2(0), true);
                    simdgroup_load(b_m[i], Bs + kk * PITCH + (sg_c + i * 8), PITCH);
                }
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a_m[i], b_m[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_r && full_c) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                if constexpr (is_same_v<OutT, float>) {
                    simdgroup_store(acc[i][j], O + (tg_r + sg_r + i * 8) * N + tg_c + sg_c + j * 8, N);
                } else {
                    simdgroup_matrix<OutT, 8, 8> o_m;
                    o_m.thread_elements()[0] = OutT(acc[i][j].thread_elements()[0]);
                    o_m.thread_elements()[1] = OutT(acc[i][j].thread_elements()[1]);
                    simdgroup_store(o_m, O + (tg_r + sg_r + i * 8) * N + tg_c + sg_c + j * 8, N);
                }
            }
    } else {
        threadgroup float* scratch = reinterpret_cast<threadgroup float*>(As) + sg * 64;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], scratch, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint lane = tid & 31;
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 2; ++t) {
                    uint idx = lane + t * 32;
                    uint gr = tg_r + sg_r + i * 8 + idx / 8;
                    uint gc = tg_c + sg_c + j * 8 + idx % 8;
                    if (gr < N && gc < N) O[gr * N + gc] = OutT(scratch[idx]);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
"""

# Fused 16-bit SwiGLU up-projection + SiLU*gate (strict FP32 accumulation).
# Computes G[M, H] = silu(X @ W1^T) * (X @ W2^T) without materializing [M, 2H].
SWIGLU_UP_GATE_FP16 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_m = threadgroup_position_in_grid.y * 64;
    const uint tg_h = threadgroup_position_in_grid.x * 32;
    const uint M = X_shape[0];
    const uint sg_r = (sg / 2) * 32;
    const uint sg_c = (sg % 2) * 16;

    using TileT = conditional_t<NativeTile, T, float>;
    constexpr uint BK = NativeTile ? 32 : 16;
    constexpr uint PITCH = NativeTile ? 40 : 20;
    struct TileBufs {
        TileT As[64 * PITCH];
        TileT W1s[32 * PITCH];
        TileT W2s[32 * PITCH];
    };
    union SharedMem {
        TileBufs tiles;
        TileT out_buf[64 * 32];
    };
    alignas(16) threadgroup SharedMem smem;

    simdgroup_matrix<float, 8, 8> acc_a[4][2];
    simdgroup_matrix<float, 8, 8> acc_b[4][2];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            acc_a[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_b[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    constexpr uint A_ITERS = (64 * BK) / 512;
    constexpr uint W_ITERS = (32 * BK) / 512;

    for (uint k = 0; k < K_DIM; k += BK) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < A_ITERS; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / BK, c = idx % BK;
            ulong gr = tg_m + r;
            vec<T, 4> xv = gr < M
                ? *reinterpret_cast<const device vec<T, 4>*>(X + gr * K_DIM + k + c)
                : vec<T, 4>(0);
            *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.tiles.As + r * PITCH + c) = vec<TileT, 4>(xv);
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < W_ITERS; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / BK, c = idx % BK;
            vec<T, 4> w1v = *reinterpret_cast<const device vec<T, 4>*>(W12 + ulong(tg_h + r) * K_DIM + k + c);
            vec<T, 4> w2v = *reinterpret_cast<const device vec<T, 4>*>(W12 + ulong(H_DIM + tg_h + r) * K_DIM + k + c);
            *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.tiles.W1s + r * PITCH + c) = vec<TileT, 4>(w1v);
            *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.tiles.W2s + r * PITCH + c) = vec<TileT, 4>(w2v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<TileT, 8, 8> x_m[4], w1_m[2], w2_m[2];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                simdgroup_load(x_m[i], smem.tiles.As + (sg_r + i * 8) * PITCH + kk, PITCH);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                simdgroup_load(w1_m[j], smem.tiles.W1s + (sg_c + j * 8) * PITCH + kk, PITCH, ulong2(0), true);
                simdgroup_load(w2_m[j], smem.tiles.W2s + (sg_c + j * 8) * PITCH + kk, PITCH, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc_a[i][j], x_m[i], w1_m[j], acc_a[i][j]);
                    simdgroup_multiply_accumulate(acc_b[i][j], x_m[i], w2_m[j], acc_b[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (NativeTile) {
        if (tg_m + 64 <= M) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) {
                    simdgroup_matrix<T, 8, 8> g_m;
                    float a0 = acc_a[i][j].thread_elements()[0];
                    float a1 = acc_a[i][j].thread_elements()[1];
                    float b0 = acc_b[i][j].thread_elements()[0];
                    float b1 = acc_b[i][j].thread_elements()[1];
                    g_m.thread_elements()[0] = T((a0 / (1.0f + exp(-a0))) * b0);
                    g_m.thread_elements()[1] = T((a1 / (1.0f + exp(-a1))) * b1);
                    simdgroup_store(g_m, G + ulong(tg_m + sg_r + i * 8) * H_DIM + tg_h + sg_c + j * 8, H_DIM);
                }
            return;
        }
    }
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            simdgroup_matrix<TileT, 8, 8> g_m;
            float a0 = acc_a[i][j].thread_elements()[0];
            float a1 = acc_a[i][j].thread_elements()[1];
            float b0 = acc_b[i][j].thread_elements()[0];
            float b1 = acc_b[i][j].thread_elements()[1];
            g_m.thread_elements()[0] = TileT((a0 / (1.0f + exp(-a0))) * b0);
            g_m.thread_elements()[1] = TileT((a1 / (1.0f + exp(-a1))) * b1);
            simdgroup_store(g_m, smem.out_buf + (sg_r + i * 8) * 32 + sg_c + j * 8, 32);
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4; ++t) {
        uint idx = (tid + t * 128) * 4;
        uint r = idx / 32, c = idx % 32;
        ulong gr = tg_m + r;
        if (gr < M) {
            vec<TileT, 4> gv = *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.out_buf + idx);
            *reinterpret_cast<device vec<T, 4>*>(G + gr * H_DIM + tg_h + c) = vec<T, 4>(gv);
        }
    }
"""

# Fused 16-bit SwiGLU up-projection recompute + gate backward (strict FP32 accumulation).
# Recomputes (a, b) = X @ W12^T in registers without materializing [M, 2H], then writes
# dAB [M, 2H] (and optionally G [M, H] when HPF_SAVE_G is defined).
SWIGLU_BWD_UP_GATE_FP16 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_m = threadgroup_position_in_grid.y * 64;
    const uint tg_h = threadgroup_position_in_grid.x * 32;
    const uint M = X_shape[0];
    const uint sg_r = (sg / 2) * 32;
    const uint sg_c = (sg % 2) * 16;

    using TileT = conditional_t<NativeTile, T, float>;
    constexpr uint BK = NativeTile ? 32 : 16;
    constexpr uint PITCH = NativeTile ? 40 : 20;
    struct TileBufs {
        TileT As[64 * PITCH];
        TileT W1s[32 * PITCH];
        TileT W2s[32 * PITCH];
    };
    union SharedMem {
        TileBufs tiles;
        TileT buf[64 * 32];
    };
    alignas(16) threadgroup SharedMem smem;

    simdgroup_matrix<float, 8, 8> acc_a[4][2];
    simdgroup_matrix<float, 8, 8> acc_b[4][2];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            acc_a[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_b[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    constexpr uint A_ITERS = (64 * BK) / 512;
    constexpr uint W_ITERS = (32 * BK) / 512;

    for (uint k = 0; k < K_DIM; k += BK) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < A_ITERS; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / BK, c = idx % BK;
            ulong gr = tg_m + r;
            vec<T, 4> xv = gr < M
                ? *reinterpret_cast<const device vec<T, 4>*>(X + gr * K_DIM + k + c)
                : vec<T, 4>(0);
            *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.tiles.As + r * PITCH + c) = vec<TileT, 4>(xv);
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < W_ITERS; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / BK, c = idx % BK;
            vec<T, 4> w1v = *reinterpret_cast<const device vec<T, 4>*>(W12 + ulong(tg_h + r) * K_DIM + k + c);
            vec<T, 4> w2v = *reinterpret_cast<const device vec<T, 4>*>(W12 + ulong(H_DIM + tg_h + r) * K_DIM + k + c);
            *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.tiles.W1s + r * PITCH + c) = vec<TileT, 4>(w1v);
            *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.tiles.W2s + r * PITCH + c) = vec<TileT, 4>(w2v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<TileT, 8, 8> x_m[4], w1_m[2], w2_m[2];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                simdgroup_load(x_m[i], smem.tiles.As + (sg_r + i * 8) * PITCH + kk, PITCH);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                simdgroup_load(w1_m[j], smem.tiles.W1s + (sg_c + j * 8) * PITCH + kk, PITCH, ulong2(0), true);
                simdgroup_load(w2_m[j], smem.tiles.W2s + (sg_c + j * 8) * PITCH + kk, PITCH, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc_a[i][j], x_m[i], w1_m[j], acc_a[i][j]);
                    simdgroup_multiply_accumulate(acc_b[i][j], x_m[i], w2_m[j], acc_b[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if constexpr (NativeTile) {
        if (tg_m + 64 <= M) {
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) {
                    simdgroup_matrix<T, 8, 8> dg_m, da_m, db_m;
#ifdef HPF_SAVE_G
                    simdgroup_matrix<T, 8, 8> g_m;
#endif
                    ulong r0 = tg_m + sg_r + i * 8;
                    ulong c0 = tg_h + sg_c + j * 8;
                    simdgroup_load(dg_m, dG + r0 * H_DIM + c0, H_DIM);
                    #pragma clang loop unroll(full)
                    for (int e = 0; e < 2; ++e) {
                        float a = acc_a[i][j].thread_elements()[e];
                        float b = acc_b[i][j].thread_elements()[e];
                        float gg = float(dg_m.thread_elements()[e]);
                        float s = 1.0f / (1.0f + exp(-a));
                        float silu = a * s;
                        da_m.thread_elements()[e] = T(gg * b * (s + silu * (1.0f - s)));
                        db_m.thread_elements()[e] = T(gg * silu);
#ifdef HPF_SAVE_G
                        g_m.thread_elements()[e] = T(silu * b);
#endif
                    }
                    simdgroup_store(da_m, dAB + r0 * (2 * H_DIM) + c0, 2 * H_DIM);
                    simdgroup_store(db_m, dAB + r0 * (2 * H_DIM) + H_DIM + c0, 2 * H_DIM);
#ifdef HPF_SAVE_G
                    simdgroup_store(g_m, G + r0 * H_DIM + c0, H_DIM);
#endif
                }
            return;
        }
    }

    // Tail or non-NativeTile path: stage dG into smem.buf, compute da/db/g in registers,
    // and stream each output tile sequentially through smem.buf.
    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4; ++t) {
        uint idx = (tid + t * 128) * 4;
        uint r = idx / 32, c = idx % 32;
        ulong gr = tg_m + r;
        vec<T, 4> dgv = gr < M
            ? *reinterpret_cast<const device vec<T, 4>*>(dG + gr * H_DIM + tg_h + c)
            : vec<T, 4>(0);
        *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.buf + idx) = vec<TileT, 4>(dgv);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_matrix<TileT, 8, 8> da_m[4][2], db_m[4][2];
#ifdef HPF_SAVE_G
    simdgroup_matrix<TileT, 8, 8> g_m[4][2];
#endif
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            simdgroup_matrix<TileT, 8, 8> dg_m;
            simdgroup_load(dg_m, smem.buf + (sg_r + i * 8) * 32 + sg_c + j * 8, 32);
            #pragma clang loop unroll(full)
            for (int e = 0; e < 2; ++e) {
                float a = acc_a[i][j].thread_elements()[e];
                float b = acc_b[i][j].thread_elements()[e];
                float gg = float(dg_m.thread_elements()[e]);
                float s = 1.0f / (1.0f + exp(-a));
                float silu = a * s;
                da_m[i][j].thread_elements()[e] = TileT(gg * b * (s + silu * (1.0f - s)));
                db_m[i][j].thread_elements()[e] = TileT(gg * silu);
#ifdef HPF_SAVE_G
                g_m[i][j].thread_elements()[e] = TileT(silu * b);
#endif
            }
        }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #define HPF_FLUSH_TILE(MAT, DST, ROW_STRIDE, COL_OFF) do { \\
        _Pragma("clang loop unroll(full)") \\
        for (int i = 0; i < 4; ++i) \\
            for (int j = 0; j < 2; ++j) \\
                simdgroup_store(MAT[i][j], smem.buf + (sg_r + i * 8) * 32 + sg_c + j * 8, 32); \\
        threadgroup_barrier(mem_flags::mem_threadgroup); \\
        _Pragma("clang loop unroll(full)") \\
        for (uint t = 0; t < 4; ++t) { \\
            uint idx = (tid + t * 128) * 4; \\
            uint r = idx / 32, c = idx % 32; \\
            ulong gr = tg_m + r; \\
            if (gr < M) { \\
                vec<TileT, 4> v = *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.buf + idx); \\
                *reinterpret_cast<device vec<T, 4>*>(DST + gr * (ROW_STRIDE) + (COL_OFF) + tg_h + c) = vec<T, 4>(v); \\
            } \\
        } \\
    } while (0)

    HPF_FLUSH_TILE(da_m, dAB, 2 * H_DIM, 0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    HPF_FLUSH_TILE(db_m, dAB, 2 * H_DIM, H_DIM);
#ifdef HPF_SAVE_G
    threadgroup_barrier(mem_flags::mem_threadgroup);
    HPF_FLUSH_TILE(g_m, G, H_DIM, 0);
#endif
    #undef HPF_FLUSH_TILE
"""

# Fast FP16 NT GEMM (strict FP32 accumulation) with optional fused residual (+ update) epilogue.
GEMM_RESIDUAL_FP16 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tg_m = threadgroup_position_in_grid.y * 64;
    const uint tg_n = threadgroup_position_in_grid.x * 64;
    const uint M = G_shape[0];
    const uint sg_r = (sg / 2) * 32;
    const uint sg_c = (sg % 2) * 32;

    alignas(16) threadgroup half Gs[64 * 40];
    alignas(16) threadgroup half Ws[64 * 40];

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < K_DIM; k += 32) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 4; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / 32, c = idx % 32;
            ulong gr = tg_m + r;
            *reinterpret_cast<threadgroup half4*>(Gs + r * 40 + c) =
                gr < M ? *reinterpret_cast<const device half4*>(G + gr * K_DIM + k + c) : half4(0);
            *reinterpret_cast<threadgroup half4*>(Ws + r * 40 + c) =
                *reinterpret_cast<const device half4*>(W + (tg_n + r) * K_DIM + k + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> g_m[4], w_m[4];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                simdgroup_load(g_m[i], Gs + (sg_r + i * 8) * 40 + kk, 40);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j)
                simdgroup_load(w_m[j], Ws + (sg_c + j * 8) * 40 + kk, 40, ulong2(0), true);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], g_m[i], w_m[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup half* my_buf = (sg < 2 ? Gs : Ws) + (sg % 2) * 1024;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            simdgroup_matrix<half, 8, 8> o_m;
            o_m.thread_elements()[0] = half(acc[i][j].thread_elements()[0]);
            o_m.thread_elements()[1] = half(acc[i][j].thread_elements()[1]);
            simdgroup_store(o_m, my_buf + (i * 8) * 32 + j * 8, 32);
        }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 8; ++t) {
        uint idx = (lane + t * 32) * 4;
        uint r = idx / 32, c = idx % 32;
        ulong gr = tg_m + sg_r + r;
        if (gr < M) {
            ulong off = gr * N_DIM + tg_n + sg_c + c;
            half4 val = *reinterpret_cast<threadgroup half4*>(my_buf + idx);
            if constexpr (HasResidual) {
                val += half4(X_res[off], X_res[off + 1], X_res[off + 2], X_res[off + 3]);
                if constexpr (HasUpdate)
                    val += half4(U_res[off], U_res[off + 1], U_res[off + 2], U_res[off + 3]);
            }
            *reinterpret_cast<device half4*>(Out + off) = val;
        }
    }
"""

# Both triangle projections apply a sigmoid gate. On input, SIMD groups reuse
# the same activation fragments for both products and pack the result for BMM.
# On output, they share a normalized tile of the channel-first BMM result.
TRIMUL_GATED_PROJECTION = """
    const uint lane = thread_index_in_simdgroup;
    const uint row = ((lane >> 1) & 3) | ((lane >> 2) & 4);
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    const uint sg = simdgroup_index_in_threadgroup;
    const ulong batch = threadgroup_position_in_grid.z;
    const ulong positions = x_shape[1];
#ifdef HPF_PACK_INPUT
    constexpr bool pack = true;
    constexpr uint col_tiles = 4;
    constexpr uint channels = 2 * C;
    const uint first_pos = (threadgroup_position_in_grid.y * 4 + sg) * 16;
    const uint first_channel = threadgroup_position_in_grid.x * 32;
#else
    constexpr bool pack = false;
    constexpr uint col_tiles = C / (8 * Groups);
    constexpr uint channels = C;
    const uint first_pos = threadgroup_position_in_grid.y * 16;
    const uint first_channel = sg * 8 * col_tiles;
    threadgroup float norm[16][C + 4];
    for (uint i = thread_index_in_threadgroup; i < 16 * C; i += Groups * 32) {
        uint r = i % 16, c = i / 16, pos = first_pos + r;
        norm[r][c] = pos < positions ? float(mixed[(batch * C + c) * positions + pos]) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = sg; r < 16; r += Groups) {
        float sample[C / 32], sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < C / 32; ++i) {
            sample[i] = norm[r][i * 32 + lane];
            sum += sample[i];
        }
        float mean = simd_sum(sum) / float(C);
        float squares = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < C / 32; ++i) {
            sample[i] -= mean;
            squares += sample[i] * sample[i];
        }
        float inv = rsqrt(simd_sum(squares) / float(C) + eps);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < C / 32; ++i) {
            uint c = i * 32 + lane;
            norm[r][c] = float(T(sample[i] * inv * nw[c] + nb[c]));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#endif

    simdgroup_float8x8 signal[2][col_tiles], gate[2][col_tiles];
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < col_tiles; ++j) {
            signal[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            gate[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }
    #pragma clang loop unroll(full)
    for (uint k = 0; k < C; k += 8) {
        simdgroup_float8x8 input[2], gate_input[2];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            uint pos = first_pos + i * 8 + row;
            ulong offset = (batch * positions + pos) * C + k + col;
            gate_input[i].thread_elements()[0] = pos < positions ? float(x[offset]) : 0.0f;
            gate_input[i].thread_elements()[1] = pos < positions ? float(x[offset + 1]) : 0.0f;
#ifdef HPF_PACK_INPUT
            input[i] = gate_input[i];
#else
            input[i].thread_elements()[0] = norm[i * 8 + row][k + col];
            input[i].thread_elements()[1] = norm[i * 8 + row][k + col + 1];
#endif
        }
        #pragma clang loop unroll(full)
        for (uint j = 0; j < col_tiles; ++j) {
            uint offset = (k + row) * channels + first_channel + j * 8 + col;
            simdgroup_float8x8 p, g;
            p.thread_elements()[0] = wp[offset];
            p.thread_elements()[1] = wp[offset + 1];
            g.thread_elements()[0] = wg[offset];
            g.thread_elements()[1] = wg[offset + 1];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                simdgroup_multiply_accumulate(signal[i][j], input[i], p, signal[i][j]);
                simdgroup_multiply_accumulate(gate[i][j], gate_input[i], g, gate[i][j]);
            }
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < 2; ++i) {
        uint tile_pos = first_pos + i * 8;
        uint pos = tile_pos + row;
        float m = 1.0f;
#ifdef HPF_PACK_INPUT
        if (HasMask && pos < positions) m = mask[batch * positions + pos];
#endif
        #pragma clang loop unroll(full)
        for (uint j = 0; j < col_tiles; ++j) {
            uint channel = first_channel + j * 8;
            simdgroup_matrix<T, 8, 8> result;
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 2; ++t) {
                float p = signal[i][j].thread_elements()[t], g = gate[i][j].thread_elements()[t];
                result.thread_elements()[t] = T((p / (1.0f + exp(-g))) * m);
            }
            if constexpr (pack) {
                device T* plane = out + (batch * channels + channel) * positions;
                if (tile_pos + 8 <= positions) {
                    simdgroup_store(result, plane + tile_pos, positions, ulong2(0), true);
                } else if (pos < positions) {
                    plane[col * positions + pos] = result.thread_elements()[0];
                    plane[(col + 1) * positions + pos] = result.thread_elements()[1];
                }
            } else {
                if (tile_pos + 8 <= positions) {
                    simdgroup_store(result, out + (batch * positions + tile_pos) * C + channel, C);
                } else if (pos < positions) {
                    ulong offset = (batch * positions + pos) * C + channel + col;
                    out[offset] = result.thread_elements()[0];
                    out[offset + 1] = result.thread_elements()[1];
                }
            }
        }
    }
"""

# Fused 16-bit TriMul input projection + sigmoid gating + masking + transpose into [2C, N*N].
TRIMUL_IN_PACK_FP16 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_m = threadgroup_position_in_grid.x * 64;
    const uint tg_c = threadgroup_position_in_grid.y * 32;
    const ulong M = X_shape[0];
    const uint sg_r = (sg / 2) * 32;
    const uint sg_c = (sg % 2) * 16;

    using TileT = conditional_t<NativeTile, T, float>;
    constexpr uint BK = NativeTile ? 32 : 16;
    constexpr uint PITCH = NativeTile ? 40 : 20;
    struct TileBufs {
        TileT As[64 * PITCH];
        TileT Wps[32 * PITCH];
        TileT Wgs[32 * PITCH];
    };
    struct OutBufs {
        TileT vals[64 * 36];
        TileT mask_s[64];
    };
    union SharedMem {
        TileBufs tiles;
        OutBufs out;
    };
    alignas(16) threadgroup SharedMem smem;

    simdgroup_matrix<float, 8, 8> acc_p[4][2];
    simdgroup_matrix<float, 8, 8> acc_g[4][2];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            acc_p[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    constexpr uint A_ITERS = (64 * BK) / 512;
    constexpr uint W_ITERS = (32 * BK) / 512;

    for (uint k = 0; k < K_DIM; k += BK) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < A_ITERS; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / BK, c = idx % BK;
            ulong gr = tg_m + r;
            vec<T, 4> xv = gr < M
                ? *reinterpret_cast<const device vec<T, 4>*>(X + gr * K_DIM + k + c)
                : vec<T, 4>(0);
            *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.tiles.As + r * PITCH + c) = vec<TileT, 4>(xv);
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < W_ITERS; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / BK, c = idx % BK;
            vec<T, 4> wpv = *reinterpret_cast<const device vec<T, 4>*>(Wp + ulong(tg_c + r) * K_DIM + k + c);
            vec<T, 4> wgv = *reinterpret_cast<const device vec<T, 4>*>(Wg + ulong(tg_c + r) * K_DIM + k + c);
            *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.tiles.Wps + r * PITCH + c) = vec<TileT, 4>(wpv);
            *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.tiles.Wgs + r * PITCH + c) = vec<TileT, 4>(wgv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<TileT, 8, 8> x_m[4], wp_m[2], wg_m[2];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                simdgroup_load(x_m[i], smem.tiles.As + (sg_r + i * 8) * PITCH + kk, PITCH);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                simdgroup_load(wp_m[j], smem.tiles.Wps + (sg_c + j * 8) * PITCH + kk, PITCH, ulong2(0), true);
                simdgroup_load(wg_m[j], smem.tiles.Wgs + (sg_c + j * 8) * PITCH + kk, PITCH, ulong2(0), true);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc_p[i][j], x_m[i], wp_m[j], acc_p[i][j]);
                    simdgroup_multiply_accumulate(acc_g[i][j], x_m[i], wg_m[j], acc_g[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            simdgroup_matrix<TileT, 8, 8> v_m;
            float p0 = acc_p[i][j].thread_elements()[0];
            float p1 = acc_p[i][j].thread_elements()[1];
            float g0 = acc_g[i][j].thread_elements()[0];
            float g1 = acc_g[i][j].thread_elements()[1];
            v_m.thread_elements()[0] = TileT(p0 / (1.0f + exp(-g0)));
            v_m.thread_elements()[1] = TileT(p1 / (1.0f + exp(-g1)));
            simdgroup_store(v_m, smem.out.vals + (sg_r + i * 8) * 36 + sg_c + j * 8, 36);
        }
    if (HasMask && tid < 64) {
        uint gr = tg_m + tid;
        smem.out.mask_s[tid] = gr < M ? TileT(mask[gr]) : TileT(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4; ++t) {
        uint idx = tid + t * 128;
        uint c = idx / 16;
        uint p4 = (idx % 16) * 4;
        uint gp = tg_m + p4;
        if ((M & 3) == 0 && gp + 4 <= M) {
            vec<TileT, 4> vals = vec<TileT, 4>(
                smem.out.vals[(p4 + 0) * 36 + c],
                smem.out.vals[(p4 + 1) * 36 + c],
                smem.out.vals[(p4 + 2) * 36 + c],
                smem.out.vals[(p4 + 3) * 36 + c]
            );
            if (HasMask) vals *= *reinterpret_cast<threadgroup vec<TileT, 4>*>(smem.out.mask_s + p4);
            *reinterpret_cast<device vec<T, 4>*>(packed + ulong(tg_c + c) * M + gp) = vec<T, 4>(vals);
        } else {
            for (uint d = 0; d < 4; ++d) {
                if (gp + d < M) {
                    TileT v = smem.out.vals[(p4 + d) * 36 + c];
                    if (HasMask) v *= smem.out.mask_s[p4 + d];
                    packed[ulong(tg_c + c) * M + gp + d] = T(v);
                }
            }
        }
    }
"""

# Fused 2-pass 16-bit TriMul output projection + gating (+ optional residual add).
# Uses only 16 live simdgroup accumulators (Pass 1 stores to TG before Pass 2) to avoid register spills.
TRIMUL_OUT_GATE_FP16 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint tg_m = threadgroup_position_in_grid.x * 64;
    const uint tg_n = threadgroup_position_in_grid.y * 64;
    const uint M = Mn_shape[0];
    const uint sg_r = (sg / 2) * 32;
    const uint sg_c = (sg % 2) * 32;

    alignas(16) threadgroup T As[64 * 40];
    alignas(16) threadgroup T Ws[64 * 40];
    alignas(16) threadgroup T Pbuf[64 * 64];

    {
        simdgroup_matrix<float, 8, 8> acc[4][4];
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j)
                acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k = 0; k < K_DIM; k += 32) {
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 4; ++t) {
                uint idx = (tid + t * 128) * 4;
                uint r = idx / 32, c = idx % 32;
                ulong gr = tg_m + r;
                *reinterpret_cast<threadgroup vec<T, 4>*>(As + r * 40 + c) =
                    gr < M ? *reinterpret_cast<const device vec<T, 4>*>(Mn + gr * K_DIM + k + c) : vec<T, 4>(0);
                *reinterpret_cast<threadgroup vec<T, 4>*>(Ws + r * 40 + c) =
                    *reinterpret_cast<const device vec<T, 4>*>(Wp + (tg_n + r) * K_DIM + k + c);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_matrix<T, 8, 8> a_m[4], w_m[4];
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i) simdgroup_load(a_m[i], As + (sg_r + i * 8) * 40 + kk, 40);
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j) simdgroup_load(w_m[j], Ws + (sg_c + j * 8) * 40 + kk, 40, ulong2(0), true);
                #pragma clang loop unroll(full)
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        simdgroup_multiply_accumulate(acc[i][j], a_m[i], w_m[j], acc[i][j]);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Spill pass-1 projection to threadgroup memory before pass 2.
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<T, 8, 8> p_m;
                p_m.thread_elements()[0] = T(acc[i][j].thread_elements()[0]);
                p_m.thread_elements()[1] = T(acc[i][j].thread_elements()[1]);
                simdgroup_store(p_m, Pbuf + (sg_r + i * 8) * 64 + sg_c + j * 8, 64);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_matrix<float, 8, 8> acc_g[4][4];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k = 0; k < K_DIM; k += 32) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 4; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / 32, c = idx % 32;
            ulong gr = tg_m + r;
            *reinterpret_cast<threadgroup vec<T, 4>*>(As + r * 40 + c) =
                gr < M ? *reinterpret_cast<const device vec<T, 4>*>(Xn + gr * K_DIM + k + c) : vec<T, 4>(0);
            *reinterpret_cast<threadgroup vec<T, 4>*>(Ws + r * 40 + c) =
                *reinterpret_cast<const device vec<T, 4>*>(Wg + (tg_n + r) * K_DIM + k + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<T, 8, 8> a_m[4], w_m[4];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) simdgroup_load(a_m[i], As + (sg_r + i * 8) * 40 + kk, 40);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) simdgroup_load(w_m[j], Ws + (sg_c + j * 8) * 40 + kk, 40, ulong2(0), true);
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc_g[i][j], a_m[i], w_m[j], acc_g[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup T* my_buf = (sg < 2 ? As : Ws) + (sg % 2) * 1024;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            simdgroup_matrix<T, 8, 8> g_m;
            float g0 = acc_g[i][j].thread_elements()[0];
            float g1 = acc_g[i][j].thread_elements()[1];
            g_m.thread_elements()[0] = T(1.0f / (1.0f + exp(-g0)));
            g_m.thread_elements()[1] = T(1.0f / (1.0f + exp(-g1)));
            simdgroup_store(g_m, my_buf + (i * 8) * 32 + j * 8, 32);
        }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 8; ++t) {
        uint idx = (lane + t * 32) * 4;
        uint r = idx / 32, c = idx % 32;
        ulong gr = tg_m + sg_r + r;
        if (gr < M) {
            ulong off = gr * K_DIM + tg_n + sg_c + c;
            vec<T, 4> pval = *reinterpret_cast<threadgroup vec<T, 4>*>(Pbuf + (sg_r + r) * 64 + sg_c + c);
            vec<T, 4> gval = *reinterpret_cast<threadgroup vec<T, 4>*>(my_buf + idx);
            vec<T, 4> val = pval * gval;
            if constexpr (HasResidual)
                val += vec<T, 4>(X_res[off], X_res[off + 1], X_res[off + 2], X_res[off + 3]);
            *reinterpret_cast<device vec<T, 4>*>(out + off) = val;
        }
    }
"""

ATTENTION = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint tiles = BQ * 4;
    const uint rows = q_shape[1];
    const ulong heads = q_shape[SequenceMajor ? 3 : 2];
    const ulong sq = q_shape[SequenceMajor ? 2 : 3];
    const ulong sk = k_shape[SequenceMajor ? 2 : 3];
    const ulong width = q_shape[4];
    const ulong row = threadgroup_position_in_grid.y;
    const ulong head = threadgroup_position_in_grid.z;
    const uint query = threadgroup_position_in_grid.x * BQ;
    const ulong stride = SequenceMajor ? heads * width : width;
    const ulong q_base = row * heads * sq * width + head * (SequenceMajor ? width : sq * width);
    const ulong kv_base = row * heads * sk * width + head * (SequenceMajor ? width : sk * width);
    const ulong bias_base = (row / rows * heads + head) * sq * sk;
    const uint first = simd * 8;

    // Apple SIMD matrix fragments put two consecutive columns of one row in each lane.
    // The same row's other lanes are reached by toggling bits 0 and 3.
    const uint s = query + first + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    // Widen BF16 once while loading the tile on GPUs without Dynamic Caching (M1/M2).
    // Each query group can then reuse native FP32 matrix operands for every key/value block.
    using TileT = conditional_t<RegisterQ && !is_same_v<T, half>, float, T>;
    constexpr uint pitch = RegisterQ ? DP + 8 : DP;
    threadgroup TileT queries[RegisterQ ? 1 : BQ * DP];
    alignas(16) threadgroup TileT keys[BK * pitch];
#ifndef HPF_LSE_ONLY
    alignas(16) threadgroup TileT values[BK * pitch];
#endif
    simdgroup_matrix<TileT, 8, 8> query_registers[RegisterQ ? DP / 8 : 1];
    if constexpr (RegisterQ) {
        #pragma clang loop unroll(full)
        for (uint d = 0; d < DP; d += 8) {
            ulong offset = q_base + s * stride + d + col;
            query_registers[d / 8].thread_elements()[0] = s < sq ? TileT(q[offset]) : TileT(0);
            query_registers[d / 8].thread_elements()[1] = s < sq ? TileT(q[offset + 1]) : TileT(0);
        }
    } else {
        for (uint i = tid; i < BQ * DP; i += tiles) {
            uint pos = query + i / DP, d = i % DP;
            queries[i] = pos < sq && d < width ? q[q_base + pos * stride + d] : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    float maximum = -INFINITY, total = 0.0f;
#ifndef HPF_LSE_ONLY
    simdgroup_float8x8 numerator[DP / 8];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < DP / 8; ++d)
        numerator[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
#endif

    for (uint block = 0; block < sk; block += BK) {
        if constexpr (RegisterQ) {
            for (uint i = tid; i < BK * (DP / 4); i += tiles) {
                uint r = i / (DP / 4), d = (i % (DP / 4)) * 4;
                ulong offset = kv_base + (block + r) * stride + d;
                using Quad = vec<TileT, 4>;
                Quad key(0);
#ifndef HPF_LSE_ONLY
                Quad value(0);
#endif
                if (block + r < sk) {
                    key = Quad(k[offset], k[offset + 1], k[offset + 2], k[offset + 3]);
#ifndef HPF_LSE_ONLY
                    value = Quad(v[offset], v[offset + 1], v[offset + 2], v[offset + 3]);
#endif
                }
                *reinterpret_cast<threadgroup Quad*>(keys + r * pitch + d) = key;
#ifndef HPF_LSE_ONLY
                *reinterpret_cast<threadgroup Quad*>(values + r * pitch + d) = value;
#endif
            }
        } else {
            for (uint i = tid; i < BK * DP; i += tiles) {
                uint pos = block + i / DP, d = i % DP;
                bool valid = pos < sk && d < width;
                keys[i] = valid ? k[kv_base + pos * stride + d] : T(0);
#ifndef HPF_LSE_ONLY
                values[i] = valid ? v[kv_base + pos * stride + d] : T(0);
#endif
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SIMD group owns eight queries and computes a tile of Q @ K.T.
        simdgroup_float8x8 dots[BK / 8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < BK / 8; ++i)
            dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < DP; d += 8) {
            simdgroup_matrix<TileT, 8, 8> q_mat, k_mat;
            if constexpr (RegisterQ) q_mat = query_registers[d / 8];
            else simdgroup_load(q_mat, queries + first * DP + d, DP);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < BK / 8; ++i) {
                simdgroup_load(k_mat, keys + i * 8 * pitch + d, pitch, ulong2(0), true);
                simdgroup_multiply_accumulate(dots[i], q_mat, k_mat, dots[i]);
            }
        }

        // Keep scores, the softmax state and the value accumulators in registers.
        float lane_max = -INFINITY;
        ushort lane_nan = 0;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < BK / 8; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                uint key = block + i * 8 + col + j;
                float logit = -INFINITY;
                if (s < sq && key < sk) {
                    bool masked = HasMask && !keep[row * sk + key];
                    logit = masked ? -1e9f :
                        fma(dots[i].thread_elements()[j], scale, bias[bias_base + s * sk + key]);
                }
                dots[i].thread_elements()[j] = logit;
                lane_max = max(lane_max, logit);
                lane_nan |= ushort(isnan(logit));
            }
        }
        lane_max = max(lane_max, simd_shuffle_xor(lane_max, ushort(1)));
        lane_max = max(lane_max, simd_shuffle_xor(lane_max, ushort(8)));
        lane_nan |= simd_shuffle_xor(lane_nan, ushort(1));
        lane_nan |= simd_shuffle_xor(lane_nan, ushort(8));
        float next_max = lane_nan || isnan(maximum) ? NAN : max(maximum, lane_max);
        float rescale = maximum == -INFINITY ? 0.0f : exp(maximum - next_max);
        float lane_sum = 0.0f;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < BK / 8; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                float weight = next_max == -INFINITY ? 0.0f : exp(dots[i].thread_elements()[j] - next_max);
                dots[i].thread_elements()[j] = weight;
                lane_sum += weight;
            }
        }
        lane_sum += simd_shuffle_xor(lane_sum, ushort(1));
        lane_sum += simd_shuffle_xor(lane_sum, ushort(8));
        total = rescale * total + lane_sum;
        maximum = next_max;

#ifndef HPF_LSE_ONLY
        #pragma clang loop unroll(full)
        for (uint d = 0; d < DP / 8; ++d) {
            numerator[d].thread_elements()[0] *= rescale;
            numerator[d].thread_elements()[1] *= rescale;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < BK / 8; ++i) {
                simdgroup_matrix<TileT, 8, 8> loaded;
                simdgroup_load(loaded, values + i * 8 * pitch + d * 8, pitch);
                if constexpr (is_same_v<TileT, half>) {
                    simdgroup_matrix<half, 8, 8> p_mat;
                    p_mat.thread_elements()[0] = half(dots[i].thread_elements()[0]);
                    p_mat.thread_elements()[1] = half(dots[i].thread_elements()[1]);
                    simdgroup_multiply_accumulate(numerator[d], p_mat, loaded, numerator[d]);
                } else {
                    simdgroup_float8x8 v_mat;
                    v_mat.thread_elements()[0] = float(loaded.thread_elements()[0]);
                    v_mat.thread_elements()[1] = float(loaded.thread_elements()[1]);
                    simdgroup_multiply_accumulate(numerator[d], dots[i], v_mat, numerator[d]);
                }
            }
        }
#endif
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (s < sq) {
#ifndef HPF_LSE_ONLY
        #pragma clang loop unroll(full)
        for (uint i = 0; i < DP / 8; ++i) {
            uint d = i * 8 + col;
            if (d < width) out[q_base + s * stride + d] = T(numerator[i].thread_elements()[0] / total);
            if (d + 1 < width) out[q_base + s * stride + d + 1] = T(numerator[i].thread_elements()[1] / total);
        }
#endif
#ifndef HPF_OUTPUT_ONLY
        if (col == 0) {
            ulong index = (row * heads + head) * sq + s;
            lse[index] = total == 0.0f ? NAN : maximum + log(total);
#ifndef HPF_LSE_ONLY
            amax[index] = maximum;
#endif
        }
#endif
    }
"""

# High-throughput D=32 attention shader: 16 queries per simdgroup (4 SGs = 128 threads, BQ=64, BK=16).
# Reuses every K and V simdgroup_load across 2 query rows, folds scale*log2(e) into FP32 Q registers,
# uses float2 bias loads on full aligned tiles, and computes online softmax with native hardware exp2.
ATTENTION_D32_16Q_HEADER = """
template <typename T, bool SequenceMajor, bool HasMask, bool WidenBF16, bool FullTiles, bool BiasAligned, uint NSG,
          typename QPtr, typename KPtr, typename VPtr, typename BiasPtr, typename KeepPtr>
static inline void hpf_attention_d32_16q(
    QPtr q,
    KPtr k,
    VPtr v,
    BiasPtr bias,
    KeepPtr keep,
    float scale,
    device T* out,
#ifndef HPF_OUTPUT_ONLY
    device float* lse,
    device float* amax,
#endif
    uint rows,
    ulong heads,
    ulong sq,
    ulong sk,
    uint3 tgpig,
    uint tid,
    uint simd,
    uint lane,
    threadgroup conditional_t<WidenBF16, float, T>* keys,
    threadgroup conditional_t<WidenBF16, float, T>* values
) {
    const ulong row = tgpig.y;
    const ulong head = tgpig.z;
    const uint query = tgpig.x * (NSG * 16);
    const ulong stride = SequenceMajor ? heads * 32 : 32;
    const ulong q_base = row * heads * sq * 32 + head * (SequenceMajor ? 32 : sq * 32);
    const ulong kv_base = row * heads * sk * 32 + head * (SequenceMajor ? 32 : sk * 32);
    const ulong bias_base = (row / rows * heads + head) * sq * sk;
    const uint first = simd * 16;

    const uint s0 = query + first + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint s1 = s0 + 8;
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    constexpr float LOG2E = 1.4426950408889634f;
#ifndef HPF_OUTPUT_ONLY
    constexpr float LN2 = 0.6931471805599453f;
#endif
    const float sc_log2 = scale * LOG2E;

    using TileT = conditional_t<WidenBF16, float, T>;
    constexpr bool PreScaleQ = is_same_v<TileT, float>;
    constexpr uint PITCH = 32 + 8;
    simdgroup_matrix<TileT, 8, 8> q_reg[2][4];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 4; ++d) {
        ulong off0 = q_base + s0 * stride + d * 8 + col;
        ulong off1 = q_base + s1 * stride + d * 8 + col;
        if constexpr (PreScaleQ) {
            if constexpr (FullTiles) {
                q_reg[0][d].thread_elements()[0] = float(q[off0]) * sc_log2;
                q_reg[0][d].thread_elements()[1] = float(q[off0 + 1]) * sc_log2;
                q_reg[1][d].thread_elements()[0] = float(q[off1]) * sc_log2;
                q_reg[1][d].thread_elements()[1] = float(q[off1 + 1]) * sc_log2;
            } else {
                q_reg[0][d].thread_elements()[0] = s0 < sq ? float(q[off0]) * sc_log2 : 0.0f;
                q_reg[0][d].thread_elements()[1] = s0 < sq ? float(q[off0 + 1]) * sc_log2 : 0.0f;
                q_reg[1][d].thread_elements()[0] = s1 < sq ? float(q[off1]) * sc_log2 : 0.0f;
                q_reg[1][d].thread_elements()[1] = s1 < sq ? float(q[off1 + 1]) * sc_log2 : 0.0f;
            }
        } else {
            if constexpr (FullTiles) {
                q_reg[0][d].thread_elements()[0] = TileT(q[off0]);
                q_reg[0][d].thread_elements()[1] = TileT(q[off0 + 1]);
                q_reg[1][d].thread_elements()[0] = TileT(q[off1]);
                q_reg[1][d].thread_elements()[1] = TileT(q[off1 + 1]);
            } else {
                q_reg[0][d].thread_elements()[0] = s0 < sq ? TileT(q[off0]) : TileT(0);
                q_reg[0][d].thread_elements()[1] = s0 < sq ? TileT(q[off0 + 1]) : TileT(0);
                q_reg[1][d].thread_elements()[0] = s1 < sq ? TileT(q[off1]) : TileT(0);
                q_reg[1][d].thread_elements()[1] = s1 < sq ? TileT(q[off1 + 1]) : TileT(0);
            }
        }
    }

    float max0 = -INFINITY, max1 = -INFINITY;
    float tot0 = 0.0f, tot1 = 0.0f;
    simdgroup_float8x8 num[2][4];
    #pragma clang loop unroll(full)
    for (uint qm = 0; qm < 2; ++qm)
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d)
            num[qm][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint block = 0; block < sk; block += 16) {
        if constexpr (NSG == 8) {
            bool is_v = (tid >= 128u);
            uint t = tid & 127u;
            uint r = t >> 3, d = (t & 7u) << 2;
            ulong off = kv_base + (block + r) * stride + d;
            using Quad = vec<TileT, 4>;
            Quad qv(0);
            if (FullTiles || block + r < sk) {
                if (is_v) {
                    if constexpr (is_same_v<VPtr, const device float*> && is_same_v<TileT, float>) {
                        qv = Quad(*reinterpret_cast<const device packed_float4*>(v + off));
                    } else if constexpr (is_same_v<VPtr, const device half*> && is_same_v<TileT, half>) {
                        qv = Quad(*reinterpret_cast<const device packed_half4*>(v + off));
                    } else {
                        qv = Quad(v[off], v[off + 1], v[off + 2], v[off + 3]);
                    }
                } else {
                    if constexpr (is_same_v<KPtr, const device float*> && is_same_v<TileT, float>) {
                        qv = Quad(*reinterpret_cast<const device packed_float4*>(k + off));
                    } else if constexpr (is_same_v<KPtr, const device half*> && is_same_v<TileT, half>) {
                        qv = Quad(*reinterpret_cast<const device packed_half4*>(k + off));
                    } else {
                        qv = Quad(k[off], k[off + 1], k[off + 2], k[off + 3]);
                    }
                }
            }
            *reinterpret_cast<threadgroup Quad*>((is_v ? values : keys) + r * PITCH + d) = qv;
        } else {
            uint r = tid >> 3, d = (tid & 7) << 2;
            ulong off = kv_base + (block + r) * stride + d;
            using Quad = vec<TileT, 4>;
            Quad kv(0), vv(0);
            if (FullTiles || block + r < sk) {
                if constexpr (is_same_v<KPtr, const device float*>
                              && is_same_v<VPtr, const device float*>
                              && is_same_v<TileT, float>) {
                    kv = Quad(*reinterpret_cast<const device packed_float4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_float4*>(v + off));
                } else if constexpr (is_same_v<KPtr, const device half*>
                                     && is_same_v<VPtr, const device half*>
                                     && is_same_v<TileT, half>) {
                    kv = Quad(*reinterpret_cast<const device packed_half4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_half4*>(v + off));
                } else {
                    kv = Quad(k[off], k[off + 1], k[off + 2], k[off + 3]);
                    vv = Quad(v[off], v[off + 1], v[off + 2], v[off + 3]);
                }
            }
            *reinterpret_cast<threadgroup Quad*>(keys + r * PITCH + d) = kv;
            *reinterpret_cast<threadgroup Quad*>(values + r * PITCH + d) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dots[2][2];
        #pragma clang loop unroll(full)
        for (uint qm = 0; qm < 2; ++qm)
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i)
                dots[qm][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                simdgroup_matrix<TileT, 8, 8> km;
                simdgroup_load(km, keys + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                simdgroup_multiply_accumulate(dots[0][i], q_reg[0][d], km, dots[0][i]);
                simdgroup_multiply_accumulate(dots[1][i], q_reg[1][d], km, dots[1][i]);
            }
        }

        float lmax0 = -INFINITY, lmax1 = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            uint key = block + i * 8 + col;
            ulong bo0 = bias_base + s0 * sk + key;
            ulong bo1 = bias_base + s1 * sk + key;
            float l00, l01, l10, l11;
            if constexpr (FullTiles) {
                bool m0 = HasMask && !keep[row * sk + key];
                bool m1 = HasMask && !keep[row * sk + key + 1];
                float2 b0, b1;
                if constexpr (BiasAligned && is_same_v<BiasPtr, const device float*>) {
                    b0 = *reinterpret_cast<const device float2*>(bias + bo0);
                    b1 = *reinterpret_cast<const device float2*>(bias + bo1);
                } else {
                    b0 = float2(bias[bo0], bias[bo0 + 1]);
                    b1 = float2(bias[bo1], bias[bo1 + 1]);
                }
                if constexpr (PreScaleQ) {
                    l00 = m0 ? -1e9f * LOG2E : fma(b0.x, LOG2E, dots[0][i].thread_elements()[0]);
                    l01 = m1 ? -1e9f * LOG2E : fma(b0.y, LOG2E, dots[0][i].thread_elements()[1]);
                    l10 = m0 ? -1e9f * LOG2E : fma(b1.x, LOG2E, dots[1][i].thread_elements()[0]);
                    l11 = m1 ? -1e9f * LOG2E : fma(b1.y, LOG2E, dots[1][i].thread_elements()[1]);
                } else {
                    b0 *= LOG2E;
                    b1 *= LOG2E;
                    l00 = m0 ? -1e9f * LOG2E : fma(dots[0][i].thread_elements()[0], sc_log2, b0.x);
                    l01 = m1 ? -1e9f * LOG2E : fma(dots[0][i].thread_elements()[1], sc_log2, b0.y);
                    l10 = m0 ? -1e9f * LOG2E : fma(dots[1][i].thread_elements()[0], sc_log2, b1.x);
                    l11 = m1 ? -1e9f * LOG2E : fma(dots[1][i].thread_elements()[1], sc_log2, b1.y);
                }
            } else {
                bool m0 = HasMask && key < sk && !keep[row * sk + key];
                bool m1 = HasMask && key + 1 < sk && !keep[row * sk + key + 1];
                if constexpr (PreScaleQ) {
                    l00 = (s0 < sq && key < sk)
                        ? (m0 ? -1e9f * LOG2E : fma(bias[bo0], LOG2E, dots[0][i].thread_elements()[0]))
                        : -INFINITY;
                    l01 = (s0 < sq && key + 1 < sk)
                        ? (m1 ? -1e9f * LOG2E : fma(bias[bo0 + 1], LOG2E, dots[0][i].thread_elements()[1]))
                        : -INFINITY;
                    l10 = (s1 < sq && key < sk)
                        ? (m0 ? -1e9f * LOG2E : fma(bias[bo1], LOG2E, dots[1][i].thread_elements()[0]))
                        : -INFINITY;
                    l11 = (s1 < sq && key + 1 < sk)
                        ? (m1 ? -1e9f * LOG2E : fma(bias[bo1 + 1], LOG2E, dots[1][i].thread_elements()[1]))
                        : -INFINITY;
                } else {
                    l00 = (s0 < sq && key < sk)
                        ? (m0 ? -1e9f * LOG2E : fma(dots[0][i].thread_elements()[0], sc_log2, bias[bo0] * LOG2E))
                        : -INFINITY;
                    l01 = (s0 < sq && key + 1 < sk)
                        ? (m1 ? -1e9f * LOG2E : fma(dots[0][i].thread_elements()[1], sc_log2, bias[bo0 + 1] * LOG2E))
                        : -INFINITY;
                    l10 = (s1 < sq && key < sk)
                        ? (m0 ? -1e9f * LOG2E : fma(dots[1][i].thread_elements()[0], sc_log2, bias[bo1] * LOG2E))
                        : -INFINITY;
                    l11 = (s1 < sq && key + 1 < sk)
                        ? (m1 ? -1e9f * LOG2E : fma(dots[1][i].thread_elements()[1], sc_log2, bias[bo1 + 1] * LOG2E))
                        : -INFINITY;
                }
            }
            dots[0][i].thread_elements()[0] = l00;
            dots[0][i].thread_elements()[1] = l01;
            dots[1][i].thread_elements()[0] = l10;
            dots[1][i].thread_elements()[1] = l11;
            lmax0 = max(lmax0, max(l00, l01));
            lmax1 = max(lmax1, max(l10, l11));
        }
        lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(1)));
        lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(8)));
        lmax1 = max(lmax1, simd_shuffle_xor(lmax1, ushort(1)));
        lmax1 = max(lmax1, simd_shuffle_xor(lmax1, ushort(8)));
        float nmax0 = max(max0, lmax0), nmax1 = max(max1, lmax1);
        float resc0 = max0 == -INFINITY ? 0.0f : metal::fast::exp2(max0 - nmax0);
        float resc1 = max1 == -INFINITY ? 0.0f : metal::fast::exp2(max1 - nmax1);
        float lsum0 = 0.0f, lsum1 = 0.0f;
        using ProbT = conditional_t<is_same_v<TileT, half>, half, float>;
        simdgroup_matrix<ProbT, 8, 8> p_m[2][2];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            float d00 = dots[0][i].thread_elements()[0], d01 = dots[0][i].thread_elements()[1];
            float d10 = dots[1][i].thread_elements()[0], d11 = dots[1][i].thread_elements()[1];
            float w00 = d00 == -INFINITY ? 0.0f : metal::fast::exp2(d00 - nmax0);
            float w01 = d01 == -INFINITY ? 0.0f : metal::fast::exp2(d01 - nmax0);
            float w10 = d10 == -INFINITY ? 0.0f : metal::fast::exp2(d10 - nmax1);
            float w11 = d11 == -INFINITY ? 0.0f : metal::fast::exp2(d11 - nmax1);
            p_m[0][i].thread_elements()[0] = ProbT(w00);
            p_m[0][i].thread_elements()[1] = ProbT(w01);
            p_m[1][i].thread_elements()[0] = ProbT(w10);
            p_m[1][i].thread_elements()[1] = ProbT(w11);
            lsum0 += w00 + w01;
            lsum1 += w10 + w11;
        }
        lsum0 += simd_shuffle_xor(lsum0, ushort(1));
        lsum0 += simd_shuffle_xor(lsum0, ushort(8));
        lsum1 += simd_shuffle_xor(lsum1, ushort(1));
        lsum1 += simd_shuffle_xor(lsum1, ushort(8));
        tot0 = resc0 * tot0 + lsum0;
        tot1 = resc1 * tot1 + lsum1;
        max0 = nmax0;
        max1 = nmax1;

        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d) {
            num[0][d].thread_elements()[0] *= resc0;
            num[0][d].thread_elements()[1] *= resc0;
            num[1][d].thread_elements()[0] *= resc1;
            num[1][d].thread_elements()[1] *= resc1;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                simdgroup_matrix<TileT, 8, 8> vm;
                simdgroup_load(vm, values + i * 8 * PITCH + d * 8, PITCH);
                if constexpr (is_same_v<TileT, ProbT>) {
                    simdgroup_multiply_accumulate(num[0][d], p_m[0][i], vm, num[0][d]);
                    simdgroup_multiply_accumulate(num[1][d], p_m[1][i], vm, num[1][d]);
                } else {
                    simdgroup_float8x8 vf;
                    vf.thread_elements()[0] = float(vm.thread_elements()[0]);
                    vf.thread_elements()[1] = float(vm.thread_elements()[1]);
                    simdgroup_multiply_accumulate(num[0][d], p_m[0][i], vf, num[0][d]);
                    simdgroup_multiply_accumulate(num[1][d], p_m[1][i], vf, num[1][d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint s_pair[2] = {s0, s1};
    const float tot_pair[2] = {tot0, tot1};
    const float max_pair[2] = {max0, max1};
    #pragma clang loop unroll(full)
    for (uint qm = 0; qm < 2; ++qm) {
        uint sq_i = s_pair[qm];
        if (FullTiles || sq_i < sq) {
            float inv = 1.0f / tot_pair[qm];
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; ++d) {
                out[q_base + sq_i * stride + d * 8 + col] = T(num[qm][d].thread_elements()[0] * inv);
                out[q_base + sq_i * stride + d * 8 + col + 1] = T(num[qm][d].thread_elements()[1] * inv);
            }
#ifndef HPF_OUTPUT_ONLY
            if (col == 0) {
                ulong idx = (row * heads + head) * sq + sq_i;
                float m = (isnan(tot_pair[qm]) && max_pair[qm] != INFINITY) ? NAN : max_pair[qm] * LN2;
                lse[idx] = tot_pair[qm] == 0.0f ? NAN : m + log(tot_pair[qm]);
                amax[idx] = m;
            }
#endif
        }
    }
}
"""

ATTENTION_D32_16Q = """
    using TileT = conditional_t<WidenBF16, float, T>;
    constexpr uint PITCH = 32 + 8;
    alignas(16) threadgroup TileT keys[16 * PITCH], values[16 * PITCH];
    const uint rows = q_shape[1];
    const ulong heads = q_shape[SequenceMajor ? 3 : 2];
    const ulong sq = q_shape[SequenceMajor ? 2 : 3];
    const ulong sk = k_shape[SequenceMajor ? 2 : 3];
#ifndef HPF_OUTPUT_ONLY
#define HPF_D32_STATS lse, amax,
#else
#define HPF_D32_STATS
#endif
#define HPF_CALL_D32(FT, BA) \
    hpf_attention_d32_16q<T, SequenceMajor, HasMask, WidenBF16, FT, BA, NSG>( \
        q, k, v, bias, keep, scale, out, HPF_D32_STATS rows, heads, sq, sk, \
        threadgroup_position_in_grid, thread_index_in_threadgroup, \
        simdgroup_index_in_threadgroup, thread_index_in_simdgroup, keys, values)
    if constexpr (FullTiles) {
        if ((reinterpret_cast<ulong>(bias) & 7UL) == 0) HPF_CALL_D32(true, true);
        else HPF_CALL_D32(true, false);
    } else {
        HPF_CALL_D32(false, false);
    }
#undef HPF_CALL_D32
#undef HPF_D32_STATS
"""

# High-throughput D in {48, 64} attention shader: 8 queries per simdgroup (4 SGs = 128 threads, BQ=32, BK=16).
# Uses packed vector KV loads, packed_float2 bias loads on full tiles, pre-scaled FP32 Q, and fast::exp2.
ATTENTION_D64_8Q = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint rows = q_shape[1];
    const ulong heads = q_shape[SequenceMajor ? 3 : 2];
    const ulong sq = q_shape[SequenceMajor ? 2 : 3];
    const ulong sk = k_shape[SequenceMajor ? 2 : 3];
    const ulong row = threadgroup_position_in_grid.y;
    const ulong head = threadgroup_position_in_grid.z;
    const uint query = threadgroup_position_in_grid.x * 32;
    const ulong stride = SequenceMajor ? heads * D : D;
    const ulong q_base = row * heads * sq * D + head * (SequenceMajor ? D : sq * D);
    const ulong kv_base = row * heads * sk * D + head * (SequenceMajor ? D : sk * D);
    const ulong bias_base = (row / rows * heads + head) * sq * sk;

    const uint s0 = query + simd * 8 + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    constexpr float LOG2E = 1.4426950408889634f;
#ifndef HPF_OUTPUT_ONLY
    constexpr float LN2 = 0.6931471805599453f;
#endif
    const float sc_log2 = scale * LOG2E;

    using TileT = conditional_t<WidenBF16, float, T>;
    constexpr bool PreScaleQ = is_same_v<TileT, float>;
    constexpr uint ND = D / 8u;
    constexpr uint QPR = D / 4u;
    constexpr uint NQUADS = 16u * QPR;
    constexpr uint PITCH = D + 8u;
    alignas(16) threadgroup TileT keys[16 * PITCH];
    alignas(16) threadgroup TileT values[16 * PITCH];

    simdgroup_matrix<TileT, 8, 8> q_reg[ND];
    const bool v0 = FullTiles || s0 < sq;
    #pragma clang loop unroll(full)
    for (uint d = 0; d < ND; ++d) {
        ulong off = q_base + s0 * stride + d * 8 + col;
        if constexpr (PreScaleQ) {
            q_reg[d].thread_elements()[0] = v0 ? float(q[off]) * sc_log2 : 0.0f;
            q_reg[d].thread_elements()[1] = v0 ? float(q[off + 1]) * sc_log2 : 0.0f;
        } else {
            q_reg[d].thread_elements()[0] = v0 ? TileT(q[off]) : TileT(0);
            q_reg[d].thread_elements()[1] = v0 ? TileT(q[off + 1]) : TileT(0);
        }
    }

    float max0 = -INFINITY;
    float tot0 = 0.0f;
    simdgroup_float8x8 num[ND];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < ND; ++d)
        num[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint block = 0; block < sk; block += 16) {
        #pragma clang loop unroll(full)
        for (uint i = tid; i < NQUADS; i += 128u) {
            uint r = i / QPR, d = (i % QPR) << 2;
            ulong off = kv_base + (block + r) * stride + d;
            using Quad = vec<TileT, 4>;
            Quad kv(0), vv(0);
            if (FullTiles || block + r < sk) {
                if constexpr (is_same_v<T, float> && is_same_v<TileT, float>) {
                    kv = Quad(*reinterpret_cast<const device packed_float4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_float4*>(v + off));
                } else if constexpr (is_same_v<T, half> && is_same_v<TileT, half>) {
                    kv = Quad(*reinterpret_cast<const device packed_half4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_half4*>(v + off));
                } else {
                    kv = Quad(k[off], k[off + 1], k[off + 2], k[off + 3]);
                    vv = Quad(v[off], v[off + 1], v[off + 2], v[off + 3]);
                }
            }
            *reinterpret_cast<threadgroup Quad*>(keys + r * PITCH + d) = kv;
            *reinterpret_cast<threadgroup Quad*>(values + r * PITCH + d) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dots[2];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i)
            dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma clang loop unroll(full)
        for (uint d = 0; d < ND; ++d) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                simdgroup_matrix<TileT, 8, 8> km;
                simdgroup_load(km, keys + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                simdgroup_multiply_accumulate(dots[i], q_reg[d], km, dots[i]);
            }
        }

        float lmax0 = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            uint key = block + i * 8 + col;
            ulong bo = bias_base + s0 * sk + key;
            float l0, l1;
            if constexpr (FullTiles) {
                bool m0 = HasMask && !keep[row * sk + key];
                bool m1 = HasMask && !keep[row * sk + key + 1];
                float2 b0 = float2(*reinterpret_cast<const device packed_float2*>(bias + bo));
                if constexpr (PreScaleQ) {
                    l0 = m0 ? -1e9f * LOG2E : fma(b0.x, LOG2E, dots[i].thread_elements()[0]);
                    l1 = m1 ? -1e9f * LOG2E : fma(b0.y, LOG2E, dots[i].thread_elements()[1]);
                } else {
                    b0 *= LOG2E;
                    l0 = m0 ? -1e9f * LOG2E : fma(dots[i].thread_elements()[0], sc_log2, b0.x);
                    l1 = m1 ? -1e9f * LOG2E : fma(dots[i].thread_elements()[1], sc_log2, b0.y);
                }
            } else {
                bool m0 = HasMask && key < sk && !keep[row * sk + key];
                bool m1 = HasMask && key + 1 < sk && !keep[row * sk + key + 1];
                if constexpr (PreScaleQ) {
                    l0 = (s0 < sq && key < sk)
                        ? (m0 ? -1e9f * LOG2E : fma(bias[bo], LOG2E, dots[i].thread_elements()[0]))
                        : -INFINITY;
                    l1 = (s0 < sq && key + 1 < sk)
                        ? (m1 ? -1e9f * LOG2E : fma(bias[bo + 1], LOG2E, dots[i].thread_elements()[1]))
                        : -INFINITY;
                } else {
                    l0 = (s0 < sq && key < sk)
                        ? (m0 ? -1e9f * LOG2E : fma(dots[i].thread_elements()[0], sc_log2, bias[bo] * LOG2E))
                        : -INFINITY;
                    l1 = (s0 < sq && key + 1 < sk)
                        ? (m1 ? -1e9f * LOG2E : fma(dots[i].thread_elements()[1], sc_log2, bias[bo + 1] * LOG2E))
                        : -INFINITY;
                }
            }
            dots[i].thread_elements()[0] = l0;
            dots[i].thread_elements()[1] = l1;
            lmax0 = max(lmax0, max(l0, l1));
        }
        lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(1)));
        lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(8)));
        float nmax0 = max(max0, lmax0);
        float resc0 = max0 == -INFINITY ? 0.0f : metal::fast::exp2(max0 - nmax0);
        float lsum0 = 0.0f;
        using ProbT = conditional_t<is_same_v<TileT, half>, half, float>;
        simdgroup_matrix<ProbT, 8, 8> p_m[2];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            float d0 = dots[i].thread_elements()[0], d1 = dots[i].thread_elements()[1];
            float w0 = d0 == -INFINITY ? 0.0f : metal::fast::exp2(d0 - nmax0);
            float w1 = d1 == -INFINITY ? 0.0f : metal::fast::exp2(d1 - nmax0);
            p_m[i].thread_elements()[0] = ProbT(w0);
            p_m[i].thread_elements()[1] = ProbT(w1);
            lsum0 += w0 + w1;
        }
        lsum0 += simd_shuffle_xor(lsum0, ushort(1));
        lsum0 += simd_shuffle_xor(lsum0, ushort(8));
        tot0 = resc0 * tot0 + lsum0;
        max0 = nmax0;

        #pragma clang loop unroll(full)
        for (uint d = 0; d < ND; ++d) {
            num[d].thread_elements()[0] *= resc0;
            num[d].thread_elements()[1] *= resc0;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                simdgroup_matrix<TileT, 8, 8> vm;
                simdgroup_load(vm, values + i * 8 * PITCH + d * 8, PITCH);
                if constexpr (is_same_v<TileT, ProbT>) {
                    simdgroup_multiply_accumulate(num[d], p_m[i], vm, num[d]);
                } else {
                    simdgroup_float8x8 vf;
                    vf.thread_elements()[0] = float(vm.thread_elements()[0]);
                    vf.thread_elements()[1] = float(vm.thread_elements()[1]);
                    simdgroup_multiply_accumulate(num[d], p_m[i], vf, num[d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (FullTiles || s0 < sq) {
        float inv = 1.0f / tot0;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < ND; ++d) {
            out[q_base + s0 * stride + d * 8 + col] = T(num[d].thread_elements()[0] * inv);
            out[q_base + s0 * stride + d * 8 + col + 1] = T(num[d].thread_elements()[1] * inv);
        }
#ifndef HPF_OUTPUT_ONLY
        if (col == 0) {
            ulong idx = (row * heads + head) * sq + s0;
            float m = (isnan(tot0) && max0 != INFINITY) ? NAN : max0 * LN2;
            lse[idx] = tot0 == 0.0f ? NAN : m + log(tot0);
            amax[idx] = m;
        }
#endif
    }
"""

THREEFRY_HEADER = """
inline uint hpf_rotl32(uint x, uint r) {
    return (x << r) | (x >> (32u - r));
}

inline void hpf_threefry2x32(uint k0, uint k1, uint x0, uint x1, thread uint& y0, thread uint& y1) {
    const uint ks[3] = {k0, k1, k0 ^ k1 ^ 0x1BD11BDAu};
    x0 += ks[0];
    x1 += ks[1];
    constexpr uint rots[8] = {13u, 15u, 26u, 6u, 17u, 29u, 16u, 24u};
    #pragma clang loop unroll(full)
    for (uint r = 0u; r < 20u; ++r) {
        x0 += x1;
        x1 = hpf_rotl32(x1, rots[r & 7u]) ^ x0;
        if ((r & 3u) == 3u) {
            uint s = (r + 1u) >> 2u;
            x0 += ks[s % 3u];
            x1 += ks[(s + 1u) % 3u] + s;
        }
    }
    y0 = x0;
    y1 = x1;
}
"""

# Fused Threefry2x32 counter-based PRNG: generates random bits (8/16/32/64-bit) or split keys
# directly from (0, idx) in registers with zero counter or round intermediate allocations.
THREEFRY_BITS = """
    const ulong idx = ulong(thread_position_in_grid.y) * 65536UL + ulong(thread_position_in_grid.x);
    const ulong batch = ulong(thread_position_in_grid.z);
    const ulong count = n_out[0];
    if (idx >= count) return;
    const uint k0 = keys[batch * 2UL];
    const uint k1 = keys[batch * 2UL + 1UL];
    uint y0, y1;
    hpf_threefry2x32(k0, k1, uint(idx >> 32), uint(idx), y0, y1);
    const ulong base = batch * count + idx;
    if constexpr (BitWidth == 0) {
        out[base * 2UL] = y0;
        out[base * 2UL + 1UL] = y1;
    } else if constexpr (BitWidth == 64) {
        out[base] = (ulong(y0) << 32) | ulong(y1);
    } else {
        out[base] = T(y0 ^ y1);
    }
"""

# General Threefry2x32 over explicit uint32 counter pairs (x0, x1) with per-batch key broadcast.
THREEFRY_APPLY = """
    const ulong idx = ulong(thread_position_in_grid.y) * 65536UL + ulong(thread_position_in_grid.x);
    const ulong batch = ulong(thread_position_in_grid.z);
    const ulong count = ulong(x0_shape[1]);
    if (idx >= count) return;
    const ulong kb = keys_shape[0] == 1 ? 0UL : batch;
    const uint k0 = keys[kb * 2UL];
    const uint k1 = keys[kb * 2UL + 1UL];
    const ulong off = batch * count + idx;
    uint o0, o1;
    hpf_threefry2x32(k0, k1, x0[off], x1[off], o0, o1);
    y0[off] = o0;
    y1[off] = o1;
"""

# O(log N) binary search along the last axis of sorted `a` (1D broadcast or batched).
SEARCHSORTED = """
    const ulong k = ulong(thread_position_in_grid.y) * 65536UL + ulong(thread_position_in_grid.x);
    const ulong b = ulong(thread_position_in_grid.z);
    const ulong K = ulong(v_shape[1]);
    if (k >= K) return;
    const ulong n = ulong(a_shape[1]);
    const ulong ba = a_shape[0] == 1 ? 0UL : b;
    const ulong row_base = ba * n;
    const T val = v[b * K + k];
    ulong lo = 0UL, hi = n;
    while (lo < hi) {
        ulong mid = lo + ((hi - lo) >> 1);
        bool go_right = Right ? !(val < a[row_base + mid]) : !(val <= a[row_base + mid]);
        if (go_right) lo = mid + 1UL;
        else hi = mid;
    }
    out[b * K + k] = int(lo);
"""

# Mixed-precision 16-bit -> FP32 batched GEMM: avoids materializing FP32 copies of LHS/RHS
# when JAX dot_general requests preferred_element_type=float32 on fp16/bf16 operands.
GEMM_16_TO_FP32 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.z;
    const uint tg_r = threadgroup_position_in_grid.y * 64;
    const uint tg_c = threadgroup_position_in_grid.x * 64;
    const uint M = A_shape[1];
    const uint K = A_shape[2];
    const uint N = TransB ? B_shape[1] : B_shape[2];
    const uint sg_r = (sg / 2) * 32;
    const uint sg_c = (sg % 2) * 32;
    const ulong ba = A_shape[0] == 1 ? 0UL : ulong(b);
    const ulong bb = B_shape[0] == 1 ? 0UL : ulong(b);
    const ulong a_base = ba * ulong(M) * ulong(K);
    const ulong b_base = bb * ulong(N) * ulong(K);
    device float* O_ptr = out + ulong(b) * ulong(M) * ulong(N);

    using TileT = conditional_t<NativeTile, T, float>;
    constexpr uint BK = NativeTile ? 32 : 16;
    constexpr uint PITCH_A = BK + 4;
    constexpr uint PITCH_B = TransB ? (BK + 4) : (64 + 4);
    alignas(16) threadgroup TileT As[64 * PITCH_A];
    alignas(16) threadgroup TileT Bs[TransB ? (64 * PITCH_B) : (BK * PITCH_B)];

    simdgroup_matrix<float, 8, 8> acc[4][4];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        #pragma clang loop unroll(full)
        for (int j = 0; j < 4; ++j)
            acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool full_r = (tg_r + 64 <= M);
    const bool full_c = (tg_c + 64 <= N);
    constexpr uint TILE_ITERS = (64 * BK) / 128;

    for (uint k = 0; k < K; k += BK) {
        const bool full_k = (k + BK <= K);
        if (NativeTile && full_r && full_k && ((K & 3) == 0)) {
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TILE_ITERS / 4; ++t) {
                uint idx = (tid + t * 128) * 4;
                uint r = idx / BK, c = idx % BK;
                ulong off = a_base + ulong(tg_r + r) * ulong(K) + ulong(k + c);
                *reinterpret_cast<threadgroup vec<TileT, 4>*>(As + r * PITCH_A + c) =
                    vec<TileT, 4>(A[off], A[off + 1], A[off + 2], A[off + 3]);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint t = 0; t < TILE_ITERS; ++t) {
                uint idx = tid + t * 128;
                uint r = idx / BK, c = idx % BK;
                uint gr = tg_r + r, gk = k + c;
                As[r * PITCH_A + c] = (gr < M && gk < K)
                    ? TileT(A[a_base + ulong(gr) * ulong(K) + ulong(gk)]) : TileT(0);
            }
        }
        if constexpr (TransB) {
            if (NativeTile && full_c && full_k && ((K & 3) == 0)) {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < TILE_ITERS / 4; ++t) {
                    uint idx = (tid + t * 128) * 4;
                    uint r = idx / BK, c = idx % BK;
                    ulong off = b_base + ulong(tg_c + r) * ulong(K) + ulong(k + c);
                    *reinterpret_cast<threadgroup vec<TileT, 4>*>(Bs + r * PITCH_B + c) =
                        vec<TileT, 4>(B[off], B[off + 1], B[off + 2], B[off + 3]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < TILE_ITERS; ++t) {
                    uint idx = tid + t * 128;
                    uint r = idx / BK, c = idx % BK;
                    uint gn = tg_c + r, gk = k + c;
                    Bs[r * PITCH_B + c] = (gn < N && gk < K)
                        ? TileT(B[b_base + ulong(gn) * ulong(K) + ulong(gk)]) : TileT(0);
                }
            }
        } else {
            if (NativeTile && full_c && full_k && ((N & 3) == 0)) {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < TILE_ITERS / 4; ++t) {
                    uint idx = (tid + t * 128) * 4;
                    uint r = idx / 64, c = idx % 64;
                    ulong off = b_base + ulong(k + r) * ulong(N) + ulong(tg_c + c);
                    *reinterpret_cast<threadgroup vec<TileT, 4>*>(Bs + r * PITCH_B + c) =
                        vec<TileT, 4>(B[off], B[off + 1], B[off + 2], B[off + 3]);
                }
            } else {
                #pragma clang loop unroll(full)
                for (uint t = 0; t < TILE_ITERS; ++t) {
                    uint idx = tid + t * 128;
                    uint r = idx / 64, c = idx % 64;
                    uint gk = k + r, gn = tg_c + c;
                    Bs[r * PITCH_B + c] = (gk < K && gn < N)
                        ? TileT(B[b_base + ulong(gk) * ulong(N) + ulong(gn)]) : TileT(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_matrix<TileT, 8, 8> a_m[4], b_m[4];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i) {
                simdgroup_load(a_m[i], As + (sg_r + i * 8) * PITCH_A + kk, PITCH_A);
                if constexpr (TransB) {
                    simdgroup_load(b_m[i], Bs + (sg_c + i * 8) * PITCH_B + kk, PITCH_B, ulong2(0), true);
                } else {
                    simdgroup_load(b_m[i], Bs + kk * PITCH_B + (sg_c + i * 8), PITCH_B);
                }
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                #pragma clang loop unroll(full)
                for (int j = 0; j < 4; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a_m[i], b_m[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_r && full_c) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j)
                simdgroup_store(
                    acc[i][j], O_ptr + ulong(tg_r + sg_r + i * 8) * ulong(N) + ulong(tg_c + sg_c + j * 8), ulong(N)
                );
    } else {
        threadgroup float* scratch = reinterpret_cast<threadgroup float*>(As) + sg * 64;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i) {
            #pragma clang loop unroll(full)
            for (int j = 0; j < 4; ++j) {
                simdgroup_store(acc[i][j], scratch, 8);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                uint lane = tid & 31;
                #pragma clang loop unroll(full)
                for (uint t = 0; t < 2; ++t) {
                    uint idx = lane + t * 32;
                    uint gr = tg_r + sg_r + i * 8 + idx / 8;
                    uint gc = tg_c + sg_c + j * 8 + idx % 8;
                    if (gr < M && gc < N) O_ptr[ulong(gr) * ulong(N) + ulong(gc)] = scratch[idx];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
"""

# FlashAttention-style triangle/biased attention backward: query gradient dQ.
# RegisterQ loads K and V into separate threadgroup tiles (1 barrier per KV block);
# !RegisterQ reuses a single kv_buf so DP up to 128 stays below Metal's 32 KiB limit.
ATTENTION_BWD_DQ = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint threads = BQ * 4;
    const uint rows = q_shape[1];
    const ulong heads = q_shape[SequenceMajor ? 3 : 2];
    const ulong sq = q_shape[SequenceMajor ? 2 : 3];
    const ulong sk = k_shape[SequenceMajor ? 2 : 3];
    const ulong width = q_shape[4];
    const ulong row = threadgroup_position_in_grid.y;
    const ulong head = threadgroup_position_in_grid.z;
    const uint query = threadgroup_position_in_grid.x * BQ;
    const ulong stride = SequenceMajor ? heads * width : width;
    const ulong q_base = row * heads * sq * width + head * (SequenceMajor ? width : sq * width);
    const ulong kv_base = row * heads * sk * width + head * (SequenceMajor ? width : sk * width);
    const ulong bias_base = (row / rows * heads + head) * sq * sk;
    const ulong stat_base = (row * heads + head) * sq;
    const uint first = simd * 8;

    const uint s = query + first + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    const float lse_val = s < sq ? lse[stat_base + s] : 0.0f;
    const float delta_val = s < sq ? delta[stat_base + s] : 0.0f;
    const bool row_any_mask = HasMask ? any_mask[row] : true;
    const float inv_sk = 1.0f / float(sk);

    constexpr float LOG2E = 1.4426950408889634f;
    using TileT = conditional_t<is_same_v<T, half>, half, float>;
    constexpr uint pitch = RegisterQ ? DP + 8 : DP + 4;
    alignas(16) threadgroup TileT queries[RegisterQ ? 1 : BQ * pitch];
    alignas(16) threadgroup TileT douts[RegisterQ ? 1 : BQ * pitch];
    alignas(16) threadgroup TileT kv_buf[BK * pitch];
    alignas(16) threadgroup TileT v_buf[RegisterQ ? BK * pitch : 1];
    simdgroup_matrix<TileT, 8, 8> q_reg[RegisterQ ? DP / 8 : 1];
    simdgroup_matrix<TileT, 8, 8> do_reg[RegisterQ ? DP / 8 : 1];

    if constexpr (RegisterQ) {
        #pragma clang loop unroll(full)
        for (uint d = 0; d < DP; d += 8) {
            uint c0 = d + col;
            ulong off = q_base + s * stride + c0;
            q_reg[d / 8].thread_elements()[0] = (s < sq && c0 < width) ? TileT(q[off]) : TileT(0);
            q_reg[d / 8].thread_elements()[1] = (s < sq && c0 + 1 < width) ? TileT(q[off + 1]) : TileT(0);
            do_reg[d / 8].thread_elements()[0] = (s < sq && c0 < width) ? TileT(dout[off]) : TileT(0);
            do_reg[d / 8].thread_elements()[1] = (s < sq && c0 + 1 < width) ? TileT(dout[off + 1]) : TileT(0);
        }
    } else {
        for (uint i = tid; i < BQ * DP; i += threads) {
            uint r = i / DP, d = i % DP;
            uint pos = query + r;
            bool valid = pos < sq && d < width;
            queries[r * pitch + d] = valid ? TileT(q[q_base + pos * stride + d]) : TileT(0);
            douts[r * pitch + d] = valid ? TileT(dout[q_base + pos * stride + d]) : TileT(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_float8x8 dq_acc[DP / 8];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < DP / 8; ++d)
        dq_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint block = 0; block < sk; block += BK) {
        simdgroup_float8x8 dp_dots[BK / 8];
        simdgroup_float8x8 s_dots[BK / 8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < BK / 8; ++i) {
            dp_dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            s_dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
        if constexpr (RegisterQ) {
            for (uint i = tid; i < BK * DP; i += threads) {
                uint r = i / DP, d = i % DP;
                uint pos = block + r;
                bool valid = pos < sk && d < width;
                ulong off = kv_base + pos * stride + d;
                kv_buf[r * pitch + d] = valid ? TileT(k[off]) : TileT(0);
                v_buf[r * pitch + d] = valid ? TileT(v[off]) : TileT(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DP; d += 8) {
                simdgroup_matrix<TileT, 8, 8> q_mat = q_reg[d / 8];
                simdgroup_matrix<TileT, 8, 8> do_mat = do_reg[d / 8];
                #pragma clang loop unroll(full)
                for (uint i = 0; i < BK / 8; ++i) {
                    simdgroup_matrix<TileT, 8, 8> k_mat, v_mat;
                    simdgroup_load(k_mat, kv_buf + i * 8 * pitch + d, pitch, ulong2(0), true);
                    simdgroup_load(v_mat, v_buf + i * 8 * pitch + d, pitch, ulong2(0), true);
                    simdgroup_multiply_accumulate(s_dots[i], q_mat, k_mat, s_dots[i]);
                    simdgroup_multiply_accumulate(dp_dots[i], do_mat, v_mat, dp_dots[i]);
                }
            }
        } else {
            for (uint i = tid; i < BK * DP; i += threads) {
                uint r = i / DP, d = i % DP;
                uint pos = block + r;
                kv_buf[r * pitch + d] = (pos < sk && d < width) ? TileT(v[kv_base + pos * stride + d]) : TileT(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DP; d += 8) {
                simdgroup_matrix<TileT, 8, 8> do_mat, v_mat;
                simdgroup_load(do_mat, douts + first * pitch + d, pitch);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < BK / 8; ++i) {
                    simdgroup_load(v_mat, kv_buf + i * 8 * pitch + d, pitch, ulong2(0), true);
                    simdgroup_multiply_accumulate(dp_dots[i], do_mat, v_mat, dp_dots[i]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint i = tid; i < BK * DP; i += threads) {
                uint r = i / DP, d = i % DP;
                uint pos = block + r;
                kv_buf[r * pitch + d] = (pos < sk && d < width) ? TileT(k[kv_base + pos * stride + d]) : TileT(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DP; d += 8) {
                simdgroup_matrix<TileT, 8, 8> q_mat, k_mat;
                simdgroup_load(q_mat, queries + first * pitch + d, pitch);
                #pragma clang loop unroll(full)
                for (uint i = 0; i < BK / 8; ++i) {
                    simdgroup_load(k_mat, kv_buf + i * 8 * pitch + d, pitch, ulong2(0), true);
                    simdgroup_multiply_accumulate(s_dots[i], q_mat, k_mat, s_dots[i]);
                }
            }
        }

        #pragma clang loop unroll(full)
        for (uint i = 0; i < BK / 8; ++i) {
            #pragma clang loop unroll(full)
            for (uint j = 0; j < 2; ++j) {
                uint key = block + i * 8 + col + j;
                bool valid = (s < sq) && (key < sk);
                bool kept = !HasMask || (key < sk && keep[row * sk + key]);
                float p = 0.0f;
                if (valid) {
                    if (HasMask && !row_any_mask) {
                        p = inv_sk;
                    } else {
                        float logit = kept
                            ? fma(s_dots[i].thread_elements()[j], scale, bias[bias_base + s * sk + key])
                            : -1e9f;
                        p = metal::fast::exp2((logit - lse_val) * LOG2E);
                    }
                }
                float ds = p * (dp_dots[i].thread_elements()[j] - delta_val);
                if constexpr (!AdditiveMask && HasMask) {
                    if (!kept) ds = 0.0f;
                }
                s_dots[i].thread_elements()[j] = ds;
            }
        }

        #pragma clang loop unroll(full)
        for (uint d = 0; d < DP / 8; ++d) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < BK / 8; ++i) {
                simdgroup_matrix<TileT, 8, 8> loaded;
                simdgroup_load(loaded, kv_buf + i * 8 * pitch + d * 8, pitch);
                if constexpr (is_same_v<TileT, float>) {
                    simdgroup_multiply_accumulate(dq_acc[d], s_dots[i], loaded, dq_acc[d]);
                } else {
                    simdgroup_float8x8 kf;
                    kf.thread_elements()[0] = float(loaded.thread_elements()[0]);
                    kf.thread_elements()[1] = float(loaded.thread_elements()[1]);
                    simdgroup_multiply_accumulate(dq_acc[d], s_dots[i], kf, dq_acc[d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (s < sq) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < DP / 8; ++i) {
            uint d = i * 8 + col;
            if (d < width) dq[q_base + s * stride + d] = T(dq_acc[i].thread_elements()[0] * scale);
            if (d + 1 < width) dq[q_base + s * stride + d + 1] = T(dq_acc[i].thread_elements()[1] * scale);
        }
    }
"""

# FlashAttention-style triangle/biased attention backward: key/value gradients dK, dV
# and atomic-free grouped partial dBias [B, groups, H, SQ, SK].
ATTENTION_BWD_DKDV = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint threads = BK * 4;
    const uint rows = q_shape[1];
    const ulong heads = q_shape[SequenceMajor ? 3 : 2];
    const ulong sq = q_shape[SequenceMajor ? 2 : 3];
    const ulong sk = k_shape[SequenceMajor ? 2 : 3];
    const ulong width = q_shape[4];
    const ulong bg = threadgroup_position_in_grid.y;
    const ulong b = bg / groups;
    const uint g = uint(bg % groups);
    const ulong head = threadgroup_position_in_grid.z;
    const uint key_base = threadgroup_position_in_grid.x * BK;
    const ulong stride = SequenceMajor ? heads * width : width;
    const ulong bias_base = (b * heads + head) * sq * sk;
    const ulong db_group_base = (bg * heads + head) * sq * sk;
    const uint first = simd * 8;

    const uint k_local = first + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint k_pos = key_base + k_local;
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    const float inv_sk = 1.0f / float(sk);

    const uint base_r = rows / groups;
    const uint rem_r = rows % groups;
    const uint r_start = g * base_r + min(g, rem_r);
    const uint r_end = r_start + base_r + (g < rem_r ? 1u : 0u);

    constexpr float LOG2E = 1.4426950408889634f;
    using TileT = conditional_t<is_same_v<T, half>, half, float>;
    constexpr uint pitch = RegisterKV ? DP + 8 : DP + 4;
    constexpr uint bpitch = BK + 1;
    alignas(16) threadgroup TileT k_tg[RegisterKV ? 1 : BK * pitch];
    alignas(16) threadgroup TileT v_tg[RegisterKV ? 1 : BK * pitch];
    alignas(16) threadgroup TileT q_tg[BQ * pitch];
    alignas(16) threadgroup TileT do_tg[BQ * pitch];
    alignas(16) threadgroup float bias_tg[BQ * bpitch];
    threadgroup float lse_tg[BQ];
    threadgroup float delta_tg[BQ];

    simdgroup_matrix<TileT, 8, 8> k_reg[RegisterKV ? DP / 8 : 1];
    simdgroup_matrix<TileT, 8, 8> v_reg[RegisterKV ? DP / 8 : 1];

    for (uint r = r_start; r < r_end; ++r) {
        const bool first_row = (r == r_start);
        const ulong row = b * rows + r;
        const ulong q_base = row * heads * sq * width + head * (SequenceMajor ? width : sq * width);
        const ulong kv_base = row * heads * sk * width + head * (SequenceMajor ? width : sk * width);
        const ulong stat_base = (row * heads + head) * sq;
        const bool row_any_mask = HasMask ? any_mask[row] : true;
        const bool kept = !HasMask || (k_pos < sk && keep[row * sk + k_pos]);

        if constexpr (RegisterKV) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DP; d += 8) {
                uint c0 = d + col;
                ulong off = kv_base + k_pos * stride + c0;
                k_reg[d / 8].thread_elements()[0] = (k_pos < sk && c0 < width) ? TileT(k[off]) : TileT(0);
                k_reg[d / 8].thread_elements()[1] = (k_pos < sk && c0 + 1 < width) ? TileT(k[off + 1]) : TileT(0);
                v_reg[d / 8].thread_elements()[0] = (k_pos < sk && c0 < width) ? TileT(v[off]) : TileT(0);
                v_reg[d / 8].thread_elements()[1] = (k_pos < sk && c0 + 1 < width) ? TileT(v[off + 1]) : TileT(0);
            }
        } else {
            for (uint i = tid; i < BK * DP; i += threads) {
                uint kr = i / DP, d = i % DP;
                uint pos = key_base + kr;
                bool valid = pos < sk && d < width;
                k_tg[kr * pitch + d] = valid ? TileT(k[kv_base + pos * stride + d]) : TileT(0);
                v_tg[kr * pitch + d] = valid ? TileT(v[kv_base + pos * stride + d]) : TileT(0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_float8x8 dk_acc[DP / 8];
        simdgroup_float8x8 dv_acc[DP / 8];
        #pragma clang loop unroll(full)
        for (uint d = 0; d < DP / 8; ++d) {
            dk_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dv_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint q_blk = 0; q_blk < sq; q_blk += BQ) {
            for (uint i = tid; i < BQ * DP; i += threads) {
                uint qr = i / DP, d = i % DP;
                uint pos = q_blk + qr;
                bool valid = pos < sq && d < width;
                q_tg[qr * pitch + d] = valid ? TileT(q[q_base + pos * stride + d]) : TileT(0);
                do_tg[qr * pitch + d] = valid ? TileT(dout[q_base + pos * stride + d]) : TileT(0);
            }
            for (uint i = tid; i < BQ * BK; i += threads) {
                uint qr = i / BK, kl = i % BK;
                uint gm = q_blk + qr, gn = key_base + kl;
                bias_tg[qr * bpitch + kl] = (gm < sq && gn < sk) ? bias[bias_base + gm * sk + gn] : 0.0f;
            }
            if (tid < BQ) {
                uint gm = q_blk + tid;
                lse_tg[tid] = gm < sq ? lse[stat_base + gm] : 0.0f;
                delta_tg[tid] = gm < sq ? delta[stat_base + gm] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 st_dots[BQ / 8];
            simdgroup_float8x8 dpt_dots[BQ / 8];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < BQ / 8; ++i) {
                st_dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                dpt_dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DP; d += 8) {
                simdgroup_matrix<TileT, 8, 8> km, vm, qm, dom;
                if constexpr (RegisterKV) {
                    km = k_reg[d / 8];
                    vm = v_reg[d / 8];
                } else {
                    simdgroup_load(km, k_tg + first * pitch + d, pitch);
                    simdgroup_load(vm, v_tg + first * pitch + d, pitch);
                }
                #pragma clang loop unroll(full)
                for (uint i = 0; i < BQ / 8; ++i) {
                    simdgroup_load(qm, q_tg + i * 8 * pitch + d, pitch, ulong2(0), true);
                    simdgroup_load(dom, do_tg + i * 8 * pitch + d, pitch, ulong2(0), true);
                    simdgroup_multiply_accumulate(st_dots[i], km, qm, st_dots[i]);
                    simdgroup_multiply_accumulate(dpt_dots[i], vm, dom, dpt_dots[i]);
                }
            }

            #pragma clang loop unroll(full)
            for (uint i = 0; i < BQ / 8; ++i) {
                #pragma clang loop unroll(full)
                for (uint j = 0; j < 2; ++j) {
                    uint ql = i * 8 + col + j;
                    uint q_pos = q_blk + ql;
                    bool valid = (q_pos < sq) && (k_pos < sk);
                    float p = 0.0f;
                    if (valid) {
                        if (HasMask && !row_any_mask) {
                            p = inv_sk;
                        } else {
                            float logit = kept
                                ? fma(st_dots[i].thread_elements()[j], scale, bias_tg[ql * bpitch + k_local])
                                : -1e9f;
                            p = metal::fast::exp2((logit - lse_tg[ql]) * LOG2E);
                        }
                    }
                    float ds = p * (dpt_dots[i].thread_elements()[j] - delta_tg[ql]);
                    if constexpr (!AdditiveMask && HasMask) {
                        if (!kept) ds = 0.0f;
                    }
                    st_dots[i].thread_elements()[j] = p;
                    dpt_dots[i].thread_elements()[j] = ds;
                }
            }

            #pragma clang loop unroll(full)
            for (uint d = 0; d < DP / 8; ++d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < BQ / 8; ++i) {
                    simdgroup_matrix<TileT, 8, 8> qm, dom;
                    simdgroup_load(qm, q_tg + i * 8 * pitch + d * 8, pitch);
                    simdgroup_load(dom, do_tg + i * 8 * pitch + d * 8, pitch);
                    if constexpr (is_same_v<TileT, float>) {
                        simdgroup_multiply_accumulate(dk_acc[d], dpt_dots[i], qm, dk_acc[d]);
                        simdgroup_multiply_accumulate(dv_acc[d], st_dots[i], dom, dv_acc[d]);
                    } else {
                        simdgroup_float8x8 qf, dof;
                        qf.thread_elements()[0] = float(qm.thread_elements()[0]);
                        qf.thread_elements()[1] = float(qm.thread_elements()[1]);
                        dof.thread_elements()[0] = float(dom.thread_elements()[0]);
                        dof.thread_elements()[1] = float(dom.thread_elements()[1]);
                        simdgroup_multiply_accumulate(dk_acc[d], dpt_dots[i], qf, dk_acc[d]);
                        simdgroup_multiply_accumulate(dv_acc[d], st_dots[i], dof, dv_acc[d]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < BQ / 8; ++i) {
                uint ql = i * 8 + col;
                bias_tg[ql * bpitch + k_local] = dpt_dots[i].thread_elements()[0];
                bias_tg[(ql + 1) * bpitch + k_local] = dpt_dots[i].thread_elements()[1];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint idx = tid; idx < BQ * BK; idx += threads) {
                uint ql = idx / BK, kl = idx % BK;
                uint gm = q_blk + ql, gn = key_base + kl;
                if (gm < sq && gn < sk) {
                    ulong db_off = db_group_base + gm * sk + gn;
                    float val = bias_tg[ql * bpitch + kl];
                    if (first_row) db[db_off] = val;
                    else db[db_off] += val;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (k_pos < sk) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < DP / 8; ++d) {
                uint c0 = d * 8 + col;
                if (c0 < width) {
                    dk[kv_base + k_pos * stride + c0] = T(dk_acc[d].thread_elements()[0] * scale);
                    dv[kv_base + k_pos * stride + c0] = T(dv_acc[d].thread_elements()[0]);
                }
                if (c0 + 1 < width) {
                    dk[kv_base + k_pos * stride + c0 + 1] = T(dk_acc[d].thread_elements()[1] * scale);
                    dv[kv_base + k_pos * stride + c0 + 1] = T(dv_acc[d].thread_elements()[1]);
                }
            }
        }
        if constexpr (!RegisterKV) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
"""

# Fused attention backward delta: delta[b, r, h, q] = sum_d float(out[...]) * float(dout[...]).
# Avoids materializing FP32 copies of out and dout; uses 8-lane float4 reduction for D=32 BNHSD.
ATTENTION_BWD_DELTA = """
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const ulong heads = out_shape[SequenceMajor ? 3 : 2];
    const ulong sq = out_shape[SequenceMajor ? 2 : 3];
    const ulong width = out_shape[4];
    const ulong total_rows = ulong(out_shape[0]) * ulong(out_shape[1]) * heads * sq;
    if constexpr (D32 && !SequenceMajor) {
        const ulong q_idx = ulong(threadgroup_position_in_grid.x) * 16UL + ulong(sg) * 4UL + ulong(lane >> 3);
        if (q_idx >= total_rows) return;
        const uint d = (lane & 7u) << 2;
        const ulong off = q_idx * 32UL + d;
        float4 ov, dv;
        if constexpr (is_same_v<T, float>) {
            ov = float4(*reinterpret_cast<const device packed_float4*>(out + off));
            dv = float4(*reinterpret_cast<const device packed_float4*>(dout + off));
        } else if constexpr (is_same_v<T, half>) {
            ov = float4(*reinterpret_cast<const device packed_half4*>(out + off));
            dv = float4(*reinterpret_cast<const device packed_half4*>(dout + off));
        } else {
            ov = float4(out[off], out[off + 1], out[off + 2], out[off + 3]);
            dv = float4(dout[off], dout[off + 1], dout[off + 2], dout[off + 3]);
        }
        float s = dot(ov, dv);
        s += simd_shuffle_xor(s, ushort(1));
        s += simd_shuffle_xor(s, ushort(2));
        s += simd_shuffle_xor(s, ushort(4));
        if ((lane & 7u) == 0u) delta[q_idx] = s;
    } else {
        const ulong q_idx = ulong(threadgroup_position_in_grid.x) * 4UL + ulong(sg);
        if (q_idx >= total_rows) return;
        const ulong q_pos = q_idx % sq;
        const ulong rh = q_idx / sq;
        const ulong head = rh % heads;
        const ulong row = rh / heads;
        const ulong stride = SequenceMajor ? heads * width : width;
        const ulong base = row * heads * sq * width + head * (SequenceMajor ? width : sq * width) + q_pos * stride;
        float s = 0.0f;
        for (uint d = lane; d < width; d += 32u) {
            s += float(out[base + d]) * float(dout[base + d]);
        }
        s = simd_sum(s);
        if (lane == 0u) delta[q_idx] = s;
    }
"""

# Specialized D=32 attention backward dQ: 16 queries/simdgroup (4 SGs = 128 threads, BQ=64, BK=32).
# Halves threadgroup barriers vs BK=16, uses packed vector KV + packed_float2 bias loads, and pre-scaled Q/LSE.
ATTENTION_BWD_DQ_D32 = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint rows = q_shape[1];
    const ulong heads = q_shape[SequenceMajor ? 3 : 2];
    const ulong sq = q_shape[SequenceMajor ? 2 : 3];
    const ulong sk = k_shape[SequenceMajor ? 2 : 3];
    const ulong row = threadgroup_position_in_grid.y;
    const ulong head = threadgroup_position_in_grid.z;
    const uint query = threadgroup_position_in_grid.x * 64;
    const ulong stride = SequenceMajor ? heads * 32 : 32;
    const ulong q_base = row * heads * sq * 32 + head * (SequenceMajor ? 32 : sq * 32);
    const ulong kv_base = row * heads * sk * 32 + head * (SequenceMajor ? 32 : sk * 32);
    const ulong bias_base = (row / rows * heads + head) * sq * sk;
    const ulong stat_base = (row * heads + head) * sq;
    const uint first = simd * 16;

    const uint s0 = query + first + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint s1 = s0 + 8;
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc_log2 = scale * LOG2E;
    const float lse0 = (FullTiles || s0 < sq) ? lse[stat_base + s0] * LOG2E : 0.0f;
    const float lse1 = (FullTiles || s1 < sq) ? lse[stat_base + s1] * LOG2E : 0.0f;
    const float del0 = (FullTiles || s0 < sq) ? delta[stat_base + s0] : 0.0f;
    const float del1 = (FullTiles || s1 < sq) ? delta[stat_base + s1] : 0.0f;
    const bool row_any_mask = HasMask ? any_mask[row] : true;
    const float inv_sk = 1.0f / float(sk);

    using TileT = conditional_t<is_same_v<T, half>, half, float>;
    constexpr bool PreScaleQ = is_same_v<TileT, float>;
    constexpr uint PITCH = 32 + 8;
    alignas(16) threadgroup TileT keys[32 * PITCH];
    alignas(16) threadgroup TileT values[32 * PITCH];

    simdgroup_matrix<TileT, 8, 8> q_reg[2][4];
    simdgroup_matrix<TileT, 8, 8> do_reg[2][4];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 4; ++d) {
        ulong off0 = q_base + s0 * stride + d * 8 + col;
        ulong off1 = q_base + s1 * stride + d * 8 + col;
        const bool v0 = FullTiles || s0 < sq;
        const bool v1 = FullTiles || s1 < sq;
        if constexpr (PreScaleQ) {
            q_reg[0][d].thread_elements()[0] = v0 ? float(q[off0]) * sc_log2 : 0.0f;
            q_reg[0][d].thread_elements()[1] = v0 ? float(q[off0 + 1]) * sc_log2 : 0.0f;
            q_reg[1][d].thread_elements()[0] = v1 ? float(q[off1]) * sc_log2 : 0.0f;
            q_reg[1][d].thread_elements()[1] = v1 ? float(q[off1 + 1]) * sc_log2 : 0.0f;
        } else {
            q_reg[0][d].thread_elements()[0] = v0 ? TileT(q[off0]) : TileT(0);
            q_reg[0][d].thread_elements()[1] = v0 ? TileT(q[off0 + 1]) : TileT(0);
            q_reg[1][d].thread_elements()[0] = v1 ? TileT(q[off1]) : TileT(0);
            q_reg[1][d].thread_elements()[1] = v1 ? TileT(q[off1 + 1]) : TileT(0);
        }
        do_reg[0][d].thread_elements()[0] = v0 ? TileT(dout[off0]) : TileT(0);
        do_reg[0][d].thread_elements()[1] = v0 ? TileT(dout[off0 + 1]) : TileT(0);
        do_reg[1][d].thread_elements()[0] = v1 ? TileT(dout[off1]) : TileT(0);
        do_reg[1][d].thread_elements()[1] = v1 ? TileT(dout[off1 + 1]) : TileT(0);
    }

    simdgroup_float8x8 dq_acc[2][4];
    #pragma clang loop unroll(full)
    for (uint qm = 0; qm < 2; ++qm)
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d)
            dq_acc[qm][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint block = 0; block < sk; block += 32) {
        #pragma clang loop unroll(full)
        for (uint kt = 0; kt < 2; ++kt) {
            uint r = kt * 16 + (tid >> 3), d = (tid & 7) << 2;
            ulong off = kv_base + (block + r) * stride + d;
            using Quad = vec<TileT, 4>;
            Quad kv(0), vv(0);
            if (FullTiles || block + r < sk) {
                if constexpr (is_same_v<T, float>) {
                    kv = Quad(*reinterpret_cast<const device packed_float4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_float4*>(v + off));
                } else if constexpr (is_same_v<T, half>) {
                    kv = Quad(*reinterpret_cast<const device packed_half4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_half4*>(v + off));
                } else {
                    kv = Quad(k[off], k[off + 1], k[off + 2], k[off + 3]);
                    vv = Quad(v[off], v[off + 1], v[off + 2], v[off + 3]);
                }
            }
            *reinterpret_cast<threadgroup Quad*>(keys + r * PITCH + d) = kv;
            *reinterpret_cast<threadgroup Quad*>(values + r * PITCH + d) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_dots[2][4], dp_dots[2][4];
        #pragma clang loop unroll(full)
        for (uint qm = 0; qm < 2; ++qm)
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                s_dots[qm][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                dp_dots[qm][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }

        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                simdgroup_matrix<TileT, 8, 8> km, vm;
                simdgroup_load(km, keys + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                simdgroup_load(vm, values + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                simdgroup_multiply_accumulate(s_dots[0][i], q_reg[0][d], km, s_dots[0][i]);
                simdgroup_multiply_accumulate(s_dots[1][i], q_reg[1][d], km, s_dots[1][i]);
                simdgroup_multiply_accumulate(dp_dots[0][i], do_reg[0][d], vm, dp_dots[0][i]);
                simdgroup_multiply_accumulate(dp_dots[1][i], do_reg[1][d], vm, dp_dots[1][i]);
            }
        }

        #pragma clang loop unroll(full)
        for (uint i = 0; i < 4; ++i) {
            uint key = block + i * 8 + col;
            ulong bo0 = bias_base + s0 * sk + key;
            ulong bo1 = bias_base + s1 * sk + key;
            bool k0 = !HasMask || ((FullTiles || key < sk) && keep[row * sk + key]);
            bool k1 = !HasMask || ((FullTiles || key + 1 < sk) && keep[row * sk + key + 1]);
            float2 b0, b1;
            if constexpr (FullTiles) {
                b0 = float2(*reinterpret_cast<const device packed_float2*>(bias + bo0));
                b1 = float2(*reinterpret_cast<const device packed_float2*>(bias + bo1));
            } else {
                b0 = float2((s0 < sq && key < sk) ? bias[bo0] : 0.0f, (s0 < sq && key + 1 < sk) ? bias[bo0 + 1] : 0.0f);
                b1 = float2((s1 < sq && key < sk) ? bias[bo1] : 0.0f, (s1 < sq && key + 1 < sk) ? bias[bo1 + 1] : 0.0f);
            }
            const bool v00 = FullTiles || (s0 < sq && key < sk);
            const bool v01 = FullTiles || (s0 < sq && key + 1 < sk);
            const bool v10 = FullTiles || (s1 < sq && key < sk);
            const bool v11 = FullTiles || (s1 < sq && key + 1 < sk);
            float p00, p01, p10, p11;
            if (HasMask && !row_any_mask) {
                p00 = v00 ? inv_sk : 0.0f; p01 = v01 ? inv_sk : 0.0f;
                p10 = v10 ? inv_sk : 0.0f; p11 = v11 ? inv_sk : 0.0f;
            } else {
                float l00, l01, l10, l11;
                if constexpr (PreScaleQ) {
                    l00 = k0 ? fma(b0.x, LOG2E, s_dots[0][i].thread_elements()[0]) : -1e9f * LOG2E;
                    l01 = k1 ? fma(b0.y, LOG2E, s_dots[0][i].thread_elements()[1]) : -1e9f * LOG2E;
                    l10 = k0 ? fma(b1.x, LOG2E, s_dots[1][i].thread_elements()[0]) : -1e9f * LOG2E;
                    l11 = k1 ? fma(b1.y, LOG2E, s_dots[1][i].thread_elements()[1]) : -1e9f * LOG2E;
                } else {
                    b0 *= LOG2E; b1 *= LOG2E;
                    l00 = k0 ? fma(s_dots[0][i].thread_elements()[0], sc_log2, b0.x) : -1e9f * LOG2E;
                    l01 = k1 ? fma(s_dots[0][i].thread_elements()[1], sc_log2, b0.y) : -1e9f * LOG2E;
                    l10 = k0 ? fma(s_dots[1][i].thread_elements()[0], sc_log2, b1.x) : -1e9f * LOG2E;
                    l11 = k1 ? fma(s_dots[1][i].thread_elements()[1], sc_log2, b1.y) : -1e9f * LOG2E;
                }
                p00 = v00 ? metal::fast::exp2(l00 - lse0) : 0.0f;
                p01 = v01 ? metal::fast::exp2(l01 - lse0) : 0.0f;
                p10 = v10 ? metal::fast::exp2(l10 - lse1) : 0.0f;
                p11 = v11 ? metal::fast::exp2(l11 - lse1) : 0.0f;
            }
            float ds00 = p00 * (dp_dots[0][i].thread_elements()[0] - del0);
            float ds01 = p01 * (dp_dots[0][i].thread_elements()[1] - del0);
            float ds10 = p10 * (dp_dots[1][i].thread_elements()[0] - del1);
            float ds11 = p11 * (dp_dots[1][i].thread_elements()[1] - del1);
            if constexpr (!AdditiveMask && HasMask) {
                if (!k0) { ds00 = 0.0f; ds10 = 0.0f; }
                if (!k1) { ds01 = 0.0f; ds11 = 0.0f; }
            }
            s_dots[0][i].thread_elements()[0] = ds00;
            s_dots[0][i].thread_elements()[1] = ds01;
            s_dots[1][i].thread_elements()[0] = ds10;
            s_dots[1][i].thread_elements()[1] = ds11;
        }

        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 4; ++i) {
                simdgroup_matrix<TileT, 8, 8> km;
                simdgroup_load(km, keys + i * 8 * PITCH + d * 8, PITCH);
                if constexpr (is_same_v<TileT, float>) {
                    simdgroup_multiply_accumulate(dq_acc[0][d], s_dots[0][i], km, dq_acc[0][d]);
                    simdgroup_multiply_accumulate(dq_acc[1][d], s_dots[1][i], km, dq_acc[1][d]);
                } else {
                    simdgroup_float8x8 kf;
                    kf.thread_elements()[0] = float(km.thread_elements()[0]);
                    kf.thread_elements()[1] = float(km.thread_elements()[1]);
                    simdgroup_multiply_accumulate(dq_acc[0][d], s_dots[0][i], kf, dq_acc[0][d]);
                    simdgroup_multiply_accumulate(dq_acc[1][d], s_dots[1][i], kf, dq_acc[1][d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (FullTiles || s0 < sq) {
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d) {
            dq[q_base + s0 * stride + d * 8 + col] = T(dq_acc[0][d].thread_elements()[0] * scale);
            dq[q_base + s0 * stride + d * 8 + col + 1] = T(dq_acc[0][d].thread_elements()[1] * scale);
        }
    }
    if (FullTiles || s1 < sq) {
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d) {
            dq[q_base + s1 * stride + d * 8 + col] = T(dq_acc[1][d].thread_elements()[0] * scale);
            dq[q_base + s1 * stride + d * 8 + col + 1] = T(dq_acc[1][d].thread_elements()[1] * scale);
        }
    }
"""

# Specialized D=32 attention backward dK/dV/dBias: 16 keys/simdgroup (4 SGs = 128 threads, BK=64).
# Overwrites st_dots/dpt_dots in-place to minimize register pressure and uses coalesced packed_float4 RMW for dBias.
ATTENTION_BWD_DKDV_D32 = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint rows = q_shape[1];
    const ulong heads = q_shape[SequenceMajor ? 3 : 2];
    const ulong sq = q_shape[SequenceMajor ? 2 : 3];
    const ulong sk = k_shape[SequenceMajor ? 2 : 3];
    const ulong head = threadgroup_position_in_grid.z;
    const uint key_base = threadgroup_position_in_grid.x * 64;
    const ulong stride = SequenceMajor ? heads * 32 : 32;
    const uint first = simd * 16;

    const uint kl0 = first + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint kl1 = kl0 + 8;
    const uint kp0 = key_base + kl0;
    const uint kp1 = key_base + kl1;
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    const float inv_sk = 1.0f / float(sk);
    constexpr float LOG2E = 1.4426950408889634f;
    const float sc_log2 = scale * LOG2E;

    const ulong bg = threadgroup_position_in_grid.y;
    const ulong b = bg / groups;
    const uint g = uint(bg % groups);
    const uint base_r = rows / groups;
    const uint rem_r = rows % groups;
    const uint r_start = g * base_r + min(g, rem_r);
    const uint r_end = r_start + base_r + (g < rem_r ? 1u : 0u);
    const ulong bias_base = (b * heads + head) * sq * sk;
    const ulong db_group_base = (bg * heads + head) * sq * sk;

    using TileT = conditional_t<is_same_v<T, half>, half, float>;
    constexpr bool PreScaleK = is_same_v<TileT, float>;
    constexpr uint PITCH = 32 + 8;
    constexpr uint BPITCH = 64 + 4;
    alignas(16) threadgroup TileT q_tg[BQ * PITCH];
    alignas(16) threadgroup TileT do_tg[BQ * PITCH];
    alignas(16) threadgroup float bias_tg[BQ * BPITCH];
    threadgroup float lse_tg[BQ];
    threadgroup float delta_tg[BQ];

    for (uint r = r_start; r < r_end; ++r) {
        const bool first_row = (r == r_start);
        const ulong row = b * rows + r;
        const ulong q_base = row * heads * sq * 32 + head * (SequenceMajor ? 32 : sq * 32);
        const ulong kv_base = row * heads * sk * 32 + head * (SequenceMajor ? 32 : sk * 32);
        const ulong stat_base = (row * heads + head) * sq;
        const bool row_any_mask = HasMask ? any_mask[row] : true;
        const bool kept0 = !HasMask || ((FullTiles || kp0 < sk) && keep[row * sk + kp0]);
        const bool kept1 = !HasMask || ((FullTiles || kp1 < sk) && keep[row * sk + kp1]);

        simdgroup_matrix<TileT, 8, 8> k_reg[2][4], v_reg[2][4];
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d) {
            ulong off0 = kv_base + kp0 * stride + d * 8 + col;
            ulong off1 = kv_base + kp1 * stride + d * 8 + col;
            const bool v0 = FullTiles || kp0 < sk;
            const bool v1 = FullTiles || kp1 < sk;
            if constexpr (PreScaleK) {
                k_reg[0][d].thread_elements()[0] = v0 ? float(k[off0]) * sc_log2 : 0.0f;
                k_reg[0][d].thread_elements()[1] = v0 ? float(k[off0 + 1]) * sc_log2 : 0.0f;
                k_reg[1][d].thread_elements()[0] = v1 ? float(k[off1]) * sc_log2 : 0.0f;
                k_reg[1][d].thread_elements()[1] = v1 ? float(k[off1 + 1]) * sc_log2 : 0.0f;
            } else {
                k_reg[0][d].thread_elements()[0] = v0 ? TileT(k[off0]) : TileT(0);
                k_reg[0][d].thread_elements()[1] = v0 ? TileT(k[off0 + 1]) : TileT(0);
                k_reg[1][d].thread_elements()[0] = v1 ? TileT(k[off1]) : TileT(0);
                k_reg[1][d].thread_elements()[1] = v1 ? TileT(k[off1 + 1]) : TileT(0);
            }
            v_reg[0][d].thread_elements()[0] = v0 ? TileT(v[off0]) : TileT(0);
            v_reg[0][d].thread_elements()[1] = v0 ? TileT(v[off0 + 1]) : TileT(0);
            v_reg[1][d].thread_elements()[0] = v1 ? TileT(v[off1]) : TileT(0);
            v_reg[1][d].thread_elements()[1] = v1 ? TileT(v[off1 + 1]) : TileT(0);
        }

        simdgroup_float8x8 dk_acc[2][4], dv_acc[2][4];
        #pragma clang loop unroll(full)
        for (uint km = 0; km < 2; ++km)
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; ++d) {
                dk_acc[km][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                dv_acc[km][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }

        constexpr uint Q_ITERS = BQ / 16;
        constexpr uint NT = BQ / 8;
        for (uint q_blk = 0; q_blk < sq; q_blk += BQ) {
            #pragma clang loop unroll(full)
            for (uint qt = 0; qt < Q_ITERS; ++qt) {
                uint qr = qt * 16 + (tid >> 3), d = (tid & 7) << 2;
                ulong off = q_base + (q_blk + qr) * stride + d;
                using Quad = vec<TileT, 4>;
                Quad qv(0), dov(0);
                if (FullTiles || q_blk + qr < sq) {
                    if constexpr (is_same_v<T, float>) {
                        qv = Quad(*reinterpret_cast<const device packed_float4*>(q + off));
                        dov = Quad(*reinterpret_cast<const device packed_float4*>(dout + off));
                    } else if constexpr (is_same_v<T, half>) {
                        qv = Quad(*reinterpret_cast<const device packed_half4*>(q + off));
                        dov = Quad(*reinterpret_cast<const device packed_half4*>(dout + off));
                    } else {
                        qv = Quad(q[off], q[off + 1], q[off + 2], q[off + 3]);
                        dov = Quad(dout[off], dout[off + 1], dout[off + 2], dout[off + 3]);
                    }
                }
                *reinterpret_cast<threadgroup Quad*>(q_tg + qr * PITCH + d) = qv;
                *reinterpret_cast<threadgroup Quad*>(do_tg + qr * PITCH + d) = dov;
            }
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 2 * Q_ITERS; ++t) {
                uint idx = (tid + t * 128) * 4;
                uint qr = idx >> 6, kl = idx & 63;
                uint gm = q_blk + qr, gn = key_base + kl;
                float4 bv(0.0f);
                if constexpr (FullTiles) {
                    bv = float4(*reinterpret_cast<const device packed_float4*>(bias + bias_base + gm * sk + gn));
                } else if (gm < sq) {
                    bv.x = (gn < sk) ? bias[bias_base + gm * sk + gn] : 0.0f;
                    bv.y = (gn + 1 < sk) ? bias[bias_base + gm * sk + gn + 1] : 0.0f;
                    bv.z = (gn + 2 < sk) ? bias[bias_base + gm * sk + gn + 2] : 0.0f;
                    bv.w = (gn + 3 < sk) ? bias[bias_base + gm * sk + gn + 3] : 0.0f;
                }
                *reinterpret_cast<threadgroup float4*>(bias_tg + qr * BPITCH + kl) = bv * LOG2E;
            }
            if (tid < BQ) {
                uint gm = q_blk + tid;
                lse_tg[tid] = (FullTiles || gm < sq) ? lse[stat_base + gm] * LOG2E : 0.0f;
                delta_tg[tid] = (FullTiles || gm < sq) ? delta[stat_base + gm] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 st_dots[2][NT], dpt_dots[2][NT];
            #pragma clang loop unroll(full)
            for (uint km = 0; km < 2; ++km)
                #pragma clang loop unroll(full)
                for (uint i = 0; i < NT; ++i) {
                    st_dots[km][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    dpt_dots[km][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                }

            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; ++d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < NT; ++i) {
                    simdgroup_matrix<TileT, 8, 8> qm, dom;
                    simdgroup_load(qm, q_tg + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                    simdgroup_load(dom, do_tg + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                    simdgroup_multiply_accumulate(st_dots[0][i], k_reg[0][d], qm, st_dots[0][i]);
                    simdgroup_multiply_accumulate(st_dots[1][i], k_reg[1][d], qm, st_dots[1][i]);
                    simdgroup_multiply_accumulate(dpt_dots[0][i], v_reg[0][d], dom, dpt_dots[0][i]);
                    simdgroup_multiply_accumulate(dpt_dots[1][i], v_reg[1][d], dom, dpt_dots[1][i]);
                }
            }

            #pragma clang loop unroll(full)
            for (uint i = 0; i < NT; ++i) {
                uint ql0 = i * 8 + col;
                uint ql1 = ql0 + 1;
                float lse_a = lse_tg[ql0], lse_b = lse_tg[ql1];
                float del_a = delta_tg[ql0], del_b = delta_tg[ql1];
                const bool vq0 = FullTiles || (q_blk + ql0 < sq);
                const bool vq1 = FullTiles || (q_blk + ql1 < sq);
                const bool vk0 = FullTiles || (kp0 < sk);
                const bool vk1 = FullTiles || (kp1 < sk);
                float p00, p01, p10, p11;
                if (HasMask && !row_any_mask) {
                    p00 = (vq0 && vk0) ? inv_sk : 0.0f; p01 = (vq1 && vk0) ? inv_sk : 0.0f;
                    p10 = (vq0 && vk1) ? inv_sk : 0.0f; p11 = (vq1 && vk1) ? inv_sk : 0.0f;
                } else {
                    float b00 = bias_tg[ql0 * BPITCH + kl0];
                    float b01 = bias_tg[ql1 * BPITCH + kl0];
                    float b10 = bias_tg[ql0 * BPITCH + kl1];
                    float b11 = bias_tg[ql1 * BPITCH + kl1];
                    float l00, l01, l10, l11;
                    if constexpr (PreScaleK) {
                        l00 = kept0 ? (st_dots[0][i].thread_elements()[0] + b00) : -1e9f * LOG2E;
                        l01 = kept0 ? (st_dots[0][i].thread_elements()[1] + b01) : -1e9f * LOG2E;
                        l10 = kept1 ? (st_dots[1][i].thread_elements()[0] + b10) : -1e9f * LOG2E;
                        l11 = kept1 ? (st_dots[1][i].thread_elements()[1] + b11) : -1e9f * LOG2E;
                    } else {
                        l00 = kept0 ? fma(st_dots[0][i].thread_elements()[0], sc_log2, b00) : -1e9f * LOG2E;
                        l01 = kept0 ? fma(st_dots[0][i].thread_elements()[1], sc_log2, b01) : -1e9f * LOG2E;
                        l10 = kept1 ? fma(st_dots[1][i].thread_elements()[0], sc_log2, b10) : -1e9f * LOG2E;
                        l11 = kept1 ? fma(st_dots[1][i].thread_elements()[1], sc_log2, b11) : -1e9f * LOG2E;
                    }
                    p00 = (vq0 && vk0) ? metal::fast::exp2(l00 - lse_a) : 0.0f;
                    p01 = (vq1 && vk0) ? metal::fast::exp2(l01 - lse_b) : 0.0f;
                    p10 = (vq0 && vk1) ? metal::fast::exp2(l10 - lse_a) : 0.0f;
                    p11 = (vq1 && vk1) ? metal::fast::exp2(l11 - lse_b) : 0.0f;
                }
                float d00 = p00 * (dpt_dots[0][i].thread_elements()[0] - del_a);
                float d01 = p01 * (dpt_dots[0][i].thread_elements()[1] - del_b);
                float d10 = p10 * (dpt_dots[1][i].thread_elements()[0] - del_a);
                float d11 = p11 * (dpt_dots[1][i].thread_elements()[1] - del_b);
                if constexpr (!AdditiveMask && HasMask) {
                    if (!kept0) { d00 = 0.0f; d01 = 0.0f; }
                    if (!kept1) { d10 = 0.0f; d11 = 0.0f; }
                }
                st_dots[0][i].thread_elements()[0] = p00;
                st_dots[0][i].thread_elements()[1] = p01;
                st_dots[1][i].thread_elements()[0] = p10;
                st_dots[1][i].thread_elements()[1] = p11;
                dpt_dots[0][i].thread_elements()[0] = d00;
                dpt_dots[0][i].thread_elements()[1] = d01;
                dpt_dots[1][i].thread_elements()[0] = d10;
                dpt_dots[1][i].thread_elements()[1] = d11;
                bias_tg[ql0 * BPITCH + kl0] = d00;
                bias_tg[ql1 * BPITCH + kl0] = d01;
                bias_tg[ql0 * BPITCH + kl1] = d10;
                bias_tg[ql1 * BPITCH + kl1] = d11;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 2 * Q_ITERS; ++t) {
                uint idx = (lane + t * 32) * 4;
                uint qr = idx >> 4, kl = first + (idx & 15);
                uint gm = q_blk + qr, gn = key_base + kl;
                if constexpr (FullTiles) {
                    ulong off = db_group_base + gm * sk + gn;
                    float4 val = *reinterpret_cast<threadgroup float4*>(bias_tg + qr * BPITCH + kl);
                    if (first_row) {
                        *reinterpret_cast<device packed_float4*>(db + off) = packed_float4(val);
                    } else {
                        float4 cur = float4(*reinterpret_cast<const device packed_float4*>(db + off));
                        *reinterpret_cast<device packed_float4*>(db + off) = packed_float4(cur + val);
                    }
                } else if (gm < sq) {
                    for (uint c = 0; c < 4; ++c) {
                        if (gn + c < sk) {
                            ulong off = db_group_base + gm * sk + gn + c;
                            float val = bias_tg[qr * BPITCH + kl + c];
                            if (first_row) db[off] = val;
                            else db[off] += val;
                        }
                    }
                }
            }

            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; ++d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < NT; ++i) {
                    simdgroup_matrix<TileT, 8, 8> qm, dom;
                    simdgroup_load(qm, q_tg + i * 8 * PITCH + d * 8, PITCH);
                    simdgroup_load(dom, do_tg + i * 8 * PITCH + d * 8, PITCH);
                    if constexpr (is_same_v<TileT, float>) {
                        simdgroup_multiply_accumulate(dk_acc[0][d], dpt_dots[0][i], qm, dk_acc[0][d]);
                        simdgroup_multiply_accumulate(dk_acc[1][d], dpt_dots[1][i], qm, dk_acc[1][d]);
                        simdgroup_multiply_accumulate(dv_acc[0][d], st_dots[0][i], dom, dv_acc[0][d]);
                        simdgroup_multiply_accumulate(dv_acc[1][d], st_dots[1][i], dom, dv_acc[1][d]);
                    } else {
                        simdgroup_float8x8 qf, dof;
                        qf.thread_elements()[0] = float(qm.thread_elements()[0]);
                        qf.thread_elements()[1] = float(qm.thread_elements()[1]);
                        dof.thread_elements()[0] = float(dom.thread_elements()[0]);
                        dof.thread_elements()[1] = float(dom.thread_elements()[1]);
                        simdgroup_multiply_accumulate(dk_acc[0][d], dpt_dots[0][i], qf, dk_acc[0][d]);
                        simdgroup_multiply_accumulate(dk_acc[1][d], dpt_dots[1][i], qf, dk_acc[1][d]);
                        simdgroup_multiply_accumulate(dv_acc[0][d], st_dots[0][i], dof, dv_acc[0][d]);
                        simdgroup_multiply_accumulate(dv_acc[1][d], st_dots[1][i], dof, dv_acc[1][d]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (FullTiles || kp0 < sk) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; ++d) {
                dk[kv_base + kp0 * stride + d * 8 + col] = T(dk_acc[0][d].thread_elements()[0] * scale);
                dk[kv_base + kp0 * stride + d * 8 + col + 1] = T(dk_acc[0][d].thread_elements()[1] * scale);
                dv[kv_base + kp0 * stride + d * 8 + col] = T(dv_acc[0][d].thread_elements()[0]);
                dv[kv_base + kp0 * stride + d * 8 + col + 1] = T(dv_acc[0][d].thread_elements()[1]);
            }
        }
        if (FullTiles || kp1 < sk) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; ++d) {
                dk[kv_base + kp1 * stride + d * 8 + col] = T(dk_acc[1][d].thread_elements()[0] * scale);
                dk[kv_base + kp1 * stride + d * 8 + col + 1] = T(dk_acc[1][d].thread_elements()[1] * scale);
                dv[kv_base + kp1 * stride + d * 8 + col] = T(dv_acc[1][d].thread_elements()[0]);
                dv[kv_base + kp1 * stride + d * 8 + col + 1] = T(dv_acc[1][d].thread_elements()[1]);
            }
        }
    }
"""

# Specialized D=64 attention backward dQ: 8 queries/simdgroup (4 SGs = 128 threads, BQ=32, BK=16).
# Uses packed vector KV + packed_float2 bias loads, FullTiles zero-branch path, and pre-scaled Q/LSE.
ATTENTION_BWD_DQ_D64 = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint rows = q_shape[1];
    const ulong heads = q_shape[SequenceMajor ? 3 : 2];
    const ulong sq = q_shape[SequenceMajor ? 2 : 3];
    const ulong sk = k_shape[SequenceMajor ? 2 : 3];
    const ulong row = threadgroup_position_in_grid.y;
    const ulong head = threadgroup_position_in_grid.z;
    const uint query = threadgroup_position_in_grid.x * 32;
    const ulong stride = SequenceMajor ? heads * 64 : 64;
    const ulong q_base = row * heads * sq * 64 + head * (SequenceMajor ? 64 : sq * 64);
    const ulong kv_base = row * heads * sk * 64 + head * (SequenceMajor ? 64 : sk * 64);
    const ulong bias_base = (row / rows * heads + head) * sq * sk;
    const ulong stat_base = (row * heads + head) * sq;

    const uint s0 = query + simd * 8 + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    constexpr float LOG2E = 1.4426950408889634f;
    const float sc_log2 = scale * LOG2E;
    const float lse0 = (FullTiles || s0 < sq) ? lse[stat_base + s0] * LOG2E : 0.0f;
    const float del0 = (FullTiles || s0 < sq) ? delta[stat_base + s0] : 0.0f;
    const bool row_any_mask = HasMask ? any_mask[row] : true;
    const float inv_sk = 1.0f / float(sk);

    using TileT = conditional_t<is_same_v<T, half>, half, float>;
    constexpr bool PreScaleQ = is_same_v<TileT, float>;
    constexpr uint PITCH = 64 + 8;
    alignas(16) threadgroup TileT keys[16 * PITCH];
    alignas(16) threadgroup TileT values[16 * PITCH];

    simdgroup_matrix<TileT, 8, 8> q_reg[8], do_reg[8];
    const bool v0 = FullTiles || s0 < sq;
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 8; ++d) {
        ulong off = q_base + s0 * stride + d * 8 + col;
        if constexpr (PreScaleQ) {
            q_reg[d].thread_elements()[0] = v0 ? float(q[off]) * sc_log2 : 0.0f;
            q_reg[d].thread_elements()[1] = v0 ? float(q[off + 1]) * sc_log2 : 0.0f;
        } else {
            q_reg[d].thread_elements()[0] = v0 ? TileT(q[off]) : TileT(0);
            q_reg[d].thread_elements()[1] = v0 ? TileT(q[off + 1]) : TileT(0);
        }
        do_reg[d].thread_elements()[0] = v0 ? TileT(dout[off]) : TileT(0);
        do_reg[d].thread_elements()[1] = v0 ? TileT(dout[off + 1]) : TileT(0);
    }

    simdgroup_float8x8 dq_acc[8];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 8; ++d) dq_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint block = 0; block < sk; block += 16) {
        #pragma clang loop unroll(full)
        for (uint i = tid; i < 256u; i += 128u) {
            uint r = i >> 4, d = (i & 15u) << 2;
            ulong off = kv_base + (block + r) * stride + d;
            using Quad = vec<TileT, 4>;
            Quad kv(0), vv(0);
            if (FullTiles || block + r < sk) {
                if constexpr (is_same_v<T, float>) {
                    kv = Quad(*reinterpret_cast<const device packed_float4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_float4*>(v + off));
                } else if constexpr (is_same_v<T, half>) {
                    kv = Quad(*reinterpret_cast<const device packed_half4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_half4*>(v + off));
                } else {
                    kv = Quad(k[off], k[off + 1], k[off + 2], k[off + 3]);
                    vv = Quad(v[off], v[off + 1], v[off + 2], v[off + 3]);
                }
            }
            *reinterpret_cast<threadgroup Quad*>(keys + r * PITCH + d) = kv;
            *reinterpret_cast<threadgroup Quad*>(values + r * PITCH + d) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s_dots[2], dp_dots[2];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            s_dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dp_dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        #pragma clang loop unroll(full)
        for (uint d = 0; d < 8; ++d) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                simdgroup_matrix<TileT, 8, 8> km, vm;
                simdgroup_load(km, keys + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                simdgroup_load(vm, values + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                simdgroup_multiply_accumulate(s_dots[i], q_reg[d], km, s_dots[i]);
                simdgroup_multiply_accumulate(dp_dots[i], do_reg[d], vm, dp_dots[i]);
            }
        }

        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            uint key = block + i * 8 + col;
            ulong bo = bias_base + s0 * sk + key;
            bool k0 = !HasMask || ((FullTiles || key < sk) && keep[row * sk + key]);
            bool k1 = !HasMask || ((FullTiles || key + 1 < sk) && keep[row * sk + key + 1]);
            float2 b0;
            if constexpr (FullTiles) {
                b0 = float2(*reinterpret_cast<const device packed_float2*>(bias + bo));
            } else {
                b0 = float2((s0 < sq && key < sk) ? bias[bo] : 0.0f, (s0 < sq && key + 1 < sk) ? bias[bo + 1] : 0.0f);
            }
            const bool v00 = FullTiles || (s0 < sq && key < sk);
            const bool v01 = FullTiles || (s0 < sq && key + 1 < sk);
            float p0, p1;
            if (HasMask && !row_any_mask) {
                p0 = v00 ? inv_sk : 0.0f;
                p1 = v01 ? inv_sk : 0.0f;
            } else {
                float l0, l1;
                if constexpr (PreScaleQ) {
                    l0 = k0 ? fma(b0.x, LOG2E, s_dots[i].thread_elements()[0]) : -1e9f * LOG2E;
                    l1 = k1 ? fma(b0.y, LOG2E, s_dots[i].thread_elements()[1]) : -1e9f * LOG2E;
                } else {
                    b0 *= LOG2E;
                    l0 = k0 ? fma(s_dots[i].thread_elements()[0], sc_log2, b0.x) : -1e9f * LOG2E;
                    l1 = k1 ? fma(s_dots[i].thread_elements()[1], sc_log2, b0.y) : -1e9f * LOG2E;
                }
                p0 = v00 ? metal::fast::exp2(l0 - lse0) : 0.0f;
                p1 = v01 ? metal::fast::exp2(l1 - lse0) : 0.0f;
            }
            float ds0 = p0 * (dp_dots[i].thread_elements()[0] - del0);
            float ds1 = p1 * (dp_dots[i].thread_elements()[1] - del0);
            if constexpr (!AdditiveMask && HasMask) {
                if (!k0) ds0 = 0.0f;
                if (!k1) ds1 = 0.0f;
            }
            s_dots[i].thread_elements()[0] = ds0;
            s_dots[i].thread_elements()[1] = ds1;
        }

        #pragma clang loop unroll(full)
        for (uint d = 0; d < 8; ++d) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                simdgroup_matrix<TileT, 8, 8> km;
                simdgroup_load(km, keys + i * 8 * PITCH + d * 8, PITCH);
                if constexpr (is_same_v<TileT, float>) {
                    simdgroup_multiply_accumulate(dq_acc[d], s_dots[i], km, dq_acc[d]);
                } else {
                    simdgroup_float8x8 kf;
                    kf.thread_elements()[0] = float(km.thread_elements()[0]);
                    kf.thread_elements()[1] = float(km.thread_elements()[1]);
                    simdgroup_multiply_accumulate(dq_acc[d], s_dots[i], kf, dq_acc[d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (FullTiles || s0 < sq) {
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 8; ++d) {
            dq[q_base + s0 * stride + d * 8 + col] = T(dq_acc[d].thread_elements()[0] * scale);
            dq[q_base + s0 * stride + d * 8 + col + 1] = T(dq_acc[d].thread_elements()[1] * scale);
        }
    }
"""

# Specialized D=64 attention backward dK/dV/dBias: 8 keys/simdgroup (4 SGs = 128 threads, BK=32, BQ=16).
# Keeps K/V in registers, uses packed vector loads, pre-scaled K/LSE, and coalesced packed_float4 dBias RMW.
ATTENTION_BWD_DKDV_D64 = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint rows = q_shape[1];
    const ulong heads = q_shape[SequenceMajor ? 3 : 2];
    const ulong sq = q_shape[SequenceMajor ? 2 : 3];
    const ulong sk = k_shape[SequenceMajor ? 2 : 3];
    const ulong head = threadgroup_position_in_grid.z;
    const uint key_base = threadgroup_position_in_grid.x * 32;
    const ulong stride = SequenceMajor ? heads * 64 : 64;
    const uint first = simd * 8;

    const uint kl0 = first + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint kp0 = key_base + kl0;
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    const float inv_sk = 1.0f / float(sk);
    constexpr float LOG2E = 1.4426950408889634f;
    const float sc_log2 = scale * LOG2E;

    const ulong bg = threadgroup_position_in_grid.y;
    const ulong b = bg / groups;
    const uint g = uint(bg % groups);
    const uint base_r = rows / groups;
    const uint rem_r = rows % groups;
    const uint r_start = g * base_r + min(g, rem_r);
    const uint r_end = r_start + base_r + (g < rem_r ? 1u : 0u);
    const ulong bias_base = (b * heads + head) * sq * sk;
    const ulong db_group_base = (bg * heads + head) * sq * sk;

    using TileT = conditional_t<is_same_v<T, half>, half, float>;
    constexpr bool PreScaleK = is_same_v<TileT, float>;
    constexpr uint PITCH = 64 + 8;
    constexpr uint BPITCH = 32 + 4;
    alignas(16) threadgroup TileT q_tg[16 * PITCH];
    alignas(16) threadgroup TileT do_tg[16 * PITCH];
    alignas(16) threadgroup float bias_tg[16 * BPITCH];
    threadgroup float lse_tg[16];
    threadgroup float delta_tg[16];

    for (uint r = r_start; r < r_end; ++r) {
        const bool first_row = (r == r_start);
        const ulong row = b * rows + r;
        const ulong q_base = row * heads * sq * 64 + head * (SequenceMajor ? 64 : sq * 64);
        const ulong kv_base = row * heads * sk * 64 + head * (SequenceMajor ? 64 : sk * 64);
        const ulong stat_base = (row * heads + head) * sq;
        const bool row_any_mask = HasMask ? any_mask[row] : true;
        const bool kept0 = !HasMask || ((FullTiles || kp0 < sk) && keep[row * sk + kp0]);

        simdgroup_matrix<TileT, 8, 8> k_reg[8], v_reg[8];
        const bool v0 = FullTiles || kp0 < sk;
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 8; ++d) {
            ulong off = kv_base + kp0 * stride + d * 8 + col;
            if constexpr (PreScaleK) {
                k_reg[d].thread_elements()[0] = v0 ? float(k[off]) * sc_log2 : 0.0f;
                k_reg[d].thread_elements()[1] = v0 ? float(k[off + 1]) * sc_log2 : 0.0f;
            } else {
                k_reg[d].thread_elements()[0] = v0 ? TileT(k[off]) : TileT(0);
                k_reg[d].thread_elements()[1] = v0 ? TileT(k[off + 1]) : TileT(0);
            }
            v_reg[d].thread_elements()[0] = v0 ? TileT(v[off]) : TileT(0);
            v_reg[d].thread_elements()[1] = v0 ? TileT(v[off + 1]) : TileT(0);
        }

        simdgroup_float8x8 dk_acc[8], dv_acc[8];
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 8; ++d) {
            dk_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            dv_acc[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

        for (uint q_blk = 0; q_blk < sq; q_blk += 16) {
            #pragma clang loop unroll(full)
            for (uint i = tid; i < 256u; i += 128u) {
                uint qr = i >> 4, d = (i & 15u) << 2;
                ulong off = q_base + (q_blk + qr) * stride + d;
                using Quad = vec<TileT, 4>;
                Quad qv(0), dov(0);
                if (FullTiles || q_blk + qr < sq) {
                    if constexpr (is_same_v<T, float>) {
                        qv = Quad(*reinterpret_cast<const device packed_float4*>(q + off));
                        dov = Quad(*reinterpret_cast<const device packed_float4*>(dout + off));
                    } else if constexpr (is_same_v<T, half>) {
                        qv = Quad(*reinterpret_cast<const device packed_half4*>(q + off));
                        dov = Quad(*reinterpret_cast<const device packed_half4*>(dout + off));
                    } else {
                        qv = Quad(q[off], q[off + 1], q[off + 2], q[off + 3]);
                        dov = Quad(dout[off], dout[off + 1], dout[off + 2], dout[off + 3]);
                    }
                }
                *reinterpret_cast<threadgroup Quad*>(q_tg + qr * PITCH + d) = qv;
                *reinterpret_cast<threadgroup Quad*>(do_tg + qr * PITCH + d) = dov;
            }
            {
                uint qr = tid >> 3, kl = (tid & 7u) << 2;
                uint gm = q_blk + qr, gn = key_base + kl;
                float4 bv(0.0f);
                if constexpr (FullTiles) {
                    bv = float4(*reinterpret_cast<const device packed_float4*>(bias + bias_base + gm * sk + gn));
                } else if (gm < sq) {
                    bv.x = (gn < sk) ? bias[bias_base + gm * sk + gn] : 0.0f;
                    bv.y = (gn + 1 < sk) ? bias[bias_base + gm * sk + gn + 1] : 0.0f;
                    bv.z = (gn + 2 < sk) ? bias[bias_base + gm * sk + gn + 2] : 0.0f;
                    bv.w = (gn + 3 < sk) ? bias[bias_base + gm * sk + gn + 3] : 0.0f;
                }
                *reinterpret_cast<threadgroup float4*>(bias_tg + qr * BPITCH + kl) = bv * LOG2E;
            }
            if (tid < 16u) {
                uint gm = q_blk + tid;
                lse_tg[tid] = (FullTiles || gm < sq) ? lse[stat_base + gm] * LOG2E : 0.0f;
                delta_tg[tid] = (FullTiles || gm < sq) ? delta[stat_base + gm] : 0.0f;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 st_dots[2], dpt_dots[2];
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                st_dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                dpt_dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }

            #pragma clang loop unroll(full)
            for (uint d = 0; d < 8; ++d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i) {
                    simdgroup_matrix<TileT, 8, 8> qm, dom;
                    simdgroup_load(qm, q_tg + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                    simdgroup_load(dom, do_tg + i * 8 * PITCH + d * 8, PITCH, ulong2(0), true);
                    simdgroup_multiply_accumulate(st_dots[i], k_reg[d], qm, st_dots[i]);
                    simdgroup_multiply_accumulate(dpt_dots[i], v_reg[d], dom, dpt_dots[i]);
                }
            }

            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                uint ql0 = i * 8 + col, ql1 = ql0 + 1;
                float lse_a = lse_tg[ql0], lse_b = lse_tg[ql1];
                float del_a = delta_tg[ql0], del_b = delta_tg[ql1];
                const bool vq0 = FullTiles || (q_blk + ql0 < sq);
                const bool vq1 = FullTiles || (q_blk + ql1 < sq);
                const bool vk0 = FullTiles || (kp0 < sk);
                float p0, p1;
                if (HasMask && !row_any_mask) {
                    p0 = (vq0 && vk0) ? inv_sk : 0.0f;
                    p1 = (vq1 && vk0) ? inv_sk : 0.0f;
                } else {
                    float b0 = bias_tg[ql0 * BPITCH + kl0], b1 = bias_tg[ql1 * BPITCH + kl0];
                    float l0, l1;
                    if constexpr (PreScaleK) {
                        l0 = kept0 ? (st_dots[i].thread_elements()[0] + b0) : -1e9f * LOG2E;
                        l1 = kept0 ? (st_dots[i].thread_elements()[1] + b1) : -1e9f * LOG2E;
                    } else {
                        l0 = kept0 ? fma(st_dots[i].thread_elements()[0], sc_log2, b0) : -1e9f * LOG2E;
                        l1 = kept0 ? fma(st_dots[i].thread_elements()[1], sc_log2, b1) : -1e9f * LOG2E;
                    }
                    p0 = (vq0 && vk0) ? metal::fast::exp2(l0 - lse_a) : 0.0f;
                    p1 = (vq1 && vk0) ? metal::fast::exp2(l1 - lse_b) : 0.0f;
                }
                float d0 = p0 * (dpt_dots[i].thread_elements()[0] - del_a);
                float d1 = p1 * (dpt_dots[i].thread_elements()[1] - del_b);
                if constexpr (!AdditiveMask && HasMask) {
                    if (!kept0) { d0 = 0.0f; d1 = 0.0f; }
                }
                st_dots[i].thread_elements()[0] = p0;
                st_dots[i].thread_elements()[1] = p1;
                dpt_dots[i].thread_elements()[0] = d0;
                dpt_dots[i].thread_elements()[1] = d1;
                bias_tg[ql0 * BPITCH + kl0] = d0;
                bias_tg[ql1 * BPITCH + kl0] = d1;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            {
                uint qr = lane >> 1, kl = first + ((lane & 1u) << 2);
                uint gm = q_blk + qr, gn = key_base + kl;
                if constexpr (FullTiles) {
                    ulong off = db_group_base + gm * sk + gn;
                    float4 val = *reinterpret_cast<threadgroup float4*>(bias_tg + qr * BPITCH + kl);
                    if (first_row) {
                        *reinterpret_cast<device packed_float4*>(db + off) = packed_float4(val);
                    } else {
                        float4 cur = float4(*reinterpret_cast<const device packed_float4*>(db + off));
                        *reinterpret_cast<device packed_float4*>(db + off) = packed_float4(cur + val);
                    }
                } else if (gm < sq) {
                    for (uint c = 0; c < 4; ++c) {
                        if (gn + c < sk) {
                            ulong off = db_group_base + gm * sk + gn + c;
                            float val = bias_tg[qr * BPITCH + kl + c];
                            if (first_row) db[off] = val;
                            else db[off] += val;
                        }
                    }
                }
            }

            #pragma clang loop unroll(full)
            for (uint d = 0; d < 8; ++d) {
                #pragma clang loop unroll(full)
                for (uint i = 0; i < 2; ++i) {
                    simdgroup_matrix<TileT, 8, 8> qm, dom;
                    simdgroup_load(qm, q_tg + i * 8 * PITCH + d * 8, PITCH);
                    simdgroup_load(dom, do_tg + i * 8 * PITCH + d * 8, PITCH);
                    if constexpr (is_same_v<TileT, float>) {
                        simdgroup_multiply_accumulate(dk_acc[d], dpt_dots[i], qm, dk_acc[d]);
                        simdgroup_multiply_accumulate(dv_acc[d], st_dots[i], dom, dv_acc[d]);
                    } else {
                        simdgroup_float8x8 qf, dof;
                        qf.thread_elements()[0] = float(qm.thread_elements()[0]);
                        qf.thread_elements()[1] = float(qm.thread_elements()[1]);
                        dof.thread_elements()[0] = float(dom.thread_elements()[0]);
                        dof.thread_elements()[1] = float(dom.thread_elements()[1]);
                        simdgroup_multiply_accumulate(dk_acc[d], dpt_dots[i], qf, dk_acc[d]);
                        simdgroup_multiply_accumulate(dv_acc[d], st_dots[i], dof, dv_acc[d]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (FullTiles || kp0 < sk) {
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 8; ++d) {
                dk[kv_base + kp0 * stride + d * 8 + col] = T(dk_acc[d].thread_elements()[0] * scale);
                dk[kv_base + kp0 * stride + d * 8 + col + 1] = T(dk_acc[d].thread_elements()[1] * scale);
                dv[kv_base + kp0 * stride + d * 8 + col] = T(dv_acc[d].thread_elements()[0]);
                dv[kv_base + kp0 * stride + d * 8 + col + 1] = T(dv_acc[d].thread_elements()[1]);
            }
        }
    }
"""

# In-place sliding-window D=32 attention shader: 2 simdgroups = 64 threads = 32 queries per threadgroup.
# Reads K and V directly from ungathered [..., N, H, 32] tensors (zero 4x gather copy),
# optionally fuses +q_bias on Q load and *sigmoid(gate) on output write.
WINDOWED_ATTENTION_D32_16Q = """
    const uint tid = thread_index_in_threadgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;

    const uint rows = q_shape[1];
    const ulong n_atoms = q_shape[2];
    const ulong heads = q_shape[3];
    const uint nw = uint(bias_shape[1]);
    const uint wq = uint(bias_shape[3]);
    const uint wk = uint(bias_shape[4]);
    const int pad_left = int((wk - wq) / 2);
    const uint q_tiles_per_win = (wq + 31u) / 32u;

    const uint w = threadgroup_position_in_grid.x / q_tiles_per_win;
    const uint q_tile = threadgroup_position_in_grid.x % q_tiles_per_win;
    const ulong row = threadgroup_position_in_grid.y;
    const ulong head = threadgroup_position_in_grid.z;

    const ulong stride = heads * 32ul;
    const ulong qkv_base = row * n_atoms * stride + head * 32ul;
    const ulong bias_base = ((row / rows * ulong(nw) + ulong(w)) * heads + head) * ulong(wq) * ulong(wk);

    const uint ql0 = q_tile * 32u + simd * 16u + (((lane >> 1) & 3u) | ((lane >> 2) & 4u));
    const uint ql1 = ql0 + 8u;
    const uint qg0 = w * wq + ql0;
    const uint qg1 = w * wq + ql1;
    const uint col = ((lane & 8u) >> 1) + ((lane & 1u) << 1);

    constexpr float LOG2E = 1.4426950408889634f;
    const float sc_log2 = scale[0] * LOG2E;

    using TileT = conditional_t<WidenBF16, float, T>;
    constexpr bool PreScaleQ = is_same_v<TileT, float>;
    constexpr uint PITCH = 32u + 8u;
    alignas(16) threadgroup TileT keys[16u * PITCH];
    alignas(16) threadgroup TileT values[16u * PITCH];

    simdgroup_matrix<TileT, 8, 8> q_reg[2][4];
    const bool vq0 = ql0 < wq;
    const bool vq1 = ql1 < wq;
    #pragma clang loop unroll(full)
    for (uint d = 0; d < 4; ++d) {
        ulong off0 = qkv_base + ulong(qg0) * stride + d * 8u + col;
        ulong off1 = qkv_base + ulong(qg1) * stride + d * 8u + col;
        float qb0 = HasQBias ? float(q_bias[head * 32ul + d * 8u + col]) : 0.0f;
        float qb1 = HasQBias ? float(q_bias[head * 32ul + d * 8u + col + 1u]) : 0.0f;
        if constexpr (PreScaleQ) {
            q_reg[0][d].thread_elements()[0] = vq0 ? (float(q[off0]) + qb0) * sc_log2 : 0.0f;
            q_reg[0][d].thread_elements()[1] = vq0 ? (float(q[off0 + 1u]) + qb1) * sc_log2 : 0.0f;
            q_reg[1][d].thread_elements()[0] = vq1 ? (float(q[off1]) + qb0) * sc_log2 : 0.0f;
            q_reg[1][d].thread_elements()[1] = vq1 ? (float(q[off1 + 1u]) + qb1) * sc_log2 : 0.0f;
        } else {
            q_reg[0][d].thread_elements()[0] = vq0 ? TileT(float(q[off0]) + qb0) : TileT(0);
            q_reg[0][d].thread_elements()[1] = vq0 ? TileT(float(q[off0 + 1u]) + qb1) : TileT(0);
            q_reg[1][d].thread_elements()[0] = vq1 ? TileT(float(q[off1]) + qb0) : TileT(0);
            q_reg[1][d].thread_elements()[1] = vq1 ? TileT(float(q[off1 + 1u]) + qb1) : TileT(0);
        }
    }

    float max0 = -INFINITY, max1 = -INFINITY;
    float tot0 = 0.0f, tot1 = 0.0f;
    simdgroup_float8x8 num[2][4];
    #pragma clang loop unroll(full)
    for (uint qm = 0; qm < 2; ++qm)
        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d)
            num[qm][d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const int k_win_base = int(w * wq) - pad_left;
    const ulong keep_base = row * n_atoms;

    for (uint block = 0; block < wk; block += 16u) {
        int k_blk_start = k_win_base + int(block);
        if (k_blk_start + 16 <= 0 || k_blk_start >= int(n_atoms)) {
            continue;
        }
        #pragma clang loop unroll(full)
        for (uint idx = tid; idx < 128u; idx += 64u) {
            uint r = idx >> 3;
            uint d = (idx & 7u) << 2;
            int kg = k_blk_start + int(r);
            using Quad = vec<TileT, 4>;
            Quad kv(0), vv(0);
            if (kg >= 0 && kg < int(n_atoms) && (block + r) < wk && (!HasMask || keep[keep_base + ulong(kg)])) {
                ulong off = qkv_base + ulong(kg) * stride + d;
                if constexpr (is_same_v<T, float> && is_same_v<TileT, float>) {
                    kv = Quad(*reinterpret_cast<const device packed_float4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_float4*>(v + off));
                } else if constexpr (is_same_v<T, half> && is_same_v<TileT, half>) {
                    kv = Quad(*reinterpret_cast<const device packed_half4*>(k + off));
                    vv = Quad(*reinterpret_cast<const device packed_half4*>(v + off));
                } else {
                    kv = Quad(k[off], k[off + 1u], k[off + 2u], k[off + 3u]);
                    vv = Quad(v[off], v[off + 1u], v[off + 2u], v[off + 3u]);
                }
            }
            *reinterpret_cast<threadgroup Quad*>(keys + r * PITCH + d) = kv;
            *reinterpret_cast<threadgroup Quad*>(values + r * PITCH + d) = vv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 dots[2][2];
        #pragma clang loop unroll(full)
        for (uint qm = 0; qm < 2; ++qm)
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i)
                dots[qm][i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                simdgroup_matrix<TileT, 8, 8> km;
                simdgroup_load(km, keys + i * 8u * PITCH + d * 8u, PITCH, ulong2(0), true);
                simdgroup_multiply_accumulate(dots[0][i], q_reg[0][d], km, dots[0][i]);
                simdgroup_multiply_accumulate(dots[1][i], q_reg[1][d], km, dots[1][i]);
            }
        }

        float lmax0 = -INFINITY, lmax1 = -INFINITY;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            uint kl = block + i * 8u + col;
            int kg0 = k_win_base + int(kl);
            int kg1 = kg0 + 1;
            bool ok0 = (kl < wk) && (kg0 >= 0) && (kg0 < int(n_atoms))
                       && (!HasMask || keep[keep_base + ulong(kg0)]);
            bool ok1 = (kl + 1u < wk) && (kg1 >= 0) && (kg1 < int(n_atoms))
                       && (!HasMask || keep[keep_base + ulong(kg1)]);
            ulong bo0 = bias_base + ulong(ql0) * ulong(wk) + ulong(kl);
            ulong bo1 = bias_base + ulong(ql1) * ulong(wk) + ulong(kl);
            float l00, l01, l10, l11;
            if constexpr (PreScaleQ) {
                l00 = (vq0 && ok0) ? fma(float(bias[bo0]), LOG2E, dots[0][i].thread_elements()[0]) : -INFINITY;
                l01 = (vq0 && ok1) ? fma(float(bias[bo0 + 1u]), LOG2E, dots[0][i].thread_elements()[1]) : -INFINITY;
                l10 = (vq1 && ok0) ? fma(float(bias[bo1]), LOG2E, dots[1][i].thread_elements()[0]) : -INFINITY;
                l11 = (vq1 && ok1) ? fma(float(bias[bo1 + 1u]), LOG2E, dots[1][i].thread_elements()[1]) : -INFINITY;
            } else {
                l00 = (vq0 && ok0)
                    ? fma(dots[0][i].thread_elements()[0], sc_log2, float(bias[bo0]) * LOG2E) : -INFINITY;
                l01 = (vq0 && ok1)
                    ? fma(dots[0][i].thread_elements()[1], sc_log2, float(bias[bo0 + 1u]) * LOG2E) : -INFINITY;
                l10 = (vq1 && ok0)
                    ? fma(dots[1][i].thread_elements()[0], sc_log2, float(bias[bo1]) * LOG2E) : -INFINITY;
                l11 = (vq1 && ok1)
                    ? fma(dots[1][i].thread_elements()[1], sc_log2, float(bias[bo1 + 1u]) * LOG2E) : -INFINITY;
            }
            dots[0][i].thread_elements()[0] = l00;
            dots[0][i].thread_elements()[1] = l01;
            dots[1][i].thread_elements()[0] = l10;
            dots[1][i].thread_elements()[1] = l11;
            lmax0 = max(lmax0, max(l00, l01));
            lmax1 = max(lmax1, max(l10, l11));
        }
        lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(1)));
        lmax0 = max(lmax0, simd_shuffle_xor(lmax0, ushort(8)));
        lmax1 = max(lmax1, simd_shuffle_xor(lmax1, ushort(1)));
        lmax1 = max(lmax1, simd_shuffle_xor(lmax1, ushort(8)));
        float nmax0 = max(max0, lmax0), nmax1 = max(max1, lmax1);
        float resc0 = (max0 == -INFINITY || nmax0 == -INFINITY) ? 0.0f : metal::fast::exp2(max0 - nmax0);
        float resc1 = (max1 == -INFINITY || nmax1 == -INFINITY) ? 0.0f : metal::fast::exp2(max1 - nmax1);
        float lsum0 = 0.0f, lsum1 = 0.0f;
        using ProbT = conditional_t<is_same_v<TileT, half>, half, float>;
        simdgroup_matrix<ProbT, 8, 8> p_m[2][2];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < 2; ++i) {
            float d00 = dots[0][i].thread_elements()[0], d01 = dots[0][i].thread_elements()[1];
            float d10 = dots[1][i].thread_elements()[0], d11 = dots[1][i].thread_elements()[1];
            float w00 = d00 == -INFINITY ? 0.0f : metal::fast::exp2(d00 - nmax0);
            float w01 = d01 == -INFINITY ? 0.0f : metal::fast::exp2(d01 - nmax0);
            float w10 = d10 == -INFINITY ? 0.0f : metal::fast::exp2(d10 - nmax1);
            float w11 = d11 == -INFINITY ? 0.0f : metal::fast::exp2(d11 - nmax1);
            p_m[0][i].thread_elements()[0] = ProbT(w00);
            p_m[0][i].thread_elements()[1] = ProbT(w01);
            p_m[1][i].thread_elements()[0] = ProbT(w10);
            p_m[1][i].thread_elements()[1] = ProbT(w11);
            lsum0 += w00 + w01;
            lsum1 += w10 + w11;
        }
        lsum0 += simd_shuffle_xor(lsum0, ushort(1));
        lsum0 += simd_shuffle_xor(lsum0, ushort(8));
        lsum1 += simd_shuffle_xor(lsum1, ushort(1));
        lsum1 += simd_shuffle_xor(lsum1, ushort(8));
        tot0 = resc0 * tot0 + lsum0;
        tot1 = resc1 * tot1 + lsum1;
        max0 = nmax0;
        max1 = nmax1;

        #pragma clang loop unroll(full)
        for (uint d = 0; d < 4; ++d) {
            num[0][d].thread_elements()[0] *= resc0;
            num[0][d].thread_elements()[1] *= resc0;
            num[1][d].thread_elements()[0] *= resc1;
            num[1][d].thread_elements()[1] *= resc1;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < 2; ++i) {
                simdgroup_matrix<TileT, 8, 8> vm;
                simdgroup_load(vm, values + i * 8u * PITCH + d * 8u, PITCH);
                if constexpr (is_same_v<TileT, ProbT>) {
                    simdgroup_multiply_accumulate(num[0][d], p_m[0][i], vm, num[0][d]);
                    simdgroup_multiply_accumulate(num[1][d], p_m[1][i], vm, num[1][d]);
                } else {
                    simdgroup_float8x8 vf;
                    vf.thread_elements()[0] = float(vm.thread_elements()[0]);
                    vf.thread_elements()[1] = float(vm.thread_elements()[1]);
                    simdgroup_multiply_accumulate(num[0][d], p_m[0][i], vf, num[0][d]);
                    simdgroup_multiply_accumulate(num[1][d], p_m[1][i], vf, num[1][d]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint ql_pair[2] = {ql0, ql1};
    const uint qg_pair[2] = {qg0, qg1};
    const float tot_pair[2] = {tot0, tot1};
    const float max_pair[2] = {max0, max1};
    #pragma clang loop unroll(full)
    for (uint qm = 0; qm < 2; ++qm) {
        if (ql_pair[qm] < wq) {
            float inv = tot_pair[qm] > 0.0f ? (1.0f / tot_pair[qm]) : 0.0f;
            ulong base = qkv_base + ulong(qg_pair[qm]) * stride;
#ifdef HPF_SAVE_LSE
            if (col == 0u) {
                ulong lse_idx = (row * n_atoms + ulong(qg_pair[qm])) * heads + head;
                lse[lse_idx] = (tot_pair[qm] > 0.0f)
                    ? (max_pair[qm] * 0.6931471805599453f + metal::log(tot_pair[qm]))
                    : (-INFINITY);
            }
#endif
            #pragma clang loop unroll(full)
            for (uint d = 0; d < 4; ++d) {
                ulong off = base + d * 8u + col;
                float o0 = num[qm][d].thread_elements()[0] * inv;
                float o1 = num[qm][d].thread_elements()[1] * inv;
                if constexpr (HasGate) {
                    o0 *= 1.0f / (1.0f + metal::fast::exp(-float(gate[off])));
                    o1 *= 1.0f / (1.0f + metal::fast::exp(-float(gate[off + 1u])));
                }
                out[off] = T(o0);
                out[off + 1u] = T(o1);
            }
        }
    }
"""

# Fused token-to-atom gather + linear combine + SwiGLU activation (+ optional inv_scale):
#   h1 = ca * A[m, t, j] + cb * B[mc, t, j] + C[mc, t, j] + Hq[m, n, j]
#   h2 = ca * A[m, t, j+H] + cb * B[mc, t, j+H] + C[mc, t, j+H] + Hq[m, n, j+H]
#   out[m, n, j] = OT((silu(h1) * h2) * inv_scale)
FACTORED_SWIGLU_GATHER = """
    const uint hdim = uint(hq_shape[2]) >> 1;
    const uint n_atoms = uint(hq_shape[1]);
    const uint t1 = uint(a_shape[1]);
    const uint mc_size = uint(b_shape[0]);
    const float sc = inv_scale[0];

    const uint mn = thread_position_in_grid.y;
    if (mn >= uint(hq_shape[0]) * n_atoms) return;
    const uint m = mn / n_atoms;
    const uint n = mn % n_atoms;
    int ti = int(ids[n]);
    if (ti < 0) ti += int(t1);
    const uint t = uint(clamp(ti, 0, int(t1) - 1));
    const uint mc = (mc_size == 1u) ? 0u : m;
    const float ca_v = float(ca[mn]);
    const float cb_v = float(cb[mn]);

    const ulong stride2 = ulong(hdim) << 1;
    const ulong ia = (ulong(m) * ulong(t1) + ulong(t)) * stride2;
    const ulong ib = (ulong(mc) * ulong(t1) + ulong(t)) * stride2;
    const ulong iq = ulong(mn) * stride2;
    const ulong io = ulong(mn) * ulong(hdim);

    if constexpr (Vec4) {
        const uint j = thread_position_in_grid.x << 2;
        if (j >= hdim) return;
        #pragma clang loop unroll(full)
        for (uint k = 0; k < 4u; ++k) {
            uint jk = j + k;
            float h1 = ca_v * float(a[ia + jk]) + cb_v * float(b[ib + jk])
                     + float(c[ib + jk]) + float(hq[iq + jk]);
            float h2 = ca_v * float(a[ia + hdim + jk]) + cb_v * float(b[ib + hdim + jk])
                     + float(c[ib + hdim + jk]) + float(hq[iq + hdim + jk]);
            float g = (h1 / (1.0f + metal::fast::exp(-h1))) * h2 * sc;
            out[io + jk] = OT(g);
        }
    } else {
        const uint j = thread_position_in_grid.x;
        if (j >= hdim) return;
        float h1 = ca_v * float(a[ia + j]) + cb_v * float(b[ib + j])
                 + float(c[ib + j]) + float(hq[iq + j]);
        float h2 = ca_v * float(a[ia + hdim + j]) + cb_v * float(b[ib + hdim + j])
                 + float(c[ib + hdim + j]) + float(hq[iq + hdim + j]);
        float g = (h1 / (1.0f + metal::fast::exp(-h1))) * h2 * sc;
        out[io + j] = OT(g);
    }
"""

# Single-kernel weighted Kabsch rigid alignment via Horn's 4x4 quaternion eigensystem.
# Aligns src[B, N, 3] onto dst[B, N, 3] under nonnegative weights[W_B, N] (W_B in {1, B}).
# One 128-thread threadgroup (4 simdgroups) per batch element.
WEIGHTED_RIGID_ALIGN = """
    const uint tid = thread_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint b = threadgroup_position_in_grid.y;
    const uint n_atoms = uint(src_shape[1]);
    const uint wb = (uint(weights_shape[0]) == 1u) ? 0u : b;
    const ulong base = ulong(b) * ulong(n_atoms) * 3ul;
    const ulong wbase = ulong(wb) * ulong(n_atoms);

    threadgroup float red[4][10];
    threadgroup float centroids[6];
    threadgroup float rot[9];

    // Pass 1: weighted centroids for src and dst.
    float sw = 0.0f;
    float ssx = 0.0f, ssy = 0.0f, ssz = 0.0f;
    float sdx = 0.0f, sdy = 0.0f, sdz = 0.0f;
    for (uint i = tid; i < n_atoms; i += 128u) {
        float w = weights[wbase + i];
        ulong off = base + ulong(i) * 3ul;
        sw += w;
        ssx += w * float(src[off + 0u]);
        ssy += w * float(src[off + 1u]);
        ssz += w * float(src[off + 2u]);
        sdx += w * float(dst[off + 0u]);
        sdy += w * float(dst[off + 1u]);
        sdz += w * float(dst[off + 2u]);
    }
    sw = simd_sum(sw);
    ssx = simd_sum(ssx); ssy = simd_sum(ssy); ssz = simd_sum(ssz);
    sdx = simd_sum(sdx); sdy = simd_sum(sdy); sdz = simd_sum(sdz);
    if (lane == 0u) {
        red[sg][0] = sw;
        red[sg][1] = ssx; red[sg][2] = ssy; red[sg][3] = ssz;
        red[sg][4] = sdx; red[sg][5] = sdy; red[sg][6] = sdz;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float tw = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        float denom = max(tw, min_weight[0]);
        float inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
        centroids[0] = (red[0][1] + red[1][1] + red[2][1] + red[3][1]) * inv;
        centroids[1] = (red[0][2] + red[1][2] + red[2][2] + red[3][2]) * inv;
        centroids[2] = (red[0][3] + red[1][3] + red[2][3] + red[3][3]) * inv;
        centroids[3] = (red[0][4] + red[1][4] + red[2][4] + red[3][4]) * inv;
        centroids[4] = (red[0][5] + red[1][5] + red[2][5] + red[3][5]) * inv;
        centroids[5] = (red[0][6] + red[1][6] + red[2][6] + red[3][6]) * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scx = centroids[0], scy = centroids[1], scz = centroids[2];
    const float dcx = centroids[3], dcy = centroids[4], dcz = centroids[5];

    // Pass 2: weighted 3x3 cross-covariance cov[i, j] = sum_n w[n] * dst_c[n, i] * src_c[n, j].
    float c00 = 0.0f, c01 = 0.0f, c02 = 0.0f;
    float c10 = 0.0f, c11 = 0.0f, c12 = 0.0f;
    float c20 = 0.0f, c21 = 0.0f, c22 = 0.0f;
    for (uint i = tid; i < n_atoms; i += 128u) {
        float w = weights[wbase + i];
        ulong off = base + ulong(i) * 3ul;
        float sx = float(src[off + 0u]) - scx;
        float sy = float(src[off + 1u]) - scy;
        float sz = float(src[off + 2u]) - scz;
        float wdx = w * (float(dst[off + 0u]) - dcx);
        float wdy = w * (float(dst[off + 1u]) - dcy);
        float wdz = w * (float(dst[off + 2u]) - dcz);
        c00 += wdx * sx; c01 += wdx * sy; c02 += wdx * sz;
        c10 += wdy * sx; c11 += wdy * sy; c12 += wdy * sz;
        c20 += wdz * sx; c21 += wdz * sy; c22 += wdz * sz;
    }
    c00 = simd_sum(c00); c01 = simd_sum(c01); c02 = simd_sum(c02);
    c10 = simd_sum(c10); c11 = simd_sum(c11); c12 = simd_sum(c12);
    c20 = simd_sum(c20); c21 = simd_sum(c21); c22 = simd_sum(c22);
    if (lane == 0u) {
        red[sg][0] = c00; red[sg][1] = c01; red[sg][2] = c02;
        red[sg][3] = c10; red[sg][4] = c11; red[sg][5] = c12;
        red[sg][6] = c20; red[sg][7] = c21; red[sg][8] = c22;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Solve Horn's 4x4 symmetric eigensystem in thread 0 via 6 cyclic Jacobi sweeps.
    if (tid == 0u) {
        float m00 = red[0][0] + red[1][0] + red[2][0] + red[3][0];
        float m01 = red[0][1] + red[1][1] + red[2][1] + red[3][1];
        float m02 = red[0][2] + red[1][2] + red[2][2] + red[3][2];
        float m10 = red[0][3] + red[1][3] + red[2][3] + red[3][3];
        float m11 = red[0][4] + red[1][4] + red[2][4] + red[3][4];
        float m12 = red[0][5] + red[1][5] + red[2][5] + red[3][5];
        float m20 = red[0][6] + red[1][6] + red[2][6] + red[3][6];
        float m21 = red[0][7] + red[1][7] + red[2][7] + red[3][7];
        float m22 = red[0][8] + red[1][8] + red[2][8] + red[3][8];

        float scale = max(max(max(abs(m00), abs(m01)), max(abs(m02), abs(m10))),
                          max(max(abs(m11), abs(m12)), max(max(abs(m20), abs(m21)), abs(m22))));
        if (scale < 1e-30f) {
            rot[0] = 1.0f; rot[1] = 0.0f; rot[2] = 0.0f;
            rot[3] = 0.0f; rot[4] = 1.0f; rot[5] = 0.0f;
            rot[6] = 0.0f; rot[7] = 0.0f; rot[8] = 1.0f;
        } else {
            m00 /= scale; m01 /= scale; m02 /= scale;
            m10 /= scale; m11 /= scale; m12 /= scale;
            m20 /= scale; m21 /= scale; m22 /= scale;

            float A[4][4];
            A[0][0] =  m00 + m11 + m22;
            A[1][1] =  m00 - m11 - m22;
            A[2][2] = -m00 + m11 - m22;
            A[3][3] = -m00 - m11 + m22;
            A[0][1] = A[1][0] = m21 - m12;
            A[0][2] = A[2][0] = m02 - m20;
            A[0][3] = A[3][0] = m10 - m01;
            A[1][2] = A[2][1] = m01 + m10;
            A[1][3] = A[3][1] = m02 + m20;
            A[2][3] = A[3][2] = m12 + m21;

            float V[4][4];
            #pragma clang loop unroll(full)
            for (int r = 0; r < 4; ++r) {
                #pragma clang loop unroll(full)
                for (int c = 0; c < 4; ++c) {
                    V[r][c] = (r == c) ? 1.0f : 0.0f;
                }
            }

            const int ps[6] = {0, 0, 0, 1, 1, 2};
            const int qs[6] = {1, 2, 3, 2, 3, 3};
            for (int sweep = 0; sweep < 6; ++sweep) {
                #pragma clang loop unroll(full)
                for (int pair = 0; pair < 6; ++pair) {
                    int p = ps[pair];
                    int q = qs[pair];
                    float apq = A[p][q];
                    if (abs(apq) > 1e-12f) {
                        float tau = (A[q][q] - A[p][p]) / (2.0f * apq);
                        float denom = abs(tau) + sqrt(1.0f + tau * tau);
                        float t = (tau >= 0.0f) ? (1.0f / denom) : (-1.0f / denom);
                        float cc = rsqrt(1.0f + t * t);
                        float ss = t * cc;
                        A[p][p] -= t * apq;
                        A[q][q] += t * apq;
                        A[p][q] = 0.0f;
                        A[q][p] = 0.0f;
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < 4; ++r) {
                            if (r != p && r != q) {
                                float arp = A[r][p], arq = A[r][q];
                                float nrp = cc * arp - ss * arq;
                                float nrq = ss * arp + cc * arq;
                                A[r][p] = nrp; A[p][r] = nrp;
                                A[r][q] = nrq; A[q][r] = nrq;
                            }
                        }
                        #pragma clang loop unroll(full)
                        for (int r = 0; r < 4; ++r) {
                            float vrp = V[r][p], vrq = V[r][q];
                            V[r][p] = cc * vrp - ss * vrq;
                            V[r][q] = ss * vrp + cc * vrq;
                        }
                    }
                }
            }

            int best = 0;
            float best_val = A[0][0];
            for (int col = 1; col < 4; ++col) {
                if (A[col][col] > best_val) {
                    best_val = A[col][col];
                    best = col;
                }
            }
            float q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
            float inv_n = rsqrt(max(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3, 1e-30f));
            float qw = q0 * inv_n, qx = q1 * inv_n, qy = q2 * inv_n, qz = q3 * inv_n;

            rot[0] = 1.0f - 2.0f * (qy * qy + qz * qz);
            rot[1] = 2.0f * (qx * qy - qw * qz);
            rot[2] = 2.0f * (qx * qz + qw * qy);
            rot[3] = 2.0f * (qx * qy + qw * qz);
            rot[4] = 1.0f - 2.0f * (qx * qx + qz * qz);
            rot[5] = 2.0f * (qy * qz - qw * qx);
            rot[6] = 2.0f * (qx * qz - qw * qy);
            rot[7] = 2.0f * (qy * qz + qw * qx);
            rot[8] = 1.0f - 2.0f * (qx * qx + qy * qy);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 3: apply optimal rigid transform out = (src - sc) @ R^T + dc.
    const float r00 = rot[0], r01 = rot[1], r02 = rot[2];
    const float r10 = rot[3], r11 = rot[4], r12 = rot[5];
    const float r20 = rot[6], r21 = rot[7], r22 = rot[8];
    for (uint i = tid; i < n_atoms; i += 128u) {
        ulong off = base + ulong(i) * 3ul;
        float sx = float(src[off + 0u]) - scx;
        float sy = float(src[off + 1u]) - scy;
        float sz = float(src[off + 2u]) - scz;
        out[off + 0u] = T(r00 * sx + r01 * sy + r02 * sz + dcx);
        out[off + 1u] = T(r10 * sx + r11 * sy + r12 * sz + dcy);
        out[off + 2u] = T(r20 * sx + r21 * sy + r22 * sz + dcz);
    }
"""
