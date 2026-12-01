"""Metal sources for MLX custom kernels."""

NORMALIZE = """
    constexpr uint parts = ChannelFirst ? 4 : 32;
    const uint batch = thread_position_in_grid.z;
    const uint pos = ChannelFirst ? thread_position_in_grid.x : thread_position_in_grid.x / 32;
    const uint lane = ChannelFirst ? thread_position_in_threadgroup.y : thread_index_in_simdgroup;
    const uint positions = x_shape[ChannelFirst ? 2 : 1];
    const uint local = thread_position_in_threadgroup.x;
    threadgroup float partial[4][32];
    float samples[(C + parts - 1) / parts];
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < (C + parts - 1) / parts; ++i) {
        uint c = lane + i * parts;
        uint offset = ChannelFirst ? (batch * C + c) * positions + pos : (batch * positions + pos) * C + c;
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
        #pragma clang loop unroll(full)
        for (uint i = 0; i < (C + parts - 1) / parts; ++i) {
            uint c = lane + i * parts;
            if (c < C)
                out[(batch * positions + pos) * C + c] = O(T(samples[i] * scale * weight[c] + bias[c]));
        }
    }
"""

SWIGLU_GATE = """
    uint i = thread_position_in_grid.x;
    uint hidden = ab_shape[1] / 2;
    uint base = i / hidden * (2 * hidden) + i % hidden;
    float a = float(ab[base]);
    T sigma = T(1.0f / (1.0f + exp(-a)));
    T silu = T(a * float(sigma));
    out[i] = T(float(silu) * float(ab[base + hidden]));
"""

# Fast FP16 LayerNorm (exact FP32 statistics) with optional fused residual update.
# Supports any C divisible by 32 (4 simdgroups = 128 threads, 4 rows per threadgroup).
LN_HALF = """
    const uint sg = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const uint r = threadgroup_position_in_grid.x * 4 + sg;
    const uint M = x_shape[0];
    if (r >= M) return;
    const uint base = r * C;
    constexpr uint K = C / 32;
    float vals[K];
    float sum = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32;
        float v = float(x[base + c]);
        if (HasUpdate) v += float(update[base + c]);
        vals[i] = v;
        sum += v;
    }
    float mean = simd_sum(sum) * (1.0f / float(C));
    float sq = 0.0f;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        vals[i] -= mean;
        sq += vals[i] * vals[i];
    }
    float inv = rsqrt(simd_sum(sq) * (1.0f / float(C)) + eps[0]);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < K; ++i) {
        uint c = lane + i * 32;
        out[base + c] = half(vals[i] * inv * nw[c] + nb[c]);
    }
"""

# Coalesced channel-first LayerNorm ([C, M] InT -> [M, C] half) using a 32x32 threadgroup transpose.
LN_CHFIRST_HALF = """
    const uint pos0 = threadgroup_position_in_grid.x * 32;
    const uint lx = thread_position_in_threadgroup.x;
    const uint ly = thread_position_in_threadgroup.y;
    const uint tid = ly * 32 + lx;
    const uint M = x_shape[1];
    const uint pos = pos0 + lx;
    constexpr uint K = C / 4;
    threadgroup float partial[4][32];
    threadgroup half tile[32][36];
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

    for (uint cb = 0; cb < C; cb += 32) {
        #pragma clang loop unroll(full)
        for (uint j = 0; j < 8; ++j) {
            uint i = (cb / 4) + j;
            uint c = cb + ly + j * 4;
            tile[lx][ly + j * 4] = half(vals[i] * inv * nw[c] + nb[c]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 2; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / 32, c = idx % 32;
            uint gp = pos0 + r;
            if (gp < M)
                *reinterpret_cast<device half4*>(out + gp * C + cb + c) =
                    *reinterpret_cast<threadgroup half4*>(tile[r] + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""

# Batched FP16->FP32 triangle contraction: A[C, N, N] @ B[C, N, N]^T (outgoing) or A^T @ B (incoming).
# Accumulates and stores in FP32 so sums over N cannot overflow FP16 before LayerNorm.
TRIMUL_BMM_FP16_TO_FP32 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint ch = threadgroup_position_in_grid.z;
    const uint tg_r = threadgroup_position_in_grid.y * 32;
    const uint tg_c = threadgroup_position_in_grid.x * 32;
    const uint N = packed_shape[1];
    const uint C_HALF = packed_shape[0] / 2;
    const uint sg_r = (sg / 2) * 16;
    const uint sg_c = (sg % 2) * 16;
    const device half* A = packed + ch * N * N;
    const device half* B = packed + (C_HALF + ch) * N * N;
    device float* O = out + ch * N * N;

    union Smem {
        half ab[2][32 * 40];
        float os[32 * 32];
    };
    threadgroup Smem smem;
    threadgroup half* As = smem.ab[0];
    threadgroup half* Bs = smem.ab[1];

    simdgroup_matrix<float, 8, 8> acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool full_r = (tg_r + 32 <= N);
    const bool full_c = (tg_c + 32 <= N);
    const bool n_div4 = ((N & 3) == 0);

    for (uint k = 0; k < N; k += 32) {
        const bool full_k = (k + 32 <= N);
        if (Outgoing && full_r && full_c && full_k && n_div4) {
            // Fast vectorized half4 loads (1024 halfs = 256 half4 -> 128 threads x 2 half4).
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 2; ++t) {
                uint idx = (tid + t * 128) * 4;
                uint r = idx / 32, c = idx % 32;
                *reinterpret_cast<threadgroup half4*>(As + r * 40 + c) =
                    *reinterpret_cast<const device half4*>(A + (tg_r + r) * N + k + c);
                *reinterpret_cast<threadgroup half4*>(Bs + r * 40 + c) =
                    *reinterpret_cast<const device half4*>(B + (tg_c + r) * N + k + c);
            }
        } else if (!Outgoing && full_r && full_c && full_k && n_div4) {
            // Incoming: load A[k+r, tg_r+c] coalesced into As_t, B[k+r, tg_c+c] coalesced into Bs!
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 2; ++t) {
                uint idx = (tid + t * 128) * 4;
                uint r = idx / 32, c = idx % 32;
                *reinterpret_cast<threadgroup half4*>(As + r * 40 + c) =
                    *reinterpret_cast<const device half4*>(A + (k + r) * N + tg_r + c);
                *reinterpret_cast<threadgroup half4*>(Bs + r * 40 + c) =
                    *reinterpret_cast<const device half4*>(B + (k + r) * N + tg_c + c);
            }
        } else {
            #pragma clang loop unroll(full)
            for (uint t = 0; t < 8; ++t) {
                uint idx = tid + t * 128;
                uint r = idx / 32, c = idx % 32;
                if constexpr (Outgoing) {
                    uint ar = tg_r + r, ac = k + c;
                    As[r * 40 + c] = (ar < N && ac < N) ? A[ar * N + ac] : half(0);
                    uint br = tg_c + r, bc = k + c;
                    Bs[r * 40 + c] = (br < N && bc < N) ? B[br * N + bc] : half(0);
                } else {
                    uint ar = k + r, ac = tg_r + c;
                    As[r * 40 + c] = (ar < N && ac < N) ? A[ar * N + ac] : half(0);
                    uint br = k + r, bc = tg_c + c;
                    Bs[r * 40 + c] = (br < N && bc < N) ? B[br * N + bc] : half(0);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> a_m[2], b_m[2];
            if constexpr (Outgoing) {
                simdgroup_load(a_m[0], As + (sg_r + 0) * 40 + kk, 40);
                simdgroup_load(a_m[1], As + (sg_r + 8) * 40 + kk, 40);
                simdgroup_load(b_m[0], Bs + (sg_c + 0) * 40 + kk, 40, ulong2(0), true);
                simdgroup_load(b_m[1], Bs + (sg_c + 8) * 40 + kk, 40, ulong2(0), true);
            } else {
                simdgroup_load(a_m[0], As + kk * 40 + (sg_r + 0), 40, ulong2(0), true);
                simdgroup_load(a_m[1], As + kk * 40 + (sg_r + 8), 40, ulong2(0), true);
                simdgroup_load(b_m[0], Bs + kk * 40 + (sg_c + 0), 40);
                simdgroup_load(b_m[1], Bs + kk * 40 + (sg_c + 8), 40);
            }
            #pragma clang loop unroll(full)
            for (int i = 0; i < 2; ++i)
                for (int j = 0; j < 2; ++j)
                    simdgroup_multiply_accumulate(acc[i][j], a_m[i], b_m[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (full_r && full_c) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                simdgroup_store(acc[i][j], O + (tg_r + sg_r + i * 8) * N + tg_c + sg_c + j * 8, N);
    } else {
        threadgroup float* Os = smem.os;
        #pragma clang loop unroll(full)
        for (int i = 0; i < 2; ++i)
            for (int j = 0; j < 2; ++j)
                simdgroup_store(acc[i][j], Os + (sg_r + i * 8) * 32 + sg_c + j * 8, 32);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 8; ++t) {
            uint idx = tid + t * 128;
            uint r = idx / 32, c = idx % 32;
            uint gr = tg_r + r, gc = tg_c + c;
            if (gr < N && gc < N) O[gr * N + gc] = Os[idx];
        }
    }
"""

# Fused FP16 SwiGLU up-projection + SiLU*gate (strict FP32 accumulation).
# Computes G[M, H] = silu(X @ W1^T) * (X @ W2^T) without materializing [M, 2H].
SWIGLU_UP_GATE_FP16 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_m = threadgroup_position_in_grid.y * 64;
    const uint tg_h = threadgroup_position_in_grid.x * 32;
    const uint M = X_shape[0];
    const uint sg_r = (sg / 2) * 32;
    const uint sg_c = (sg % 2) * 16;

    threadgroup half As[64 * 40];
    threadgroup half W1s[32 * 40];
    threadgroup half W2s[32 * 40];

    simdgroup_matrix<float, 8, 8> acc_a[4][2];
    simdgroup_matrix<float, 8, 8> acc_b[4][2];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            acc_a[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_b[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    for (uint k = 0; k < K_DIM; k += 32) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 4; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / 32, c = idx % 32;
            uint gr = tg_m + r;
            *reinterpret_cast<threadgroup half4*>(As + r * 40 + c) =
                gr < M ? *reinterpret_cast<const device half4*>(X + gr * K_DIM + k + c) : half4(0);
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 2; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / 32, c = idx % 32;
            *reinterpret_cast<threadgroup half4*>(W1s + r * 40 + c) =
                *reinterpret_cast<const device half4*>(W12 + (tg_h + r) * K_DIM + k + c);
            *reinterpret_cast<threadgroup half4*>(W2s + r * 40 + c) =
                *reinterpret_cast<const device half4*>(W12 + (H_DIM + tg_h + r) * K_DIM + k + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> x_m[4], w1_m[2], w2_m[2];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                simdgroup_load(x_m[i], As + (sg_r + i * 8) * 40 + kk, 40);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                simdgroup_load(w1_m[j], W1s + (sg_c + j * 8) * 40 + kk, 40, ulong2(0), true);
                simdgroup_load(w2_m[j], W2s + (sg_c + j * 8) * 40 + kk, 40, ulong2(0), true);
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

    if (tg_m + 64 <= M) {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 2; ++j) {
                simdgroup_matrix<half, 8, 8> g_m;
                float a0 = acc_a[i][j].thread_elements()[0];
                float a1 = acc_a[i][j].thread_elements()[1];
                float b0 = acc_b[i][j].thread_elements()[0];
                float b1 = acc_b[i][j].thread_elements()[1];
                g_m.thread_elements()[0] = half((a0 / (1.0f + exp(-a0))) * b0);
                g_m.thread_elements()[1] = half((a1 / (1.0f + exp(-a1))) * b1);
                simdgroup_store(g_m, G + (tg_m + sg_r + i * 8) * H_DIM + tg_h + sg_c + j * 8, H_DIM);
            }
    } else {
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 2; ++j) {
                simdgroup_matrix<half, 8, 8> g_m;
                float a0 = acc_a[i][j].thread_elements()[0];
                float a1 = acc_a[i][j].thread_elements()[1];
                float b0 = acc_b[i][j].thread_elements()[0];
                float b1 = acc_b[i][j].thread_elements()[1];
                g_m.thread_elements()[0] = half((a0 / (1.0f + exp(-a0))) * b0);
                g_m.thread_elements()[1] = half((a1 / (1.0f + exp(-a1))) * b1);
                simdgroup_store(g_m, As + (sg_r + i * 8) * 32 + sg_c + j * 8, 32);
            }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint t = 0; t < 4; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / 32, c = idx % 32;
            uint gr = tg_m + r;
            if (gr < M)
                *reinterpret_cast<device half4*>(G + gr * H_DIM + tg_h + c) =
                    *reinterpret_cast<threadgroup half4*>(As + idx);
        }
    }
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

    threadgroup half Gs[64 * 40];
    threadgroup half Ws[64 * 40];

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
            uint gr = tg_m + r;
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
        uint gr = tg_m + sg_r + r;
        if (gr < M) {
            uint off = gr * N_DIM + tg_n + sg_c + c;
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

# Fused FP16 TriMul input projection + sigmoid gating + masking + transpose into [2C, N*N].
TRIMUL_IN_PACK_FP16 = """
    const uint tid = thread_index_in_threadgroup;
    const uint sg = simdgroup_index_in_threadgroup;
    const uint tg_m = threadgroup_position_in_grid.x * 64;
    const uint tg_c = threadgroup_position_in_grid.y * 32;
    const uint M = X_shape[0];
    const uint sg_r = (sg / 2) * 32;
    const uint sg_c = (sg % 2) * 16;

    threadgroup half As[64 * 40];
    threadgroup half Wps[32 * 40];
    threadgroup half Wgs[32 * 40];

    simdgroup_matrix<float, 8, 8> acc_p[4][2];
    simdgroup_matrix<float, 8, 8> acc_g[4][2];
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 2; ++j) {
            acc_p[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

    for (uint k = 0; k < K_DIM; k += 32) {
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 4; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / 32, c = idx % 32;
            uint gr = tg_m + r;
            *reinterpret_cast<threadgroup half4*>(As + r * 40 + c) =
                gr < M ? *reinterpret_cast<const device half4*>(X + gr * K_DIM + k + c) : half4(0);
        }
        #pragma clang loop unroll(full)
        for (uint t = 0; t < 2; ++t) {
            uint idx = (tid + t * 128) * 4;
            uint r = idx / 32, c = idx % 32;
            *reinterpret_cast<threadgroup half4*>(Wps + r * 40 + c) =
                *reinterpret_cast<const device half4*>(Wp + (tg_c + r) * K_DIM + k + c);
            *reinterpret_cast<threadgroup half4*>(Wgs + r * 40 + c) =
                *reinterpret_cast<const device half4*>(Wg + (tg_c + r) * K_DIM + k + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> x_m[4], wp_m[2], wg_m[2];
            #pragma clang loop unroll(full)
            for (int i = 0; i < 4; ++i)
                simdgroup_load(x_m[i], As + (sg_r + i * 8) * 40 + kk, 40);
            #pragma clang loop unroll(full)
            for (int j = 0; j < 2; ++j) {
                simdgroup_load(wp_m[j], Wps + (sg_c + j * 8) * 40 + kk, 40, ulong2(0), true);
                simdgroup_load(wg_m[j], Wgs + (sg_c + j * 8) * 40 + kk, 40, ulong2(0), true);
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
            simdgroup_matrix<half, 8, 8> v_m;
            float p0 = acc_p[i][j].thread_elements()[0];
            float p1 = acc_p[i][j].thread_elements()[1];
            float g0 = acc_g[i][j].thread_elements()[0];
            float g1 = acc_g[i][j].thread_elements()[1];
            v_m.thread_elements()[0] = half(p0 / (1.0f + exp(-g0)));
            v_m.thread_elements()[1] = half(p1 / (1.0f + exp(-g1)));
            simdgroup_store(v_m, As + (sg_r + i * 8) * 36 + sg_c + j * 8, 36);
        }
    if (HasMask && tid < 64) {
        uint gr = tg_m + tid;
        Wps[tid] = gr < M ? half(mask[gr]) : half(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 4; ++t) {
        uint idx = tid + t * 128;
        uint c = idx / 16;
        uint p4 = (idx % 16) * 4;
        uint gp = tg_m + p4;
        if ((M & 3) == 0 && gp + 4 <= M) {
            half4 vals = half4(As[(p4+0)*36 + c], As[(p4+1)*36 + c], As[(p4+2)*36 + c], As[(p4+3)*36 + c]);
            if (HasMask) vals *= *reinterpret_cast<threadgroup half4*>(Wps + p4);
            *reinterpret_cast<device half4*>(packed + (tg_c + c) * M + gp) = vals;
        } else {
            for (uint d = 0; d < 4; ++d) {
                if (gp + d < M) {
                    half v = As[(p4 + d) * 36 + c];
                    if (HasMask) v *= Wps[p4 + d];
                    packed[(tg_c + c) * M + gp + d] = v;
                }
            }
        }
    }
"""

# Fused 2-pass FP16 TriMul output projection + gating (+ optional residual add).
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

    threadgroup half As[64 * 40];
    threadgroup half Ws[64 * 40];
    threadgroup half Pbuf[64 * 64];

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
                uint gr = tg_m + r;
                *reinterpret_cast<threadgroup half4*>(As + r * 40 + c) =
                    gr < M ? *reinterpret_cast<const device half4*>(Mn + gr * K_DIM + k + c) : half4(0);
                *reinterpret_cast<threadgroup half4*>(Ws + r * 40 + c) =
                    *reinterpret_cast<const device half4*>(Wp + (tg_n + r) * K_DIM + k + c);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            #pragma clang loop unroll(full)
            for (uint kk = 0; kk < 32; kk += 8) {
                simdgroup_matrix<half, 8, 8> a_m[4], w_m[4];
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

        // Store Pass 1 (p_out) into Pbuf[64][64] so acc registers are freed before Pass 2!
        #pragma clang loop unroll(full)
        for (int i = 0; i < 4; ++i)
            for (int j = 0; j < 4; ++j) {
                simdgroup_matrix<half, 8, 8> p_m;
                p_m.thread_elements()[0] = half(acc[i][j].thread_elements()[0]);
                p_m.thread_elements()[1] = half(acc[i][j].thread_elements()[1]);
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
            uint gr = tg_m + r;
            *reinterpret_cast<threadgroup half4*>(As + r * 40 + c) =
                gr < M ? *reinterpret_cast<const device half4*>(Xn + gr * K_DIM + k + c) : half4(0);
            *reinterpret_cast<threadgroup half4*>(Ws + r * 40 + c) =
                *reinterpret_cast<const device half4*>(Wg + (tg_n + r) * K_DIM + k + c);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint kk = 0; kk < 32; kk += 8) {
            simdgroup_matrix<half, 8, 8> a_m[4], w_m[4];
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

    threadgroup half* my_buf = (sg < 2 ? As : Ws) + (sg % 2) * 1024;
    #pragma clang loop unroll(full)
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) {
            simdgroup_matrix<half, 8, 8> g_m;
            float g0 = acc_g[i][j].thread_elements()[0];
            float g1 = acc_g[i][j].thread_elements()[1];
            g_m.thread_elements()[0] = half(1.0f / (1.0f + exp(-g0)));
            g_m.thread_elements()[1] = half(1.0f / (1.0f + exp(-g1)));
            simdgroup_store(g_m, my_buf + (i * 8) * 32 + j * 8, 32);
        }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    #pragma clang loop unroll(full)
    for (uint t = 0; t < 8; ++t) {
        uint idx = (lane + t * 32) * 4;
        uint r = idx / 32, c = idx % 32;
        uint gr = tg_m + sg_r + r;
        if (gr < M) {
            uint off = gr * K_DIM + tg_n + sg_c + c;
            half4 pval = *reinterpret_cast<threadgroup half4*>(Pbuf + (sg_r + r) * 64 + sg_c + c);
            half4 gval = *reinterpret_cast<threadgroup half4*>(my_buf + idx);
            half4 val = pval * gval;
            if constexpr (HasResidual)
                val += half4(X_res[off], X_res[off + 1], X_res[off + 2], X_res[off + 3]);
            *reinterpret_cast<device half4*>(out + off) = val;
        }
    }
"""

ATTENTION = """
    const uint lane = thread_index_in_simdgroup;
    const uint simd = simdgroup_index_in_threadgroup;
    const uint tid = thread_index_in_threadgroup;
    const uint tiles = BQ * 4;
    const uint rows = q_shape[1];
    const uint heads = q_shape[SequenceMajor ? 3 : 2];
    const uint sq = q_shape[SequenceMajor ? 2 : 3];
    const uint sk = k_shape[SequenceMajor ? 2 : 3];
    const uint width = q_shape[4];
    const uint row = threadgroup_position_in_grid.y;
    const uint head = threadgroup_position_in_grid.z;
    const uint query = threadgroup_position_in_grid.x * BQ;
    const uint stride = SequenceMajor ? heads * width : width;
    const uint q_base = row * heads * sq * width + head * (SequenceMajor ? width : sq * width);
    const uint kv_base = row * heads * sk * width + head * (SequenceMajor ? width : sk * width);
    const uint bias_base = (row / rows * heads + head) * sq * sk;
    const uint first = simd * 8;

    threadgroup T queries[BQ * DP];
    threadgroup T keys[BK * DP];
    threadgroup T values[BK * DP];

    for (uint i = tid; i < BQ * DP; i += tiles) {
        uint s = query + i / DP, d = i % DP;
        queries[i] = s < sq && d < width ? q[q_base + s * stride + d] : T(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Apple SIMD matrix fragments put two consecutive columns of one row in each lane.
    // The same row's other lanes are reached by toggling bits 0 and 3.
    const uint s = query + first + (((lane >> 1) & 3) | ((lane >> 2) & 4));
    const uint col = ((lane & 8) >> 1) + ((lane & 1) << 1);
    float maximum = -INFINITY, total = 0.0f;
    simdgroup_float8x8 numerator[DP / 8];
    #pragma clang loop unroll(full)
    for (uint d = 0; d < DP / 8; ++d)
        numerator[d] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint block = 0; block < sk; block += BK) {
        for (uint i = tid; i < BK * DP; i += tiles) {
            uint s = block + i / DP, d = i % DP;
            bool valid = s < sk && d < width;
            keys[i] = valid ? k[kv_base + s * stride + d] : T(0);
            values[i] = valid ? v[kv_base + s * stride + d] : T(0);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Each SIMD group owns eight queries and computes a tile of Q @ K.T.
        simdgroup_float8x8 dots[BK / 8];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < BK / 8; ++i)
            dots[i] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma clang loop unroll(full)
        for (uint d = 0; d < DP; d += 8) {
            simdgroup_matrix<T, 8, 8> q_mat, k_mat;
            simdgroup_load(q_mat, queries + first * DP + d, DP);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < BK / 8; ++i) {
                simdgroup_load(k_mat, keys + i * 8 * DP + d, DP, ulong2(0), true);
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

        #pragma clang loop unroll(full)
        for (uint d = 0; d < DP / 8; ++d) {
            numerator[d].thread_elements()[0] *= rescale;
            numerator[d].thread_elements()[1] *= rescale;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < BK / 8; ++i) {
                simdgroup_matrix<T, 8, 8> loaded;
                simdgroup_load(loaded, values + i * 8 * DP + d * 8, DP);
                simdgroup_float8x8 v_mat;
                v_mat.thread_elements()[0] = float(loaded.thread_elements()[0]);
                v_mat.thread_elements()[1] = float(loaded.thread_elements()[1]);
                simdgroup_multiply_accumulate(numerator[d], dots[i], v_mat, numerator[d]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (s < sq) {
        #pragma clang loop unroll(full)
        for (uint i = 0; i < DP / 8; ++i) {
            uint d = i * 8 + col;
            if (d < width) out[q_base + s * stride + d] = T(numerator[i].thread_elements()[0] / total);
            if (d + 1 < width) out[q_base + s * stride + d + 1] = T(numerator[i].thread_elements()[1] / total);
        }
#ifndef HPF_OUTPUT_ONLY
        if (col == 0) {
            uint index = (row * heads + head) * sq + s;
            lse[index] = total == 0.0f ? NAN : maximum + log(total);
            amax[index] = maximum;
        }
#endif
    }
"""
