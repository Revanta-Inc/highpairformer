"""Metal TensorOps attention using cooperative softmax tiles."""

import platform
from collections.abc import Callable
from functools import cache
from typing import cast

import mlx.core as mx

_HEADER = """
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;

template <bool FullTiles, int Width, int Rows, typename T>
auto input_tile(const device T* ptr, int width, int rows, int row_stride) {
    // TensorOps requires an unqualified element type. These tensors are read-only operands.
    if constexpr (FullTiles) {
        return tensor(const_cast<device T*>(ptr), extents<int, Width, Rows>{}, array<int, 2>{1, row_stride});
    } else {
        return tensor(const_cast<device T*>(ptr), dextents<int, 2>{width, rows}, array<int, 2>{1, row_stride});
    }
}

template <typename Tile, typename RowReduction>
float row_value(thread Tile& tile, uint i, thread RowReduction& rows, threadgroup const float* stored, bool mapped) {
#if __METAL_VERSION__ >= 410
    if (mapped) return *rows.map_iterator(tile.get_iterator(i));
#endif
    return stored[tile.get_multidimensional_index(i)[1]];
}

template <int Width, int Rows, typename T>
void stage_tile(
    threadgroup T* tile, const device T* src, int width, int rows, long inner_stride, long row_stride, uint lane
) {
    for (uint i = lane; i < Width * Rows; i += 32) {
        uint r = i / Width, d = i % Width;
        tile[i] = r < uint(rows) && d < uint(width) ? src[r * row_stride + d * inner_stride] : T(0);
    }
}
"""

_SOURCE = """
    constexpr int seq_axis = SequenceMajor ? 2 : 3;
    constexpr int head_axis = SequenceMajor ? 3 : 2;
    const int rows = q_shape[1], sq = q_shape[seq_axis], width = q_shape[4];
    const uint pair = threadgroup_position_in_grid.y;
    const uint batch = pair / rows, row = pair % rows;
    const uint head = threadgroup_position_in_grid.z;
    const uint group = simdgroup_index_in_threadgroup;
    const uint lane = thread_index_in_simdgroup;
    const int first_query = (threadgroup_position_in_grid.x * Groups + group) * BQ;
    if (first_query >= sq) return;

    const int query_count = min(BQ, sq - first_query);
    const long q_base = batch * q_strides[0] + row * q_strides[1] + head * q_strides[head_axis];
    const device T* query_ptr = q + q_base + first_query * q_strides[seq_axis];
    const bool stage_qk = q_strides[4] != 1 || k_strides[4] != 1 ||
        q_strides[seq_axis] < width || k_strides[seq_axis] < width ||
        q_strides[seq_axis] > INT_MAX || k_strides[seq_axis] > INT_MAX;
    const bool stage_v = v_strides[4] != 1 || v_strides[seq_axis] < width || v_strides[seq_axis] > INT_MAX;
    auto query = input_tile<FullTiles, DP, BQ>(query_ptr, width, query_count, int(q_strides[seq_axis]));

    constexpr auto qk_desc = matmul2d_descriptor(BQ, BK, DP, false, true, false);
    constexpr auto pv_desc = matmul2d_descriptor(
        BQ, DP, BK, false, false, false, matmul2d_descriptor::mode::multiply_accumulate
    );
    matmul2d<qk_desc, execution_simdgroup> qk;
    matmul2d<pv_desc, execution_simdgroup> pv;

    using QueryTile = remove_addrspace_t<decltype(query)>;
    using KVTile = remove_addrspace_t<decltype(input_tile<FullTiles, DP, BK>(k, 0, 0, 1))>;
    using ProbabilityTile = decltype(pv.template get_left_input_cooperative_tensor<T, T, float>());
    auto scores = qk.template get_destination_cooperative_tensor<QueryTile, KVTile, float>();
#if __METAL_VERSION__ >= 410
    auto rounded = qk.template get_destination_cooperative_tensor<QueryTile, KVTile, T>();
    bool same_coordinates = scores.get_capacity() == rounded.get_capacity();
    #pragma clang loop unroll(full)
    for (uint i = 0; i < rounded.get_capacity(); ++i) {
        if (!rounded.is_valid_element(i)) continue;
        if (i >= scores.get_capacity() || !scores.is_valid_element(i)) {
            same_coordinates = false;
            continue;
        }
        const auto a = scores.get_multidimensional_index(i);
        const auto b = rounded.get_multidimensional_index(i);
        same_coordinates &= a[0] == b[0] && a[1] == b[1];
    }
    const bool direct = simd_all(same_coordinates) && pv.template is_compatible_as_left_input<T, T, float>(rounded);
#else
    constexpr bool direct = false;
#endif
    // Construct each accumulator independently. macOS 26 MPP headers reject cooperative tensor copies.
    using RowReduction = decltype(
        qk.template get_row_reduction_destination_cooperative_tensor<QueryTile, KVTile, float>()
    );
    RowReduction row_max, rescale;
    auto output = pv.template get_destination_cooperative_tensor<
        remove_addrspace_t<ProbabilityTile>, KVTile, float
    >();
#if __METAL_VERSION__ >= 410
    // A reduction can be read in registers when its row lives in the same lane as the tile element.
    const bool map_max = simd_all(is_iterator_compatible(scores, row_max));
    const bool map_rescale = simd_all(is_iterator_compatible(output, rescale));
#else
    constexpr bool map_max = false, map_rescale = false;
#endif
#ifdef HPF_TENSOROPS_LAYOUT_PROBE
    if (group == 0 && lane == 0) {
        layout_info[0] = __METAL_VERSION__;
        layout_info[1] = direct;
        layout_info[2] = map_max;
        layout_info[3] = map_rescale;
        layout_info[4] = stage_qk;
        layout_info[5] = stage_v;
    }
#else
    const int heads = q_shape[head_axis], sk = k_shape[seq_axis];
    const long k_base = batch * k_strides[0] + row * k_strides[1] + head * k_strides[head_axis];
    const long v_base = batch * v_strides[0] + row * v_strides[1] + head * v_strides[head_axis];
    const long bias_base = batch * bias_strides[0] + head * bias_strides[1];
    const long keep_base = HasMask ? batch * keep_strides[0] + row * keep_strides[1] : 0;
    RowReduction tile_max, tile_sum, row_sum;
    #pragma clang loop unroll(full)
    for (uint i = 0; i < row_max.get_capacity(); ++i) {
        if (row_max.is_valid_element(i)) {
            row_max[i] = -INFINITY;
            row_sum[i] = 0.0f;
        }
    }
    #pragma clang loop unroll(full)
    for (uint i = 0; i < output.get_capacity(); ++i)
        if (output.is_valid_element(i)) output[i] = 0.0f;

    // Each SIMD group owns an independent set of rows and scratch storage.
    threadgroup float row_storage[Groups][2][BQ];
    union Scratch {
        T probability[BQ * BK];
        T operands[(BQ + BK) * DP];
    };
    threadgroup Scratch scratch[Groups];
    auto maxima = tensor(row_storage[group][0], extents<int, BQ>{}, array<int, 1>{1});
    auto factors = tensor(row_storage[group][1], extents<int, BQ>{}, array<int, 1>{1});
    auto probabilities = tensor(
        scratch[group].probability, extents<int, BK, BQ>{}, array<int, 2>{1, BK}
    );

    for (int block = 0; block < sk; block += BK) {
        const int key_count = min(BK, sk - block);
        const device T* key_ptr = k + k_base + block * k_strides[seq_axis];
        const device T* value_ptr = v + v_base + block * v_strides[seq_axis];
        auto key = input_tile<FullTiles, DP, BK>(key_ptr, width, key_count, int(k_strides[seq_axis]));
        auto value = input_tile<FullTiles, DP, BK>(value_ptr, width, key_count, int(v_strides[seq_axis]));
        if (stage_qk) {
            // TensorOps requires a contiguous feature axis. Pack only these tiles for stepped views.
            auto q_tile = scratch[group].operands;
            auto k_tile = q_tile + BQ * DP;
            stage_tile<DP, BQ>(q_tile, query_ptr, width, query_count, q_strides[4], q_strides[seq_axis], lane);
            stage_tile<DP, BK>(k_tile, key_ptr, width, key_count, k_strides[4], k_strides[seq_axis], lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto query_packed = tensor(q_tile, extents<int, DP, BQ>{}, array<int, 2>{1, DP});
            auto key_packed = tensor(k_tile, extents<int, DP, BK>{}, array<int, 2>{1, DP});
            qk.run(query_packed, key_packed, scores);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            qk.run(query, key, scores);
        }

        // Every query in this tile uses the same key mask. Load each key once per SIMD group.
        constexpr uint mask_words = (BK + 31) / 32;
        uint keep_bits[mask_words];
        if constexpr (HasMask) {
            #pragma clang loop unroll(full)
            for (uint w = 0; w < mask_words; ++w) {
                int col = int(w * 32 + lane);
                bool kept = col < key_count && keep[keep_base + (block + col) * keep_strides[2]];
                keep_bits[w] = simd_or(kept ? (1u << lane) : 0u);
            }
        }
        bool lane_nan = false;
        #pragma clang loop unroll(full)
        for (uint i = 0; i < scores.get_capacity(); ++i) {
            if (!scores.is_valid_element(i)) continue;
            const auto xy = scores.get_multidimensional_index(i);
            const int s = first_query + xy[1], key_index = block + xy[0];
            if (!FullTiles && (s >= sq || key_index >= sk)) {
                scores[i] = -INFINITY;
                continue;
            }
            const bool masked = HasMask && !(keep_bits[xy[0] / 32] & (1u << (xy[0] % 32)));
            const float b = bias[bias_base + s * bias_strides[2] + key_index * bias_strides[3]];
            scores[i] = masked ? -1e9f : fma(scores[i], scale, b);
            lane_nan |= isnan(scores[i]);
        }
        reduce_rows(scores, tile_max, reduction_operation::max, -INFINITY);
        if (simd_any(lane_nan)) {
            decltype(scores) bad;
            #pragma clang loop unroll(full)
            for (uint i = 0; i < bad.get_capacity(); ++i)
                if (bad.is_valid_element(i)) bad[i] = isnan(scores[i]) ? 1.0f : 0.0f;
            reduce_rows(bad, tile_sum, reduction_operation::max, 0.0f);
            #pragma clang loop unroll(full)
            for (uint i = 0; i < tile_max.get_capacity(); ++i)
                if (tile_max.is_valid_element(i) && tile_sum[i] != 0.0f) tile_max[i] = NAN;
        }
        #pragma clang loop unroll(full)
        for (uint i = 0; i < row_max.get_capacity(); ++i) {
            if (row_max.is_valid_element(i)) {
                const float next = isnan(row_max[i]) || isnan(tile_max[i]) ? NAN : max(row_max[i], tile_max[i]);
                rescale[i] = row_max[i] == -INFINITY ? 0.0f : exp(row_max[i] - next);
                row_max[i] = next;
            }
        }
        if (!map_max) row_max.store(maxima);
        if (!map_rescale) rescale.store(factors);
        if (!map_max || !map_rescale) simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < scores.get_capacity(); ++i) {
            if (!scores.is_valid_element(i)) continue;
            const auto xy = scores.get_multidimensional_index(i);
            float top = row_value(scores, i, row_max, row_storage[group][0], map_max);
            scores[i] = (FullTiles || xy[0] < key_count) && top != -INFINITY ? exp(scores[i] - top) : 0.0f;
            if (!direct) scratch[group].probability[xy[1] * BK + xy[0]] = T(scores[i]);
        }
        reduce_rows(scores, tile_sum, reduction_operation::sum, 0.0f);
        #pragma clang loop unroll(full)
        for (uint i = 0; i < row_sum.get_capacity(); ++i)
            if (row_sum.is_valid_element(i)) row_sum[i] = row_sum[i] * rescale[i] + tile_sum[i];
        #pragma clang loop unroll(full)
        for (uint i = 0; i < output.get_capacity(); ++i) {
            if (output.is_valid_element(i))
                output[i] *= row_value(output, i, rescale, row_storage[group][1], map_rescale);
        }

        // Keep the softmax and its sum in float, then round for the native 16-bit PV multiply.
        auto weights = pv.template get_left_input_cooperative_tensor<T, T, float>();
#if __METAL_VERSION__ >= 410
        if (direct) {
            #pragma clang loop unroll(full)
            for (uint i = 0; i < rounded.get_capacity(); ++i)
                if (rounded.is_valid_element(i)) rounded[i] = T(scores[i]);
            weights = pv.template get_left_input_cooperative_tensor<T, T, float>(rounded);
        } else
#endif
        {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            weights.load(probabilities);
        }
        if (stage_v) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto v_tile = scratch[group].operands;
            stage_tile<DP, BK>(v_tile, value_ptr, width, key_count, v_strides[4], v_strides[seq_axis], lane);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto value_packed = tensor(v_tile, extents<int, DP, BK>{}, array<int, 2>{1, DP});
            pv.run(weights, value_packed, output);
        } else {
            pv.run(weights, value, output);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    row_max.store(maxima);
    row_sum.store(factors);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const ulong out_stride = SequenceMajor ? ulong(heads) * width : width;
    const ulong out_base = ulong(pair) * heads * sq * width
        + ulong(head) * (SequenceMajor ? width : ulong(sq) * width);
    #pragma clang loop unroll(full)
    for (uint i = 0; i < output.get_capacity(); ++i) {
        if (!output.is_valid_element(i)) continue;
        const auto xy = output.get_multidimensional_index(i);
        if (xy[0] < width && xy[1] < query_count)
            out[out_base + (first_query + xy[1]) * out_stride + xy[0]] = T(output[i] / row_storage[group][1][xy[1]]);
    }
    if (lane < uint(query_count)) {
        const ulong index = (ulong(pair) * heads + head) * sq + first_query + lane;
        const float total = row_storage[group][1][lane];
        amax[index] = row_storage[group][0][lane];
        lse[index] = total == 0.0f ? NAN : amax[index] + log(total);
    }
#endif
"""


@cache
def supported_os() -> bool:
    """Cooperative tensor inputs require macOS 26.3 or newer."""
    version = platform.mac_ver()[0]
    return bool(version) and tuple(map(int, version.split(".")[:2])) >= (26, 3)


@cache
def kernel(*, probe: bool = False) -> Callable:
    op = mx.fast.metal_kernel(
        name="hpf_tensorops_layout_probe" if probe else "hpf_tensorops_triangle_attention",
        input_names=["q", "k", "v", "bias", "keep", "scale"],
        output_names=["layout_info"] if probe else ["out", "lse", "amax"],
        header=("#define HPF_TENSOROPS_LAYOUT_PROBE\n" if probe else "") + _HEADER,
        source=_SOURCE,
        ensure_row_contiguous=False,
    )
    return cast(Callable, op)
