#include <metal_stdlib>
using namespace metal;
struct TileMatch { uint index; float best; float second; };

// Expand only the active pair. Each group reads eight channels from 32
// consecutive descriptors and writes four 8 x 8 matrices. The right operand
// is transposed here once, then reused by every tile in its column.
kernel void descriptorPreparePair(device const uchar4 *first [[buffer(0)]],
                                  device const uchar4 *second [[buffer(1)]],
                                  device half4 *operands [[buffer(2)]],
                                  constant uint2 &size [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    uint row = group / 16 * 32 + lane;
    uint source = row * 32 + (group % 16) * 2;
    uint target = group * 64 + lane * 2;
    uint n = (size.x + 31) & ~31u, m = (size.y + 31) & ~31u;
    constexpr half scale = 1.0h / 512.0h;
    if (row < n) {
        operands[target] = half4(first[source]) * scale;
        operands[target + 1] = half4(first[source + 1]) * scale;
    }

    // Both bounds are padded to whole SIMD groups, so this branch is uniform.
    threadgroup half4 tile[64];
    if (row < m) {
        tile[lane * 2] = half4(second[source]) * scale;
        tile[lane * 2 + 1] = half4(second[source + 1]) * scale;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        device half *right = reinterpret_cast<device half *>(operands + n * 32 + group * 64);
        for (uint i = 0; i < 4; ++i) {
            simdgroup_half8x8 block;
            simdgroup_load(block, reinterpret_cast<threadgroup half *>(tile) + i * 64, 8, ulong2(0), true);
            simdgroup_store(block, right + i * 64, 8);
        }
    }
}

// A subgroup computes a 32 x 32 block of dot products. The inputs have
// 128 channels and both photo strides are padded with zero descriptors.
template <bool Prepared, int Unroll>
inline void scoreTile(device const half *first, device const half *second, device uint2 *partials,
                      uint2 size, uint2 group, uint lane, threadgroup float *block) {
    uint y = group.y * 32, x = group.x * 32;
    simdgroup_float8x8 scores[4][4];
    for (uint r = 0; r < 4; ++r)
        for (uint c = 0; c < 4; ++c)
            scores[r][c] = simdgroup_float8x8(0);

    #pragma clang loop unroll_count(Unroll)
    for (uint k = 0; k < 128; k += 8) {
        simdgroup_half8x8 a[4], b[4];
        for (uint i = 0; i < 4; ++i) {
            simdgroup_load(a[i], first + y * 128 + k * 32 + i * 64, 8);
            simdgroup_load(b[i], second + x * 128 + k * 32 + i * 64, 8, ulong2(0), !Prepared);
        }
        for (uint r = 0; r < 4; ++r)
            for (uint c = 0; c < 4; ++c)
                simdgroup_multiply_accumulate(scores[r][c], a[r], b[c], scores[r][c]);
    }
    // A one-element skew lets neighboring lanes read columns and rows.
    for (uint r = 0; r < 4; ++r)
        for (uint c = 0; c < 4; ++c)
            simdgroup_store(scores[r][c], block + r * 8 * 33 + c * 8, 33);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // Gossamer uses a half-precision matrix in the forward pass but exact
    // dot products in reverse. Each descriptor is a byte divided by 512.
    // 128 * 255^2 fits in 23 bits, so reverse scores are exact in float.
    // A lower feature index wins ties. Equal scores still count twice.
    uint2 best = 0, runner = 0;
    #pragma clang loop unroll_count(32)
    for (uint i = 0; i < 32; ++i) {
        uint f = as_type<ushort>(half(block[lane * 33 + i]));
        uint r = uint(block[i * 33 + lane] * 262144.0f);
        uint2 key = (uint2(f, r) << 5) | (31 - i);
        runner = max(runner, min(best, key));
        best = max(best, key);
    }
    uint n = (size.x + 31) & ~31u, m = (size.y + 31) & ~31u;
    partials[group.x * n + y + lane] = uint2(best.x, runner.x);
    partials[(m / 32) * n + group.y * m + x + lane] = uint2(best.y, runner.y);
}

kernel void descriptorTilesTransposed(device const half *first [[buffer(0)]],
                                      device const half *second [[buffer(1)]],
                                      device uint2 *partials [[buffer(2)]],
                                      constant uint2 &size [[buffer(3)]],
                                      uint2 group [[threadgroup_position_in_grid]],
                                      uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float block[32 * 33];
    scoreTile<true, 16>(first, second, partials, size, group, lane, block);
}

kernel void descriptorTiles(device const half *first [[buffer(0)]],
                            device const half *second [[buffer(1)]],
                            device uint2 *partials [[buffer(2)]],
                            constant uint2 &size [[buffer(3)]],
                            uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float block[32 * 33];
    scoreTile<false, 4>(first, second, partials, size, group, lane, block);
}

kernel void descriptorWinners(device const uint2 *partials [[buffer(2)]],
                              constant uint2 &size [[buffer(3)]],
                              device TileMatch *rows [[buffer(4)]],
                              device TileMatch *columns [[buffer(5)]],
                              uint id [[thread_position_in_grid]]) {
    uint n = (size.x + 31) & ~31u, m = (size.y + 31) & ~31u;
    bool reverse = id >= n;
    uint stride = reverse ? m : n;
    uint count = reverse ? size.x : size.y;
    uint pos = reverse ? (m / 32) * n + id - n : id;
    uint best = 0, next = 0, index = 0;
    #pragma clang loop unroll_count(8)
    for (uint i = 0; i < count; i += 32, pos += stride) {
        uint2 pair = partials[pos];
        uint top = pair.x >> 5;
        if (top > best) { index = i + 31 - (pair.x & 31); }
        next = max(next, max(pair.y >> 5, min(top, best)));
        best = max(best, top);
    }
    // Padding scores are zero, never above a real entry. A single
    // descriptor is the only case with no real second score.
    if (reverse) {
        if (id - n < size.y)
            columns[id - n] = {index, float(best) / 262144.0f, count > 1 ? float(next) / 262144.0f : -1.0f};
    } else if (id < size.x) {
        rows[id] = {index, float(as_type<half>(ushort(best))), count > 1 ? float(as_type<half>(ushort(next))) : -1.0f};
    }
}

kernel void descriptorCrossCheck(device const TileMatch *rows [[buffer(4)]],
                                  device const TileMatch *columns [[buffer(5)]],
                                  device TileMatch *back [[buffer(6)]],
                                  uint id [[thread_position_in_grid]]) {
    back[id] = columns[rows[id].index];
}
