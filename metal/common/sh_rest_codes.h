#pragma once

// Pure-C++ port of viewer/sh_rest_codes.h (no CUDA headers).
// Layout matches instantgs/common/quantization.cuh ShRestReader exactly:
// - Blocks of 32 Gaussians, each block has 47 (SH0..3) or 75 (SH4) rows of 32 int8 values.
// - Coefficient j (0..14 or 0..23) occupies rows [3*j, 3*j+1, 3*j+2]:
//   - Rows 3*j and 3*j+1 hold 32 interleaved (R, G) int8 pairs (64 bytes).
//   - Row 3*j+2 holds 32 B int8 values (32 bytes).
// - Rows 45..46 or 72..74 hold one uint32 exponent word per coefficient (4 bytes each):
//   byte 0 = R exp, byte 1 = G exp, byte 2 = B exp, byte 3 = 0.

#include "metal/shaders/shader_types.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace igs_metal {

constexpr int kExponentBlockGaussians = IGS_SH_BLOCK_GAUSSIANS;
constexpr int kShChannels = 3;
constexpr int kShRestCoefficients = IGS_SH_REST_COEFFS;
constexpr int kShRestValues = IGS_SH_REST_VALUES;
constexpr int kShExponentWordBytes = 4;
constexpr int kShExponentWordsPerRow = kExponentBlockGaussians / kShExponentWordBytes;  // 8
constexpr int kShRestExponentRows = (kShRestCoefficients + kShExponentWordsPerRow - 1) / kShExponentWordsPerRow;  // 2
constexpr int kShRestRows = igs_sh_rows(kShRestCoefficients);
constexpr int kShBlueOffset = IGS_SH_BLUE_OFFSET;

// Resize the per-channel storage for checkpoints and snapshots taken while
// training has activated only a subset of the allocated bands.
inline void copy_sh_channels(void* dst, uint32_t dst_stride, const void* src, uint32_t src_stride,
                             size_t count, size_t element_bytes = sizeof(float)) {
    if (!count) return;
    if (dst_stride == src_stride) {
        std::memcpy(dst, src, count * 3 * dst_stride * element_bytes);
        return;
    }
    const size_t copy_bytes = std::min(dst_stride, src_stride) * element_bytes;
    for (size_t c = 0; c < count * 3; ++c) {
        auto* row = static_cast<uint8_t*>(dst) + c * dst_stride * element_bytes;
        std::memcpy(row, static_cast<const uint8_t*>(src) + c * src_stride * element_bytes, copy_bytes);
        if (dst_stride > src_stride) std::memset(row + copy_bytes, 0, (dst_stride - src_stride) * element_bytes);
    }
}

inline uint32_t reserve_training_sh(std::vector<float>& rest, size_t count,
                                    uint32_t degree, uint32_t max_degree) {
    const uint32_t src = igs_sh_stride(degree);
    const uint32_t dst = igs_sh_stride(max_degree);
    if (src != dst) {
        std::vector<float> resized(count * 3 * dst);
        copy_sh_channels(resized.data(), dst, rest.data(), src, count);
        rest.swap(resized);
    }
    return dst;
}

inline size_t whole_exponent_blocks(size_t P) {
    return ((P + kExponentBlockGaussians - 1) / kExponentBlockGaussians) * kExponentBlockGaussians;
}

template <typename T>
inline T* sh_record_row(T* records, int row, size_t gaussian, uint32_t stride) {
    const size_t block_first = (gaussian / kExponentBlockGaussians) * kExponentBlockGaussians;
    return records + block_first * igs_sh_rows(stride) + static_cast<size_t>(row) * kExponentBlockGaussians;
}

inline std::vector<int8_t> quantize_sh_rest(const float* f_rest, size_t P, uint32_t degree = 3) {
    const int stride = igs_sh_stride(degree);
    const size_t N = whole_exponent_blocks(P);
    std::vector<int8_t> codes(igs_sh_rows(stride) * N, 0);
    for (size_t row0 = 0; row0 < N; row0 += kExponentBlockGaussians) {
        for (int j = 0; j < stride; ++j) {
            for (int k = 0; k < 3; ++k) {
                const size_t end = std::min(P, row0 + kExponentBlockGaussians);
                const float* source = f_rest + k * stride + j;
                float amax = 0.0f;
                for (size_t p = row0; p < end; ++p)
                    amax = std::max(amax, std::fabs(source[p * (3 * stride)]));
                uint32_t bits;
                std::memcpy(&bits, &amax, sizeof(bits));
                const int s = std::max(-126,
                    static_cast<int>(bits >> 23) - ((bits & 0x7FFFFFu) <= 0x7E0000u ? 133 : 132));
                const bool paired = k < 2;
                int8_t* channel = sh_record_row(codes.data(), j * kShChannels, row0, stride)
                                + (paired ? k : kShBlueOffset);
                for (size_t p = row0; p < end; ++p) {
                    const float q = static_cast<float>(std::nearbyint(std::ldexp(source[p * (3 * stride)], -s)));
                    channel[(paired ? 2 : 1) * (p - row0)] = static_cast<int8_t>(std::clamp(q, -127.0f, 127.0f));
                }
                sh_record_row(codes.data(), (3 * stride), row0, stride)[kShExponentWordBytes * j + k]
                    = static_cast<int8_t>(s);
            }
        }
    }
    return codes;
}

inline void decode_sh_rest_coeff(const int8_t* sh_rest, size_t idx, int c, float out_rgb[3], uint32_t degree = 3) {
    const int stride = igs_sh_stride(degree);
    const int8_t* exp_ptr = sh_record_row(sh_rest, (3 * stride), idx, stride) + c * kShExponentWordBytes;
    const int8_t* coeff = sh_record_row(sh_rest, c * kShChannels, idx, stride);
    const size_t lane = idx & (kExponentBlockGaussians - 1);
    const int8_t r_code = coeff[2 * lane];
    const int8_t g_code = coeff[2 * lane + 1];
    const int8_t b_code = coeff[kShBlueOffset + lane];
    out_rgb[0] = std::ldexp(static_cast<float>(r_code), static_cast<int>(exp_ptr[0]));
    out_rgb[1] = std::ldexp(static_cast<float>(g_code), static_cast<int>(exp_ptr[1]));
    out_rgb[2] = std::ldexp(static_cast<float>(b_code), static_cast<int>(exp_ptr[2]));
}

}  // namespace igs_metal
