#pragma once

#include "shader_types.h"

constant float SH_C0 = 0.28209479177387814f;
constant float SH_C1 = 0.4886025119029199f;
constant float SH_C2[5] = {
    1.0925484305920792f, -1.0925484305920792f, 0.31539156525252005f,
    -1.0925484305920792f, 0.5462742152960396f
};
constant float SH_C3[7] = {
    -0.5900435899266435f, 2.890611442640554f, -0.4570457994644658f,
    0.3731763325901154f, -0.4570457994644658f, 1.445305721320277f,
    -0.5900435899266435f
};

inline float3 sh_rest_coeff_quantized(device const int8_t* sh_rest, uint32_t idx, int c, uint32_t stride)
{
    const uint64_t block_first = (uint64_t(idx) / IGS_SH_BLOCK_GAUSSIANS) * IGS_SH_BLOCK_GAUSSIANS;
    const uint64_t base = block_first * uint64_t(igs_sh_rows(stride));
    const uint64_t exp_base = base + uint64_t(3u * stride) * IGS_SH_BLOCK_GAUSSIANS + uint64_t(c) * 4u;
    const uint64_t coeff_base = base + uint64_t(c * 3) * IGS_SH_BLOCK_GAUSSIANS;
    const uint32_t lane = idx & (IGS_SH_BLOCK_GAUSSIANS - 1u);

    const int er = int(sh_rest[exp_base + 0u]);
    const int eg = int(sh_rest[exp_base + 1u]);
    const int eb = int(sh_rest[exp_base + 2u]);

    const float sr = as_type<float>((127 + er) << 23);
    const float sg = as_type<float>((127 + eg) << 23);
    const float sb = as_type<float>((127 + eb) << 23);

    const float vr = float(sh_rest[coeff_base + lane * 2u]);
    const float vg = float(sh_rest[coeff_base + lane * 2u + 1u]);
    const float vb = float(sh_rest[coeff_base + uint64_t(IGS_SH_BLUE_OFFSET) + lane]);
    return float3(vr * sr, vg * sg, vb * sb);
}

inline float3 sh_rest_coeff_float(device const float* sh_rest_f, uint32_t idx, int c, uint32_t stride)
{
    // Layout [P, 3, stride] in PLY channel order.
    const uint64_t base = uint64_t(idx) * uint64_t(3u * stride);
    return float3(
        sh_rest_f[base + uint64_t(c)],
        sh_rest_f[base + uint64_t(stride + c)],
        sh_rest_f[base + uint64_t(2 * stride + c)]);
}

inline float3 load_sh_rest(
    device const int8_t* sh_rest_q,
    device const float* sh_rest_f,
    bool is_float,
    uint32_t idx,
    int c, uint32_t stride)
{
    return is_float ? sh_rest_coeff_float(sh_rest_f, idx, c, stride)
                    : sh_rest_coeff_quantized(sh_rest_q, idx, c, stride);
}

// Real degree-four harmonics on a unit direction, m = -4..4.
// The DC color is separate, so these occupy rest indices 15..23.
constant float SH_C4[9] = {
    2.5033429417967046f, -1.7701307697799304f, 0.9461746957575601f,
    -0.6690465435572892f, 0.10578554691520431f, -0.6690465435572892f,
    0.47308734787878004f, -1.7701307697799304f, 0.6258357354491761f
};

inline float sh4_basis(int m, float x, float y, float z, float xx, float yy, float zz) {
    switch (m) {
        case 0: return SH_C4[0] * x * y * (xx - yy);
        case 1: return SH_C4[1] * y * z * (3.f * xx - yy);
        case 2: return SH_C4[2] * x * y * (7.f * zz - 1.f);
        case 3: return SH_C4[3] * y * z * (7.f * zz - 3.f);
        case 4: return SH_C4[4] * (35.f * zz * zz - 30.f * zz + 3.f);
        case 5: return SH_C4[5] * x * z * (7.f * zz - 3.f);
        case 6: return SH_C4[6] * (xx - yy) * (7.f * zz - 1.f);
        case 7: return SH_C4[7] * x * z * (xx - 3.f * yy);
        default: return SH_C4[8] * (xx * xx + yy * yy - 6.f * xx * yy);
    }
}
