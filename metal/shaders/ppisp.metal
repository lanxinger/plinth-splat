#include <metal_stdlib>
#include "shader_types.h"

using namespace metal;

// Physically-based per-photo / per-lens ISP matching NVIDIA PPISP (Deutsch et al., 2026; Apache 2.0).
// Operates directly on planar CHW FP32 images [3, H, W] to avoid CHW<->RGBA copies.
// Order: exposure (per photo) -> vignetting (per lens) -> projective color homography (per photo) -> tone curve (per lens).

static inline float3 ppisp_mat3_mul(constant float* m, float3 v) {
    return float3(
        m[0] * v.x + m[1] * v.y + m[2] * v.z,
        m[3] * v.x + m[4] * v.y + m[5] * v.z,
        m[6] * v.x + m[7] * v.y + m[8] * v.z);
}

static inline float2 ppisp_place(constant PpispUniforms& u, uint i) {
    const uint x = i % u.width;
    const uint y = i / u.width;
    float2 at = float2(float(x), float(y)) + 0.5f;
    if (u.is_fisheye == 0u) {
        const float denom = float(max(u.width, u.height));
        return (at - 0.5f * float2(float(u.width), float(u.height))) / denom;
    }
    const float2 norm_xy = (at - float2(u.center[0], u.center[1])) / float2(u.focal[0], u.focal[1]);
    const float3 d = ppisp_mat3_mul(u.turn, float3(norm_xy.x, norm_xy.y, 1.0f));
    const float across = length(d.xy);
    const float angle = atan2(across, d.z);
    const float r2 = angle * angle;
    const float radial = (angle / max(across, 1.0e-9f)) * (1.0f + r2 * (u.distortion[0] + r2 * u.distortion[1]));
    at = float2(u.lens_center[0], u.lens_center[1]) + float2(u.lens_focal[0], u.lens_focal[1]) * d.xy * radial;
    const float2 sz = float2(u.lens_size[0], u.lens_size[1]);
    return clamp((at - 0.5f * sz) / max(sz.x, sz.y), -1.0f, 1.0f);
}

static inline float ppisp_falloff(constant PpispUniforms& u, uint c, float2 at) {
    constant float* v = u.vignette + c * 5u;
    const float2 d = at - float2(v[0], v[1]);
    const float r = dot(d, d);
    return 1.0f + r * (v[2] + r * (v[3] + r * v[4]));
}

static inline float3 ppisp_mixed(constant PpispUniforms& u, float3 x) {
    constant float* k = u.color;
    return x.b * float3(k[0], k[1], 1.0f)
         + k[6] * x.r * float3(k[2], k[3], 1.0f)
         + k[7] * x.g * float3(k[4], k[5], 1.0f);
}

static inline float3 ppisp_recolored(float3 x, float3 m) {
    const float3 p = m * ((x.r + x.g + x.b) / (m.z + 1.0e-5f));
    return float3(p.x, p.y, p.z - p.x - p.y);
}

struct PpispCurve {
    float toe;
    float shoulder;
    float gamma;
    float center;
    float a;
};

static inline PpispCurve ppisp_curve_of(constant PpispUniforms& u, uint c) {
    constant float* k = u.curve + c * 4u;
    return {k[0], k[1], k[2], k[3], k[1] * k[3] / mix(k[0], k[1], k[3])};
}

static inline float ppisp_shaped(PpispCurve k, float x) {
    return (x <= k.center)
        ? k.a * pow(x / k.center, k.toe)
        : 1.0f - (1.0f - k.a) * pow((1.0f - x) / (1.0f - k.center), k.shoulder);
}

static inline bool3 ppisp_moves(float3 x, float low, float high, float3 g) {
    return (x >= low || g < 0.0f) && (x <= high || g > 0.0f);
}

kernel void ppisp_forward(
    device const float* pred_raw      [[buffer(0)]],
    device float* pred_out            [[buffer(1)]],
    constant PpispUniforms& u         [[buffer(2)]],
    uint i                            [[thread_position_in_grid]])
{
    const uint plane = u.width * u.height;
    if (i >= plane) return;
    float3 x = max(float3(pred_raw[i], pred_raw[plane + i], pred_raw[2u * plane + i]), 0.0f) * u.exposure;
    const float2 at = ppisp_place(u, i);
    for (uint c = 0u; c < 3u; ++c) {
        x[c] *= saturate(ppisp_falloff(u, c, at));
    }
    x = saturate(ppisp_recolored(x, ppisp_mixed(u, x)));
    for (uint c = 0u; c < 3u; ++c) {
        const PpispCurve k = ppisp_curve_of(u, c);
        x[c] = pow(max(ppisp_shaped(k, x[c]), 0.0f), k.gamma);
    }
    pred_out[i] = x.x;
    pred_out[plane + i] = x.y;
    pred_out[2u * plane + i] = x.z;
}

// Divergence-free simd_sum reduction across IGS_PPISP_GROUP (256) threads per threadgroup.
kernel void ppisp_backward(
    device const float* pred_raw      [[buffer(0)]],
    device const float* dL_dout       [[buffer(1)]],
    device float* dL_draw             [[buffer(2)]],
    device float* sums                [[buffer(3)]],
    constant PpispUniforms& u         [[buffer(4)]],
    uint group                        [[threadgroup_position_in_grid]],
    uint member                       [[thread_index_in_threadgroup]],
    uint simd_id                      [[simdgroup_index_in_threadgroup]],
    uint lane                         [[thread_index_in_simdgroup]])
{
    threadgroup float partial[8 * 36];
    float d[36];
    for (uint k = 0u; k < 36u; ++k) d[k] = 0.0f;

    const uint plane = u.width * u.height;
    const uint i = group * IGS_PPISP_GROUP + member;
    if (i < plane) {
        const float3 raw = float3(pred_raw[i], pred_raw[plane + i], pred_raw[2u * plane + i]);
        const float3 exposed = max(raw, 0.0f) * u.exposure;
        const float2 at = ppisp_place(u, i);
        float3 f;
        for (uint c = 0u; c < 3u; ++c) f[c] = ppisp_falloff(u, c, at);
        const float3 dimmed = exposed * saturate(f);
        const float3 m = ppisp_mixed(u, dimmed);
        const float3 x = ppisp_recolored(dimmed, m);
        float3 g = float3(dL_dout[i], dL_dout[plane + i], dL_dout[2u * plane + i]);

        // Tone curve backward
        for (uint c = 0u; c < 3u; ++c) {
            const PpispCurve k = ppisp_curve_of(u, c);
            thread float* dk = d + 24u + c * 4u;
            const float v = saturate(x[c]);
            const float y = max(ppisp_shaped(k, v), 0.0f);
            float slope = 0.0f;
            if (y > 0.0f) {
                const float out_v = pow(y, k.gamma);
                const float gy = g[c] * k.gamma * out_v / y;
                float dy_da = 0.0f;
                float dy_dcenter = 0.0f;
                dk[2] = g[c] * out_v * log(y);
                if (v <= k.center) {
                    const float base = v / k.center;
                    const float power = pow(base, k.toe);
                    dy_da = power;
                    if (base > 1.0e-6f) {
                        dk[0] = gy * k.a * power * log(base);
                        slope = k.a * k.toe * power / v;
                        dy_dcenter = -slope * base;
                    }
                } else {
                    const float base = (1.0f - v) / (1.0f - k.center);
                    const float power = pow(base, k.shoulder);
                    const float b = 1.0f - k.a;
                    dy_da = power;
                    if (base > 1.0e-6f) {
                        dk[1] = -gy * b * power * log(base);
                        slope = b * k.shoulder * power / (1.0f - v);
                        dy_dcenter = -slope * base;
                    }
                }
                const float below = mix(k.toe, k.shoulder, k.center);
                const float ga = gy * dy_da;
                dk[0] -= ga * k.a * (1.0f - k.center) / below;
                dk[1] += ga * (k.center - k.a * k.center) / below;
                dk[3] = gy * dy_dcenter + ga * (k.shoulder - k.a * (k.shoulder - k.toe)) / below;
                slope *= k.gamma * out_v / y;
            }
            g[c] *= (x[c] > 1.0f || x[c] < 0.0f) ? 1.0f : min(slope, 8.0f);
        }
        g = select(float3(0.0f), g, ppisp_moves(x, 0.0f, 1.0f, g));

        // Color homography backward
        const float light = dimmed.r + dimmed.g + dimmed.b;
        const float w = m.z + 1.0e-5f;
        const float3 gp = float3(g.r - g.b, g.g - g.b, g.b);
        float3 gm = gp * (light / w);
        gm.z -= dot(gp, m) * light / (w * w);
        constant float* k = u.color;
        d[16] = gm.x * dimmed.b;
        d[17] = gm.y * dimmed.b;
        d[18] = gm.x * dimmed.r * k[6];
        d[19] = gm.y * dimmed.r * k[6];
        d[20] = gm.x * dimmed.g * k[7];
        d[21] = gm.y * dimmed.g * k[7];
        const float by_red = dot(gm, float3(k[2], k[3], 1.0f));
        const float by_green = dot(gm, float3(k[4], k[5], 1.0f));
        d[22] = by_red * dimmed.r;
        d[23] = by_green * dimmed.g;
        g = dot(gp, m) / w + float3(by_red * k[6], by_green * k[7], dot(gm, float3(k[0], k[1], 1.0f)));

        // Vignetting backward
        const float3 gf = select(float3(0.0f), g * exposed, ppisp_moves(f, 0.0f, 1.0f, g * exposed));
        for (uint c = 0u; c < 3u; ++c) {
            constant float* v = u.vignette + c * 5u;
            const float2 from = at - float2(v[0], v[1]);
            const float r = dot(from, from);
            const float steep = v[2] + r * (2.0f * v[3] + r * 3.0f * v[4]);
            thread float* dv = d + 1u + c * 5u;
            dv[0] = -2.0f * gf[c] * steep * from.x;
            dv[1] = -2.0f * gf[c] * steep * from.y;
            dv[2] = gf[c] * r;
            dv[3] = gf[c] * r * r;
            dv[4] = gf[c] * r * r * r;
        }

        // Exposure backward
        g *= saturate(f);
        d[0] = dot(g, max(raw, 0.0f));
        g *= u.exposure;
        const float3 g_out = select(float3(0.0f), g, ppisp_moves(raw, 0.0f, INFINITY, g));
        dL_draw[i] = g_out.x;
        dL_draw[plane + i] = g_out.y;
        dL_draw[2u * plane + i] = g_out.z;
    }

    // All lanes execute simd_sum unconditionally (divergence-free).
    for (uint k = 0u; k < 36u; ++k) {
        const float s = simd_sum(d[k]);
        if (lane == 0u) partial[simd_id * 36u + k] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (member < 36u) {
        float total = 0.0f;
        for (uint s = 0u; s < 8u; ++s) total += partial[s * 36u + member];
        sums[group * 36u + member] = total;
    }
}
