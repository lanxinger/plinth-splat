#include <metal_stdlib>
#include "shader_types.h"

using namespace metal;

static inline void distort_normalized_gpu(
    int32_t model_id,
    constant float* d,
    float x,
    float y,
    thread float& xd,
    thread float& yd) {
    const float k1 = d[0], k2 = d[1], p1 = d[2], p2 = d[3];
    const float k3 = d[4], k4 = d[5], k5 = d[6], k6 = d[7];
    if (model_id == 2) {
        const float r2 = x * x + y * y;
        const float rad = 1.0f + k1 * r2;
        xd = x * rad;
        yd = y * rad;
    } else if (model_id == 3) {
        const float r2 = x * x + y * y;
        const float rad = 1.0f + k1 * r2 + k2 * r2 * r2;
        xd = x * rad;
        yd = y * rad;
    } else if (model_id == 4) {
        const float r2 = x * x + y * y;
        const float r4 = r2 * r2;
        const float rad = 1.0f + k1 * r2 + k2 * r4;
        xd = x * rad + 2.0f * p1 * x * y + p2 * (r2 + 2.0f * x * x);
        yd = y * rad + p1 * (r2 + 2.0f * y * y) + 2.0f * p2 * x * y;
    } else if (model_id == 6) {
        const float r2 = x * x + y * y;
        const float r4 = r2 * r2;
        const float r6 = r4 * r2;
        const float denom = 1.0f + k4 * r2 + k5 * r4 + k6 * r6;
        if (fabs(denom) < 1.0e-6f) {
            xd = 1.0e9f;
            yd = 1.0e9f;
            return;
        }
        const float rad = (1.0f + k1 * r2 + k2 * r4 + k3 * r6) / denom;
        xd = x * rad + 2.0f * p1 * x * y + p2 * (r2 + 2.0f * x * x);
        yd = y * rad + p1 * (r2 + 2.0f * y * y) + 2.0f * p2 * x * y;
    } else if (model_id == 5 || model_id == 8 || model_id == 9) {
        const float r = sqrt(x * x + y * y);
        if (r < 1.0e-8f) {
            xd = x;
            yd = y;
        } else {
            const float th = atan(r);
            const float th2 = th * th;
            const float th4 = th2 * th2;
            float poly = 1.0f + k1 * th2;
            if (model_id == 9) {
                poly += k2 * th4;
            } else if (model_id == 5) {
                const float th6 = th4 * th2;
                const float th8 = th4 * th4;
                poly += k2 * th4 + p1 * th6 + p2 * th8;
            }
            const float s = (th * poly) / r;
            xd = x * s;
            yd = y * s;
        }
    } else {
        xd = x;
        yd = y;
    }
}

static inline float2 distorted_pixel(constant ImageUndistortUniforms& u, float2 pixel) {
    const float x = (pixel.x - u.out_cx) / u.fx;
    const float y = (pixel.y - u.out_cy) / u.fy;
    float xd, yd;
    distort_normalized_gpu(u.model_id, u.d, x, y, xd, yd);
    return float2(u.fx * xd + u.cx, u.fy * yd + u.cy);
}

// Supervise rendered opacity independently of RGB and any per-view color correction.
// Remapped pixels outside the source photo have no target, even though their mask is zero.
kernel void loss_silhouette(
    device const float* final_T      [[buffer(0)]],
    device const uchar* mask         [[buffer(1)]],
    device float* dL_dalpha          [[buffer(2)]],
    device atomic<float>* loss_accum [[buffer(3)]],
    constant uint2& size             [[buffer(4)]],
    constant float& weight_per_pixel [[buffer(5)]],
    constant ImageUndistortUniforms& lens [[buffer(6)]],
    uint2 gid                        [[thread_position_in_grid]],
    uint lane                        [[thread_index_in_simdgroup]])
{
    float loss = 0.0f;
    if (all(gid < size)) {
        const uint p = gid.y * size.x + gid.x;
        const bool foreground = mask[p] > 127u;
        bool observed = true;
        if (!foreground && lens.width != 0u) {
            const float2 extent = float2(lens.width, lens.height);
            const float2 center = (float2(gid) + 0.5f) * extent / float2(size) - 0.5f;
            const float2 src = distorted_pixel(lens, center);
            observed = all(src >= 0.0f) && all(src <= extent - 1.0f);
        }
        // A = 1 - T, so A - target is -T on the subject and 1 - T outside.
        const float error = observed ? ((foreground ? 0.0f : 1.0f) - final_T[p]) : 0.0f;
        dL_dalpha[p] = weight_per_pixel * sign(error);
        loss = weight_per_pixel * abs(error);
    }
    const float sum = simd_sum(loss);
    if (lane == 0u && sum > 0.0f) atomic_fetch_add_explicit(&loss_accum[0], sum, memory_order_relaxed);
}

// Kernel 1: Interleaved RGBA8 -> planar RGB CHW8 + optional unpremultiply / ext mask / invert / valid count.
// Divergence-free simd_sum reduction (no early return before simd_sum).
kernel void image_prep_rgba_to_chw_mask(
    device const uchar4* src_rgba     [[buffer(0)]],
    device const uchar* ext_mask      [[buffer(1)]],
    device uchar* out_chw             [[buffer(2)]],
    device uchar* out_mask            [[buffer(3)]],
    device atomic_uint* counters      [[buffer(4)]],  // [0] = valid_count
    constant ImagePrepRGBAUniforms& u [[buffer(5)]],
    uint2 gid                         [[thread_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]) {
    const uint x = gid.x;
    const uint y = gid.y;
    const bool in_bounds = (x < u.width && y < u.height);
    uint local_valid = 0u;

    if (in_bounds) {
        const uint plane = u.width * u.height;
        const uint p = y * u.width + x;
        const uchar4 px = src_rgba[p];
        uint r = px.x;
        uint g = px.y;
        uint b = px.z;
        const uint a = px.w;

        const bool use_alpha = (u.flags & 1u) != 0u;
        const bool has_ext   = (u.flags & 2u) != 0u;
        const bool invert    = (u.flags & 4u) != 0u;
        const bool write_m   = (u.flags & 8u) != 0u;

        uchar m = 255u;
        if (use_alpha) {
            if (a == 0u) {
                r = 0u; g = 0u; b = 0u;
            } else if (a < 255u) {
                r = min(255u, (r * 255u + (a >> 1u)) / a);
                g = min(255u, (g * 255u + (a >> 1u)) / a);
                b = min(255u, (b * 255u + (a >> 1u)) / a);
            }
            m = (a > 127u) ? 255u : 0u;
        }
        if (has_ext) {
            const bool ok = ext_mask[p] > 127u;
            m = (m != 0u && ok) ? 255u : 0u;
        }
        if (write_m) {
            if (invert) m = (m != 0u) ? 0u : 255u;
            out_mask[p] = m;
            local_valid = (m != 0u) ? 1u : 0u;
        } else {
            local_valid = 1u;
        }
        out_chw[p] = uchar(r);
        out_chw[plane + p] = uchar(g);
        out_chw[2u * plane + p] = uchar(b);
    }

    const uint sum_v = simd_sum(local_valid);
    if (lane == 0u && sum_v > 0u) {
        atomic_fetch_add_explicit(&counters[0], sum_v, memory_order_relaxed);
    }
}

// Kernel 2: Planar RGB CHW8 (+ optional mask) lens undistortion across all 9 COLMAP models.
// Divergence-free simd_sum reduction for counters[0]=valid_count, counters[1]=oob_count.
kernel void image_prep_undistort_rgb_mask(
    device const uchar* src_chw       [[buffer(0)]],
    device const uchar* src_mask      [[buffer(1)]],
    device uchar* out_chw             [[buffer(2)]],
    device uchar* out_mask            [[buffer(3)]],
    device atomic_uint* counters      [[buffer(4)]],
    constant ImageUndistortUniforms& u [[buffer(5)]],
    uint2 gid                         [[thread_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]) {
    const uint x_px = gid.x;
    const uint y_px = gid.y;
    const bool in_bounds = (x_px < u.width && y_px < u.height);
    uint local_valid = 0u;
    uint local_oob = 0u;

    if (in_bounds) {
        const uint W = u.width;
        const uint H = u.height;
        const uint plane = W * H;
        const uint p = y_px * W + x_px;
        const bool has_src_mask = (u.flags & 1u) != 0u;

        const float2 src = distorted_pixel(u, float2(gid));
        const float us = src.x, vs = src.y;

        if (!(us >= 0.0f && us <= float(W - 1u) && vs >= 0.0f && vs <= float(H - 1u))) {
            out_chw[p] = 0u;
            out_chw[plane + p] = 0u;
            out_chw[2u * plane + p] = 0u;
            out_mask[p] = 0u;
            local_oob = 1u;
        } else {
            const int x0 = int(floor(us));
            const int y0 = int(floor(vs));
            const int x1 = min(x0 + 1, int(W - 1u));
            const int y1 = min(y0 + 1, int(H - 1u));
            const float wx = us - float(x0);
            const float wy = vs - float(y0);
            const float w00 = (1.0f - wx) * (1.0f - wy);
            const float w01 = wx * (1.0f - wy);
            const float w10 = (1.0f - wx) * wy;
            const float w11 = wx * wy;
            const uint i00 = uint(y0) * W + uint(x0);
            const uint i01 = uint(y0) * W + uint(x1);
            const uint i10 = uint(y1) * W + uint(x0);
            const uint i11 = uint(y1) * W + uint(x1);

            for (uint c = 0u; c < 3u; ++c) {
                const uint off = c * plane;
                const float val = w00 * float(src_chw[off + i00]) +
                                  w01 * float(src_chw[off + i01]) +
                                  w10 * float(src_chw[off + i10]) +
                                  w11 * float(src_chw[off + i11]);
                out_chw[off + p] = uchar(clamp(int(rint(val)), 0, 255));
            }
            bool ok = true;
            if (has_src_mask) {
                ok = (src_mask[i00] != 0u) && (src_mask[i01] != 0u) &&
                     (src_mask[i10] != 0u) && (src_mask[i11] != 0u);
            }
            out_mask[p] = ok ? 255u : 0u;
            local_valid = ok ? 1u : 0u;
        }
    }

    const uint sv = simd_sum(local_valid);
    const uint so = simd_sum(local_oob);
    if (lane == 0u) {
        if (sv > 0u) atomic_fetch_add_explicit(&counters[0], sv, memory_order_relaxed);
        if (so > 0u) atomic_fetch_add_explicit(&counters[1], so, memory_order_relaxed);
    }
}

// Kernel 3: Discontinuity-aware bilinear depth undistortion (+ optional final mask zeroing).
kernel void image_prep_undistort_depth(
    device const float* src_depth     [[buffer(0)]],
    device const uchar* final_mask    [[buffer(1)]],
    device float* out_depth           [[buffer(2)]],
    constant ImageUndistortUniforms& u [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]]) {
    if (gid.x >= u.width || gid.y >= u.height) return;
    const uint W = u.width;
    const uint H = u.height;
    const uint p = gid.y * W + gid.x;
    if ((u.flags & 2u) != 0u && final_mask[p] == 0u) {
        out_depth[p] = 0.0f;
        return;
    }
    const float2 src = distorted_pixel(u, float2(gid));
    const float us = src.x, vs = src.y;
    if (!(us >= 0.0f && us <= float(W - 1u) && vs >= 0.0f && vs <= float(H - 1u))) {
        out_depth[p] = 0.0f;
        return;
    }
    const int x0 = int(floor(us));
    const int y0 = int(floor(vs));
    const int x1 = min(x0 + 1, int(W - 1u));
    const int y1 = min(y0 + 1, int(H - 1u));
    const float d00 = src_depth[uint(y0) * W + uint(x0)];
    const float d01 = src_depth[uint(y0) * W + uint(x1)];
    const float d10 = src_depth[uint(y1) * W + uint(x0)];
    const float d11 = src_depth[uint(y1) * W + uint(x1)];
    if (!(d00 > 0.0f && d01 > 0.0f && d10 > 0.0f && d11 > 0.0f)) {
        out_depth[p] = 0.0f;
        return;
    }
    const float min_d = min(min(d00, d01), min(d10, d11));
    const float max_d = max(max(d00, d01), max(d10, d11));
    if (max_d > 1.15f * min_d) {
        out_depth[p] = 0.0f;
        return;
    }
    const float wx = us - float(x0);
    const float wy = vs - float(y0);
    out_depth[p] = (1.0f - wx) * (1.0f - wy) * d00 + wx * (1.0f - wy) * d01 +
                   (1.0f - wx) * wy * d10 + wx * wy * d11;
}

// Kernel 4: 2x2 box downsample for planar RGB CHW8 + optional conservative mask erosion (or dilation fallback).
kernel void image_prep_downsample_2x_rgb_mask(
    device const uchar* src_chw       [[buffer(0)]],
    device const uchar* src_mask      [[buffer(1)]],
    device uchar* dst_chw             [[buffer(2)]],
    device uchar* dst_mask            [[buffer(3)]],
    device atomic_uint* counters      [[buffer(4)]],  // [0] = dst_valid_count
    constant ImageDownsampleUniforms& u [[buffer(5)]],
    uint2 gid                         [[thread_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]) {
    const bool in_bounds = (gid.x < u.dw && gid.y < u.dh);
    uint local_valid = 0u;

    if (in_bounds) {
        const uint sy0 = min(u.sh - 1u, gid.y * 2u);
        const uint sy1 = min(u.sh - 1u, sy0 + 1u);
        const uint sx0 = min(u.sw - 1u, gid.x * 2u);
        const uint sx1 = min(u.sw - 1u, sx0 + 1u);
        const uint s_plane = u.sw * u.sh;
        const uint d_plane = u.dw * u.dh;
        const uint i0 = sy0 * u.sw + sx0;
        const uint i1 = sy0 * u.sw + sx1;
        const uint i2 = sy1 * u.sw + sx0;
        const uint i3 = sy1 * u.sw + sx1;
        const uint dp = gid.y * u.dw + gid.x;

        const bool has_mask = (u.flags & 1u) != 0u;
        const bool fallback_any = (u.flags & 2u) != 0u;

        if (has_mask) {
            const bool m0 = src_mask[i0] != 0u;
            const bool m1 = src_mask[i1] != 0u;
            const bool m2 = src_mask[i2] != 0u;
            const bool m3 = src_mask[i3] != 0u;
            const uint vcnt = uint(m0) + uint(m1) + uint(m2) + uint(m3);
            for (uint c = 0u; c < 3u; ++c) {
                if (vcnt == 0u) {
                    dst_chw[c * d_plane + dp] = 0u;
                } else {
                    const uint off = c * s_plane;
                    uint sum = (m0 ? uint(src_chw[off + i0]) : 0u) +
                               (m1 ? uint(src_chw[off + i1]) : 0u) +
                               (m2 ? uint(src_chw[off + i2]) : 0u) +
                               (m3 ? uint(src_chw[off + i3]) : 0u);
                    dst_chw[c * d_plane + dp] = uchar((sum + (vcnt >> 1u)) / vcnt);
                }
            }
            const bool ok = fallback_any ? (vcnt > 0u) : (vcnt == 4u);
            dst_mask[dp] = ok ? 255u : 0u;
            local_valid = ok ? 1u : 0u;
        } else {
            for (uint c = 0u; c < 3u; ++c) {
                const uint off = c * s_plane;
                const uint sum = uint(src_chw[off + i0]) + uint(src_chw[off + i1]) +
                                 uint(src_chw[off + i2]) + uint(src_chw[off + i3]);
                dst_chw[c * d_plane + dp] = uchar((sum + 2u) >> 2u);
            }
            local_valid = 1u;
        }
    }

    const uint sv = simd_sum(local_valid);
    if (lane == 0u && sv > 0u) {
        atomic_fetch_add_explicit(&counters[0], sv, memory_order_relaxed);
    }
}

// Kernel 5: Discontinuity-aware 2x2 depth downsample (with optional any-valid fallback).
kernel void image_prep_downsample_2x_depth(
    device const float* src_depth     [[buffer(0)]],
    device float* dst_depth           [[buffer(1)]],
    device atomic_uint* counters      [[buffer(2)]],  // [0]=dst_valid, [1]=src_any
    constant ImageDownsampleUniforms& u [[buffer(3)]],
    uint2 gid                         [[thread_position_in_grid]],
    uint lane                         [[thread_index_in_simdgroup]]) {
    const bool in_bounds = (gid.x < u.dw && gid.y < u.dh);
    uint local_valid = 0u;
    uint local_any = 0u;

    if (in_bounds) {
        const uint sy0 = min(u.sh - 1u, gid.y * 2u);
        const uint sy1 = min(u.sh - 1u, sy0 + 1u);
        const uint sx0 = min(u.sw - 1u, gid.x * 2u);
        const uint sx1 = min(u.sw - 1u, sx0 + 1u);
        const float d0 = src_depth[sy0 * u.sw + sx0];
        const float d1 = src_depth[sy0 * u.sw + sx1];
        const float d2 = src_depth[sy1 * u.sw + sx0];
        const float d3 = src_depth[sy1 * u.sw + sx1];

        const bool fallback_any = (u.flags & 2u) != 0u;
        const bool any_ok = (d0 > 0.0f) || (d1 > 0.0f) || (d2 > 0.0f) || (d3 > 0.0f);
        local_any = any_ok ? 1u : 0u;

        float out_v = 0.0f;
        if (fallback_any) {
            if (d0 > 0.0f) out_v = d0;
            else if (d1 > 0.0f) out_v = d1;
            else if (d2 > 0.0f) out_v = d2;
            else if (d3 > 0.0f) out_v = d3;
            local_valid = (out_v > 0.0f) ? 1u : 0u;
        } else {
            const bool all_ok = (d0 > 0.0f) && (d1 > 0.0f) && (d2 > 0.0f) && (d3 > 0.0f);
            if (all_ok) {
                const float min_d = min(min(d0, d1), min(d2, d3));
                const float max_d = max(max(d0, d1), max(d2, d3));
                if (max_d <= 1.15f * min_d) {
                    out_v = 0.25f * (d0 + d1 + d2 + d3);
                    local_valid = 1u;
                }
            }
        }
        dst_depth[gid.y * u.dw + gid.x] = out_v;
    }

    const uint sv = simd_sum(local_valid);
    const uint sa = simd_sum(local_any);
    if (lane == 0u) {
        if (sv > 0u) atomic_fetch_add_explicit(&counters[0], sv, memory_order_relaxed);
        if (sa > 0u) atomic_fetch_add_explicit(&counters[1], sa, memory_order_relaxed);
    }
}

static inline uchar4 sample_rgba_bilinear_wrap_x(
    device const uchar4* src, uint sw, uint sh, float u, float v, bool wrap_x) {
    const float vc = clamp(v - 0.5f, 0.0f, float(sh - 1u));
    const int y0 = int(floor(vc));
    const int y1 = min(y0 + 1, int(sh - 1u));
    const float fy = vc - float(y0);

    float uc = u - 0.5f;
    int x0 = 0, x1 = 0;
    float fx = 0.0f;
    if (wrap_x) {
        const float fw = float(sw);
        uc = uc - floor(uc / fw) * fw;
        x0 = int(floor(uc)) % int(sw);
        x1 = (x0 + 1) % int(sw);
        fx = uc - floor(uc);
    } else {
        uc = clamp(uc, 0.0f, float(sw - 1u));
        x0 = int(floor(uc));
        x1 = min(x0 + 1, int(sw - 1u));
        fx = uc - float(x0);
    }

    const float4 c00 = float4(src[uint(y0) * sw + uint(x0)]);
    const float4 c01 = float4(src[uint(y0) * sw + uint(x1)]);
    const float4 c10 = float4(src[uint(y1) * sw + uint(x0)]);
    const float4 c11 = float4(src[uint(y1) * sw + uint(x1)]);
    const float4 c = mix(mix(c00, c01, fx), mix(c10, c11, fx), fy);
    return uchar4(clamp(int4(rint(c)), 0, 255));
}

// Kernel 5: Equirectangular 360 image -> rectilinear cube face on GPU (wraps longitude seamlessly).
kernel void image_prep_equirect_to_cube(
    device const uchar4* src_rgba       [[buffer(0)]],
    device uchar4* dst_rgba             [[buffer(1)]],
    constant EquirectCutUniforms& u     [[buffer(2)]],
    uint2 gid                           [[thread_position_in_grid]]) {
    if (gid.x >= u.dst_w || gid.y >= u.dst_h) return;
    const float nx = (float(gid.x) + 0.5f - u.cx) / u.focal;
    const float ny = (float(gid.y) + 0.5f - u.cy) / u.focal;
    constant float* m = u.turn_t;
    const float3 d = float3(
        m[0] * nx + m[1] * ny + m[2],
        m[3] * nx + m[4] * ny + m[5],
        m[6] * nx + m[7] * ny + m[8]);
    const float inv_2pi = 0.15915494309189535f;
    const float inv_pi  = 0.3183098861837907f;
    const float su = (atan2(d.x, d.z) * inv_2pi + 0.5f) * float(u.src_w);
    const float sv = (atan2(d.y, length(float2(d.x, d.z))) * inv_pi + 0.5f) * float(u.src_h);
    dst_rgba[gid.y * u.dst_w + gid.x] = sample_rgba_bilinear_wrap_x(src_rgba, u.src_w, u.src_h, su, sv, true);
}

// Kernel 6: Fisheye image -> rectilinear tangent view + binary validity mask on GPU (divergence-free simd_sum).
kernel void image_prep_fisheye_to_tangent(
    device const uchar4* src_rgba       [[buffer(0)]],
    device uchar4* dst_rgba             [[buffer(1)]],
    device uchar* dst_mask              [[buffer(2)]],
    device atomic_uint* valid_counter   [[buffer(3)]],
    constant FisheyeCutUniforms& u      [[buffer(4)]],
    uint2 gid                           [[thread_position_in_grid]],
    uint lane                           [[thread_index_in_simdgroup]]) {
    const bool in_bounds = (gid.x < u.dst_w && gid.y < u.dst_h);
    uint local_valid = 0u;

    if (in_bounds) {
        const float nx = (float(gid.x) + 0.5f - u.cx) / u.focal;
        const float ny = (float(gid.y) + 0.5f - u.cy) / u.focal;
        constant float* m = u.turn_t;
        const float3 d = float3(
            m[0] * nx + m[1] * ny + m[2],
            m[3] * nx + m[4] * ny + m[5],
            m[6] * nx + m[7] * ny + m[8]);
        const float across = length(d.xy);
        const float angle = atan2(across, d.z);
        const float r2 = angle * angle;
        const float mono = 1.0f + r2 * (3.0f * u.k1 + r2 * 5.0f * u.k2);
        const uint p = gid.y * u.dst_w + gid.x;
        bool valid = (angle < 2.6f && mono > 0.1f);
        float su = -1.0f, sv = -1.0f;
        if (valid) {
            const float radial = (across > 1.0e-9f)
                ? (angle / across) * (1.0f + r2 * (u.k1 + r2 * u.k2))
                : 1.0f;
            su = u.lens_cx + u.lens_fx * d.x * radial;
            sv = u.lens_cy + u.lens_fy * d.y * radial;
            const bool inside_img = (su >= 1.0f && sv >= 1.0f &&
                                     su <= float(u.src_w) - 1.0f && sv <= float(u.src_h) - 1.0f);
            bool inside_circle = true;
            if (u.circle_r > 0.0f && isfinite(u.circle_r)) {
                const float cd = length(float2(su - u.circle_cx, sv - u.circle_cy));
                inside_circle = (cd <= u.circle_r - 1.0f);
            }
            valid = inside_img && inside_circle;
        }
        if (valid) {
            dst_rgba[p] = sample_rgba_bilinear_wrap_x(src_rgba, u.src_w, u.src_h, su, sv, false);
            dst_mask[p] = 255u;
            local_valid = 1u;
        } else {
            dst_rgba[p] = uchar4(0u, 0u, 0u, 255u);
            dst_mask[p] = 0u;
        }
    }

    const uint sv = simd_sum(local_valid);
    if (lane == 0u && sv > 0u) {
        atomic_fetch_add_explicit(&valid_counter[0], sv, memory_order_relaxed);
    }
}
