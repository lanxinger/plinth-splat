#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal/cli/colmap_loader.h"
#include "metal/cli/projection_meta.h"
#include "metal/cli/sfm_refine.h"
#include "metal/cli/wide_lens.h"
#include "metal/common/exporters.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/runtime/metal_context.h"
#include "metal/shaders/shader_types.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/ppisp_state.h"
#include "viewer/model.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;
using namespace igs_metal;

namespace {

int g_fail = 0;

void check(bool cond, const std::string& msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg.c_str());
        ++g_fail;
    }
}

void write_be32(std::vector<uint8_t>& buf, uint32_t v) {
    buf.push_back(uint8_t((v >> 24) & 0xff));
    buf.push_back(uint8_t((v >> 16) & 0xff));
    buf.push_back(uint8_t((v >> 8) & 0xff));
    buf.push_back(uint8_t(v & 0xff));
}

std::vector<uint8_t> make_box(const char type[4], const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> out;
    write_be32(out, static_cast<uint32_t>(8 + payload.size()));
    out.insert(out.end(), type, type + 4);
    out.insert(out.end(), payload.begin(), payload.end());
    return out;
}

void write_rgba_file(const fs::path& path, const std::vector<uint8_t>& rgba, uint32_t w, uint32_t h, CFStringRef uti) {
    CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
    CGContextRef ctx = CGBitmapContextCreate(
        const_cast<uint8_t*>(rgba.data()), w, h, 8, size_t(w) * 4u, cs,
        static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big) |
        static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
    CGColorSpaceRelease(cs);
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, uti, 1, nullptr);
    CGImageDestinationAddImage(dst, img, nullptr);
    CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(img);
}

void write_colmap_cameras_bin(const fs::path& path, uint64_t cid, int32_t model_id, uint64_t w, uint64_t h, const std::vector<double>& params) {
    std::ofstream f(path, std::ios::binary);
    uint64_t n = 1;
    f.write(reinterpret_cast<const char*>(&n), 8);
    uint32_t cid32 = static_cast<uint32_t>(cid);
    f.write(reinterpret_cast<const char*>(&cid32), 4);
    f.write(reinterpret_cast<const char*>(&model_id), 4);
    f.write(reinterpret_cast<const char*>(&w), 8);
    f.write(reinterpret_cast<const char*>(&h), 8);
    f.write(reinterpret_cast<const char*>(params.data()), static_cast<std::streamsize>(params.size() * sizeof(double)));
}

void mat3_to_quat_t(const std::array<double, 9>& R, double& qw, double& qx, double& qy, double& qz) {
    const double tr = R[0] + R[4] + R[8];
    if (tr > 0.0) {
        const double s = std::sqrt(tr + 1.0) * 2.0;
        qw = 0.25 * s;
        qx = (R[7] - R[5]) / s;
        qy = (R[2] - R[6]) / s;
        qz = (R[3] - R[1]) / s;
    } else if (R[0] > R[4] && R[0] > R[8]) {
        const double s = std::sqrt(1.0 + R[0] - R[4] - R[8]) * 2.0;
        qw = (R[7] - R[5]) / s;
        qx = 0.25 * s;
        qy = (R[1] + R[3]) / s;
        qz = (R[2] + R[6]) / s;
    } else if (R[4] > R[8]) {
        const double s = std::sqrt(1.0 + R[4] - R[0] - R[8]) * 2.0;
        qw = (R[2] - R[6]) / s;
        qx = (R[1] + R[3]) / s;
        qy = 0.25 * s;
        qz = (R[5] + R[7]) / s;
    } else {
        const double s = std::sqrt(1.0 + R[8] - R[0] - R[4]) * 2.0;
        qw = (R[3] - R[1]) / s;
        qx = (R[2] + R[6]) / s;
        qy = (R[5] + R[7]) / s;
        qz = 0.25 * s;
    }
    const double n = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    qw /= n; qx /= n; qy /= n; qz /= n;
}

std::array<double, 9> mat3_mul_t(const std::array<double, 9>& a, const std::array<double, 9>& b) {
    std::array<double, 9> r{};
    for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j)
            r[3 * i + j] = a[3 * i + 0] * b[0 + j] + a[3 * i + 1] * b[3 + j] + a[3 * i + 2] * b[6 + j];
    return r;
}

std::array<double, 3> mat3_vec_t(const std::array<double, 9>& m, const std::array<double, 3>& v) {
    return {
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
    };
}

std::array<double, 9> quat_to_mat3_t(double qw, double qx, double qy, double qz) {
    return {
        1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy - qw * qz),       2.0 * (qx * qz + qw * qy),
        2.0 * (qx * qy + qw * qz),       1.0 - 2.0 * (qx * qx + qz * qz), 2.0 * (qy * qz - qw * qx),
        2.0 * (qx * qz - qw * qy),       2.0 * (qy * qz + qw * qx),       1.0 - 2.0 * (qx * qx + qy * qy),
    };
}

std::array<double, 9> rot_y_t(double rad) {
    const double c = std::cos(rad), s = std::sin(rad);
    return {c, 0, s, 0, 1, 0, -s, 0, c};
}

// ---------- Test 1: SH-trimmed PLY round-trip ----------
void test_sh_trimmed_ply(MetalContext& ctx, const fs::path& tmp) {
    std::printf("[Test 1] SH-trimmed PLY round-trip (deg 0..4)...\n");
    constexpr uint32_t P = 64u;
    std::vector<float> xyz(P * 3u), sc(P * 3u, -2.0f), rot(P * 4u, 0.0f), op(P, 1.0f),
                       dc(P * 3u, 0.1f);
    for (uint32_t i = 0; i < P; ++i) {
        xyz[3 * i] = float(i) * 0.1f;
        rot[4 * i] = 1.0f;
    }

    const uint32_t expected_rest_props[5] = {0u, 9u, 24u, 45u, 72u};
    const uint32_t expected_dims[5] = {0u, 3u, 8u, 15u, 24u};
    uint64_t prev_sz = 0u;

    for (uint32_t deg = 0u; deg <= 4u; ++deg) {
        const uint32_t stride = deg == 4u ? 24u : 15u;
        std::vector<float> rest(size_t(P) * 3 * stride);
        for (size_t i = 0; i < rest.size(); ++i) rest[i] = 0.001f * float(i + 1);
        MetalRasterizer rast(ctx);
        GaussianScene gs{};
        gs.count = P;
        gs.sh_degree = deg;
        gs.compact_box_mult = 0.25f;
        gs.means3D = xyz.data();
        gs.scales_raw = sc.data();
        gs.rotations = rot.data();
        gs.opacities = op.data();
        gs.sh_dc = dc.data();
        gs.sh_rest_f = rest.data();
        rast.upload_gaussians(gs);

        MetalTrainer trainer(ctx, rast);
        const fs::path ply_path = tmp / ("sh_" + std::to_string(deg) + ".ply");
        trainer.export_ply(ply_path.string());

        // Count f_rest_* header lines.
        std::ifstream hf(ply_path);
        std::string line;
        uint32_t f_rest_cnt = 0u;
        while (std::getline(hf, line)) {
            if (line.find("property float f_rest_") == 0) ++f_rest_cnt;
            if (line == "end_header") break;
        }
        check(f_rest_cnt == expected_rest_props[deg],
              "PLY deg=" + std::to_string(deg) + " f_rest count mismatch: got " + std::to_string(f_rest_cnt));

        const uint64_t sz = fs::file_size(ply_path);
        if (deg > 0u) {
            check(sz > prev_sz, "PLY file size did not grow strictly with SH degree");
        }
        prev_sz = sz;

        OwnedGaussianData loaded{};
        load_ply_gaussians(ply_path.string(), loaded);
        check(loaded.count == P, "PLY loaded count mismatch");
        check(loaded.sh_degree == deg, "PLY loaded sh_degree mismatch for deg=" + std::to_string(deg));
        const uint32_t dim = expected_dims[deg];
        double max_err = 0.0;
        for (uint32_t i = 0; i < P; ++i) {
            for (uint32_t ch = 0; ch < 3u; ++ch) {
                for (uint32_t c = 0; c < stride; ++c) {
                    const float got = loaded.sh_rest_f[(size_t(i) * 3 + ch) * stride + c];
                    const float exp_v = (c < dim) ? rest[(size_t(i) * 3 + ch) * stride + c] : 0.0f;
                    max_err = std::max(max_err, std::fabs(double(got - exp_v)));
                }
            }
        }
        check(max_err < 1.0e-6, "PLY channel-major SH round-trip error too large: " + std::to_string(max_err));

        // Regression: viewer/model.cpp (igs::load_ply) must reopen SH-trimmed PLYs and expand to [P, 3, stride].
        const igs::PlyGaussians vply = igs::load_ply(ply_path.string());
        check(vply.count == int64_t(P), "viewer load_ply count mismatch for deg=" + std::to_string(deg));
        check(vply.sh_degree == int(deg), "viewer load_ply sh_degree mismatch for deg=" + std::to_string(deg));
        check(vply.f_rest.size() == size_t(P) * 3 * stride,
              "viewer load_ply f_rest size mismatch for deg=" + std::to_string(deg));
        double v_max_err = 0.0;
        for (uint32_t i = 0; i < P; ++i) {
            for (uint32_t ch = 0; ch < 3u; ++ch) {
                for (uint32_t c = 0; c < stride; ++c) {
                    const float got = vply.f_rest[(size_t(i) * 3 + ch) * stride + c];
                    const float exp_v = (c < dim) ? rest[(size_t(i) * 3 + ch) * stride + c] : 0.0f;
                    v_max_err = std::max(v_max_err, std::fabs(double(got - exp_v)));
                }
            }
        }
        check(v_max_err < 1.0e-6,
              "viewer load_ply channel-major SH round-trip error too large for deg=" + std::to_string(deg) +
              ": " + std::to_string(v_max_err));
    }
    std::printf("  OK (last size=%llu bytes)\n", static_cast<unsigned long long>(prev_sz));
}

// ---------- Test 2: EXR + 16-bit linear TIFF sRGB decode ----------
void test_linear_light_decode(MetalContext& ctx, const fs::path& tmp) {
    std::printf("[Test 2] EXR & 16-bit linear TIFF sRGB decode...\n");
    constexpr uint32_t W = 256u, H = 16u;
    auto srgb_to_lin = [](float v) -> float {
        return (v <= 0.04045f) ? (v / 12.92f) : std::pow((v + 0.055f) / 1.055f, 2.4f);
    };

    for (int kind = 0; kind < 2; ++kind) {
        const bool is_exr = (kind == 0);
        const fs::path img_path = tmp / (is_exr ? "ramp.exr" : "ramp.tif");
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(
            is_exr ? kCGColorSpaceExtendedLinearSRGB : kCGColorSpaceLinearSRGB);
        CGImageRef img = nullptr;
        std::vector<float> floats(size_t(W) * H * 4u);
        std::vector<uint16_t> u16s(size_t(W) * H * 4u);
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const float l = (is_exr && y >= 12u && x >= 128u) ? 8.0f : srgb_to_lin(float(x) / 255.0f);
                const size_t i = (size_t(y) * W + x) * 4u;
                floats[i + 0] = l; floats[i + 1] = l; floats[i + 2] = l; floats[i + 3] = 1.0f;
                const uint16_t q = static_cast<uint16_t>(std::clamp(std::lround(l * 65535.0f), 0l, 65535l));
                u16s[i + 0] = q; u16s[i + 1] = q; u16s[i + 2] = q; u16s[i + 3] = 65535u;
            }
        }
        if (is_exr) {
            CFDataRef data = CFDataCreate(nullptr, reinterpret_cast<const UInt8*>(floats.data()),
                                          static_cast<CFIndex>(floats.size() * sizeof(float)));
            CGDataProviderRef prov = CGDataProviderCreateWithCFData(data);
            CFRelease(data);
            img = CGImageCreate(W, H, 32, 128, W * 16u, cs,
                                static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) |
                                static_cast<CGBitmapInfo>(kCGBitmapFloatComponents) |
                                static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Little),
                                prov, nullptr, false, kCGRenderingIntentDefault);
            CGDataProviderRelease(prov);
        } else {
            CFDataRef data = CFDataCreate(nullptr, reinterpret_cast<const UInt8*>(u16s.data()),
                                          static_cast<CFIndex>(u16s.size() * sizeof(uint16_t)));
            CGDataProviderRef prov = CGDataProviderCreateWithCFData(data);
            CFRelease(data);
            img = CGImageCreate(W, H, 16, 64, W * 8u, cs,
                                static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast) |
                                static_cast<CGBitmapInfo>(kCGBitmapByteOrder16Little),
                                prov, nullptr, false, kCGRenderingIntentDefault);
            CGDataProviderRelease(prov);
        }
        CGColorSpaceRelease(cs);
        check(img != nullptr, std::string("Failed creating CGImage for ") + (is_exr ? "EXR" : "TIFF"));
        CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:img_path.c_str()]];
        CFStringRef uti = is_exr ? CFSTR("com.ilm.openexr-image") : (__bridge CFStringRef)UTTypeTIFF.identifier;
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, uti, 1, nullptr);
        check(dst != nullptr, std::string("Failed creating destination for ") + (is_exr ? "EXR" : "TIFF"));
        if (dst) {
            CGImageDestinationAddImage(dst, img, nullptr);
            check(CGImageDestinationFinalize(dst), std::string("Failed finalizing ") + (is_exr ? "EXR" : "TIFF"));
            CFRelease(dst);
        }
        CGImageRelease(img);

        ColmapView v{};
        v.image_path = img_path.string();
        v.width = W;
        v.height = H;
        v.keep_native_size = true;
        v.gpu_image_prep = false;
        MetalBuffer out_img, out_mask;
        uint32_t vp = 0u;
        decode_view_full_res(ctx, v, out_img, out_mask, vp);
        check(out_img.valid(), std::string("decode_view_full_res failed for ") + (is_exr ? "EXR" : "TIFF"));
        const uint8_t* ptr = out_img.data_as<uint8_t>();
        int max_diff = 0;
        for (uint32_t y : {0u, 15u}) {
            for (uint32_t x = 0u; x < W; ++x) {
                const int exp_v = (is_exr && y >= 12u && x >= 128u) ? 255 : int(x);
                const int got_v = int(ptr[size_t(y) * W + x]);
                max_diff = std::max(max_diff, std::abs(got_v - exp_v));
            }
        }
        check(max_diff <= 1, std::string(is_exr ? "EXR" : "TIFF") + " sRGB decode max_diff=" + std::to_string(max_diff));
    }
    std::printf("  OK\n");
}

// ---------- Test 3: Projection tag & heuristic detection ----------
void test_projection_detection(const fs::path& tmp) {
    std::printf("[Test 3] Projection tag & heuristic detection...\n");
    // 3a. Synthetic MP4 moov/sv3d/proj/equi (mono equirectangular) & st3d stereo rejection.
    auto make_sv3d_mp4 = [&](bool stereo, bool cropped, const fs::path& out_p) {
        std::vector<uint8_t> equi_pl(20, 0);
        if (cropped) equi_pl[4] = 1;
        auto equi = make_box("equi", equi_pl);
        auto proj = make_box("proj", equi);
        auto sv3d = make_box("sv3d", proj);
        std::vector<uint8_t> entry_pl(78, 0);
        entry_pl.insert(entry_pl.end(), sv3d.begin(), sv3d.end());
        if (stereo) {
            std::vector<uint8_t> st3d_pl = {0, 0, 0, 0, 1};
            auto st3d = make_box("st3d", st3d_pl);
            entry_pl.insert(entry_pl.end(), st3d.begin(), st3d.end());
        }
        auto entry = make_box("avc1", entry_pl);
        std::vector<uint8_t> stsd_pl(8, 0);
        stsd_pl.insert(stsd_pl.end(), entry.begin(), entry.end());
        auto stsd = make_box("stsd", stsd_pl);
        auto stbl = make_box("stbl", stsd);
        auto minf = make_box("minf", stbl);
        auto mdia = make_box("mdia", minf);
        auto trak = make_box("trak", mdia);
        auto moov = make_box("moov", trak);
        std::ofstream f(out_p, std::ios::binary);
        f.write(reinterpret_cast<const char*>(moov.data()), static_cast<std::streamsize>(moov.size()));
    };

    const fs::path p_mono = tmp / "sv3d_mono.mp4";
    const fs::path p_stereo = tmp / "sv3d_stereo.mp4";
    const fs::path p_crop = tmp / "sv3d_crop.mp4";
    make_sv3d_mp4(false, false, p_mono);
    make_sv3d_mp4(true, false, p_stereo);
    make_sv3d_mp4(false, true, p_crop);
    auto r_mono = probe_video_projection(p_mono.string(), false);
    auto r_stereo = probe_video_projection(p_stereo.string(), false);
    auto r_crop = probe_video_projection(p_crop.string(), false);
    check(r_mono.kind == ProjectionKind::Equirectangular && r_mono.from_tag, "sv3d mono equirect failed");
    check(r_stereo.kind == ProjectionKind::Unsupported && r_stereo.from_tag, "sv3d stereo reject failed");
    check(r_crop.kind == ProjectionKind::Unsupported && r_crop.from_tag, "sv3d cropped reject failed");

    // 3b. Google Spherical Video v1 uuid XML.
    const fs::path p_v1 = tmp / "sv3d_v1.mp4";
    {
        const uint8_t uuid_id[16] = {
            0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93,
            0x88, 0x14, 0x58, 0x7a, 0x02, 0x52, 0x1f, 0xdd,
        };
        const std::string xml = "<GSpherical:Spherical>true</GSpherical:Spherical>"
                                "<GSpherical:ProjectionType>equirectangular</GSpherical:ProjectionType>"
                                "<GSpherical:StereoMode>mono</GSpherical:StereoMode>";
        std::vector<uint8_t> u_pl(uuid_id, uuid_id + 16);
        u_pl.insert(u_pl.end(), xml.begin(), xml.end());
        auto uuid = make_box("uuid", u_pl);
        auto trak = make_box("trak", uuid);
        auto moov = make_box("moov", trak);
        std::ofstream f(p_v1, std::ios::binary);
        f.write(reinterpret_cast<const char*>(moov.data()), static_cast<std::streamsize>(moov.size()));
    }
    auto r_v1 = probe_video_projection(p_v1.string(), false);
    check(r_v1.kind == ProjectionKind::Equirectangular && r_v1.from_tag, "Google v1 uuid XML failed");

    // 3c. Synthetic 2:1 equirectangular image (smooth seam + uniform poles).
    {
        const uint32_t W = 1024u, H = 512u;
        std::vector<uint8_t> rgba(size_t(W) * H * 4u, 255u);
        for (uint32_t y = 0; y < H; ++y) {
            const float lat = float(y) / float(H - 1u);
            const float amp = std::sin(lat * 3.14159265f);  // 0 at poles -> uniform rows
            for (uint32_t x = 0; x < W; ++x) {
                const float lon = (float(x) / float(W)) * 6.2831853f;
                const uint8_t v = static_cast<uint8_t>(std::clamp(128.0f + 100.0f * amp * std::cos(lon * 4.0f), 0.0f, 255.0f));
                const size_t i = (size_t(y) * W + x) * 4u;
                rgba[i] = v; rgba[i + 1] = uint8_t(128.0f + 60.0f * amp * std::sin(lon * 3.0f)); rgba[i + 2] = 160u;
            }
        }
        const fs::path eq_p = tmp / "eq_heur.png";
        write_rgba_file(eq_p, rgba, W, H, (__bridge CFStringRef)UTTypePNG.identifier);
        auto r_eq = probe_photo_projection(eq_p.string(), true);
        check(r_eq.kind == ProjectionKind::Equirectangular && !r_eq.from_tag, "Equirect heuristic detection failed");
    }

    // 3d. Synthetic circular fisheye image (black corners + bright circle).
    {
        const uint32_t W = 640u, H = 480u;
        std::vector<uint8_t> rgba(size_t(W) * H * 4u, 0u);
        const float cx = 320.0f, cy = 240.0f, rad = 220.0f;
        for (uint32_t y = 0; y < H; ++y) {
            for (uint32_t x = 0; x < W; ++x) {
                const size_t i = (size_t(y) * W + x) * 4u;
                const float d = std::hypot(float(x) - cx, float(y) - cy);
                rgba[i + 3] = 255u;
                if (d <= rad) {
                    rgba[i] = 200u; rgba[i + 1] = 180u; rgba[i + 2] = 160u;
                }
            }
        }
        const fs::path fe_p = tmp / "fe_heur.png";
        write_rgba_file(fe_p, rgba, W, H, (__bridge CFStringRef)UTTypePNG.identifier);
        auto r_fe = probe_photo_projection(fe_p.string(), true);
        check(r_fe.kind == ProjectionKind::Fisheye && r_fe.is_circular_fisheye, "Circular fisheye heuristic failed");
        check(std::fabs(r_fe.circle_radius - rad / float(W)) < 0.03f, "Circular fisheye radius mismatch");
    }

    // 3e. XMP GPano partial panorama rejection & full equirectangular accept.
    {
        const uint32_t W = 64u, H = 32u;
        std::vector<uint8_t> rgba(size_t(W) * H * 4u, 128u);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        CGContextRef ctx = CGBitmapContextCreate(rgba.data(), W, H, 8, W * 4u, cs,
                                                 static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big) |
                                                 static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
        CGColorSpaceRelease(cs);
        CGImageRef img = CGBitmapContextCreateImage(ctx);
        CGContextRelease(ctx);

        for (int partial = 0; partial < 2; ++partial) {
            CGMutableImageMetadataRef mm = CGImageMetadataCreateMutable();
            CGImageMetadataRegisterNamespaceForPrefix(mm, CFSTR("http://ns.google.com/photos/1.0/panorama/"), CFSTR("GPano"), nullptr);
            CGImageMetadataSetValueWithPath(mm, nullptr, CFSTR("GPano:ProjectionType"), CFSTR("equirectangular"));
            CGImageMetadataSetValueWithPath(mm, nullptr, CFSTR("GPano:FullPanoWidthPixels"), CFSTR("4000"));
            CGImageMetadataSetValueWithPath(mm, nullptr, CFSTR("GPano:CroppedAreaImageWidthPixels"), partial ? CFSTR("2000") : CFSTR("4000"));
            const fs::path gp_p = tmp / (partial ? "gpano_part.jpg" : "gpano_full.jpg");
            CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:gp_p.c_str()]];
            CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
            CGImageDestinationAddImageAndMetadata(dst, img, mm, nullptr);
            CGImageDestinationFinalize(dst);
            CFRelease(dst);
            CFRelease(mm);
            auto r = probe_photo_projection(gp_p.string(), false);
            if (partial) check(r.kind == ProjectionKind::Unsupported && r.from_tag, "GPano partial reject failed");
            else check(r.kind == ProjectionKind::Equirectangular && r.from_tag, "GPano full accept failed");
        }

        // Regression: malformed GPano dimension strings must return Unsupported without throwing.
        struct BadGpanoCase {
            const char* name;
            CFStringRef full_w;
            CFStringRef crop_w;
            CFStringRef full_h;
            CFStringRef crop_h;
        };
        const BadGpanoCase bad_cases[] = {
            {"gpano_bad_nan_w.jpg", CFSTR("not_a_number"), CFSTR("4000"), CFSTR("2000"), CFSTR("2000")},
            {"gpano_bad_overflow_h.jpg", CFSTR("4000"), CFSTR("4000"), CFSTR("1e9999"), CFSTR("2000")},
        };
        for (const auto& bc : bad_cases) {
            CGMutableImageMetadataRef mm = CGImageMetadataCreateMutable();
            CGImageMetadataRegisterNamespaceForPrefix(mm, CFSTR("http://ns.google.com/photos/1.0/panorama/"), CFSTR("GPano"), nullptr);
            CGImageMetadataSetValueWithPath(mm, nullptr, CFSTR("GPano:ProjectionType"), CFSTR("equirectangular"));
            CGImageMetadataSetValueWithPath(mm, nullptr, CFSTR("GPano:FullPanoWidthPixels"), bc.full_w);
            CGImageMetadataSetValueWithPath(mm, nullptr, CFSTR("GPano:CroppedAreaImageWidthPixels"), bc.crop_w);
            CGImageMetadataSetValueWithPath(mm, nullptr, CFSTR("GPano:FullPanoHeightPixels"), bc.full_h);
            CGImageMetadataSetValueWithPath(mm, nullptr, CFSTR("GPano:CroppedAreaImageHeightPixels"), bc.crop_h);
            const fs::path gp_p = tmp / bc.name;
            CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:gp_p.c_str()]];
            CGImageDestinationRef dst = CGImageDestinationCreateWithURL(url, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
            CGImageDestinationAddImageAndMetadata(dst, img, mm, nullptr);
            CGImageDestinationFinalize(dst);
            CFRelease(dst);
            CFRelease(mm);
            auto r = probe_photo_projection(gp_p.string(), false);
            check(r.kind == ProjectionKind::Unsupported && r.from_tag && !r.reject_reason.empty(),
                  std::string("Malformed GPano failed to return Unsupported: ") + bc.name);
        }
        CGImageRelease(img);
    }
    std::printf("  OK\n");
}

// ---------- Test 4: PPISP GPU finite-difference gradient check ----------
void test_ppisp_gradients(MetalContext& ctx) {
    std::printf("[Test 4] PPISP GPU backward finite-difference check (rectilinear & fisheye)...\n");
    constexpr uint32_t W = 24u, H = 16u, N = W * H;
    std::mt19937 rng(1234);
    std::uniform_real_distribution<float> rgb_d(0.08f, 0.75f);
    std::uniform_real_distribution<float> g_d(-0.5f, 0.5f);

    std::vector<float> raw(3u * N), upstream(3u * N);
    for (uint32_t i = 0; i < 3u * N; ++i) {
        raw[i] = rgb_d(rng);
        upstream[i] = g_d(rng);
    }

    for (int fisheye = 0; fisheye < 2; ++fisheye) {
        PpispState st;
        PpispViewPart vp{};
        if (fisheye) {
            vp.is_fisheye = 1u;
            vp.focal = {14.0f, 14.0f};
            vp.center = {12.0f, 8.0f};
            vp.cut_size = {float(W), float(H)};
            vp.lens_focal = {20.0f, 20.0f};
            vp.lens_center = {32.0f, 24.0f};
            vp.distortion = {0.02f, -0.005f};
            vp.lens_size = {64.0f, 48.0f};
        }
        st.init({0u}, {0u}, {{1.15f, 0.95f, 1.05f}}, {vp});
        // Set non-trivial strictly-interior vignette and curve parameters for all 3 channels.
        auto& ps = st.mutable_params();
        for (int ch = 0; ch < 3; ++ch) {
            ps[9 + ch * 5 + 0] = 0.03 - 0.01 * ch;
            ps[9 + ch * 5 + 1] = -0.02 + 0.01 * ch;
            ps[9 + ch * 5 + 2] = -0.35 - 0.05 * ch;
            ps[9 + ch * 5 + 3] = -0.15;
            ps[9 + ch * 5 + 4] = -0.05;
        }
        ps[9 + 15 + 0] = 0.35; ps[9 + 15 + 1] = 0.15; ps[9 + 15 + 2] = 0.55; ps[9 + 15 + 3] = -0.25;
        ps[9 + 15 + 4] = 0.25; ps[9 + 15 + 5] = 0.30; ps[9 + 15 + 6] = 0.45; ps[9 + 15 + 7] = 0.15;
        ps[9 + 15 + 8] = 0.40; ps[9 + 15 + 9] = 0.10; ps[9 + 15 + 10] = 0.60; ps[9 + 15 + 11] = -0.10;

        MetalRasterizer rast(ctx);
        MetalTrainer trainer(ctx, rast);
        trainer.mutable_ppisp_state() = st;

        void* dev = ctx.mtl_device();
        MetalBuffer raw_buf, up_buf, out_buf, draw_buf, sums_buf;
        raw_buf.upload(dev, raw.data(), raw.size() * sizeof(float));
        up_buf.upload(dev, upstream.data(), upstream.size() * sizeof(float));

        uint32_t gcnt = 0u;
        trainer.apply_ppisp_backward(raw_buf, up_buf, 0u, W, H, draw_buf, sums_buf, gcnt);
        const float* got_draw = draw_buf.data_as<float>();
        const float* sums_ptr = sums_buf.data_as<float>();
        double sums36[36]{};
        for (uint32_t g = 0; g < gcnt; ++g)
            for (uint32_t k = 0; k < 36u; ++k) sums36[k] += double(sums_ptr[g * 36u + k]);

        double got_p[9]{}, got_l[27]{};
        PpispState::chain_rule(sums36, st.params().data(), st.params().data() + 9, got_p, got_l);

        auto eval_dot = [&](const std::vector<float>& img_in, const std::vector<double>& params_in) -> double {
            trainer.mutable_ppisp_state().mutable_params() = params_in;
            trainer.apply_ppisp_forward(raw_buf, 0u, W, H, out_buf);
            (void)img_in;
            const float* out_p = out_buf.data_as<float>();
            double acc = 0.0;
            for (uint32_t i = 0; i < 3u * N; ++i) acc += double(out_p[i]) * double(upstream[i]);
            return acc;
        };

        // Check all 36 raw parameters with step sized above FP32 forward-pass cancellation noise.
        constexpr double kEps = 5.0e-3;
        double max_rel = 0.0;
        for (size_t k = 0; k < 36u; ++k) {
            auto pp = st.params();
            auto pm = st.params();
            pp[k] += kEps;
            pm[k] -= kEps;
            const double num = (eval_dot(raw, pp) - eval_dot(raw, pm)) / (2.0 * kEps);
            const double ana = (k < 9u) ? got_p[k] : got_l[k - 9u];
            const double denom = std::max({1.0e-2, std::fabs(num), std::fabs(ana)});
            const double rel = std::fabs(num - ana) / denom;
            if (rel > 1.0e-2) {
                std::fprintf(stderr, "    mismatch k=%zu fisheye=%d num=%.6f ana=%.6f rel=%.5f\n",
                             k, fisheye, num, ana, rel);
            }
            max_rel = std::max(max_rel, rel);
        }
        // Check a sample of input RGB pixels.
        double max_pix_rel = 0.0;
        for (uint32_t idx : {0u, 17u, 123u, 300u, 383u}) {
            for (uint32_t ch = 0u; ch < 3u; ++ch) {
                const uint32_t pos = ch * N + idx;
                const float orig = raw[pos];
                const float eps = 1.0e-3f;
                trainer.mutable_ppisp_state().mutable_params() = st.params();
                raw_buf.data_as<float>()[pos] = orig + eps;
                trainer.apply_ppisp_forward(raw_buf, 0u, W, H, out_buf);
                double fp = 0.0;
                for (uint32_t i = 0; i < 3u * N; ++i) fp += double(out_buf.data_as<float>()[i]) * double(upstream[i]);
                raw_buf.data_as<float>()[pos] = orig - eps;
                trainer.apply_ppisp_forward(raw_buf, 0u, W, H, out_buf);
                double fm = 0.0;
                for (uint32_t i = 0; i < 3u * N; ++i) fm += double(out_buf.data_as<float>()[i]) * double(upstream[i]);
                raw_buf.data_as<float>()[pos] = orig;
                const double num = (fp - fm) / (2.0 * double(eps));
                const double ana = double(got_draw[pos]);
                const double rel = std::fabs(num - ana) / std::max({1.0e-2, std::fabs(num), std::fabs(ana)});
                max_pix_rel = std::max(max_pix_rel, rel);
            }
        }
        check(max_rel < 1.0e-2, "PPISP param grad rel err too high (fisheye=" + std::to_string(fisheye) + "): " + std::to_string(max_rel));
        check(max_pix_rel < 2.0e-3, "PPISP pixel grad rel err too high (fisheye=" + std::to_string(fisheye) + "): " + std::to_string(max_pix_rel));
        if (fisheye) {
            const PpispUniforms u_q = st.make_uniforms(0u, W / 4u, H / 4u);
            check(std::fabs(u_q.focal[0] - 14.0f * 0.25f) < 1.0e-5f &&
                  std::fabs(u_q.center[0] - 12.0f * 0.25f) < 1.0e-5f &&
                  std::fabs(u_q.center[1] - 8.0f * 0.25f) < 1.0e-5f,
                  "PPISP fisheye cut intrinsics did not scale to quarter resolution");
        }
        std::printf("  fisheye=%d: max_param_rel=%.5f, max_pix_rel=%.5f\n", fisheye, max_rel, max_pix_rel);
    }
    std::printf("  OK\n");
}

// ---------- Test 5: PPISP synthetic training, checkpoint resume & tone-curve export bake ----------
void test_ppisp_train_and_bake(MetalContext& ctx, const fs::path& tmp) {
    std::printf("[Test 5] PPISP training, resume & tone-curve export bake...\n");
    constexpr uint32_t W = 32u, H = 24u, P = 1u;
    std::vector<float> xyz = {0.0f, 0.0f, 3.0f};
    std::vector<float> sc = {0.5f, 0.5f, 0.5f};
    std::vector<float> rot = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> op = {5.0f};
    std::vector<float> dc = {0.0f, 0.0f, 0.0f};  // 0.5 gray
    std::vector<float> rest(45u, 0.0f);

    MetalRasterizer rast(ctx);
    GaussianScene gs{};
    gs.count = P; gs.sh_degree = 0u; gs.compact_box_mult = 0.25f;
    gs.means3D = xyz.data(); gs.scales_raw = sc.data(); gs.rotations = rot.data();
    gs.opacities = op.data(); gs.sh_dc = dc.data(); gs.sh_rest_f = rest.data();
    rast.upload_gaussians(gs);

    CameraParams cam{};
    cam.viewmatrix[0] = 1.0f;
    cam.viewmatrix[5] = 1.0f;
    cam.viewmatrix[10] = 1.0f;
    cam.viewmatrix[15] = 1.0f;
    cam.campos[0] = 0.0f;
    cam.campos[1] = 0.0f;
    cam.campos[2] = 0.0f;
    cam.tan_fovx = 1.0f;
    cam.tan_fovy = float(H) / float(W);

    // 8 views with varying exposure shifts around 0.5 base color.
    constexpr uint32_t V = 8u;
    const float stops[V] = {-0.7f, -0.5f, -0.3f, -0.1f, 0.1f, 0.3f, 0.5f, 0.7f};
    std::vector<MetalBuffer> targets(V);
    void* dev = ctx.mtl_device();
    for (uint32_t v = 0; v < V; ++v) {
        const float val = std::clamp(0.5f * std::exp2(stops[v]), 0.0f, 1.0f);
        const uint8_t uval = static_cast<uint8_t>(std::lround(val * 255.0f));
        std::vector<uint8_t> img(size_t(W) * H * 3u, uval);
        targets[v].upload(dev, img.data(), img.size());
    }

    MetalTrainer trainer(ctx, rast);
    std::vector<uint32_t> v2p(V), v2l(V, 0u);
    for (uint32_t v = 0; v < V; ++v) v2p[v] = v;
    trainer.init_ppisp(v2p, v2l);

    LossConfig lc{};
    AdamConfig ac{};
    ac.lr_xyz = 0.0f; ac.lr_scales = 0.0f; ac.lr_rotations = 0.0f; ac.lr_opacities = 0.0f;
    ac.lr_sh_dc = 0.0f; ac.lr_sh_rest = 0.0f;
    ac.ppisp_lr = 0.05f;

    float loss_first = 0.0f, loss_last = 0.0f;
    for (uint32_t step = 0; step < 120u; ++step) {
        const uint32_t v = step % V;
        std::vector<uint32_t> vids = {v};
        BatchOptions opts{};
        opts.view_ids = &vids;
        opts.async_pipeline = false;
        const auto r = trainer.train_batch_step_ex({cam}, {&targets[v]}, {W}, {H}, {0, 0, 0}, lc, ac, opts);
        if (step < 8u) loss_first += r.loss / 8.0f;
        if (step >= 112u) loss_last += r.loss / 8.0f;
    }
    check(loss_last < loss_first * 0.6f,
          "PPISP training did not reduce loss enough: " + std::to_string(loss_first) + " -> " + std::to_string(loss_last));

    // Verify exposure ordering learned correctly (view 0 darkest < view 7 brightest).
    const double exp0 = trainer.ppisp_state().params()[0];
    const double exp7 = trainer.ppisp_state().params()[7u * 9u];
    check(exp7 > exp0 + 0.3, "PPISP failed to learn exposure ordering: exp0=" + std::to_string(exp0) + " exp7=" + std::to_string(exp7));

    // Verify optimizer checkpoint round-trip.
    const fs::path ckpt = tmp / "ppisp_opt.bin";
    trainer.save_optimizer_state(ckpt.string());
    const auto saved_params = trainer.ppisp_state().params();
    trainer.mutable_ppisp_state().mutable_params().assign(saved_params.size(), 0.0);
    check(trainer.load_optimizer_state(ckpt.string()), "PPISP load_optimizer_state failed");
    double max_ckpt_diff = 0.0;
    for (size_t i = 0; i < saved_params.size(); ++i) {
        max_ckpt_diff = std::max(max_ckpt_diff, std::fabs(saved_params[i] - trainer.ppisp_state().params()[i]));
    }
    check(max_ckpt_diff < 1.0e-12, "PPISP checkpoint round-trip mismatch");

    // Verify export baking applies average_look without mutating raw rasterizer sh_dc.
    trainer.mutable_ppisp_state().mutable_params()[0] += 0.5;
    const float raw_dc_before = rast.sh_dc_buf().data_as<float>()[0];
    const fs::path baked_ply = tmp / "ppisp_baked.ply";
    const fs::path resume_opt = tmp / "ppisp_resume_opt.bin";
    // Seed a non-zero sh_rest_f value to verify raw SH restore round-trips alongside baked PLY.
    rast.sh_rest_f_buf().data_as<float>()[0] = 0.123f;
    rast.sh_rest_f_buf().data_as<float>()[15] = -0.045f;
    trainer.save_optimizer_state(resume_opt.string());
    trainer.export_ply(baked_ply.string());
    const float raw_dc_after = rast.sh_dc_buf().data_as<float>()[0];
    check(raw_dc_before == raw_dc_after, "export_ply mutated raw rasterizer sh_dc!");
    OwnedGaussianData loaded{};
    load_ply_gaussians(baked_ply.string(), loaded);
    const auto look = trainer.ppisp_state().average_look();
    const auto exp_rgb = look.develop_rgb({0.5f, 0.5f, 0.5f});
    const float expected_dc0 = (exp_rgb[0] - 0.5f) / 0.28209479177387814f;
    check(std::fabs(loaded.sh_dc[0] - expected_dc0) < 1.0e-3f, "Baked PLY DC mismatch vs average_look");

    // Simulate resume: load the baked PLY into a fresh rasterizer/trainer, then restore optimizer.bin.
    {
        MetalRasterizer rast2(ctx);
        GaussianScene gs2{};
        gs2.count = loaded.count; gs2.sh_degree = loaded.sh_degree; gs2.compact_box_mult = 0.25f;
        gs2.means3D = loaded.means3D.data(); gs2.scales_raw = loaded.scales_raw.data();
        gs2.rotations = loaded.rotations.data(); gs2.opacities = loaded.opacities.data();
        gs2.sh_dc = loaded.sh_dc.data(); gs2.sh_rest_f = loaded.sh_rest_f.data();
        rast2.upload_gaussians(gs2);
        MetalTrainer tr2(ctx, rast2);
        tr2.init_ppisp(v2p, v2l);
        check(tr2.load_optimizer_state(resume_opt.string()), "Resume load_optimizer_state with kTagRawSH failed");
        check(std::fabs(rast2.sh_dc_buf().data_as<float>()[0] - raw_dc_before) < 1.0e-6f,
              "Resumed sh_dc was not restored to unbaked raw value");
        check(std::fabs(rast2.sh_rest_f_buf().data_as<float>()[0] - 0.123f) < 1.0e-6f &&
              std::fabs(rast2.sh_rest_f_buf().data_as<float>()[15] - (-0.045f)) < 1.0e-6f,
              "Resumed sh_rest_f was not restored to unbaked raw value");
    }
    // One unmerged and two merged points with identical raw colors must all
    // receive the same PPISP look as the full-resolution PLY.
    {
        const float xyz3[] = {-.1f, 0, 3, 0, 0, 3, .1f, 0, 3};
        const float q3[] = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
        std::vector<float> sc3(9, .5f), op3(3, 5.f), dc3(9, raw_dc_before), rest3(3*45, 0.f);
        for (int i = 0; i < 3; ++i) rest3[i*45] = .123f;
        rast.upload_gaussians({3, 1, .25f, xyz3, sc3.data(), q3, op3.data(), dc3.data(), nullptr, 0, rest3.data()});
        OwnedGaussianData compact;
        trainer.decimate_for_export(2u, compact);
        check(compact.count == 2 && compact.sh_degree == 1, "PPISP decimation layout");
        check(std::abs(loaded.sh_dc[0] - raw_dc_before) > 1e-4f, "PPISP test requires nonidentity colors");
        look.bake_gaussian_sh(dc3.data(), rest3.data(), 15u, 3u);
        for (uint32_t i = 0; i < compact.count; ++i) {
            check(std::abs(compact.sh_dc.at(3*i) - loaded.sh_dc[0]) < 1e-5f, "decimation skipped PPISP DC bake");
            check(std::abs(compact.sh_rest_f.at(45*i) - rest3[0]) < 1e-5f, "decimation skipped PPISP SH bake");
        }
        check(rast.sh_dc_buf().data_as<float>()[0] == raw_dc_before &&
              rast.sh_rest_f_buf().data_as<float>()[0] == .123f, "decimation modified training colors");
    }
    std::printf("  OK (loss %.4f -> %.4f, exp0=%.3f, exp7=%.3f)\n", loss_first, loss_last, exp0, exp7);
}

// ---------- Test 6: 360 cube cut, fisheye tangent cut & rigid-rig BA completion ----------
void test_wide_lens_and_rig_ba(MetalContext& ctx, const fs::path& tmp) {
    std::printf("[Test 6] 360 cube cut, fisheye tangent cut & rigid-rig BA completion...\n");

    // 6a. Equirectangular GPU cut accuracy (encode unit direction into RGB).
    {
        constexpr uint32_t SW = 512u, SH = 256u, E = 64u;
        std::vector<uint8_t> eq(size_t(SW) * SH * 4u, 255u);
        for (uint32_t y = 0; y < SH; ++y) {
            const double lat = ((double(y) + 0.5) / double(SH) - 0.5) * 3.14159265358979323846;
            for (uint32_t x = 0; x < SW; ++x) {
                const double lon = ((double(x) + 0.5) / double(SW) - 0.5) * 6.28318530717958647692;
                const double dx = std::cos(lat) * std::sin(lon);
                const double dy = std::sin(lat);
                const double dz = std::cos(lat) * std::cos(lon);
                const size_t i = (size_t(y) * SW + x) * 4u;
                eq[i + 0] = static_cast<uint8_t>(std::clamp(std::lround((dx * 0.5 + 0.5) * 255.0), 0l, 255l));
                eq[i + 1] = static_cast<uint8_t>(std::clamp(std::lround((dy * 0.5 + 0.5) * 255.0), 0l, 255l));
                eq[i + 2] = static_cast<uint8_t>(std::clamp(std::lround((dz * 0.5 + 0.5) * 255.0), 0l, 255l));
            }
        }
        int max_err = 0;
        for (const auto& [name, R] : equirect_cube_faces()) {
            std::vector<uint8_t> face;
            gpu_equirect_to_cube_face(ctx, eq.data(), SW, SH, R, E, face);
            // Check center pixel maps to row 2 of R (optical axis in pano frame).
            const size_t c_idx = (size_t(E / 2) * E + (E / 2)) * 4u;
            const double ed[3] = {R[6], R[7], R[8]};
            for (int c = 0; c < 3; ++c) {
                const int exp_v = int(std::lround((ed[c] * 0.5 + 0.5) * 255.0));
                max_err = std::max(max_err, std::abs(int(face[c_idx + c]) - exp_v));
            }
        }
        check(max_err <= 4, "Equirect cube cut center direction err too large: " + std::to_string(max_err));
    }

    // 6b. Fisheye tangent cut mask outside circle.
    {
        constexpr uint32_t SW = 320u, SH = 240u, E = 96u;
        std::vector<uint8_t> src(size_t(SW) * SH * 4u, 200u);
        std::vector<uint8_t> cut_rgba, cut_mask;
        const uint32_t valid = gpu_fisheye_to_tangent_view(
            ctx, src.data(), SW, SH, {1, 0, 0, 0, 1, 0, 0, 0, 1},
            E, E, 0.5 * E, 60.0, 60.0, 160.0, 120.0, 0.0, 0.0,
            160.0, 120.0, 45.0, cut_rgba, cut_mask);
        check(valid > 0u && valid < E * E, "Fisheye circular mask expected partial coverage, got " + std::to_string(valid));
        check(cut_mask[0] == 0u && cut_mask[(E / 2) * E + (E / 2)] == 255u, "Fisheye mask polarity mismatch");

        // Multi-frame circular fisheye dataset: verify detected circle is retained for frame 2+.
        const fs::path fe_in = tmp / "fe_multi_in";
        const fs::path fe_imgs = tmp / "fe_multi_imgs";
        const fs::path fe_masks = tmp / "fe_multi_masks";
        const fs::path fe_work = tmp / "fe_multi_work";
        fs::create_directories(fe_in);
        std::vector<uint8_t> circ(size_t(640) * 480 * 4u, 0u);
        for (uint32_t y = 0; y < 480u; ++y) {
            for (uint32_t x = 0; x < 640u; ++x) {
                const size_t idx = (size_t(y) * 640u + x) * 4u;
                circ[idx + 3] = 255u;
                if (std::hypot(float(x) - 320.0f, float(y) - 240.0f) <= 220.0f) {
                    circ[idx] = 200u; circ[idx + 1] = 190u; circ[idx + 2] = 180u;
                }
            }
        }
        write_rgba_file(fe_in / "img_0.png", circ, 640u, 480u, (__bridge CFStringRef)UTTypePNG.identifier);
        write_rgba_file(fe_in / "img_1.png", circ, 640u, 480u, (__bridge CFStringRef)UTTypePNG.identifier);
        WideLensPrepareOptions wopts{};
        wopts.kind = ProjectionKind::Fisheye;
        wopts.circle_r_norm = 0.0f;  // force auto-detect on frame 0
        const auto wres = prepare_wide_lens_dataset(
            ctx, fe_in.string(), fe_imgs.string(), fe_masks.string(), fe_work.string(), wopts);
        check(wres.ok && wres.source_frames == 2u, "Multi-frame fisheye prepare failed");
        check(fs::exists(fe_masks / "frame_0000_center.png") || fs::exists(fe_masks / "frame_0000_left.png"),
              "Frame 0 missing fisheye mask");
        bool frame1_has_mask = false;
        if (fs::is_directory(fe_masks)) {
            for (const auto& entry : fs::directory_iterator(fe_masks)) {
                if (entry.path().filename().string().find("frame_0001_") == 0) {
                    frame1_has_mask = true;
                    break;
                }
            }
        }
        check(frame1_has_mask, "Frame 1 lost cached circular fisheye mask!");
    }

    // 6c. Synthetic 4-frame equirectangular rig sparse model with frame 2's `up` face missing + pose noise.
    {
        const fs::path rig_dir = tmp / "rig_ba";
        const fs::path sp_dir = rig_dir / "sparse" / "0";
        fs::create_directories(sp_dir);
        constexpr uint32_t E = 640u;
        constexpr double F = 320.0, CX = 320.0, CY = 320.0;
        const auto faces = equirect_cube_faces();

        RigManifest manifest{};
        manifest.version = 1;
        manifest.kind = "equirectangular";
        manifest.fixed_intrinsics = true;

        struct GTFrame { std::array<double, 9> R_f; std::array<double, 3> C_f; };
        // Large world translation offset exercises rotational Jacobian -[R_f * X]_x vs t_f != 0.
        const std::vector<GTFrame> gt_frames = {
            {rot_y_t(0.00), {10.0, -5.0, 8.0}},
            {rot_y_t(0.10), {10.8, -5.0, 8.1}},
            {rot_y_t(-0.08), {11.6, -4.95, 7.95}},
            {rot_y_t(0.15), {12.4, -5.02, 8.1}},
        };

        // 24 3D points surrounding the rig trajectory.
        std::vector<std::array<double, 3>> gt_pts;
        std::mt19937 rng(77);
        std::uniform_real_distribution<double> udir(-1.0, 1.0);
        for (int i = 0; i < 24; ++i) {
            const double ang = double(i) * (6.2831853 / 24.0);
            const double rad = 4.0 + 0.5 * udir(rng);
            gt_pts.push_back({11.2 + rad * std::cos(ang), -5.0 + 0.4 * udir(rng), 8.0 + rad * std::sin(ang)});
        }

        // Write cameras.bin (single PINHOLE camera).
        write_colmap_cameras_bin(sp_dir / "cameras.bin", 1, 1, E, E, {F, F, CX, CY});

        // Build images.bin (omit frame 2 "up" face) & points3D.bin.
        struct ImgEntry { uint32_t id; double qw, qx, qy, qz, tx, ty, tz; uint32_t cid; std::string name; std::vector<std::tuple<double, double, uint64_t>> pts2d; };
        std::vector<ImgEntry> img_entries;
        std::vector<std::vector<std::pair<uint32_t, uint32_t>>> pt_tracks(gt_pts.size());
        std::normal_distribution<double> t_noise(0.0, 0.02);
        uint32_t img_id = 1u;
        std::string missing_name;
        std::array<double, 9> gt_missing_R{};
        std::array<double, 3> gt_missing_t{};

        for (size_t fi = 0; fi < gt_frames.size(); ++fi) {
            RigFrameEntry fr{};
            fr.frame_idx = static_cast<int>(fi);
            fr.source_name = "src_" + std::to_string(fi) + ".png";
            fr.lens_id = 0;
            const auto& gf = gt_frames[fi];
            const std::array<double, 3> t_f = {
                -(gf.R_f[0] * gf.C_f[0] + gf.R_f[1] * gf.C_f[1] + gf.R_f[2] * gf.C_f[2]),
                -(gf.R_f[3] * gf.C_f[0] + gf.R_f[4] * gf.C_f[1] + gf.R_f[5] * gf.C_f[2]),
                -(gf.R_f[6] * gf.C_f[0] + gf.R_f[7] * gf.C_f[1] + gf.R_f[8] * gf.C_f[2]),
            };
            for (const auto& [side, R_face] : faces) {
                const std::string name = "frame_" + std::to_string(fi) + "_" + side + ".jpg";
                RigViewEntry rv{};
                rv.name = name; rv.side = side; rv.width = E; rv.height = E;
                rv.fx = F; rv.fy = F; rv.cx = CX; rv.cy = CY; rv.R_face_from_frame = R_face;
                fr.views.push_back(rv);

                const auto R_i = mat3_mul_t(R_face, gf.R_f);
                const auto t_i = mat3_vec_t(R_face, t_f);
                if (fi == 2 && std::string(side) == "up") {
                    missing_name = name;
                    gt_missing_R = R_i;
                    gt_missing_t = t_i;
                    continue;
                }
                ImgEntry ie{};
                ie.id = img_id++;
                ie.cid = 1u;
                ie.name = name;
                mat3_to_quat_t(R_i, ie.qw, ie.qx, ie.qy, ie.qz);
                // Add slight pose noise to non-anchor frames.
                ie.tx = t_i[0] + (fi > 0 ? t_noise(rng) : 0.0);
                ie.ty = t_i[1] + (fi > 0 ? t_noise(rng) : 0.0);
                ie.tz = t_i[2] + (fi > 0 ? t_noise(rng) : 0.0);
                for (size_t pi = 0; pi < gt_pts.size(); ++pi) {
                    const auto pc = mat3_vec_t(R_i, {gt_pts[pi][0] - gf.C_f[0], gt_pts[pi][1] - gf.C_f[1], gt_pts[pi][2] - gf.C_f[2]});
                    if (pc[2] <= 0.5) continue;
                    const double u = F * (pc[0] / pc[2]) + CX;
                    const double v = F * (pc[1] / pc[2]) + CY;
                    if (u >= 5.0 && u <= E - 5.0 && v >= 5.0 && v <= E - 5.0) {
                        const uint32_t p2_idx = static_cast<uint32_t>(ie.pts2d.size());
                        ie.pts2d.emplace_back(u, v, uint64_t(pi + 1));
                        pt_tracks[pi].emplace_back(ie.id, p2_idx);
                    }
                }
                img_entries.push_back(std::move(ie));
            }
            manifest.frames.push_back(std::move(fr));
        }

        const fs::path rm_path = rig_dir / "rig_manifest.json";
        check(write_rig_manifest(rm_path.string(), manifest), "write_rig_manifest failed");

        {
            std::ofstream f(sp_dir / "images.bin", std::ios::binary);
            uint64_t n = img_entries.size();
            f.write(reinterpret_cast<const char*>(&n), 8);
            for (const auto& ie : img_entries) {
                f.write(reinterpret_cast<const char*>(&ie.id), 4);
                f.write(reinterpret_cast<const char*>(&ie.qw), 8);
                f.write(reinterpret_cast<const char*>(&ie.qx), 8);
                f.write(reinterpret_cast<const char*>(&ie.qy), 8);
                f.write(reinterpret_cast<const char*>(&ie.qz), 8);
                f.write(reinterpret_cast<const char*>(&ie.tx), 8);
                f.write(reinterpret_cast<const char*>(&ie.ty), 8);
                f.write(reinterpret_cast<const char*>(&ie.tz), 8);
                f.write(reinterpret_cast<const char*>(&ie.cid), 4);
                f.write(ie.name.c_str(), static_cast<std::streamsize>(ie.name.size() + 1));
                uint64_t np2 = ie.pts2d.size();
                f.write(reinterpret_cast<const char*>(&np2), 8);
                for (const auto& [x, y, pid] : ie.pts2d) {
                    f.write(reinterpret_cast<const char*>(&x), 8);
                    f.write(reinterpret_cast<const char*>(&y), 8);
                    f.write(reinterpret_cast<const char*>(&pid), 8);
                }
            }
        }
        {
            std::ofstream f(sp_dir / "points3D.bin", std::ios::binary);
            std::vector<size_t> keep;
            for (size_t i = 0; i < gt_pts.size(); ++i) if (pt_tracks[i].size() >= 2) keep.push_back(i);
            uint64_t n = keep.size();
            f.write(reinterpret_cast<const char*>(&n), 8);
            for (size_t i : keep) {
                uint64_t pid = i + 1;
                double err = 0.0;
                uint8_t rgb[3] = {128, 128, 128};
                uint64_t tl = pt_tracks[i].size();
                f.write(reinterpret_cast<const char*>(&pid), 8);
                f.write(reinterpret_cast<const char*>(gt_pts[i].data()), 24);
                f.write(reinterpret_cast<const char*>(rgb), 3);
                f.write(reinterpret_cast<const char*>(&err), 8);
                f.write(reinterpret_cast<const char*>(&tl), 8);
                for (const auto& [im_id, p2_i] : pt_tracks[i]) {
                    f.write(reinterpret_cast<const char*>(&im_id), 4);
                    f.write(reinterpret_cast<const char*>(&p2_i), 4);
                }
            }
        }

        SfmRefineOptions ropts{};
        ropts.refine_principal_point = false;
        ropts.pose_retry = false;
        ropts.rig_manifest_path = rm_path.string();
        ropts.max_ba_iters = 20;
        const auto rr = refine_colmap_sparse_model(sp_dir.string(), ropts);
        check(rr.ok, "Rigid-rig refine failed: " + rr.message);
        check(rr.rig_completed_views == 1u, "Expected rig_completed_views==1, got " + std::to_string(rr.rig_completed_views));
        check(rr.mean_reproj_after <= rr.mean_reproj_before + 1.0e-3 && rr.mean_reproj_after < 1.0,
              "Rigid-rig BA reproj error bad: before=" + std::to_string(rr.mean_reproj_before) +
              " after=" + std::to_string(rr.mean_reproj_after));

        // Read images.bin back and verify synthesized `up` face pose accuracy.
        std::ifstream f(sp_dir / "images.bin", std::ios::binary);
        uint64_t n = 0;
        f.read(reinterpret_cast<char*>(&n), 8);
        check(n == 24u, "Expected 24 total images after completion, got " + std::to_string(n));
        bool found_missing = false;
        for (uint64_t i = 0; i < n; ++i) {
            uint32_t iid = 0, cid = 0;
            double qw, qx, qy, qz, tx, ty, tz;
            f.read(reinterpret_cast<char*>(&iid), 4);
            f.read(reinterpret_cast<char*>(&qw), 8);
            f.read(reinterpret_cast<char*>(&qx), 8);
            f.read(reinterpret_cast<char*>(&qy), 8);
            f.read(reinterpret_cast<char*>(&qz), 8);
            f.read(reinterpret_cast<char*>(&tx), 8);
            f.read(reinterpret_cast<char*>(&ty), 8);
            f.read(reinterpret_cast<char*>(&tz), 8);
            f.read(reinterpret_cast<char*>(&cid), 4);
            std::string nm;
            char ch;
            while (f.get(ch) && ch != '\0') nm.push_back(ch);
            uint64_t np2 = 0;
            f.read(reinterpret_cast<char*>(&np2), 8);
            f.seekg(static_cast<std::streamoff>(np2 * 24u), std::ios::cur);
            if (nm == missing_name) {
                found_missing = true;
                const auto got_R = quat_to_mat3_t(qw, qx, qy, qz);
                double tr = 0.0;
                for (int r = 0; r < 3; ++r)
                    for (int c = 0; c < 3; ++c) tr += got_R[3 * r + c] * gt_missing_R[3 * r + c];
                const double ang_err = std::acos(std::clamp(0.5 * (tr - 1.0), -1.0, 1.0));
                const double t_err = std::sqrt(
                    std::pow(tx - gt_missing_t[0], 2) +
                    std::pow(ty - gt_missing_t[1], 2) +
                    std::pow(tz - gt_missing_t[2], 2));
                check(ang_err < 1.0e-2, "Missing up face rotation err too large: " + std::to_string(ang_err));
                check(t_err < 5.0e-2, "Missing up face trans err too large: " + std::to_string(t_err));
                std::printf("  Rig completion: ang_err=%.5f rad, t_err=%.5f, reproj %.4f->%.4f px\n",
                            ang_err, t_err, rr.mean_reproj_before, rr.mean_reproj_after);
            }
        }
        check(found_missing, "Synthesized missing up face not found in images.bin");
    }
    std::printf("  OK\n");
}

void test_rig_holdout(MetalContext& ctx, const fs::path& tmp) {
    const auto root = tmp / "holdout";
    const auto model = root / "colmap";
    const auto sparse = model / "sparse" / "0";
    fs::create_directories(sparse);
    fs::create_directories(root / "images");
    std::ofstream(sparse / "cameras.txt") << "1 PINHOLE 16 16 12 12 7.5 7.5\n";
    std::ofstream(sparse / "points3D.txt") << "1 0 0 3 128 128 128 0.1\n";
    const std::vector<uint8_t> pixels(16 * 16 * 4, 255);
    {
        std::ofstream images(sparse / "images.txt");
        for (int i = 12; i >= 1; --i) {
            const auto name = std::string(1, char('a' + i - 1)) + ".png";
            images << i << " 1 0 0 0 " << i << " 0 0 1 " << name << "\n\n";
            write_rgba_file(root / "images" / name, pixels, 16, 16, (__bridge CFStringRef)UTTypePNG.identifier);
        }
    }

    auto verify = [&](bool eval, const std::string& train, const std::string& test) {
        SceneLoadOptions opts;
        opts.eval_split = eval;
        auto scene = load_scene(ctx, root.string(), opts);
        std::string got_train, got_test;
        for (const auto& view : scene.train_views) got_train += view.stem;
        for (const auto& view : scene.test_views) got_test += view.stem;
        check(got_train == train && got_test == test, "Unexpected train/test split " + got_train + "/" + got_test);
    };
    verify(true, "bcdefghjkl", "ai");
    // Interleaved faces, a missing projection and gaps in the solve must not
    // affect the cadence. The ninth registered photo starts at k, not i.
    std::ofstream(model / "rig_manifest.json") << R"({"kind":"fisheye","frames":[
        {"frame_idx":8,"views":[{"name":"b.png"},{"name":"f.png"}]},
        {"frame_idx":11,"views":[{"name":"a.png"},{"name":"c.png"},{"name":"missing.png"}]},
        {"frame_idx":30,"views":[{"name":"k.png"},{"name":"l.png"}]}
    ]})";
    verify(true, "bdefghij", "ackl");
    verify(false, "abcdefghijkl", "");
    fs::rename(model / "sparse", root / "sparse");
    fs::rename(model / "rig_manifest.json", root / "rig_manifest.json");
    verify(true, "bdefghij", "ackl");
}

}  // namespace

int main() {
    @autoreleasepool {
        const fs::path tmp = fs::temp_directory_path() / "plinth_wave26_test";
        std::error_code ec;
        fs::remove_all(tmp, ec);
        fs::create_directories(tmp);

        MetalContext ctx;
        std::printf("=== Wave 26 Verification Suite (%s) ===\n", ctx.device_name().c_str());

        test_sh_trimmed_ply(ctx, tmp);
        test_linear_light_decode(ctx, tmp);
        test_projection_detection(tmp);
        test_ppisp_gradients(ctx);
        test_ppisp_train_and_bake(ctx, tmp);
        test_wide_lens_and_rig_ba(ctx, tmp);
        test_rig_holdout(ctx, tmp);

        fs::remove_all(tmp, ec);
        if (g_fail == 0) {
            std::printf("=== ALL WAVE 26 TESTS PASSED ===\n");
            return 0;
        }
        std::fprintf(stderr, "=== WAVE 26 FAILED (%d failure(s)) ===\n", g_fail);
        return 1;
    }
}
