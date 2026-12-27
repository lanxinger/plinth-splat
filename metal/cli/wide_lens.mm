#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "metal/cli/wide_lens.h"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace igs_metal {
namespace {

constexpr double kPi = 3.14159265358979323846;

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool is_img_file(const fs::path& p) {
    const std::string ext = to_lower(p.extension().string());
    return ext == ".jpg" || ext == ".jpeg" || ext == ".png" || ext == ".webp" ||
           ext == ".tif" || ext == ".tiff" || ext == ".heic" || ext == ".heif" || ext == ".exr";
}

bool load_rgba_srgb(const std::string& path, uint32_t& out_w, uint32_t& out_h, std::vector<uint8_t>& out_rgba) {
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) return false;
        NSDictionary* opts = @{
            (__bridge NSString*)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
            (__bridge NSString*)kCGImageSourceCreateThumbnailWithTransform: @YES,
            (__bridge NSString*)kCGImageSourceThumbnailMaxPixelSize: @8192,
        };
        CGImageRef img = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)opts);
        if (!img) img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
        CFRelease(src);
        if (!img) return false;

        out_w = static_cast<uint32_t>(CGImageGetWidth(img));
        out_h = static_cast<uint32_t>(CGImageGetHeight(img));
        if (out_w == 0u || out_h == 0u) {
            CGImageRelease(img);
            return false;
        }
        out_rgba.assign(size_t(out_w) * size_t(out_h) * 4u, 0u);
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(
            out_rgba.data(), out_w, out_h, 8, size_t(out_w) * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big) |
            static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
        CGColorSpaceRelease(cs);
        if (!ctx) {
            CGImageRelease(img);
            return false;
        }
        CGContextDrawImage(ctx, CGRectMake(0, 0, out_w, out_h), img);
        CGContextRelease(ctx);
        CGImageRelease(img);
        return true;
    }
}

bool save_rgba_jpeg(const std::string& path, const uint8_t* rgba, uint32_t w, uint32_t h, float quality = 0.94f) {
    @autoreleasepool {
        fs::create_directories(fs::path(path).parent_path());
        CGColorSpaceRef cs = CGColorSpaceCreateWithName(kCGColorSpaceSRGB);
        if (!cs) cs = CGColorSpaceCreateDeviceRGB();
        CGContextRef ctx = CGBitmapContextCreate(
            const_cast<uint8_t*>(rgba), w, h, 8, size_t(w) * 4u, cs,
            static_cast<CGBitmapInfo>(kCGBitmapByteOrder32Big) |
            static_cast<CGBitmapInfo>(kCGImageAlphaNoneSkipLast));
        CGColorSpaceRelease(cs);
        if (!ctx) return false;
        CGImageRef img = CGBitmapContextCreateImage(ctx);
        CGContextRelease(ctx);
        if (!img) return false;
        CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            url, (__bridge CFStringRef)UTTypeJPEG.identifier, 1, nullptr);
        if (!dst) {
            CGImageRelease(img);
            return false;
        }
        NSDictionary* props = @{(__bridge NSString*)kCGImageDestinationLossyCompressionQuality: @(quality)};
        CGImageDestinationAddImage(dst, img, (__bridge CFDictionaryRef)props);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        return ok;
    }
}

bool save_gray_png(const std::string& path, const uint8_t* gray, uint32_t w, uint32_t h) {
    @autoreleasepool {
        fs::create_directories(fs::path(path).parent_path());
        CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
        CGContextRef ctx = CGBitmapContextCreate(
            const_cast<uint8_t*>(gray), w, h, 8, w, cs, static_cast<CGBitmapInfo>(kCGImageAlphaNone));
        CGColorSpaceRelease(cs);
        if (!ctx) return false;
        CGImageRef img = CGBitmapContextCreateImage(ctx);
        CGContextRelease(ctx);
        if (!img) return false;
        CFURLRef url = (__bridge CFURLRef)[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
            url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
        if (!dst) {
            CGImageRelease(img);
            return false;
        }
        CGImageDestinationAddImage(dst, img, nullptr);
        const bool ok = CGImageDestinationFinalize(dst);
        CFRelease(dst);
        CGImageRelease(img);
        return ok;
    }
}

std::array<float, 9> transpose_to_f32(const std::array<double, 9>& m) {
    return {
        float(m[0]), float(m[3]), float(m[6]),
        float(m[1]), float(m[4]), float(m[7]),
        float(m[2]), float(m[5]), float(m[8]),
    };
}

std::array<double, 9> tilt_rotation_x(double rad) {
    const double c = std::cos(rad), s = std::sin(rad);
    return {1, 0, 0,  0, c, s,  0, -s, c};
}

std::array<double, 9> tilt_rotation_y(double rad) {
    const double c = std::cos(rad), s = std::sin(rad);
    return {c, 0, -s,  0, 1, 0,  s, 0, c};
}

}  // namespace

std::array<std::pair<const char*, std::array<double, 9>>, 6> equirect_cube_faces() {
    // OpenCV camera frame: +X right, +Y down, +Z forward. Matches Gossamer Panorama.Side.turn.
    return {{
        {"front", { 1, 0,  0,   0, 1,  0,   0,  0,  1}},
        {"right", { 0, 0, -1,   0, 1,  0,   1,  0,  0}},
        {"back",  {-1, 0,  0,   0, 1,  0,   0,  0, -1}},
        {"left",  { 0, 0,  1,   0, 1,  0,  -1,  0,  0}},
        {"up",    { 1, 0,  0,   0, 0,  1,   0, -1,  0}},
        {"down",  { 1, 0,  0,   0, 0, -1,   0,  1,  0}},
    }};
}

void gpu_equirect_to_cube_face(
    MetalContext& ctx,
    const uint8_t* src_rgba, uint32_t src_w, uint32_t src_h,
    const std::array<double, 9>& R_face_from_frame,
    uint32_t face_edge,
    std::vector<uint8_t>& out_rgba) {
    void* dev = ctx.mtl_device();
    MetalBuffer src_buf, dst_buf;
    src_buf.upload(dev, src_rgba, size_t(src_w) * size_t(src_h) * 4u);
    dst_buf.resize(dev, size_t(face_edge) * size_t(face_edge) * 4u);

    EquirectCutUniforms u{};
    u.src_w = src_w;
    u.src_h = src_h;
    u.dst_w = face_edge;
    u.dst_h = face_edge;
    u.focal = 0.5f * float(face_edge);
    u.cx = 0.5f * float(face_edge);
    u.cy = 0.5f * float(face_edge);
    const auto rt = transpose_to_f32(R_face_from_frame);
    std::copy(rt.begin(), rt.end(), u.turn_t);

    void* cb = ctx.begin_command_buffer();
    void* enc = ctx.begin_compute_encoder(cb);
    ctx.encode_compute(enc, "image_prep_equirect_to_cube",
                       {src_buf.binding(), dst_buf.binding()},
                       {{&u, sizeof(u)}},
                       face_edge, face_edge, 1u, 16u, 16u, 1u, false);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);

    out_rgba.resize(size_t(face_edge) * size_t(face_edge) * 4u);
    std::memcpy(out_rgba.data(), dst_buf.data(), out_rgba.size());
}

uint32_t gpu_fisheye_to_tangent_view(
    MetalContext& ctx,
    const uint8_t* src_rgba, uint32_t src_w, uint32_t src_h,
    const std::array<double, 9>& R_face_from_frame,
    uint32_t dst_w, uint32_t dst_h, double dst_focal,
    double lens_fx, double lens_fy, double lens_cx, double lens_cy,
    double k1, double k2,
    double circle_cx, double circle_cy, double circle_r,
    std::vector<uint8_t>& out_rgba,
    std::vector<uint8_t>& out_mask) {
    void* dev = ctx.mtl_device();
    MetalBuffer src_buf, dst_buf, mask_buf, cnt_buf;
    src_buf.upload(dev, src_rgba, size_t(src_w) * size_t(src_h) * 4u);
    dst_buf.resize(dev, size_t(dst_w) * size_t(dst_h) * 4u);
    mask_buf.resize(dev, size_t(dst_w) * size_t(dst_h));
    uint32_t zero = 0u;
    cnt_buf.upload(dev, &zero, sizeof(zero));

    FisheyeCutUniforms u{};
    u.src_w = src_w;
    u.src_h = src_h;
    u.dst_w = dst_w;
    u.dst_h = dst_h;
    u.focal = float(dst_focal);
    u.cx = 0.5f * float(dst_w);
    u.cy = 0.5f * float(dst_h);
    u.lens_fx = float(lens_fx);
    u.lens_fy = float(lens_fy);
    u.lens_cx = float(lens_cx);
    u.lens_cy = float(lens_cy);
    u.k1 = float(k1);
    u.k2 = float(k2);
    u.circle_cx = float(circle_cx);
    u.circle_cy = float(circle_cy);
    u.circle_r = float(circle_r);
    const auto rt = transpose_to_f32(R_face_from_frame);
    std::copy(rt.begin(), rt.end(), u.turn_t);

    void* cb = ctx.begin_command_buffer();
    void* enc = ctx.begin_compute_encoder(cb);
    ctx.encode_compute(enc, "image_prep_fisheye_to_tangent",
                       {src_buf.binding(), dst_buf.binding(), mask_buf.binding(), cnt_buf.binding()},
                       {{&u, sizeof(u)}},
                       dst_w, dst_h, 1u, 16u, 16u, 1u, false);
    MetalContext::end_compute_encoder(enc);
    MetalContext::commit_and_wait(cb);

    out_rgba.resize(size_t(dst_w) * size_t(dst_h) * 4u);
    out_mask.resize(size_t(dst_w) * size_t(dst_h));
    std::memcpy(out_rgba.data(), dst_buf.data(), out_rgba.size());
    std::memcpy(out_mask.data(), mask_buf.data(), out_mask.size());
    return *cnt_buf.data_as<uint32_t>();
}

bool write_rig_manifest(const std::string& path, const RigManifest& manifest) {
    @autoreleasepool {
        NSMutableArray* framesArr = [NSMutableArray arrayWithCapacity:manifest.frames.size()];
        for (const auto& fr : manifest.frames) {
            NSMutableArray* viewsArr = [NSMutableArray arrayWithCapacity:fr.views.size()];
            for (const auto& v : fr.views) {
                NSMutableArray* rotArr = [NSMutableArray arrayWithCapacity:9];
                for (double rv : v.R_face_from_frame) [rotArr addObject:@(rv)];
                NSMutableDictionary* vd = [@{
                    @"name": [NSString stringWithUTF8String:v.name.c_str()],
                    @"side": [NSString stringWithUTF8String:v.side.c_str()],
                    @"width": @(v.width),
                    @"height": @(v.height),
                    @"fx": @(v.fx),
                    @"fy": @(v.fy),
                    @"cx": @(v.cx),
                    @"cy": @(v.cy),
                    @"R_face_from_frame": rotArr,
                } mutableCopy];
                if (v.fisheye_part.is_fisheye) {
                    NSMutableArray* turnArr = [NSMutableArray arrayWithCapacity:9];
                    for (float tv : v.fisheye_part.turn) [turnArr addObject:@(tv)];
                    vd[@"fisheye_part"] = @{
                        @"turn": turnArr,
                        @"focal": @[@(v.fisheye_part.focal[0]), @(v.fisheye_part.focal[1])],
                        @"center": @[@(v.fisheye_part.center[0]), @(v.fisheye_part.center[1])],
                        @"cut_size": @[@(v.fisheye_part.cut_size[0]), @(v.fisheye_part.cut_size[1])],
                        @"lens_focal": @[@(v.fisheye_part.lens_focal[0]), @(v.fisheye_part.lens_focal[1])],
                        @"lens_center": @[@(v.fisheye_part.lens_center[0]), @(v.fisheye_part.lens_center[1])],
                        @"distortion": @[@(v.fisheye_part.distortion[0]), @(v.fisheye_part.distortion[1])],
                        @"lens_size": @[@(v.fisheye_part.lens_size[0]), @(v.fisheye_part.lens_size[1])],
                    };
                }
                [viewsArr addObject:vd];
            }
            [framesArr addObject:@{
                @"frame_idx": @(fr.frame_idx),
                @"source_name": [NSString stringWithUTF8String:fr.source_name.c_str()],
                @"lens_id": @(fr.lens_id),
                @"views": viewsArr,
            }];
        }
        NSDictionary* root = @{
            @"version": @(manifest.version),
            @"kind": [NSString stringWithUTF8String:manifest.kind.c_str()],
            @"fixed_intrinsics": @(manifest.fixed_intrinsics),
            @"frames": framesArr,
        };
        NSError* err = nil;
        NSData* data = [NSJSONSerialization dataWithJSONObject:root options:NSJSONWritingPrettyPrinted error:&err];
        if (!data || err) return false;
        fs::create_directories(fs::path(path).parent_path());
        NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
        return [data writeToFile:nsPath atomically:YES];
    }
}

bool load_rig_manifest(const std::string& path, RigManifest& out_manifest) {
    out_manifest = RigManifest{};
    @autoreleasepool {
        NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
        NSData* data = [NSData dataWithContentsOfFile:nsPath];
        if (!data) return false;
        NSDictionary* root = [NSJSONSerialization JSONObjectWithData:data options:0 error:nil];
        if (![root isKindOfClass:[NSDictionary class]]) return false;
        out_manifest.version = [root[@"version"] intValue];
        NSString* kindStr = root[@"kind"];
        if ([kindStr isKindOfClass:[NSString class]] && kindStr.UTF8String) out_manifest.kind = kindStr.UTF8String;
        out_manifest.fixed_intrinsics = root[@"fixed_intrinsics"] ? [root[@"fixed_intrinsics"] boolValue] : true;
        NSArray* framesArr = root[@"frames"];
        if (![framesArr isKindOfClass:[NSArray class]]) return false;
        for (NSDictionary* fd in framesArr) {
            if (![fd isKindOfClass:[NSDictionary class]]) continue;
            RigFrameEntry fr{};
            fr.frame_idx = [fd[@"frame_idx"] intValue];
            if ([fd[@"source_name"] isKindOfClass:[NSString class]]) {
                fr.source_name = [fd[@"source_name"] UTF8String];
            }
            fr.lens_id = [fd[@"lens_id"] intValue];
            NSArray* viewsArr = fd[@"views"];
            if ([viewsArr isKindOfClass:[NSArray class]]) {
                for (NSDictionary* vd in viewsArr) {
                    if (![vd isKindOfClass:[NSDictionary class]]) continue;
                    RigViewEntry v{};
                    if ([vd[@"name"] isKindOfClass:[NSString class]]) v.name = [vd[@"name"] UTF8String];
                    if ([vd[@"side"] isKindOfClass:[NSString class]]) v.side = [vd[@"side"] UTF8String];
                    v.width = [vd[@"width"] unsignedIntValue];
                    v.height = [vd[@"height"] unsignedIntValue];
                    v.fx = [vd[@"fx"] doubleValue];
                    v.fy = [vd[@"fy"] doubleValue];
                    v.cx = [vd[@"cx"] doubleValue];
                    v.cy = [vd[@"cy"] doubleValue];
                    NSArray* rotArr = vd[@"R_face_from_frame"];
                    if ([rotArr isKindOfClass:[NSArray class]] && rotArr.count == 9) {
                        for (int k = 0; k < 9; ++k) v.R_face_from_frame[k] = [rotArr[k] doubleValue];
                    }
                    NSDictionary* fp = vd[@"fisheye_part"];
                    if ([fp isKindOfClass:[NSDictionary class]]) {
                        v.fisheye_part.is_fisheye = 1u;
                        NSArray* ta = fp[@"turn"];
                        if ([ta isKindOfClass:[NSArray class]] && ta.count == 9) {
                            for (int k = 0; k < 9; ++k) v.fisheye_part.turn[k] = [ta[k] floatValue];
                        }
                        auto read2 = [&](NSString* key, std::array<float, 2>& dst) {
                            NSArray* a = fp[key];
                            if ([a isKindOfClass:[NSArray class]] && a.count == 2) {
                                dst[0] = [a[0] floatValue];
                                dst[1] = [a[1] floatValue];
                            }
                        };
                        read2(@"focal", v.fisheye_part.focal);
                        read2(@"center", v.fisheye_part.center);
                        if ([fp[@"cut_size"] isKindOfClass:[NSArray class]]) {
                            read2(@"cut_size", v.fisheye_part.cut_size);
                        } else {
                            v.fisheye_part.cut_size = {float(v.width), float(v.height)};
                        }
                        read2(@"lens_focal", v.fisheye_part.lens_focal);
                        read2(@"lens_center", v.fisheye_part.lens_center);
                        read2(@"distortion", v.fisheye_part.distortion);
                        read2(@"lens_size", v.fisheye_part.lens_size);
                    }
                    fr.views.push_back(std::move(v));
                }
            }
            out_manifest.frames.push_back(std::move(fr));
        }
        return !out_manifest.frames.empty();
    }
}

WideLensPrepareResult prepare_wide_lens_dataset(
    MetalContext& ctx,
    const std::string& src_images_dir,
    const std::string& out_images_dir,
    const std::string& out_masks_dir,
    const std::string& work_dir,
    const WideLensPrepareOptions& opts) {
    WideLensPrepareResult res{};
    if (!fs::is_directory(src_images_dir)) {
        res.message = "Source images directory not found: " + src_images_dir;
        return res;
    }

    std::vector<fs::path> src_files;
    for (const auto& entry : fs::directory_iterator(src_images_dir)) {
        if (!entry.is_regular_file()) continue;
        const std::string fn = entry.path().filename().string();
        if (!fn.empty() && fn[0] == '.') continue;
        if (is_img_file(entry.path())) src_files.push_back(entry.path());
    }
    std::sort(src_files.begin(), src_files.end());
    if (src_files.empty()) {
        res.message = "No supported images found in " + src_images_dir;
        return res;
    }

    fs::create_directories(out_images_dir);
    if (opts.kind == ProjectionKind::Fisheye) fs::create_directories(out_masks_dir);
    fs::create_directories(work_dir);

    RigManifest manifest{};
    manifest.version = 1;
    manifest.kind = (opts.kind == ProjectionKind::Equirectangular) ? "equirectangular" : "fisheye";
    manifest.fixed_intrinsics = (opts.kind == ProjectionKind::Equirectangular);

    const auto cube_faces = equirect_cube_faces();
    const double tilt_rad = 50.0 * kPi / 180.0;
    const std::array<std::pair<const char*, std::array<double, 9>>, 5> fisheye_views = {{
        {"center", {1, 0, 0, 0, 1, 0, 0, 0, 1}},
        {"right",  tilt_rotation_y(-tilt_rad)},
        {"left",   tilt_rotation_y( tilt_rad)},
        {"up",     tilt_rotation_x( tilt_rad)},
        {"down",   tilt_rotation_x(-tilt_rad)},
    }};

    // Cache detected circular-fisheye parameters outside the frame loop so all frames share consistent geometry.
    float cached_cx_norm = opts.circle_cx_norm;
    float cached_cy_norm = opts.circle_cy_norm;
    float cached_r_norm = opts.circle_r_norm;
    bool circle_probed = (opts.circle_r_norm > 0.0f);

    for (size_t fi = 0; fi < src_files.size(); ++fi) {
        uint32_t sw = 0, sh = 0;
        std::vector<uint8_t> rgba;
        if (!load_rgba_srgb(src_files[fi].string(), sw, sh, rgba)) continue;

        RigFrameEntry fr{};
        fr.frame_idx = static_cast<int>(fi);
        fr.source_name = src_files[fi].filename().string();
        fr.lens_id = 0;

        std::ostringstream prefix_ss;
        prefix_ss << "frame_" << std::setw(4) << std::setfill('0') << fi;
        const std::string prefix = prefix_ss.str();

        if (opts.kind == ProjectionKind::Equirectangular) {
            uint32_t edge = std::max(64u, static_cast<uint32_t>(std::llround(double(sw) / kPi / 2.0)) * 2u);
            if (opts.max_face_edge > 0u) edge = std::min(edge, opts.max_face_edge);
            if (edge % 2u != 0u) ++edge;
            std::vector<uint8_t> face_rgba;
            for (const auto& [side_name, R_face] : cube_faces) {
                gpu_equirect_to_cube_face(ctx, rgba.data(), sw, sh, R_face, edge, face_rgba);
                const std::string out_name = prefix + "_" + side_name + ".jpg";
                if (!save_rgba_jpeg((fs::path(out_images_dir) / out_name).string(), face_rgba.data(), edge, edge)) {
                    res.message = "Failed writing cube face: " + out_name;
                    return res;
                }
                RigViewEntry v{};
                v.name = out_name;
                v.side = side_name;
                v.width = edge;
                v.height = edge;
                v.fx = 0.5 * double(edge);
                v.fy = 0.5 * double(edge);
                v.cx = 0.5 * double(edge);
                v.cy = 0.5 * double(edge);
                v.R_face_from_frame = R_face;
                fr.views.push_back(std::move(v));
                ++res.output_views;
            }
        } else {
            // Fisheye: compute initial equidistant lens model (circular if detected, else full-frame diagonal).
            double circle_cx = 0.0, circle_cy = 0.0, circle_r = -1.0;
            double lens_f = 0.0, lens_cx = 0.5 * double(sw), lens_cy = 0.5 * double(sh);
            if (!circle_probed) {
                const auto pp = probe_photo_projection(src_files[fi].string(), true);
                if (pp.is_circular_fisheye) {
                    cached_cx_norm = pp.circle_cx;
                    cached_cy_norm = pp.circle_cy;
                    cached_r_norm = pp.circle_radius;
                }
                circle_probed = true;
            }
            const float cx_norm = cached_cx_norm;
            const float cy_norm = cached_cy_norm;
            const float r_norm = cached_r_norm;
            if (r_norm > 0.0f) {
                circle_cx = double(cx_norm) * double(sw);
                circle_cy = double(cy_norm) * double(sw);
                circle_r = double(r_norm) * double(sw) * 0.985;
                lens_f = circle_r / 1.66;
                lens_cx = circle_cx;
                lens_cy = circle_cy;
            } else {
                const double diag = std::hypot(double(sw), double(sh));
                const double f35 = opts.focal35_override;
                const double half_angle = (f35 > 0.0) ? std::clamp(21.635 / f35, 0.9, 1.75) : 1.35;
                lens_f = (0.5 * diag) / half_angle;
            }
            uint32_t edge = std::max(64u, std::min(opts.max_face_edge, std::max(sw, sh) / 2u));
            if (edge % 2u != 0u) ++edge;
            const double cut_f = 0.5 * double(edge);

            std::vector<uint8_t> cut_rgba, cut_mask;
            for (const auto& [side_name, R_face] : fisheye_views) {
                const uint32_t valid = gpu_fisheye_to_tangent_view(
                    ctx, rgba.data(), sw, sh, R_face, edge, edge, cut_f,
                    lens_f, lens_f, lens_cx, lens_cy, 0.0, 0.0,
                    circle_cx, circle_cy, circle_r, cut_rgba, cut_mask);
                const float cov = float(valid) / float(std::max(1u, edge * edge));
                if (std::string(side_name) != "center" && cov < opts.min_fisheye_coverage) continue;

                const std::string out_name = prefix + "_" + side_name + ".jpg";
                if (!save_rgba_jpeg((fs::path(out_images_dir) / out_name).string(), cut_rgba.data(), edge, edge)) {
                    res.message = "Failed writing fisheye tangent view: " + out_name;
                    return res;
                }
                if (valid < edge * edge) {
                    const std::string m_name = prefix + "_" + side_name + ".png";
                    save_gray_png((fs::path(out_masks_dir) / m_name).string(), cut_mask.data(), edge, edge);
                    ++res.output_masks;
                }
                RigViewEntry v{};
                v.name = out_name;
                v.side = side_name;
                v.width = edge;
                v.height = edge;
                v.fx = cut_f;
                v.fy = cut_f;
                v.cx = 0.5 * double(edge);
                v.cy = 0.5 * double(edge);
                v.R_face_from_frame = R_face;
                v.fisheye_part.is_fisheye = 1u;
                v.fisheye_part.turn = transpose_to_f32(R_face);
                v.fisheye_part.focal = {float(cut_f), float(cut_f)};
                v.fisheye_part.center = {0.5f * float(edge), 0.5f * float(edge)};
                v.fisheye_part.cut_size = {float(edge), float(edge)};
                v.fisheye_part.lens_focal = {float(lens_f), float(lens_f)};
                v.fisheye_part.lens_center = {float(lens_cx), float(lens_cy)};
                v.fisheye_part.distortion = {0.0f, 0.0f};
                v.fisheye_part.lens_size = {float(sw), float(sh)};
                fr.views.push_back(std::move(v));
                ++res.output_views;
            }
        }
        if (!fr.views.empty()) manifest.frames.push_back(std::move(fr));
    }

    if (manifest.frames.empty()) {
        res.message = "No valid wide-lens frames were decomposed.";
        return res;
    }
    res.source_frames = manifest.frames.size();
    res.rig_manifest_path = (fs::path(work_dir) / "rig_manifest.json").string();
    if (!write_rig_manifest(res.rig_manifest_path, manifest)) {
        res.message = "Failed to write rig_manifest.json";
        return res;
    }

    // Write smart pair list: pair views across nearby frames with dot(z_a, z_b) > 0.15
    // plus adjacent faces within neighboring frames for strong rigid-rig overlap.
    res.pairs_file_path = (fs::path(work_dir) / "rig_pairs.txt").string();
    std::ofstream pf(res.pairs_file_path);
    if (pf) {
        const size_t F = manifest.frames.size();
        const size_t window = opts.ordered_frames ? std::min<size_t>(F, 5u) : F;
        for (size_t i = 0; i < F; ++i) {
            for (size_t j = i + 1; j < std::min(F, i + window); ++j) {
                for (const auto& va : manifest.frames[i].views) {
                    const auto& Ra = va.R_face_from_frame;
                    // Optical axis of face in parent frame is row 2 of R_face_from_frame.
                    const double ax = Ra[6], ay = Ra[7], az = Ra[8];
                    for (const auto& vb : manifest.frames[j].views) {
                        const auto& Rb = vb.R_face_from_frame;
                        const double dot = ax * Rb[6] + ay * Rb[7] + az * Rb[8];
                        if (dot > -0.1) {
                            pf << va.name << " " << vb.name << "\n";
                        }
                    }
                }
            }
            // Intra-frame adjacent faces (dot == 0, i.e. 90 deg overlap).
            const auto& fv = manifest.frames[i].views;
            for (size_t a = 0; a < fv.size(); ++a) {
                const auto& Ra = fv[a].R_face_from_frame;
                for (size_t b = a + 1; b < fv.size(); ++b) {
                    const auto& Rb = fv[b].R_face_from_frame;
                    const double dot = Ra[6] * Rb[6] + Ra[7] * Rb[7] + Ra[8] * Rb[8];
                    if (dot > -0.1) {
                        pf << fv[a].name << " " << fv[b].name << "\n";
                    }
                }
            }
        }
    }

    res.ok = true;
    res.message = "Decomposed " + std::to_string(res.source_frames) + " frames into " +
                  std::to_string(res.output_views) + " rectilinear views";
    return res;
}

}  // namespace igs_metal
