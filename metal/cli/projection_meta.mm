#import <AVFoundation/AVFoundation.h>
#import <CoreGraphics/CoreGraphics.h>
#import <CoreMedia/CoreMedia.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>

#include "metal/cli/projection_meta.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace igs_metal {
namespace {

std::string to_lower(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

bool names_fisheye_lens(const std::string& name) {
    // Manufacturers spell the same projection as "Fish Eye", "Fish-Eye"
    // and "Fisheye". A short focal length alone is ambiguous on phones.
    std::string key;
    for (unsigned char c : name) {
        if (std::isalnum(c)) key += static_cast<char>(std::tolower(c));
    }
    return key.find("fisheye") != std::string::npos;
}

bool is_video_ext_pm(const std::string& ext) {
    return ext == ".mov" || ext == ".mp4" || ext == ".m4v" || ext == ".mkv" || ext == ".avi";
}

bool render_gray(CGImageRef img, uint32_t w, uint32_t h, std::vector<float>& out_gray) {
    if (!img || w == 0u || h == 0u) return false;
    std::vector<uint8_t> bytes(size_t(w) * size_t(h), 0u);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceGray();
    CGContextRef ctx = CGBitmapContextCreate(
        bytes.data(), w, h, 8, w, cs, static_cast<CGBitmapInfo>(kCGImageAlphaNone));
    CGColorSpaceRelease(cs);
    if (!ctx) return false;
    CGContextSetInterpolationQuality(ctx, kCGInterpolationLow);
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx);
    out_gray.resize(bytes.size());
    for (size_t i = 0; i < bytes.size(); ++i) out_gray[i] = static_cast<float>(bytes[i]);
    return true;
}

bool detect_equirect_heuristic(CGImageRef img, uint32_t orig_w, uint32_t orig_h) {
    if (orig_w < 1000u || orig_h < 500u) return false;
    if (std::abs(static_cast<int64_t>(orig_w) - 2 * static_cast<int64_t>(orig_h)) > 2) return false;
    constexpr uint32_t w = 256u, h = 128u;
    std::vector<float> gray;
    if (!render_gray(img, w, h, gray)) return false;

    auto at = [&](uint32_t x, uint32_t y) { return gray[size_t(y) * w + size_t(x)]; };
    auto col_diff = [&](uint32_t a, uint32_t b) {
        double sum = 0.0;
        for (uint32_t y = 0; y < h; ++y) sum += std::abs(at(a, y) - at(b, y));
        return static_cast<float>(sum / double(h));
    };

    std::vector<float> steps;
    steps.reserve(w - 1u);
    for (uint32_t x = 0; x + 1u < w; ++x) steps.push_back(col_diff(x, x + 1u));
    std::sort(steps.begin(), steps.end());
    const float p90 = steps[(steps.size() * 9u) / 10u];
    const float seam = col_diff(0u, w - 1u);

    auto row_std = [&](uint32_t y) {
        double mean = 0.0;
        for (uint32_t x = 0; x < w; ++x) mean += at(x, y);
        mean /= double(w);
        double var = 0.0;
        for (uint32_t x = 0; x < w; ++x) {
            const double d = double(at(x, y)) - mean;
            var += d * d;
        }
        return static_cast<float>(std::sqrt(var / double(w)));
    };
    return (seam < 2.0f * p90 + 2.0f) && (row_std(0u) < 16.0f) && (row_std(h - 1u) < 16.0f);
}

// Fits circle (cx, cy, r) to 2D points via Kasa algebraic least squares.
bool fit_circle_kasa(const std::vector<std::array<double, 2>>& pts, double& cx, double& cy, double& r) {
    if (pts.size() < 6u) return false;
    double sx = 0, sy = 0, sxx = 0, syy = 0, sxy = 0, sxxx = 0, syyy = 0, sxxy = 0, sxyy = 0;
    const double n = static_cast<double>(pts.size());
    for (const auto& p : pts) {
        const double x = p[0], y = p[1];
        const double x2 = x * x, y2 = y * y;
        sx += x; sy += y;
        sxx += x2; syy += y2; sxy += x * y;
        sxxx += x2 * x; syyy += y2 * y;
        sxxy += x2 * y; sxyy += x * y2;
    }
    // Solve 3x3 normal equations for (A, B, C) in x^2 + y^2 = A*x + B*y + C.
    double m[3][4] = {
        {sxx, sxy, sx, sxxx + sxyy},
        {sxy, syy, sy, sxxy + syyy},
        {sx,  sy,  n,  sxx + syy},
    };
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        for (int row = col + 1; row < 3; ++row) {
            if (std::abs(m[row][col]) > std::abs(m[piv][col])) piv = row;
        }
        if (std::abs(m[piv][col]) < 1e-12) return false;
        if (piv != col) {
            for (int k = col; k < 4; ++k) std::swap(m[col][k], m[piv][k]);
        }
        for (int row = col + 1; row < 3; ++row) {
            const double f = m[row][col] / m[col][col];
            for (int k = col; k < 4; ++k) m[row][k] -= f * m[col][k];
        }
    }
    double sol[3]{};
    for (int row = 2; row >= 0; --row) {
        double rhs = m[row][3];
        for (int k = row + 1; k < 3; ++k) rhs -= m[row][k] * sol[k];
        sol[row] = rhs / m[row][row];
    }
    cx = 0.5 * sol[0];
    cy = 0.5 * sol[1];
    const double r2 = sol[2] + cx * cx + cy * cy;
    if (r2 <= 1e-6) return false;
    r = std::sqrt(r2);
    return true;
}

bool detect_circular_fisheye(CGImageRef img, float& out_cx_norm, float& out_cy_norm, float& out_r_norm) {
    const uint32_t iw = static_cast<uint32_t>(CGImageGetWidth(img));
    const uint32_t ih = static_cast<uint32_t>(CGImageGetHeight(img));
    if (iw < 100u || ih < 100u) return false;
    const uint32_t w = 384u;
    const uint32_t h = std::max(1u, static_cast<uint32_t>(std::llround(double(w) * double(ih) / double(iw))));
    std::vector<float> gray;
    if (!render_gray(img, w, h, gray)) return false;
    auto at = [&](uint32_t x, uint32_t y) { return gray[size_t(y) * w + size_t(x)]; };

    // All 4 corners must be dark (noise floor < 14).
    const uint32_t corner = std::max(3u, std::min(w, h) / 24u);
    const std::array<std::pair<uint32_t, uint32_t>, 4> corners = {{
        {0u, 0u}, {w - corner, 0u}, {0u, h - corner}, {w - corner, h - corner},
    }};
    for (const auto& [x0, y0] : corners) {
        double sum = 0.0;
        for (uint32_t y = y0; y < y0 + corner; ++y) {
            for (uint32_t x = x0; x < x0 + corner; ++x) sum += at(x, y);
        }
        if (sum / double(corner * corner) >= 14.0) return false;
    }

    // Collect boundary transitions walking inward from each side.
    std::vector<std::array<double, 2>> edge_pts;
    for (uint32_t y = 1u; y + 1u < h; y += 2u) {
        for (uint32_t i = 0u; i + 2u < w / 2u; ++i) {
            if (at(i, y) > 24.0f && at(i + 1u, y) > 24.0f && at(i + 2u, y) > 24.0f) {
                if (i > 1u) edge_pts.push_back({double(i), double(y) + 0.5});
                break;
            }
        }
        for (uint32_t i = 0u; i + 2u < w / 2u; ++i) {
            const uint32_t x = w - 1u - i;
            if (at(x, y) > 24.0f && at(x - 1u, y) > 24.0f && at(x - 2u, y) > 24.0f) {
                if (i > 1u) edge_pts.push_back({double(w) - double(i), double(y) + 0.5});
                break;
            }
        }
    }
    for (uint32_t x = 1u; x + 1u < w; x += 2u) {
        for (uint32_t i = 0u; i + 2u < h / 2u; ++i) {
            if (at(x, i) > 24.0f && at(x, i + 1u) > 24.0f && at(x, i + 2u) > 24.0f) {
                if (i > 1u) edge_pts.push_back({double(x) + 0.5, double(i)});
                break;
            }
        }
        for (uint32_t i = 0u; i + 2u < h / 2u; ++i) {
            const uint32_t y = h - 1u - i;
            if (at(x, y) > 24.0f && at(x, y - 1u) > 24.0f && at(x, y - 2u) > 24.0f) {
                if (i > 1u) edge_pts.push_back({double(x) + 0.5, double(h) - double(i)});
                break;
            }
        }
    }
    if (edge_pts.size() <= 24u) return false;

    double cx = 0.0, cy = 0.0, r = 0.0;
    if (!fit_circle_kasa(edge_pts, cx, cy, r)) return false;
    const double r_norm = r / double(w);
    if (r_norm < 0.25 || r_norm > 0.55) return false;

    // Require >= 75% inliers within 0.025 * w of fitted circle.
    const double tol = 0.025 * double(w);
    size_t inliers = 0u;
    std::vector<std::array<double, 2>> inlier_pts;
    inlier_pts.reserve(edge_pts.size());
    for (const auto& p : edge_pts) {
        const double d = std::hypot(p[0] - cx, p[1] - cy);
        if (std::abs(d - r) <= tol) {
            ++inliers;
            inlier_pts.push_back(p);
        }
    }
    if (double(inliers) < 0.75 * double(edge_pts.size())) return false;
    // Refit on inliers if enough points remain.
    if (inlier_pts.size() >= 12u) {
        double cx2 = cx, cy2 = cy, r2 = r;
        if (fit_circle_kasa(inlier_pts, cx2, cy2, r2)) {
            cx = cx2; cy = cy2; r = r2;
        }
    }
    // Center must lie reasonably close to image center.
    if (std::abs(cx / double(w) - 0.5) > 0.12 || std::abs(cy / double(h) - 0.5) > 0.12) return false;

    out_cx_norm = static_cast<float>(cx / double(w));
    out_cy_norm = static_cast<float>(cy / double(w));
    out_r_norm = static_cast<float>(r / double(w));
    return true;
}

std::string copy_xmp_string(CGImageMetadataRef meta, const char* path) {
    if (!meta) return "";
    CFStringRef cf_path = CFStringCreateWithCString(kCFAllocatorDefault, path, kCFStringEncodingUTF8);
    if (!cf_path) return "";
    CGImageMetadataTagRef tag = CGImageMetadataCopyTagWithPath(meta, nullptr, cf_path);
    CFRelease(cf_path);
    if (!tag) return "";
    CFTypeRef val = CGImageMetadataTagCopyValue(tag);
    CFRelease(tag);
    if (!val) return "";
    std::string out;
    if (CFGetTypeID(val) == CFStringGetTypeID()) {
        NSString* ns = (__bridge NSString*)val;
        if (ns.UTF8String) out = ns.UTF8String;
    } else if (CFGetTypeID(val) == CFNumberGetTypeID()) {
        NSNumber* num = (__bridge NSNumber*)val;
        out = std::to_string([num doubleValue]);
    }
    CFRelease(val);
    return out;
}

struct Mp4Box {
    char type[5] = {};
    uint64_t start = 0;
    uint64_t size = 0;
    uint64_t header = 0;
    uint64_t inside_start() const { return start + header; }
    uint64_t inside_end() const { return start + size; }
    uint64_t inside_len() const { return (size > header) ? (size - header) : 0; }
};

uint64_t read_be_u(const uint8_t* p, size_t n) {
    uint64_t v = 0;
    for (size_t i = 0; i < n; ++i) v = (v << 8) | uint64_t(p[i]);
    return v;
}

bool parse_mp4_box(const uint8_t* buf, size_t buf_len, uint64_t at, uint64_t limit_end, Mp4Box& out) {
    if (at + 8 > limit_end || at + 8 > buf_len) return false;
    uint64_t sz = read_be_u(buf + at, 4);
    uint64_t hdr = 8;
    if (sz == 1) {
        if (at + 16 > limit_end || at + 16 > buf_len) return false;
        sz = read_be_u(buf + at + 8, 8);
        hdr = 16;
    } else if (sz == 0) {
        sz = limit_end - at;
    }
    if (sz < hdr || at + sz > limit_end || at + sz > buf_len) return false;
    std::memcpy(out.type, buf + at + 4, 4);
    out.type[4] = '\0';
    out.start = at;
    out.size = sz;
    out.header = hdr;
    return true;
}

std::vector<Mp4Box> list_mp4_boxes(const uint8_t* buf, size_t buf_len, uint64_t start, uint64_t end) {
    std::vector<Mp4Box> res;
    uint64_t at = start;
    while (at < end) {
        Mp4Box b{};
        if (!parse_mp4_box(buf, buf_len, at, end, b)) break;
        res.push_back(b);
        at += b.size;
    }
    return res;
}

bool find_mp4_box_path(
    const uint8_t* buf, size_t buf_len,
    uint64_t start, uint64_t end,
    const std::vector<const char*>& path,
    Mp4Box& out) {
    uint64_t cur_s = start, cur_e = end;
    for (size_t i = 0; i < path.size(); ++i) {
        const auto boxes = list_mp4_boxes(buf, buf_len, cur_s, cur_e);
        bool found = false;
        for (const auto& b : boxes) {
            if (std::strcmp(b.type, path[i]) == 0) {
                if (i + 1 == path.size()) {
                    out = b;
                    return true;
                }
                cur_s = b.inside_start();
                cur_e = b.inside_end();
                found = true;
                break;
            }
        }
        if (!found) return false;
    }
    return false;
}

std::string xml_tag_value_ci(const std::string& xml_low, const std::string& tag_low) {
    const std::string open = "gspherical:" + tag_low + ">";
    const size_t p0 = xml_low.find(open);
    if (p0 == std::string::npos) return "";
    const size_t v0 = p0 + open.size();
    const size_t p1 = xml_low.find('<', v0);
    if (p1 == std::string::npos) return "";
    std::string val = xml_low.substr(v0, p1 - v0);
    while (!val.empty() && std::isspace(static_cast<unsigned char>(val.front()))) val.erase(val.begin());
    while (!val.empty() && std::isspace(static_cast<unsigned char>(val.back()))) val.pop_back();
    return val;
}

bool parse_moov_projection(const uint8_t* moov, size_t len, ProjectionProbeResult& out) {
    Mp4Box root{};
    if (!parse_mp4_box(moov, len, 0, len, root)) return false;
    const uint8_t kSphericalUUID[16] = {
        0xff, 0xcc, 0x82, 0x63, 0xf8, 0x55, 0x4a, 0x93,
        0x88, 0x14, 0x58, 0x7a, 0x02, 0x52, 0x1f, 0xdd,
    };

    for (const auto& track : list_mp4_boxes(moov, len, root.inside_start(), root.inside_end())) {
        if (std::strcmp(track.type, "trak") != 0) continue;

        // Google Spherical Video v2 (sv3d / proj / equi + st3d stereo check).
        Mp4Box stsd{};
        if (find_mp4_box_path(moov, len, track.inside_start(), track.inside_end(),
                              {"mdia", "minf", "stbl", "stsd"}, stsd) &&
            stsd.inside_len() > 8) {
            const auto entries = list_mp4_boxes(moov, len, stsd.inside_start() + 8, stsd.inside_end());
            if (!entries.empty() && entries[0].inside_len() > 78) {
                const uint64_t own_s = entries[0].inside_start() + 78;
                const uint64_t own_e = entries[0].inside_end();
                Mp4Box proj{};
                if (find_mp4_box_path(moov, len, own_s, own_e, {"sv3d", "proj"}, proj)) {
                    out.from_tag = true;
                    Mp4Box st3d{};
                    if (find_mp4_box_path(moov, len, own_s, own_e, {"st3d"}, st3d) &&
                        st3d.inside_len() >= 5 && moov[st3d.inside_start() + 4] != 0) {
                        out.kind = ProjectionKind::Unsupported;
                        out.reject_reason = "Stereo 360 video (st3d) is not supported yet.";
                        return true;
                    }
                    Mp4Box equi{};
                    if (!find_mp4_box_path(moov, len, proj.inside_start(), proj.inside_end(), {"equi"}, equi)) {
                        out.kind = ProjectionKind::Unsupported;
                        out.reject_reason = "Non-equirectangular sv3d video projection (e.g. cubemap/mesh) is not supported.";
                        return true;
                    }
                    if (equi.inside_len() >= 20) {
                        for (uint64_t i = 4; i < 20; ++i) {
                            if (moov[equi.inside_start() + i] != 0) {
                                out.kind = ProjectionKind::Unsupported;
                                out.reject_reason = "Cropped/partial equirectangular video (e.g. VR180) is not supported.";
                                return true;
                            }
                        }
                    }
                    out.kind = ProjectionKind::Equirectangular;
                    return true;
                }
            }
        }

        // Google Spherical Video v1 (uuid box with RDF/XML).
        for (const auto& box : list_mp4_boxes(moov, len, track.inside_start(), track.inside_end())) {
            if (std::strcmp(box.type, "uuid") == 0 && box.inside_len() > 16 &&
                std::memcmp(moov + box.inside_start(), kSphericalUUID, 16) == 0) {
                const std::string xml(reinterpret_cast<const char*>(moov + box.inside_start() + 16),
                                      box.inside_len() - 16);
                const std::string xml_low = to_lower(xml);
                if (xml_tag_value_ci(xml_low, "spherical") != "true") continue;
                out.from_tag = true;
                const std::string proj_t = xml_tag_value_ci(xml_low, "projectiontype");
                const std::string stereo = xml_tag_value_ci(xml_low, "stereomode");
                if ((proj_t.empty() || proj_t == "equirectangular") && (stereo.empty() || stereo == "mono")) {
                    out.kind = ProjectionKind::Equirectangular;
                } else {
                    out.kind = ProjectionKind::Unsupported;
                    out.reject_reason = "Unsupported spherical video projection/stereo mode (v1 metadata).";
                }
                return true;
            }
        }
    }
    return false;
}

bool probe_mp4_moov_boxes(const std::string& path, ProjectionProbeResult& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return false;
    f.seekg(0, std::ios::end);
    const std::streamoff end_off = f.tellg();
    if (end_off <= 8) return false;
    const uint64_t file_end = static_cast<uint64_t>(end_off);
    uint64_t at = 0;
    while (at + 8 <= file_end) {
        f.seekg(static_cast<std::streamoff>(at), std::ios::beg);
        uint8_t head[16]{};
        f.read(reinterpret_cast<char*>(head), static_cast<std::streamsize>(std::min<uint64_t>(16, file_end - at)));
        const std::streamsize got = f.gcount();
        if (got < 8) return false;
        uint64_t sz = read_be_u(head, 4);
        uint64_t hdr = 8;
        if (sz == 1) {
            if (got < 16) return false;
            sz = read_be_u(head + 8, 8);
            hdr = 16;
        } else if (sz == 0) {
            sz = file_end - at;
        }
        if (sz < hdr || at + sz > file_end) return false;
        char btype[5]{};
        std::memcpy(btype, head + 4, 4);
        if (std::strcmp(btype, "moov") == 0) {
            constexpr uint64_t kMaxMoovBytes = 256ull * 1024ull * 1024ull;
            if (sz > kMaxMoovBytes) return false;
            std::vector<uint8_t> moov(static_cast<size_t>(sz));
            f.seekg(static_cast<std::streamoff>(at), std::ios::beg);
            f.read(reinterpret_cast<char*>(moov.data()), static_cast<std::streamsize>(sz));
            if (static_cast<uint64_t>(f.gcount()) != sz) return false;
            return parse_moov_projection(moov.data(), moov.size(), out);
        }
        at += sz;
    }
    return false;
}

bool parse_gpano_dim(const std::string& s, double& out) {
    if (s.empty()) return false;
    errno = 0;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (end == s.c_str() || errno == ERANGE || !std::isfinite(v)) return false;
    while (*end != '\0' && std::isspace(static_cast<unsigned char>(*end))) ++end;
    if (*end != '\0' || v <= 0.0) return false;
    out = v;
    return true;
}

}  // namespace

const char* projection_kind_name(ProjectionKind kind) {
    switch (kind) {
        case ProjectionKind::Flat: return "flat";
        case ProjectionKind::Equirectangular: return "equirectangular";
        case ProjectionKind::Fisheye: return "fisheye";
        case ProjectionKind::Unsupported: return "unsupported";
    }
    return "flat";
}

ProjectionProbeResult probe_photo_projection(const std::string& path, bool allow_heuristic) {
    ProjectionProbeResult res{};
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
        if (!src) return res;

        NSDictionary* props = CFBridgingRelease(CGImageSourceCopyPropertiesAtIndex(src, 0, nullptr));
        if (props) {
            NSDictionary* exif = props[(__bridge NSString*)kCGImagePropertyExifDictionary];
            if ([exif isKindOfClass:[NSDictionary class]]) {
                NSString* lens = exif[(__bridge NSString*)kCGImagePropertyExifLensModel];
                if ([lens isKindOfClass:[NSString class]] && lens.UTF8String) {
                    res.lens_name = lens.UTF8String;
                }
                NSNumber* f35 = exif[(__bridge NSString*)kCGImagePropertyExifFocalLenIn35mmFilm];
                if ([f35 isKindOfClass:[NSNumber class]]) {
                    res.focal35_mm = [f35 doubleValue];
                }
            }
        }

        // 1. XMP GPano tags.
        CGImageMetadataRef meta = CGImageSourceCopyMetadataAtIndex(src, 0, nullptr);
        if (meta) {
            const std::string gp_proj = to_lower(copy_xmp_string(meta, "GPano:ProjectionType"));
            const std::string gp_crop_w = copy_xmp_string(meta, "GPano:CroppedAreaImageWidthPixels");
            const std::string gp_full_w = copy_xmp_string(meta, "GPano:FullPanoWidthPixels");
            const std::string gp_crop_h = copy_xmp_string(meta, "GPano:CroppedAreaImageHeightPixels");
            const std::string gp_full_h = copy_xmp_string(meta, "GPano:FullPanoHeightPixels");
            CFRelease(meta);
            if (!gp_proj.empty()) {
                res.from_tag = true;
                if (gp_proj == "equirectangular") {
                    bool partial = false;
                    bool invalid_dims = false;
                    if (!gp_crop_w.empty() && !gp_full_w.empty()) {
                        double cw = 0.0, fw = 0.0;
                        if (!parse_gpano_dim(gp_crop_w, cw) || !parse_gpano_dim(gp_full_w, fw)) {
                            invalid_dims = true;
                        } else if (cw < fw * 0.99) {
                            partial = true;
                        }
                    }
                    if (!invalid_dims && !gp_crop_h.empty() && !gp_full_h.empty()) {
                        double ch = 0.0, fh = 0.0;
                        if (!parse_gpano_dim(gp_crop_h, ch) || !parse_gpano_dim(gp_full_h, fh)) {
                            invalid_dims = true;
                        } else if (ch < fh * 0.99) {
                            partial = true;
                        }
                    }
                    if (invalid_dims) {
                        res.kind = ProjectionKind::Unsupported;
                        res.reject_reason = "Invalid GPano dimension metadata.";
                    } else if (partial) {
                        res.kind = ProjectionKind::Unsupported;
                        res.reject_reason = "Partial equirectangular panorama (GPano crop < full sphere) is not supported.";
                    } else {
                        res.kind = ProjectionKind::Equirectangular;
                    }
                    CFRelease(src);
                    return res;
                } else if (gp_proj == "fisheye" || gp_proj == "fish-eye" || gp_proj == "fish eye") {
                    res.kind = ProjectionKind::Fisheye;
                } else {
                    res.kind = ProjectionKind::Unsupported;
                    res.reject_reason = "Unsupported GPano projection type: " + gp_proj;
                    CFRelease(src);
                    return res;
                }
            }
        }

        // 2. EXIF lens model indicating fisheye.
        if (res.kind == ProjectionKind::Fisheye || names_fisheye_lens(res.lens_name)) {
            res.kind = ProjectionKind::Fisheye;
            res.from_tag = true;
            if (allow_heuristic) {
                CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
                if (img) {
                    float cx = 0.5f, cy = 0.5f, r = 0.0f;
                    if (detect_circular_fisheye(img, cx, cy, r)) {
                        res.is_circular_fisheye = true;
                        res.circle_cx = cx;
                        res.circle_cy = cy;
                        res.circle_radius = r;
                    }
                    CGImageRelease(img);
                }
            }
            CFRelease(src);
            return res;
        }

        // 3. Content heuristics (equirectangular 2:1 seam+pole check, circular fisheye black-corner check).
        if (allow_heuristic) {
            NSDictionary* thumbOpts = @{
                (__bridge NSString*)kCGImageSourceCreateThumbnailFromImageAlways: @YES,
                (__bridge NSString*)kCGImageSourceThumbnailMaxPixelSize: @512,
                (__bridge NSString*)kCGImageSourceCreateThumbnailWithTransform: @YES,
            };
            CGImageRef thumb = CGImageSourceCreateThumbnailAtIndex(src, 0, (__bridge CFDictionaryRef)thumbOpts);
            if (!thumb) thumb = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
            uint32_t orig_w = 0u, orig_h = 0u;
            if (props) {
                orig_w = [props[(__bridge NSString*)kCGImagePropertyPixelWidth] unsignedIntValue];
                orig_h = [props[(__bridge NSString*)kCGImagePropertyPixelHeight] unsignedIntValue];
            }
            if (thumb) {
                if (orig_w == 0u) orig_w = static_cast<uint32_t>(CGImageGetWidth(thumb));
                if (orig_h == 0u) orig_h = static_cast<uint32_t>(CGImageGetHeight(thumb));
                if (detect_equirect_heuristic(thumb, orig_w, orig_h)) {
                    res.kind = ProjectionKind::Equirectangular;
                    res.from_tag = false;
                } else {
                    float cx = 0.5f, cy = 0.5f, r = 0.0f;
                    if (detect_circular_fisheye(thumb, cx, cy, r)) {
                        res.kind = ProjectionKind::Fisheye;
                        res.from_tag = false;
                        res.is_circular_fisheye = true;
                        res.circle_cx = cx;
                        res.circle_cy = cy;
                        res.circle_radius = r;
                    }
                }
                CGImageRelease(thumb);
            }
        }
        CFRelease(src);
    }
    return res;
}

ProjectionProbeResult probe_video_projection(const std::string& path, bool allow_heuristic) {
    ProjectionProbeResult res{};
    @autoreleasepool {
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
        AVURLAsset* asset = [AVURLAsset URLAssetWithURL:url options:nil];

        // Extract camera / lens metadata if available.
        dispatch_semaphore_t metaSem = dispatch_semaphore_create(0);
        __block AVAssetTrack* videoTrack = nil;
        __block NSArray<AVMetadataItem*>* metaItems = nil;
        __block NSArray* formatDescs = nil;
        [asset loadTracksWithMediaType:AVMediaTypeVideo completionHandler:^(NSArray<AVAssetTrack*>* tracks, NSError*) {
            if (tracks.count > 0) {
                videoTrack = tracks[0];
                [videoTrack loadValuesAsynchronouslyForKeys:@[@"formatDescriptions"] completionHandler:^{
                    NSError* fErr = nil;
                    if ([videoTrack statusOfValueForKey:@"formatDescriptions" error:&fErr] == AVKeyValueStatusLoaded) {
                        formatDescs = videoTrack.formatDescriptions;
                    }
                    dispatch_semaphore_signal(metaSem);
                }];
            } else {
                dispatch_semaphore_signal(metaSem);
            }
        }];
        dispatch_semaphore_wait(metaSem, DISPATCH_TIME_FOREVER);

        dispatch_semaphore_t m2 = dispatch_semaphore_create(0);
        [asset loadMetadataForFormat:AVMetadataFormatQuickTimeMetadata completionHandler:^(NSArray<AVMetadataItem*>* items, NSError*) {
            metaItems = items;
            dispatch_semaphore_signal(m2);
        }];
        dispatch_semaphore_wait(m2, DISPATCH_TIME_FOREVER);

        std::string lens_parts;
        if (metaItems) {
            for (AVMetadataItem* item in metaItems) {
                NSString* key = [item.key description];
                if (!key) continue;
                const std::string kl = to_lower(key.UTF8String);
                if (kl.find("make") != std::string::npos || kl.find("model") != std::string::npos ||
                    kl.find("lens") != std::string::npos) {
                    NSString* val = [item.value isKindOfClass:[NSString class]] ? (NSString*)item.value : nil;
                    if (val && val.UTF8String) {
                        if (!lens_parts.empty()) lens_parts += " ";
                        lens_parts += val.UTF8String;
                    }
                }
            }
        }
        res.lens_name = lens_parts;

        // 1. AVFoundation CMFormatDescription projection & stereo tags.
        if (formatDescs.count > 0) {
            CMFormatDescriptionRef fd = (__bridge CMFormatDescriptionRef)formatDescs[0];
            if (fd) {
                CFPropertyListRef viewPack = CMFormatDescriptionGetExtension(fd, kCMFormatDescriptionExtension_ViewPackingKind);
                if (viewPack) {
                    res.from_tag = true;
                    res.kind = ProjectionKind::Unsupported;
                    res.reject_reason = "Stereo/packed video (ViewPackingKind) is not supported.";
                    return res;
                }
                CFPropertyListRef projKind = CMFormatDescriptionGetExtension(fd, kCMFormatDescriptionExtension_ProjectionKind);
                if (projKind && CFGetTypeID(projKind) == CFStringGetTypeID()) {
                    NSString* ps = (__bridge NSString*)projKind;
                    if ([ps isEqualToString:(__bridge NSString*)kCMFormatDescriptionProjectionKind_Equirectangular]) {
                        res.from_tag = true;
                        res.kind = ProjectionKind::Equirectangular;
                        return res;
                    } else if ([ps isEqualToString:(__bridge NSString*)kCMFormatDescriptionProjectionKind_Rectilinear]) {
                        res.from_tag = true;
                        res.kind = ProjectionKind::Flat;
                        return res;
                    } else {
                        res.from_tag = true;
                        res.kind = ProjectionKind::Unsupported;
                        res.reject_reason = std::string("Unsupported video projection kind: ") +
                                            (ps.UTF8String ? ps.UTF8String : "unknown");
                        return res;
                    }
                }
            }
        }

        // 2. Google Spherical Video v1/v2 MP4/MOV moov box parser.
        if (probe_mp4_moov_boxes(path, res)) {
            return res;
        }

        // 3. Lens metadata fisheye check.
        if (names_fisheye_lens(res.lens_name)) {
            res.from_tag = true;
            res.kind = ProjectionKind::Fisheye;
            return res;
        }

        // 4. First-frame content heuristic fallback.
        if (allow_heuristic) {
            AVAssetImageGenerator* gen = [AVAssetImageGenerator assetImageGeneratorWithAsset:asset];
            gen.appliesPreferredTrackTransform = YES;
            gen.maximumSize = CGSizeMake(512, 512);
            CGImageRef frame = nullptr;
            NSError* err = nil;
            dispatch_semaphore_t fsem = dispatch_semaphore_create(0);
            __block CGImageRef outImg = nullptr;
            [gen generateCGImageAsynchronouslyForTime:CMTimeMake(0, 600) completionHandler:^(CGImageRef img, CMTime, NSError* e) {
                if (img && !e) outImg = CGImageRetain(img);
                dispatch_semaphore_signal(fsem);
            }];
            (void)err;
            dispatch_semaphore_wait(fsem, DISPATCH_TIME_FOREVER);
            frame = outImg;
            if (frame) {
                uint32_t orig_w = static_cast<uint32_t>(CGImageGetWidth(frame));
                uint32_t orig_h = static_cast<uint32_t>(CGImageGetHeight(frame));
                if (videoTrack) {
                    const CGSize ns = videoTrack.naturalSize;
                    if (ns.width > 0 && ns.height > 0) {
                        orig_w = static_cast<uint32_t>(std::llround(std::abs(ns.width)));
                        orig_h = static_cast<uint32_t>(std::llround(std::abs(ns.height)));
                    }
                }
                if (detect_equirect_heuristic(frame, orig_w, orig_h)) {
                    res.kind = ProjectionKind::Equirectangular;
                    res.from_tag = false;
                } else {
                    float cx = 0.5f, cy = 0.5f, r = 0.0f;
                    if (detect_circular_fisheye(frame, cx, cy, r)) {
                        res.kind = ProjectionKind::Fisheye;
                        res.from_tag = false;
                        res.is_circular_fisheye = true;
                        res.circle_cx = cx;
                        res.circle_cy = cy;
                        res.circle_radius = r;
                    }
                }
                CGImageRelease(frame);
            }
        }
    }
    return res;
}

ProjectionProbeResult probe_media_projection(const std::string& path, bool allow_heuristic) {
    const size_t dot = path.find_last_of('.');
    const std::string ext = (dot != std::string::npos) ? to_lower(path.substr(dot)) : "";
    if (is_video_ext_pm(ext)) return probe_video_projection(path, allow_heuristic);
    return probe_photo_projection(path, allow_heuristic);
}

}  // namespace igs_metal
