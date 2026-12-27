#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "metal/cli/projection_meta.h"
#include "metal/runtime/metal_context.h"
#include "metal/training/ppisp_state.h"

namespace igs_metal {

struct RigViewEntry {
    std::string name;
    std::string side;
    uint32_t width = 0;
    uint32_t height = 0;
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    std::array<double, 9> R_face_from_frame{1, 0, 0, 0, 1, 0, 0, 0, 1};
    PpispViewPart fisheye_part{};
};

struct RigFrameEntry {
    int frame_idx = 0;
    std::string source_name;
    int lens_id = 0;
    std::vector<RigViewEntry> views;
};

struct RigManifest {
    int version = 1;
    std::string kind;  // "equirectangular" or "fisheye"
    bool fixed_intrinsics = true;
    std::vector<RigFrameEntry> frames;
};

// Returns the 6 cube-face rotations (front, right, back, left, up, down) matching OpenCV +X right, +Y down, +Z forward.
std::array<std::pair<const char*, std::array<double, 9>>, 6> equirect_cube_faces();

// GPU-resamples an RGBA8 equirectangular image into a single rectilinear cube face.
void gpu_equirect_to_cube_face(
    MetalContext& ctx,
    const uint8_t* src_rgba, uint32_t src_w, uint32_t src_h,
    const std::array<double, 9>& R_face_from_frame,
    uint32_t face_edge,
    std::vector<uint8_t>& out_rgba);

// GPU-resamples an RGBA8 fisheye image into a single rectilinear tangent view + binary validity mask (0/255).
uint32_t gpu_fisheye_to_tangent_view(
    MetalContext& ctx,
    const uint8_t* src_rgba, uint32_t src_w, uint32_t src_h,
    const std::array<double, 9>& R_face_from_frame,
    uint32_t dst_w, uint32_t dst_h, double dst_focal,
    double lens_fx, double lens_fy, double lens_cx, double lens_cy,
    double k1, double k2,
    double circle_cx, double circle_cy, double circle_r,
    std::vector<uint8_t>& out_rgba,
    std::vector<uint8_t>& out_mask);

struct WideLensPrepareOptions {
    ProjectionKind kind = ProjectionKind::Equirectangular;
    uint32_t max_face_edge = 1600;
    float min_fisheye_coverage = 0.30f;
    double focal35_override = 0.0;
    bool ordered_frames = true;
    // Optional circular fisheye hint (normalized to image width); auto-detected if <= 0.
    float circle_cx_norm = 0.5f;
    float circle_cy_norm = 0.5f;
    float circle_r_norm = 0.0f;
};

struct WideLensPrepareResult {
    bool ok = false;
    size_t source_frames = 0;
    size_t output_views = 0;
    size_t output_masks = 0;
    std::string rig_manifest_path;
    std::string pairs_file_path;
    std::string message;
};

// Decomposes a directory of equirectangular or fisheye images into rectilinear views (+ masks for fisheye),
// writing rig_manifest.json and rig_pairs.txt for coupled rigid-rig SfM and PPISP.
WideLensPrepareResult prepare_wide_lens_dataset(
    MetalContext& ctx,
    const std::string& src_images_dir,
    const std::string& out_images_dir,
    const std::string& out_masks_dir,
    const std::string& work_dir,
    const WideLensPrepareOptions& opts);

bool write_rig_manifest(const std::string& path, const RigManifest& manifest);
bool load_rig_manifest(const std::string& path, RigManifest& out_manifest);

}  // namespace igs_metal
