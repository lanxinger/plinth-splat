#pragma once

#include <cstdint>
#include <functional>
#include <string>
#include <vector>

namespace igs_metal {

class MetalContext;

struct ExportGaussianData {
    uint32_t count = 0;
    uint32_t sh_degree = 3;
    const float* means3D = nullptr;     // [P * 3]
    const float* scales_raw = nullptr;  // [P * 3] log-scale
    const float* rotations = nullptr;   // [P * 4] (w, x, y, z)
    const float* opacities = nullptr;   // [P]     logit opacity
    const float* sh_dc = nullptr;       // [P * 3]
    const float* sh_rest_f = nullptr;   // [P, 3, 15] for SH0–3 or [P, 3, 24] for SH4 channel-major (nullable)
    std::string model;                  // "", "antialiased", or "2dgs" (SOG only)
    const float* opacity_linear = nullptr;  // optional linear opacity (allows SOG v3 A > 1 up to 1.5625)
};

struct OwnedGaussianData {
    uint32_t count = 0;
    uint32_t sh_degree = 0;
    std::vector<float> means3D;     // [P * 3]
    std::vector<float> scales_raw;  // [P * 3]
    std::vector<float> rotations;   // [P * 4] (w, x, y, z)
    std::vector<float> opacities;   // [P]
    std::vector<float> opacity_linear;  // non-empty when any Gaussian has A > 1.0 (SOG v3 §3.6)
    std::vector<float> sh_dc;       // [P * 3]
    std::vector<float> sh_rest_f;   // [P, 3, 15] for SH0–3 or [P, 3, 24] for SH4
    std::string model;              // "", "antialiased", or "2dgs"
};

struct SogExportOptions {
    uint32_t sh_palette_size = 0;  // 0 = auto (exact for P <= 1024; up to 16384 for large scenes)
    int webp_level = 6;            // libwebp lossless preset 0..9 (6 matches PlayCanvas)
    MetalContext* gpu_ctx = nullptr;  // optional Metal GPU context for fast SH k-means
};

// Exports antimatter15 / web-viewer compatible .splat (32 bytes/Gaussian, importance-sorted).
void export_splat(const std::string& path, const ExportGaussianData& data);

// Writes the SPZ v4 container with independently compressed Zstandard streams.
inline constexpr uint32_t kSpzExportVersion = 4;
void export_spz(const std::string& path, const ExportGaussianData& data, uint8_t fractional_bits = 12);

// Reads SPZ v4 and legacy gzip v2/v3 scenes into the renderer's SH0–4 layout.
void load_spz(const std::string& path, OwnedGaussianData& out);

// Loads an antimatter15 / web-viewer .splat file (32 bytes/Gaussian) into InstantGS host float arrays.
void load_splat(const std::string& path, OwnedGaussianData& out);

// Writes only the active bands, in channel-major PLY order.
void export_ply(const std::string& path, const ExportGaussianData& data,
                const std::string& checkpoint_id = {});

// Request consecutive batches in vertex order. The returned view must stay
// valid until the next call so producers can reuse their baking buffers.
void export_ply_chunks(const std::string& path, uint32_t count, uint32_t degree,
                       const std::function<ExportGaussianData(uint32_t first, uint32_t count)>& read,
                       const std::string& checkpoint_id = {});

// Loads a standard 3DGS / InstantGS binary little-endian point_cloud.ply into host float arrays.
void load_ply_gaussians(const std::string& path, OwnedGaussianData& out,
                        std::string* checkpoint_id = nullptr);

// Resolves a --resume DIR|PLY path into (ply_path, optional optimizer_path, parsed_iteration).
bool resolve_resume_checkpoint(
    const std::string& path_or_dir,
    std::string& out_ply_path,
    std::string& out_optimizer_path,
    uint32_t& out_iteration);

// Exports PlayCanvas SOG v3 (.sog ZIP bundle, or unbundled directory / meta.json path).
void export_sog(const std::string& path, const ExportGaussianData& data,
                const SogExportOptions& opts = {});

// Loads PlayCanvas SOG v3 or v2 (.sog ZIP bundle, unbundled directory, or meta.json path).
void load_sog(const std::string& path, OwnedGaussianData& out);

// Mass-preserving Morton-window Gaussian decimation (outputs SOG v3 over-unity opacity_linear when A > 1).
void decimate_gaussians(const ExportGaussianData& in, uint32_t target_count, OwnedGaussianData& out,
                        MetalContext* gpu_ctx = nullptr);

}  // namespace igs_metal
