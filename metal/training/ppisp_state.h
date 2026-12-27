#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include "metal/shaders/shader_types.h"

namespace igs_metal {

// Describes which tangent sub-view of a fisheye photo a view represents (vignetting lives on the whole fisheye photo).
struct PpispViewPart {
    uint32_t is_fisheye = 0u;
    std::array<float, 9> turn{1, 0, 0, 0, 1, 0, 0, 0, 1};  // face -> fisheye ray rotation (row-major 3x3)
    std::array<float, 2> focal{1.0f, 1.0f};
    std::array<float, 2> center{0.0f, 0.0f};
    std::array<float, 2> cut_size{0.0f, 0.0f};    // reference tangent-cut (W, H) for resolution scaling
    std::array<float, 2> lens_focal{1.0f, 1.0f};
    std::array<float, 2> lens_center{0.0f, 0.0f};
    std::array<float, 2> distortion{0.0f, 0.0f};  // k1, k2
    std::array<float, 2> lens_size{1.0f, 1.0f};   // original fisheye (W, H)
};

// Resolved ISP settings for evaluation / export baking.
struct PpispLook {
    float exposure = 1.0f;
    std::array<float, 15> vignette{};
    std::array<float, 8> color{};
    std::array<float, 12> curve{};

    std::array<float, 3> develop_rgb(const std::array<float, 3>& rgb) const;
    // Bakes exposure + color + tone curve into a Gaussian's DC color and view-dependent SH coefficients
    // via 3x3 central finite-difference Jacobian (matches Gossamer PPISP.Settings.apply).
    void bake_gaussian_sh(float sh_dc[3], float* sh_rest_f, uint32_t sh_rest_coeffs_stride, uint32_t sh_dim) const;
};

// Host state + double-precision Adam optimizer for physically-based camera ISP (PPISP, Deutsch et al. 2026; Apache 2.0).
class PpispState {
public:
    static constexpr uint32_t kPhotoParams = IGS_PPISP_PHOTO_PARAMS;  // 9
    static constexpr uint32_t kLensParams = IGS_PPISP_LENS_PARAMS;    // 27
    static constexpr uint32_t kSumsPerGroup = IGS_PPISP_SUMS;         // 36

    void init(
        const std::vector<uint32_t>& view_to_photo,
        const std::vector<uint32_t>& view_to_lens,
        const std::vector<std::array<float, 3>>& init_photo_gains = {},
        const std::vector<PpispViewPart>& view_parts = {});

    void clear();
    bool enabled() const { return num_photos_ > 0u && num_lenses_ > 0u && !view_to_photo_.empty(); }
    uint32_t num_views() const { return static_cast<uint32_t>(view_to_photo_.size()); }
    uint32_t num_photos() const { return num_photos_; }
    uint32_t num_lenses() const { return num_lenses_; }
    uint32_t usual_lens() const { return usual_lens_; }
    uint32_t step_count() const { return step_count_; }

    PpispUniforms make_uniforms(uint32_t view_idx, uint32_t width, uint32_t height) const;
    PpispLook view_look(uint32_t view_idx, bool include_vignette = true) const;
    PpispLook average_look() const;

    // Accumulates GPU per-threadgroup gradient sums (num_groups x 36 floats) for one view into pending grad accumulator.
    void accumulate_gpu_sums(const float* sums_buf, uint32_t num_groups, uint32_t view_idx);
    // Applies PPISP regularizers and executes one bias-corrected Adam step in double precision.
    void step_adam(double lr);
    void discard_pending_grads();

    // Direct accessors for testing & serialization.
    const std::vector<double>& params() const { return params_; }
    std::vector<double>& mutable_params() { return params_; }
    void serialize(std::vector<uint8_t>& out_bytes) const;
    bool deserialize(const uint8_t* data, size_t size);

    // Converts a linear per-channel gain (applied to sRGB-like photos) to initial PPISP photo parameters.
    static std::array<double, kPhotoParams> photo_init_from_gain(const std::array<float, 3>& gain);
    // Computes the 8 projective color homography values from the 8 unconstrained offsets.
    static std::array<double, 8> color_homography(const double offsets8[8]);
    // Computes (toe, shoulder, gamma, center) for one channel from raw unconstrained lens params.
    static std::array<double, 4> curve_params(const double* lens27, uint32_t c);
    // Chain rule from the 36 shader gradient sums to (9 photo grads, 27 lens grads).
    static void chain_rule(
        const double sums36[36],
        const double photo9[9],
        const double lens27[27],
        double out_photo9[9],
        double out_lens27[27]);

private:
    void apply_regularization(std::vector<double>& grad) const;

    uint32_t num_photos_ = 0u;
    uint32_t num_lenses_ = 0u;
    uint32_t usual_lens_ = 0u;
    uint32_t step_count_ = 0u;
    std::vector<uint32_t> view_to_photo_;
    std::vector<uint32_t> view_to_lens_;
    std::vector<PpispViewPart> view_parts_;
    std::vector<double> params_;
    std::vector<double> moments_;
    std::vector<double> squares_;
    std::vector<double> pending_grad_;
    uint32_t pending_count_ = 0u;
};

}  // namespace igs_metal
