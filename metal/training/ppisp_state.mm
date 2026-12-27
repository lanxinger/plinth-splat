#include "metal/training/ppisp_state.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <unordered_map>

namespace igs_metal {
namespace {

constexpr double kShC0 = 0.28209479177387814;

// Symmetric 2x2 scaling matrices equalizing gradient sensitivity across blue, red, green, and gray offsets (NVIDIA PPISP).
constexpr double kColorStrengths[4][3] = {
    {0.0480542, -0.0043631, 0.0481283},
    {0.0580570, -0.0179872, 0.0431061},
    {0.0433336, -0.0180537, 0.0580500},
    {0.0128369, -0.0034654, 0.0128158},
};

inline double softplus_d(double v) {
    if (v > 30.0) return v;
    if (v < -30.0) return std::exp(v);
    return std::log1p(std::exp(v));
}

inline double sigmoid_d(double v) {
    return 1.0 / (1.0 + std::exp(-std::clamp(v, -60.0, 60.0)));
}

inline double smooth_abs_slope(double v, double width) {
    if (std::abs(v) < width) return v / width;
    return (v < 0.0) ? -1.0 : 1.0;
}

inline std::array<double, 8> apply_color_strengths(const double p8[8]) {
    std::array<double, 8> out{};
    for (int k = 0; k < 4; ++k) {
        const double a = kColorStrengths[k][0];
        const double b = kColorStrengths[k][1];
        const double c = kColorStrengths[k][2];
        const double x = p8[2 * k];
        const double y = p8[2 * k + 1];
        out[2 * k] = a * x + b * y;
        out[2 * k + 1] = b * x + c * y;
    }
    return out;
}

struct Vec3d { double x, y, z; };
inline Vec3d cross_d(Vec3d a, Vec3d b) {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
inline double dot_d(Vec3d a, Vec3d b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
inline double vol_d(Vec3d a, Vec3d b, Vec3d c) { return dot_d(a, cross_d(b, c)); }

inline std::array<double, 27> plain_lens_params() {
    std::array<double, 27> l{};
    const double t0 = std::log(std::expm1(0.7));
    const double g0 = std::log(std::expm1(0.9));
    for (int c = 0; c < 3; ++c) {
        const size_t k = 15 + c * 4;
        l[k + 0] = t0;
        l[k + 1] = t0;
        l[k + 2] = g0;
        l[k + 3] = 0.0;
    }
    return l;
}

}  // namespace

std::array<float, 3> PpispLook::develop_rgb(const std::array<float, 3>& rgb) const {
    float x[3] = {
        std::max(rgb[0], 0.0f) * exposure,
        std::max(rgb[1], 0.0f) * exposure,
        std::max(rgb[2], 0.0f) * exposure,
    };
    const float* k = color.data();
    const float light = x[0] + x[1] + x[2];
    const float mx = x[2] * k[0] + k[6] * x[0] * k[2] + k[7] * x[1] * k[4];
    const float my = x[2] * k[1] + k[6] * x[0] * k[3] + k[7] * x[1] * k[5];
    const float mz = x[2] + k[6] * x[0] + k[7] * x[1];
    const float s = light / (mz + 1.0e-5f);
    const float px = mx * s;
    const float py = my * s;
    const float pz = mz * s;
    x[0] = std::clamp(px, 0.0f, 1.0f);
    x[1] = std::clamp(py, 0.0f, 1.0f);
    x[2] = std::clamp(pz - px - py, 0.0f, 1.0f);

    for (uint32_t c = 0u; c < 3u; ++c) {
        const float toe = curve[c * 4u + 0u];
        const float shoulder = curve[c * 4u + 1u];
        const float gamma = curve[c * 4u + 2u];
        const float center = curve[c * 4u + 3u];
        const float a = shoulder * center / (toe + (shoulder - toe) * center);
        const float y = (x[c] <= center)
            ? a * std::pow(x[c] / center, toe)
            : 1.0f - (1.0f - a) * std::pow((1.0f - x[c]) / (1.0f - center), shoulder);
        x[c] = std::pow(std::max(y, 0.0f), gamma);
    }
    return {x[0], x[1], x[2]};
}

void PpispLook::bake_gaussian_sh(
    float sh_dc[3], float* sh_rest_f, uint32_t sh_rest_coeffs_stride, uint32_t sh_dim) const {
    constexpr float kStep = 0.01f;
    const float c0 = static_cast<float>(kShC0);
    std::array<float, 3> col = {
        0.5f + c0 * sh_dc[0],
        0.5f + c0 * sh_dc[1],
        0.5f + c0 * sh_dc[2],
    };
    std::array<float, 3> inside = {
        std::clamp(col[0], kStep, 1.0f - kStep),
        std::clamp(col[1], kStep, 1.0f - kStep),
        std::clamp(col[2], kStep, 1.0f - kStep),
    };
    // Jacobian J[row][col] = d(develop)/d(rgb)
    float J[3][3]{};
    for (int c = 0; c < 3; ++c) {
        std::array<float, 3> p = inside;
        std::array<float, 3> m = inside;
        p[c] += kStep;
        m[c] -= kStep;
        const auto dp = develop_rgb(p);
        const auto dm = develop_rgb(m);
        for (int r = 0; r < 3; ++r) {
            J[r][c] = (dp[r] - dm[r]) / (2.0f * kStep);
        }
    }
    const auto base = develop_rgb(inside);
    const float diff[3] = {col[0] - inside[0], col[1] - inside[1], col[2] - inside[2]};
    for (int r = 0; r < 3; ++r) {
        const float out_c = base[r] + J[r][0] * diff[0] + J[r][1] * diff[1] + J[r][2] * diff[2];
        sh_dc[r] = (out_c - 0.5f) / c0;
    }
    if (sh_rest_f && sh_dim > 0u) {
        for (uint32_t k = 0u; k < sh_dim; ++k) {
            const float v0 = sh_rest_f[0u * sh_rest_coeffs_stride + k];
            const float v1 = sh_rest_f[1u * sh_rest_coeffs_stride + k];
            const float v2 = sh_rest_f[2u * sh_rest_coeffs_stride + k];
            for (int r = 0; r < 3; ++r) {
                sh_rest_f[uint32_t(r) * sh_rest_coeffs_stride + k] =
                    J[r][0] * v0 + J[r][1] * v1 + J[r][2] * v2;
            }
        }
    }
}

std::array<double, 9> PpispState::photo_init_from_gain(const std::array<float, 3>& gain) {
    double made[3]{};
    double sum = 0.0;
    for (int c = 0; c < 3; ++c) {
        const double g = std::max(double(gain[c]), 1.0e-4);
        made[c] = std::pow(g, -1.0 / 2.2);
        sum += made[c];
    }
    const double red = made[0] / sum - 1.0 / 3.0;
    const double green = made[1] / sum - 1.0 / 3.0;
    const double a = kColorStrengths[3][0];
    const double b = kColorStrengths[3][1];
    const double c = kColorStrengths[3][2];
    const double det = a * c - b * b;
    return {
        std::log2(sum / 3.0),
        0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
        (c * red - b * green) / det,
        (a * green - b * red) / det,
    };
}

std::array<double, 8> PpispState::color_homography(const double offsets8[8]) {
    const auto o = apply_color_strengths(offsets8);
    constexpr double third = 1.0 / 3.0;
    const Vec3d blue{o[0], o[1], 1.0};
    const Vec3d red{1.0 + o[2], o[3], 1.0};
    const Vec3d green{o[4], 1.0 + o[5], 1.0};
    const Vec3d gray{third + o[6], third + o[7], 1.0};
    const double by_blue = vol_d(gray, red, green);
    const double denom = (std::abs(by_blue) > 1.0e-12) ? by_blue : 1.0e-12;
    return {
        blue.x, blue.y,
        red.x, red.y,
        green.x, green.y,
        vol_d(blue, gray, green) / denom,
        vol_d(blue, red, gray) / denom,
    };
}

std::array<double, 4> PpispState::curve_params(const double* lens27, uint32_t c) {
    const size_t k = 15 + size_t(c) * 4u;
    return {
        0.3 + softplus_d(lens27[k + 0]),
        0.3 + softplus_d(lens27[k + 1]),
        0.1 + softplus_d(lens27[k + 2]),
        sigmoid_d(lens27[k + 3]),
    };
}

void PpispState::clear() {
    num_photos_ = 0u;
    num_lenses_ = 0u;
    usual_lens_ = 0u;
    step_count_ = 0u;
    view_to_photo_.clear();
    view_to_lens_.clear();
    view_parts_.clear();
    params_.clear();
    moments_.clear();
    squares_.clear();
    pending_grad_.clear();
    pending_count_ = 0u;
}

void PpispState::init(
    const std::vector<uint32_t>& view_to_photo,
    const std::vector<uint32_t>& view_to_lens,
    const std::vector<std::array<float, 3>>& init_photo_gains,
    const std::vector<PpispViewPart>& view_parts) {
    clear();
    if (view_to_photo.empty() || view_to_photo.size() != view_to_lens.size()) return;
    view_to_photo_ = view_to_photo;
    view_to_lens_ = view_to_lens;
    view_parts_.resize(view_to_photo.size());
    const size_t n_parts = std::min(view_parts.size(), view_parts_.size());
    for (size_t i = 0; i < n_parts; ++i) {
        view_parts_[i] = view_parts[i];
    }

    uint32_t max_p = 0u, max_l = 0u;
    std::unordered_map<uint32_t, uint32_t> lens_counts;
    for (size_t i = 0; i < view_to_photo_.size(); ++i) {
        max_p = std::max(max_p, view_to_photo_[i]);
        max_l = std::max(max_l, view_to_lens_[i]);
        lens_counts[view_to_lens_[i]]++;
    }
    num_photos_ = max_p + 1u;
    num_lenses_ = max_l + 1u;
    uint32_t best_cnt = 0u;
    usual_lens_ = 0u;
    for (const auto& [lid, cnt] : lens_counts) {
        if (cnt > best_cnt || (cnt == best_cnt && lid < usual_lens_)) {
            best_cnt = cnt;
            usual_lens_ = lid;
        }
    }

    const size_t total = size_t(num_photos_) * kPhotoParams + size_t(num_lenses_) * kLensParams;
    params_.assign(total, 0.0);
    for (uint32_t p = 0u; p < num_photos_; ++p) {
        if (p < init_photo_gains.size()) {
            const auto& g = init_photo_gains[p];
            if (std::abs(g[0] - 1.0f) > 1.0e-4f ||
                std::abs(g[1] - 1.0f) > 1.0e-4f ||
                std::abs(g[2] - 1.0f) > 1.0e-4f) {
                const auto init_p = photo_init_from_gain(g);
                for (uint32_t k = 0u; k < kPhotoParams; ++k) {
                    params_[size_t(p) * kPhotoParams + k] = init_p[k];
                }
            }
        }
    }
    const auto pl = plain_lens_params();
    const size_t lens_base = size_t(num_photos_) * kPhotoParams;
    for (uint32_t l = 0u; l < num_lenses_; ++l) {
        std::copy(pl.begin(), pl.end(), params_.begin() + static_cast<std::ptrdiff_t>(lens_base + size_t(l) * kLensParams));
    }

    moments_.assign(total, 0.0);
    squares_.assign(total, 0.0);
    pending_grad_.assign(total, 0.0);
    pending_count_ = 0u;
}

PpispLook PpispState::view_look(uint32_t view_idx, bool include_vignette) const {
    PpispLook out{};
    if (!enabled()) {
        out.exposure = 1.0f;
        out.color = {0, 0, 1, 0, 0, 1, 1, 1};
        for (int c = 0; c < 3; ++c) {
            out.curve[c * 4 + 0] = 1.0f;
            out.curve[c * 4 + 1] = 1.0f;
            out.curve[c * 4 + 2] = 1.0f;
            out.curve[c * 4 + 3] = 0.5f;
        }
        return out;
    }
    const uint32_t vi = std::min(view_idx, num_views() - 1u);
    const uint32_t pi = view_to_photo_[vi];
    const uint32_t li = view_to_lens_[vi];
    const double* pp = params_.data() + size_t(pi) * kPhotoParams;
    const double* lp = params_.data() + size_t(num_photos_) * kPhotoParams + size_t(li) * kLensParams;
    out.exposure = static_cast<float>(std::exp2(pp[0]));
    if (include_vignette) {
        for (int k = 0; k < 15; ++k) out.vignette[k] = static_cast<float>(lp[k]);
    }
    const auto hom = color_homography(pp + 1);
    for (int k = 0; k < 8; ++k) out.color[k] = static_cast<float>(hom[k]);
    for (uint32_t c = 0u; c < 3u; ++c) {
        const auto cv = curve_params(lp, c);
        for (int k = 0; k < 4; ++k) out.curve[c * 4u + k] = static_cast<float>(cv[k]);
    }
    return out;
}

PpispLook PpispState::average_look() const {
    PpispLook out{};
    if (!enabled()) return view_look(0u, false);
    double mean_p[kPhotoParams]{};
    for (uint32_t p = 0u; p < num_photos_; ++p) {
        const double* pp = params_.data() + size_t(p) * kPhotoParams;
        for (uint32_t k = 0u; k < kPhotoParams; ++k) mean_p[k] += pp[k] / double(num_photos_);
    }
    const double* lp = params_.data() + size_t(num_photos_) * kPhotoParams + size_t(usual_lens_) * kLensParams;
    out.exposure = static_cast<float>(std::exp2(mean_p[0]));
    // Vignetting intentionally zeroed for novel/exported views.
    const auto hom = color_homography(mean_p + 1);
    for (int k = 0; k < 8; ++k) out.color[k] = static_cast<float>(hom[k]);
    for (uint32_t c = 0u; c < 3u; ++c) {
        const auto cv = curve_params(lp, c);
        for (int k = 0; k < 4; ++k) out.curve[c * 4u + k] = static_cast<float>(cv[k]);
    }
    return out;
}

PpispUniforms PpispState::make_uniforms(uint32_t view_idx, uint32_t width, uint32_t height) const {
    PpispUniforms u{};
    const auto lk = view_look(view_idx, true);
    u.exposure = lk.exposure;
    std::copy(lk.vignette.begin(), lk.vignette.end(), u.vignette);
    std::copy(lk.color.begin(), lk.color.end(), u.color);
    std::copy(lk.curve.begin(), lk.curve.end(), u.curve);
    u.width = width;
    u.height = height;
    if (view_idx < view_parts_.size() && view_parts_[view_idx].is_fisheye) {
        const auto& vp = view_parts_[view_idx];
        const float sx = (vp.cut_size[0] > 0.0f) ? (float(width) / vp.cut_size[0]) : 1.0f;
        const float sy = (vp.cut_size[1] > 0.0f) ? (float(height) / vp.cut_size[1]) : 1.0f;
        u.is_fisheye = 1u;
        std::copy(vp.turn.begin(), vp.turn.end(), u.turn);
        u.focal[0] = vp.focal[0] * sx; u.focal[1] = vp.focal[1] * sy;
        u.center[0] = vp.center[0] * sx; u.center[1] = vp.center[1] * sy;
        u.lens_focal[0] = vp.lens_focal[0]; u.lens_focal[1] = vp.lens_focal[1];
        u.lens_center[0] = vp.lens_center[0]; u.lens_center[1] = vp.lens_center[1];
        u.distortion[0] = vp.distortion[0]; u.distortion[1] = vp.distortion[1];
        u.lens_size[0] = vp.lens_size[0]; u.lens_size[1] = vp.lens_size[1];
    } else {
        u.is_fisheye = 0u;
        u.turn[0] = 1.0f; u.turn[4] = 1.0f; u.turn[8] = 1.0f;
    }
    return u;
}

void PpispState::chain_rule(
    const double sums36[36],
    const double photo9[9],
    const double lens27[27],
    double out_photo9[9],
    double out_lens27[27]) {
    // Exposure: d(exp2(e))/de = exp2(e) * ln(2).
    out_photo9[0] = sums36[0] * std::exp2(photo9[0]) * std::log(2.0);
    // Color homography: central finite difference over the 8 offsets (matches PPISP.swift).
    constexpr double kEps = 1.0e-4;
    for (int k = 1; k < 9; ++k) {
        double more[8], less[8];
        std::copy(photo9 + 1, photo9 + 9, more);
        std::copy(photo9 + 1, photo9 + 9, less);
        more[k - 1] += kEps;
        less[k - 1] -= kEps;
        const auto hp = color_homography(more);
        const auto hm = color_homography(less);
        double acc = 0.0;
        for (int j = 0; j < 8; ++j) acc += sums36[16 + j] * (hp[j] - hm[j]) / (2.0 * kEps);
        out_photo9[k] = acc;
    }
    // Vignetting: direct identity mapping.
    for (int k = 0; k < 15; ++k) out_lens27[k] = sums36[1 + k];
    // Tone curve: softplus' = sigmoid for toe/shoulder/gamma; sigmoid' = s*(1-s) for center.
    for (int c = 0; c < 3; ++c) {
        const size_t k = 15 + c * 4;
        const size_t s = 24 + c * 4;
        const double ctr = sigmoid_d(lens27[k + 3]);
        out_lens27[k + 0] = sums36[s + 0] * sigmoid_d(lens27[k + 0]);
        out_lens27[k + 1] = sums36[s + 1] * sigmoid_d(lens27[k + 1]);
        out_lens27[k + 2] = sums36[s + 2] * sigmoid_d(lens27[k + 2]);
        out_lens27[k + 3] = sums36[s + 3] * ctr * (1.0 - ctr);
    }
}

void PpispState::accumulate_gpu_sums(const float* sums_buf, uint32_t num_groups, uint32_t view_idx) {
    if (!enabled() || !sums_buf || num_groups == 0u || view_idx >= view_to_photo_.size()) return;
    double sums36[36]{};
    for (uint32_t g = 0u; g < num_groups; ++g) {
        const float* row = sums_buf + size_t(g) * kSumsPerGroup;
        for (uint32_t k = 0u; k < kSumsPerGroup; ++k) sums36[k] += double(row[k]);
    }
    const uint32_t pi = view_to_photo_[view_idx];
    const uint32_t li = view_to_lens_[view_idx];
    const double* pp = params_.data() + size_t(pi) * kPhotoParams;
    const double* lp = params_.data() + size_t(num_photos_) * kPhotoParams + size_t(li) * kLensParams;
    double gp[kPhotoParams]{}, gl[kLensParams]{};
    chain_rule(sums36, pp, lp, gp, gl);

    double* p_dst = pending_grad_.data() + size_t(pi) * kPhotoParams;
    for (uint32_t k = 0u; k < kPhotoParams; ++k) p_dst[k] += gp[k];
    double* l_dst = pending_grad_.data() + size_t(num_photos_) * kPhotoParams + size_t(li) * kLensParams;
    for (uint32_t k = 0u; k < kLensParams; ++k) l_dst[k] += gl[k];
    pending_count_ += 1u;
}

void PpispState::discard_pending_grads() {
    if (!pending_grad_.empty()) std::fill(pending_grad_.begin(), pending_grad_.end(), 0.0);
    pending_count_ = 0u;
}

void PpispState::apply_regularization(std::vector<double>& grad) const {
    const double n = static_cast<double>(num_photos_);
    const double l = static_cast<double>(num_lenses_);
    const size_t lens_base = size_t(num_photos_) * kPhotoParams;

    double mean_p[kPhotoParams]{};
    for (uint32_t i = 0u; i < num_photos_; ++i) {
        for (uint32_t k = 0u; k < kPhotoParams; ++k) {
            mean_p[k] += params_[size_t(i) * kPhotoParams + k] / n;
        }
    }
    const double exp_reg = smooth_abs_slope(mean_p[0], 0.1) / n;
    const auto mean_off = apply_color_strengths(mean_p + 1);
    double mean_off_slope[8]{};
    for (int k = 0; k < 8; ++k) mean_off_slope[k] = smooth_abs_slope(mean_off[k], 0.005) / n / 8.0;
    const auto color_reg = apply_color_strengths(mean_off_slope);

    for (uint32_t i = 0u; i < num_photos_; ++i) {
        grad[size_t(i) * kPhotoParams] += exp_reg;
        for (int k = 0; k < 8; ++k) grad[size_t(i) * kPhotoParams + 1 + k] += color_reg[k];
    }

    for (uint32_t li = 0u; li < num_lenses_; ++li) {
        const size_t at = lens_base + size_t(li) * kLensParams;
        // Channel consistency across RGB for vignette (5 params/ch) and tone curve (4 params/ch).
        const struct { size_t off; uint32_t count; double weight; } groups[2] = {
            {at, 5u, 0.1},
            {at + 15u, 4u, 0.1},
        };
        for (const auto& grp : groups) {
            for (uint32_t k = 0u; k < grp.count; ++k) {
                double vals[3]{};
                double mean = 0.0;
                for (uint32_t c = 0u; c < 3u; ++c) {
                    vals[c] = params_[grp.off + c * grp.count + k];
                    mean += vals[c];
                }
                mean /= 3.0;
                const double scale = grp.weight * (2.0 / 3.0) / (l * double(grp.count));
                for (uint32_t c = 0u; c < 3u; ++c) {
                    grad[grp.off + c * grp.count + k] += scale * (vals[c] - mean);
                }
            }
        }
        // Vignette center L2 prior and non-positive radial falloff hinge penalty.
        for (uint32_t c = 0u; c < 3u; ++c) {
            for (uint32_t k = 0u; k < 2u; ++k) {
                grad[at + c * 5u + k] += 0.02 * 2.0 * params_[at + c * 5u + k] / (3.0 * l);
            }
            for (uint32_t k = 2u; k < 5u; ++k) {
                if (params_[at + c * 5u + k] > 0.0) {
                    grad[at + c * 5u + k] += 0.01 / (9.0 * l);
                }
            }
        }
    }
}

void PpispState::step_adam(double lr) {
    if (!enabled() || pending_count_ == 0u) return;
    const double inv_n = 1.0 / double(pending_count_);
    for (size_t i = 0; i < pending_grad_.size(); ++i) pending_grad_[i] *= inv_n;
    apply_regularization(pending_grad_);

    step_count_ += 1u;
    const double bc1 = 1.0 - std::pow(0.9, double(step_count_));
    const double bc2 = 1.0 - std::pow(0.999, double(step_count_));
    for (size_t i = 0; i < params_.size(); ++i) {
        const double g = pending_grad_[i];
        if (!std::isfinite(g)) continue;
        moments_[i] += 0.1 * (g - moments_[i]);
        squares_[i] += 0.001 * (g * g - squares_[i]);
        const double m_hat = moments_[i] / bc1;
        const double v_hat = squares_[i] / bc2;
        params_[i] -= lr * m_hat / (std::sqrt(std::max(v_hat, 0.0)) + 1.0e-15);
    }
    discard_pending_grads();
}

void PpispState::serialize(std::vector<uint8_t>& out_bytes) const {
    out_bytes.clear();
    if (!enabled()) return;
    const uint32_t header[4] = {num_photos_, num_lenses_, step_count_, static_cast<uint32_t>(params_.size())};
    const size_t vec_bytes = params_.size() * sizeof(double);
    out_bytes.resize(sizeof(header) + 3u * vec_bytes);
    uint8_t* dst = out_bytes.data();
    std::memcpy(dst, header, sizeof(header));
    dst += sizeof(header);
    std::memcpy(dst, params_.data(), vec_bytes); dst += vec_bytes;
    std::memcpy(dst, moments_.data(), vec_bytes); dst += vec_bytes;
    std::memcpy(dst, squares_.data(), vec_bytes);
}

bool PpispState::deserialize(const uint8_t* data, size_t size) {
    if (!enabled() || !data || size < 16u) return false;
    uint32_t header[4]{};
    std::memcpy(header, data, sizeof(header));
    if (header[0] != num_photos_ || header[1] != num_lenses_ || header[3] != params_.size()) return false;
    const size_t vec_bytes = params_.size() * sizeof(double);
    if (size != sizeof(header) + 3u * vec_bytes) return false;
    step_count_ = header[2];
    const uint8_t* src = data + sizeof(header);
    std::memcpy(params_.data(), src, vec_bytes); src += vec_bytes;
    std::memcpy(moments_.data(), src, vec_bytes); src += vec_bytes;
    std::memcpy(squares_.data(), src, vec_bytes);
    discard_pending_grads();
    return true;
}

}  // namespace igs_metal
