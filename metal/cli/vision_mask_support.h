#pragma once

#include "metal/cli/colmap_loader.h"

#include <algorithm>
#include <array>
#include <vector>

namespace igs_metal {

// Use only the training split. Sparse points need not cover a whole object, so
// they can identify safe interior samples but cannot define the outer boundary.
inline void find_vision_mask_support(std::vector<ColmapView>& views,
                                     const std::vector<float>& xyz) {
    const size_t n = xyz.size() / 3;
    if (n < 128 || views.size() < 8) return;
    auto can_vote = [&](size_t i) {
        return !views[i].vision_mask_missing && views[i].valid_pixels_quarter > 0;
    };
    size_t voters = 0;
    for (size_t i = 0; i < views.size(); ++i) {
        const auto& v = views[i];
        if (!v.mask_chw_quarter.valid() || v.width_quarter < 16 || v.height_quarter < 16 ||
            v.mask_chw_quarter.size_bytes() < size_t(v.width_quarter) * v.height_quarter ||
            v.source_frame_id >= 0 || v.use_alpha_mask || v.invert_mask) return;
        voters += can_vote(i);
    }
    if (voters < 8 || voters * 2 <= views.size()) return;

    // Bound the work on dense inputs. The quarter-size masks are already
    // undistorted and stay resident even in the streaming image cache.
    constexpr size_t budget = 65536;
    const size_t stride = (n + budget - 1) / budget;
    struct Vote { uint32_t seen = 0, inside = 0; };
    std::vector<Vote> votes((n + stride - 1) / stride);
    auto project = [&](const ColmapView& v, auto sample) {
        const auto& cam = v.camera;
        if (!(cam.tan_fovx > 0 && cam.tan_fovy > 0)) return;
        const auto* m = cam.viewmatrix;
        const auto* mask = v.mask_chw_quarter.data_as<uint8_t>();
        const auto w = v.width_quarter, h = v.height_quarter;
        const float fx = 0.5f * w / cam.tan_fovx, fy = 0.5f * h / cam.tan_fovy;
        const float cx = camera_cx_px(cam, w) + 0.5f, cy = camera_cy_px(cam, h) + 0.5f;
        for (size_t j = 0; j < votes.size(); ++j) {
            const auto* p = xyz.data() + 3 * j * stride;
            auto axis = [&](int a) { return m[a]*p[0] + m[a+4]*p[1] + m[a+8]*p[2] + m[a+12]; };
            const float z = axis(2);
            if (!(z > 0.05f)) continue;
            const float x = fx * (axis(0) / z) + cx, y = fy * (axis(1) / z) + cy;
            if (!(x >= 0 && x < w && y >= 0 && y < h)) continue;
            sample(votes[j], uint32_t(x), uint32_t(y), mask[size_t(y) * w + uint32_t(x)] > 127);
        }
    };
    for (size_t i = 0; i < views.size(); ++i) {
        if (!can_vote(i)) continue;
        project(views[i], [](Vote& vote, uint32_t, uint32_t, bool fg) {
            ++vote.seen;
            vote.inside += fg;
        });
    }

    constexpr uint32_t side = ColmapView::support_side;
    for (size_t i = 0; i < views.size(); ++i) {
        auto& v = views[i];
        const bool voted = can_vote(i);
        std::array<uint8_t, side * side> hit{};
        size_t visible = 0, covered = 0;
        project(v, [&](const Vote& vote, uint32_t x, uint32_t y, bool fg) {
            // Leave this camera out of the decision about its own mask.
            const auto seen = vote.seen - voted, inside = vote.inside - (voted && fg);
            if (seen < 6 || inside * 4 < seen * 3) return;
            ++visible;
            covered += fg;
            hit[(y * side / v.height_quarter) * side + x * side / v.width_quarter] = 1;
        });
        if (visible < 128 || (voted && covered * 10 >= visible)) continue;

        // Reject isolated projections and boundary cells. Do not invent a
        // replacement for a thin, occluded or poorly observed surface.
        std::vector<uint8_t> support(side * side);
        size_t kept = 0;
        for (uint32_t y = 1; y + 1 < side; ++y) {
            for (uint32_t x = 1; x + 1 < side; ++x) {
                const int cell = int(y * side + x);
                if (!hit[cell]) continue;
                int occupied = 0;
                for (int dy = -1; dy <= 1; ++dy)
                    for (int dx = -1; dx <= 1; ++dx)
                        occupied += hit[cell + dy * int(side) + dx];
                if (occupied >= 7) { support[cell] = 255; ++kept; }
            }
        }
        if (kept >= 16) v.interior_support = std::move(support);
    }
}

}  // namespace igs_metal
