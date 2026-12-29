#pragma once

#include <array>
#include <cmath>

namespace igs_metal {

// Forward projection into the original raster, shared by undistortion and LiDAR alignment.
inline void distort_normalized(int model_id, const std::array<double, 8>& d, double x, double y, double& xd, double& yd) {
    const double k1 = d[0], k2 = d[1], p1 = d[2], p2 = d[3];
    const double k3 = d[4], k4 = d[5], k5 = d[6], k6 = d[7];
    if (model_id == 2) {
        const double r2 = x * x + y * y;
        const double rad = 1.0 + k1 * r2;
        xd = x * rad;
        yd = y * rad;
    } else if (model_id == 3) {
        const double r2 = x * x + y * y;
        const double rad = 1.0 + k1 * r2 + k2 * r2 * r2;
        xd = x * rad;
        yd = y * rad;
    } else if (model_id == 4) {
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double rad = 1.0 + k1 * r2 + k2 * r4;
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    } else if (model_id == 6) {
        // FULL_OPENCV: rational radial model (k1..k6) + tangential (p1, p2).
        const double r2 = x * x + y * y;
        const double r4 = r2 * r2;
        const double r6 = r4 * r2;
        const double denom = 1.0 + k4 * r2 + k5 * r4 + k6 * r6;
        if (std::fabs(denom) < 1.0e-6) {
            xd = 1.0e9;
            yd = 1.0e9;
            return;
        }
        const double rad = (1.0 + k1 * r2 + k2 * r4 + k3 * r6) / denom;
        xd = x * rad + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
        yd = y * rad + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    } else if (model_id == 5 || model_id == 8 || model_id == 9) {
        // Equidistant fisheye: OPENCV_FISHEYE (5: k1..k4), SIMPLE_RADIAL_FISHEYE (8: k1), RADIAL_FISHEYE (9: k1,k2).
        const double r = std::sqrt(x * x + y * y);
        if (r < 1.0e-8) {
            xd = x;
            yd = y;
        } else {
            const double th = std::atan(r);
            const double th2 = th * th;
            const double th4 = th2 * th2;
            double poly = 1.0 + k1 * th2;
            if (model_id == 9) {
                poly += k2 * th4;
            } else if (model_id == 5) {
                const double th6 = th4 * th2;
                const double th8 = th4 * th4;
                poly += k2 * th4 + p1 * th6 + p2 * th8;
            }
            const double s = (th * poly) / r;
            xd = x * s;
            yd = y * s;
        }
    } else {
        xd = x;
        yd = y;
    }
}

}  // namespace igs_metal
