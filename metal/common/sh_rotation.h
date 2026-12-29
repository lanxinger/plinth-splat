#pragma once

#include "metal/shaders/shader_types.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace igs_metal {

// Evaluates exact real SH basis functions matching metal/shaders/preprocess.metal.
inline void eval_sh_band_basis(int band, double x, double y, double z, double* out) {
    if (band == 1) {
        constexpr double c1 = 0.4886025119029199;
        out[0] = -c1 * y;
        out[1] =  c1 * z;
        out[2] = -c1 * x;
    } else if (band == 2) {
        const double xx = x * x, yy = y * y, zz = z * z;
        out[0] =  1.0925484305920792 * x * y;
        out[1] = -1.0925484305920792 * y * z;
        out[2] =  0.31539156525252005 * (2.0 * zz - xx - yy);
        out[3] = -1.0925484305920792 * x * z;
        out[4] =  0.5462742152960396 * (xx - yy);
    } else if (band == 3) {
        const double xx = x * x, yy = y * y, zz = z * z;
        out[0] = -0.5900435899266435 * y * (3.0 * xx - yy);
        out[1] =  2.890611442640554 * x * y * z;
        out[2] = -0.4570457994644658 * y * (4.0 * zz - xx - yy);
        out[3] =  0.3731763325901154 * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
        out[4] = -0.4570457994644658 * x * (4.0 * zz - xx - yy);
        out[5] =  1.445305721320277 * z * (xx - yy);
        out[6] = -0.5900435899266435 * x * (xx - 3.0 * yy);
    } else if (band == 4) {
        const double xx = x*x, yy = y*y, zz = z*z;
        out[0] =  2.5033429417967046  * x*y * (xx - yy);
        out[1] = -1.7701307697799304  * y*z * (3*xx - yy);
        out[2] =  0.9461746957575601  * x*y * (7*zz - 1);
        out[3] = -0.6690465435572892  * y*z * (7*zz - 3);
        out[4] =  0.10578554691520431 * (35*zz*zz - 30*zz + 3);
        out[5] = -0.6690465435572892  * x*z * (7*zz - 3);
        out[6] =  0.47308734787878004 * (xx - yy) * (7*zz - 1);
        out[7] = -1.7701307697799304  * x*z * (xx - 3*yy);
        out[8] =  0.6258357354491761  * (xx*xx + yy*yy - 6*xx*yy);
    }
}

// Computes exact orthogonal band rotation matrices M[band] such that c' = M * c
// satisfies sum c'_m Y_m(R d) == sum c_m Y_m(d) identically for all unit directions d.
inline void build_sh_rotation_band(int band, const std::array<double, 9>& R, double M[81]) {
    const int dim = 2 * band + 1;
    constexpr int N = 32;
    constexpr double kGolden = 2.39996322972865332;
    double A[9 * 9] = {};
    double B[9 * 9] = {};

    for (int k = 0; k < N; ++k) {
        const double z = 1.0 - 2.0 * (double(k) + 0.5) / double(N);
        const double r = std::sqrt(std::max(0.0, 1.0 - z * z));
        const double theta = kGolden * double(k);
        const double x = r * std::cos(theta);
        const double y = r * std::sin(theta);
        const double rx = R[0] * x + R[1] * y + R[2] * z;
        const double ry = R[3] * x + R[4] * y + R[5] * z;
        const double rz = R[6] * x + R[7] * y + R[8] * z;
        double y0[9] = {}, y1[9] = {};
        eval_sh_band_basis(band, x, y, z, y0);
        eval_sh_band_basis(band, rx, ry, rz, y1);
        for (int i = 0; i < dim; ++i) {
            for (int j = 0; j < dim; ++j) {
                A[i * dim + j] += y0[i] * y0[j];
                B[i * dim + j] += y0[i] * y1[j];
            }
        }
    }

    // Solve A * X = B via Gaussian elimination with partial pivoting (X = M^T).
    double aug[9][18] = {};
    for (int i = 0; i < dim; ++i) {
        for (int j = 0; j < dim; ++j) {
            aug[i][j] = A[i * dim + j];
            aug[i][dim + j] = B[i * dim + j];
        }
    }
    for (int col = 0; col < dim; ++col) {
        int piv = col;
        double best = std::fabs(aug[col][col]);
        for (int row = col + 1; row < dim; ++row) {
            if (std::fabs(aug[row][col]) > best) {
                best = std::fabs(aug[row][col]);
                piv = row;
            }
        }
        if (piv != col) {
            for (int j = 0; j < 2 * dim; ++j) std::swap(aug[col][j], aug[piv][j]);
        }
        const double d = aug[col][col];
        if (std::fabs(d) < 1e-12) continue;
        for (int j = col; j < 2 * dim; ++j) aug[col][j] /= d;
        for (int row = 0; row < dim; ++row) {
            if (row == col) continue;
            const double f = aug[row][col];
            for (int j = col; j < 2 * dim; ++j) aug[row][j] -= f * aug[col][j];
        }
    }
    // M = X^T -> M[m * dim + n] = X[n][m] = aug[n][dim + m].
    for (int m = 0; m < dim; ++m) {
        for (int n = 0; n < dim; ++n) {
            M[m * dim + n] = aug[n][dim + m];
        }
    }
}

// Compute each matrix once per scene edit, then apply it to all surviving points.
class ShRotation {
public:
    ShRotation(uint32_t degree, const std::array<double, 9>& rotation) : degree_(degree) {
        if (degree > IGS_SH_MAX_DEGREE) throw std::invalid_argument("Unsupported SH degree");
        for (uint32_t l = 1; l <= degree_; ++l) build_sh_rotation_band(l, rotation, matrices_[l - 1]);
    }

    void apply(const float* src, float* dst) const {
        const uint32_t stride = igs_sh_stride(degree_);
        for (int c = 0; c < 3; ++c, src += stride, dst += stride) {
            for (uint32_t l = 1; l <= degree_; ++l) {
                const uint32_t start = igs_sh_dim(l - 1);
                const uint32_t dim = 2 * l + 1;
                const double* matrix = matrices_[l - 1];
                for (uint32_t row = 0; row < dim; ++row) {
                    double sum = 0;
                    for (uint32_t col = 0; col < dim; ++col) {
                        sum += matrix[row * dim + col] * src[start + col];
                    }
                    dst[start + row] = static_cast<float>(sum);
                }
            }
            std::fill(dst + igs_sh_dim(degree_), dst + stride, 0.f);
        }
    }

private:
    uint32_t degree_;
    double matrices_[IGS_SH_MAX_DEGREE][81];
};

}  // namespace igs_metal
