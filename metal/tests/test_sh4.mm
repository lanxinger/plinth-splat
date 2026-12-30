#include "metal/common/exporters.h"
#include "metal/common/sh_rest_codes.h"
#include "metal/common/sh_rotation.h"
#include "metal/rasterizer/metal_rasterizer.h"
#include "metal/training/metal_densification.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <unistd.h>

namespace {
using namespace igs_metal;
using Vec = std::array<double, 3>;
namespace fs = std::filesystem;

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

// Use associated Legendre polynomials as an independent reference for the
// Cartesian polynomials in the renderer and editor.
double basis(int order, Vec p) {
    const double z = p[2] / std::hypot(p[0], p[1], p[2]);
    const int m = std::abs(order);
    const double angle = m * std::atan2(p[1], p[0]);
    double prev = 0, cur = 1;
    for (int i = 1; i <= m; ++i) cur *= -(2*i - 1) * std::sqrt(1 - z*z);
    for (int l = m + 1; l <= 4; ++l) {
        const double next = ((2*l - 1) * z * cur - (l + m - 1) * prev) / (l - m);
        prev = cur;
        cur = next;
    }
    const double norm = std::sqrt((m ? 2 : 1) * 9 / (4 * M_PI) * std::tgamma(5-m) / std::tgamma(5+m));
    return norm * cur * (order < 0 ? std::sin(angle) : std::cos(angle));
}

double color(const float* sh, Vec p) {
    double sum = 0;
    for (int m = -4; m <= 4; ++m) sum += sh[19+m] * basis(m, p);
    return sum;
}

void test_sh4_decimation(MetalContext& ctx, const fs::path& dir) {
    // At 4096 splats the palette and decimation code take the Metal path.
    // Only the last term varies, so dropping it would merge the two colors.
    constexpr size_t count = 4096, target = 1024;
    std::vector<float> xyz(count*3), sc(count*3, -3), q(count*4), op(count, 1);
    std::vector<float> dc(count*3), rest(count*72);
    for (size_t i = 0; i < count; ++i) {
        xyz[3*i] = (float(i) + 0.5f) / count;  // Leave room for position quantization at x = 0.5.
        q[4*i] = 1.f;
        rest[i*72+71] = i < count/2 ? -0.5f : 0.5f;
    }
    ExportGaussianData data{count, 4, xyz.data(), sc.data(), q.data(), op.data(), dc.data(), rest.data(), {}};
    OwnedGaussianData cpu, gpu;
    decimate_gaussians(data, target, cpu);
    decimate_gaussians(data, target, gpu, &ctx);
    check(cpu.sh_degree == 4 && gpu.sh_degree == 4 && gpu.sh_rest_f.size() == target*72 &&
          cpu.sh_rest_f.size() == gpu.sh_rest_f.size(), "SH4 decimation size");
    for (size_t i = 0; i < cpu.sh_rest_f.size(); ++i)
        check(std::abs(cpu.sh_rest_f[i]-gpu.sh_rest_f[i]) < 1e-5f, "SH4 decimation coefficients");
    check(std::abs(gpu.sh_rest_f.back() - 0.5f) < 1e-5f, "SH4 decimation lost final term");

    const auto path = (dir/"palette.sog").string();
    export_sog(path, data, {16, 1, &ctx});
    OwnedGaussianData decoded;
    load_sog(path, decoded);
    check(decoded.sh_degree == 4 && decoded.sh_rest_f.size() == rest.size(), "SH4 palette size");
    for (size_t i = 0; i < count; ++i) {
        const float expected = decoded.means3D[3*i] < 0.5f ? -0.5f : 0.5f;
        check(std::abs(decoded.sh_rest_f[i*72+71]-expected) < 0.01f, "SH4 palette lost final term");
    }
}

void test_optimizer_scene_changes(MetalContext& ctx, const fs::path& dir) {
    constexpr uint32_t W = 32, H = 24;
    std::vector<float> xyz(8*3), sc(8*3, -2.f), q(8*4), op(8, 1.f), dc(8*3), rest(8*45);
    for (int i = 0; i < 8; ++i) {
        xyz[3*i] = .12f * (i - 4);
        xyz[3*i+2] = 2.f;
        q[4*i] = 1.f;
    }
    GaussianScene scene{8, 3, 1.f, xyz.data(), sc.data(), q.data(), op.data(), dc.data(), nullptr, 0, rest.data()};
    CameraParams cam{};
    cam.viewmatrix[0] = cam.viewmatrix[5] = cam.viewmatrix[10] = cam.viewmatrix[15] = 1;
    cam.tan_fovx = cam.tan_fovy = .8f;
    MetalBuffer target = ctx.make_buffer(3*W*H);
    std::memset(target.data(), 91, target.size_bytes());
    MetalRasterizer rast(ctx);
    rast.upload_gaussians(scene);
    MetalTrainer tr(ctx, rast);
    auto batch = [&] {
        tr.train_batch_step_ex({cam, cam}, {&target, &target}, {W, W}, {H, H}, {}, {}, {}, {});
    };
    batch();
    // Both layouts require 360 higher-order SH values, but different geometry.
    scene.count = 5;
    scene.sh_degree = 4;
    rast.upload_gaussians(scene);
    tr.train_step(cam, W, H, {}, target, {}, {});
    check(tr.step() == 1 && tr.m_means3D_buf().size_bytes() == 5*3*sizeof(float),
          "SH3 to SH4 replacement did not reset the optimizer");
    scene.count = 8;
    scene.sh_degree = 3;
    rast.upload_gaussians(scene);
    batch();
    check(tr.step() == 1 && tr.m_means3D_buf().size_bytes() == 8*3*sizeof(float),
          "SH4 to SH3 batch replacement did not resize geometry");
    rast.upload_gaussians(scene);
    bool rejected = false;
    try { tr.save_optimizer_state((dir/"stale.bin").string()); }
    catch (const std::runtime_error&) { rejected = true; }
    check(rejected && !fs::exists(dir/"stale.bin"), "saved optimizer state for a previous scene");
    rast.set_sh_degree(0);
    batch();
    const auto* grad = tr.grad_sh_rest_buf().data_as<float>();
    check(tr.step() == 1 && std::all_of(grad, grad + rest.size(), [](float x) { return x == 0.f; }),
          "same-layout reupload retained old state or inactive gradients");
    rast.set_sh_degree(1);
    batch();
    grad = tr.grad_sh_rest_buf().data_as<float>();
    check(tr.step() == 2 && std::any_of(grad, grad + rest.size(), [](float x) { return x != 0.f; }),
          "SH ramp reset the optimizer or skipped active gradients");
    // Pruning migrates the moments and must preserve the Adam step.
    DensityManager density(ctx, rast, tr);
    rast.opacities_buf().data_as<float>()[0] = -20.f;
    density.run_prune(.01f, 0.f);
    batch();
    check(rast.gaussian_count() == 7 && tr.step() == 3, "pruning discarded migrated optimizer state");
}

void test_streamed_ply(MetalContext& ctx, const fs::path& dir) {
    constexpr uint32_t P = 8192 + 5;  // A full batch and part of a packed SH block.
    std::vector<float> xyz(3*P), sc(3*P, -2), q(4*P), op(P), dc(3*P), rest(72*P), filter(P);
    for (size_t i = 0; i < P; ++i) {
        xyz[3*i] = float(i);
        dc[3*i+1] = float(i % 23) / 32;
        op[i] = float(i % 7) - 3;
        q[4*i] = 1;
        filter[i] = float(i % 11) * .001f;
        for (size_t j = 0; j < 72; ++j) rest[72*i+j] = float((i + j) % 31) / 64;
    }
    const auto path = (dir / "streamed.ply").string();
    const auto codes = quantize_sh_rest(rest.data(), P, 4);
    for (bool packed : {false, true}) {
        MetalRasterizer rast(ctx);
        GaussianScene scene{P, 4, 1, xyz.data(), sc.data(), q.data(), op.data(), dc.data()};
        if (packed) { scene.sh_rest_q = codes.data(); scene.sh_rest_q_bytes = codes.size(); }
        else scene.sh_rest_f = rest.data();
        rast.upload_gaussians(scene);
        if (!packed) rast.set_sh_degree(3);  // SH4 storage during warmup.
        rast.set_filter_3d_values(filter.data(), P);
        MetalTrainer trainer(ctx, rast);
        trainer.init_ppisp({0}, {0});
        trainer.mutable_ppisp_state().mutable_params()[0] = 0.5;
        OwnedGaussianData full, loaded;
        trainer.decimate_for_export(P, full);  // Full-resolution reference, with identical baking.
        trainer.export_ply(path, "checkpoint-42");
        std::string id;
        load_ply_gaussians(path, loaded, &id);
        check(id == "checkpoint-42" && loaded.count == P && loaded.sh_degree == full.sh_degree &&
              loaded.means3D == full.means3D && loaded.scales_raw == full.scales_raw &&
              loaded.rotations == full.rotations && loaded.opacities == full.opacities &&
              loaded.sh_dc == full.sh_dc && loaded.sh_rest_f == full.sh_rest_f,
              "Streamed PLY differs from full-scene export");
        check(!std::memcmp(dc.data(), rast.sh_dc_buf().data(), 3*P*sizeof(float)), "PLY changed training colors");
    }

    // Fail while producing the tail of a replacement file.
    bool failed = false;
    try {
        export_ply_chunks(path, P, 0, [&](uint32_t first, uint32_t n) {
            if (first) throw std::runtime_error("Simulated interruption");
            return ExportGaussianData{n, 0, xyz.data(), sc.data(), q.data(), op.data(), dc.data(), nullptr, {}};
        });
    } catch (const std::runtime_error&) { failed = true; }
    OwnedGaussianData previous;
    std::string id;
    load_ply_gaussians(path, previous, &id);
    check(failed && id == "checkpoint-42" && previous.count == P && previous.sh_degree == 4,
          "Interrupted PLY save replaced previous checkpoint");
    for (const auto& entry : fs::directory_iterator(dir))
        check(!entry.path().filename().string().starts_with(".igs-ply-"), "Stale PLY staging file");
}

void test_sh4(MetalContext& ctx, const fs::path& dir) {
    constexpr uint32_t P = 35, W = 80, H = 64;  // Include a partial second quantization block.
    std::vector<float> xyz(3*P), sc(3*P, -2.5f), q(4*P), op(P, 1.f);
    std::vector<float> dc(3*P), ref_dc(3*P), rest(72*P), proj(P*IGS_PROJ_GRAD_FIELDS);
    const Vec weights = {0.25, -0.5, 1};
    const ShRotation rot(4, {0.8, 0, 0.6, 0, 1, 0, -0.6, 0, 0.8});
    auto point = [&](int i) -> Vec { return {xyz[3*i], xyz[3*i+1], xyz[3*i+2]}; };
    for (int i = 0; i < int(P); ++i) {
        xyz[3*i] = (i%7 - 3) * .38f + .07f;
        xyz[3*i+1] = (i/7 - 2) * .41f + .09f;
        xyz[3*i+2] = 2 + i * .01f;
        q[4*i] = 1.f;
        const Vec p = point(i);
        const Vec rp = {0.8*p[0]+0.6*p[2], p[1], -0.6*p[0]+0.8*p[2]};
        for (int c = 0; c < 3; ++c) {
            float* row = rest.data() + (3*i+c)*24;
            for (int j = 15; j < 24; ++j) row[j] = ((11*i+5*c+3*j)%17-8) / 64.f;
            ref_dc[3*i+c] = float(color(row, p) * std::sqrt(4 * M_PI));
            proj[i*IGS_PROJ_GRAD_FIELDS + IGS_GRAD_COLOR_R + c] = weights[c];
        }
        float rotated[72];
        rot.apply(rest.data() + 72*i, rotated);
        for (int c = 0; c < 3; ++c) {
            check(std::abs(color(rotated+24*c, rp) - color(rest.data()+(3*i+c)*24, p)) < 1e-6,
                  "Rotating a scene changed its SH4 color");
        }
    }

    CameraParams cam{};
    cam.viewmatrix[0] = cam.viewmatrix[5] = cam.viewmatrix[10] = cam.viewmatrix[15] = 1;
    cam.tan_fovx = cam.tan_fovy = 0.8f;
    GaussianScene scene{P, 0, 1.f, xyz.data(), sc.data(), q.data(), op.data(), ref_dc.data()};
    MetalRasterizer rast(ctx);
    rast.upload_gaussians(scene);
    std::vector<float> expected, actual;
    rast.render_to_buffer(cam, W, H, {}, 1, expected);
    auto compare = [&](const float* image, float tol) {
        for (size_t i = 0; i < expected.size(); ++i)
            check(std::abs(expected[i] - image[i]) < tol, "Rendered SH4 color disagrees with reference");
    };
    scene.sh_degree = 4;
    scene.sh_dc = dc.data();
    scene.sh_rest_f = rest.data();
    rast.upload_gaussians(scene);
    rast.render_to_buffer(cam, W, H, {}, 1, actual);
    compare(actual.data(), 0.001f);
    const auto codes = quantize_sh_rest(rest.data(), P, 4);
    MetalBuffer packed;
    rast.quantize_sh_rest_gpu(packed);
    check(codes.size() == 64*75 && packed.size_bytes() == codes.size() &&
          !std::memcmp(packed.data(), codes.data(), codes.size()), "SH4 CPU/GPU quantization");
    std::vector<float> decoded;
    rast.decode_sh_rest(codes.data(), codes.size(), P, decoded);
    for (size_t i = 0; i < P; ++i)
        for (int j = 0; j < 24; ++j)
            for (int c = 0; c < 3; ++c)
                check(decoded[(i*24+j)*3+c] == rest[(3*i+c)*24+j], "SH4 GPU decoding");

    MetalBuffer projected, pred, gxyz, gsc, gq, gop, gdc, grest;
    projected.upload(ctx.mtl_device(), proj.data(), proj.size() * sizeof(float));
    for (bool quantized : {false, true}) {
        if (quantized) rast.switch_to_quantized_sh_rest();
        rast.forward_training(cam, W, H, {}, 1, pred);
        compare(pred.data_as<float>(), 0.001f);
        rast.backward_preprocess(cam, W, H, 1, projected, gxyz, gsc, gq, gop, gdc, grest);
        check(grest.size_bytes() == rest.size()*sizeof(float), "SH4 gradient buffer size");
        for (size_t i = 0; i < P; ++i) {
            const Vec p = point(i);
            auto loss = [&](Vec dir) {
                double sum = 0;
                for (int c = 0; c < 3; ++c) sum += weights[c]*color(rest.data()+(i*3+c)*24, dir);
                return sum;
            };
            for (int c = 0; c < 3; ++c) {
                for (int m = -4; m <= 4; ++m) {
                    const float grad = grest.data_as<float>()[(3*i+c)*24+19+m];
                    check(std::abs(grad - weights[c]*basis(m,p)) < 2e-5, "SH4 coefficient gradient");
                }
                Vec hi = p, lo = p;
                hi[c] += 1e-5;
                lo[c] -= 1e-5;
                const double fd = (loss(hi) - loss(lo)) / 2e-5;
                check(std::abs(gxyz.data_as<float>()[3*i+c] - fd) < 2e-5, "SH4 position gradient");
            }
        }
    }
    scene.compact_fp16 = true;
    scene.sh_rest_f = nullptr;
    scene.sh_rest_q = codes.data();
    scene.sh_rest_q_bytes = codes.size();
    rast.upload_gaussians(scene);
    rast.render_to_buffer(cam, W, H, {}, 1, actual);
    compare(actual.data(), 0.002f);
    std::vector<float> snapshot;
    rast.export_sh_rest(snapshot, true);
    check(snapshot == rest, "SH4 quantized snapshot");

    scene.compact_fp16 = false;
    scene.sh_rest_q = nullptr;
    scene.sh_rest_f = rest.data();
    rast.upload_gaussians(scene);
    MetalTrainer trainer(ctx, rast);
    trainer.set_fp16_sh_moments(true);
    trainer.export_sog((dir/"scene.sog").string());
    OwnedGaussianData scene_sog;
    load_sog((dir/"scene.sog").string(), scene_sog);
    check(scene_sog.sh_degree == 4 && scene_sog.sh_rest_f.size() == rest.size(), "SH4 SOG round trip");

    // Train past a 256-element dispatch boundary, then resume while only three bands are active.
    MetalBuffer target = ctx.make_buffer(expected.size()*sizeof(float));
    std::memset(target.data(), 0, target.size_bytes());
    trainer.train_step(cam, W, H, {}, target, {}, {});
    check(rast.sh_rest_f_buf().data_as<float>()[P*72-1] != rest.back(), "Adam missed final SH4 term");
    const auto& moment = trainer.m_sh_rest_buf();
    check(moment.size_bytes() == P * 72 * sizeof(uint16_t), "SH4 Adam storage");
    std::vector<uint16_t> before(moment.data_as<uint16_t>(), moment.data_as<uint16_t>() + P*72);
    rast.set_sh_degree(3);
    trainer.export_ply((dir/"early.ply").string());
    OwnedGaussianData early;
    load_ply_gaussians((dir/"early.ply").string(), early);
    for (size_t i = 0; i < P*3; ++i)
        for (size_t j = 0; j < 15; ++j)
            check(early.sh_rest_f[i*15+j] == rast.sh_rest_f_buf().data_as<float>()[i*24+j],
                  "SH4 warmup snapshot misaligned");
    const auto path = (dir/"optimizer.bin").string();
    trainer.save_optimizer_state(path);
    trainer.reset_optimizer();
    uint32_t degree = 0;
    check(trainer.load_optimizer_state(path, nullptr, &degree) && degree == 3 &&
          !std::memcmp(moment.data(), before.data(), moment.size_bytes()), "SH4 warmup checkpoint");
    TrainConfig cfg;
    cfg.max_sh_degree = 4;
    check(sh_degree_at_iter(550, cfg) == 3 && sh_degree_at_iter(750, cfg) == 4, "SH4 schedule");
    rast.set_sh_degree(4);
    cfg.iterations = 4000;
    apply_training_schedule(cfg);
    check(sh_degree_at_iter(1999, cfg) == 3 && sh_degree_at_iter(2000, cfg) == 4, "Quality SH4 schedule");
    // A degree-three upload must never let a later degree switch read beyond its buffer.
    scene.sh_rest_f = early.sh_rest_f.data();
    scene.sh_degree = 3;
    rast.upload_gaussians(scene);
    bool rejected = false;
    try { rast.set_sh_degree(4); } catch (const std::invalid_argument&) { rejected = true; }
    check(rejected && rast.sh_degree() == 3, "SH4 enabled on a narrow buffer");
}
} // namespace

int main() {
    const auto dir = fs::temp_directory_path() / ("plinth-sh4-" + std::to_string(getpid()));
    try {
        fs::create_directories(dir);
        MetalContext ctx;
        test_sh4(ctx, dir);
        test_streamed_ply(ctx, dir);
        test_sh4_decimation(ctx, dir);
        test_optimizer_scene_changes(ctx, dir);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "SH4 test: %s\n", e.what());
        fs::remove_all(dir);
        return 1;
    }
    fs::remove_all(dir);
}
