#include "metal/training/checkpoint.h"
#include "metal/training/metal_trainer.h"
#include "metal/training/training_schedule.h"

#include <filesystem>
#include <stdexcept>
#include <uuid/uuid.h>
#include <vector>

namespace igs_metal {
namespace fs = std::filesystem;

void save_training_checkpoint(const std::string& model_dir, uint32_t iteration,
                              const MetalTrainer& trainer, const ColmapScene& scene,
                              const TrainConfig& cfg, float compact_box_mult,
                              bool eval_split, bool save_resume) {
    uuid_t uuid;
    uuid_generate_random(uuid);
    uuid_string_t id;
    uuid_unparse_lower(uuid, id);

    const fs::path root(model_dir);
    const auto relative = fs::path("point_cloud") / ("iteration_" + std::to_string(iteration));
    const auto stage = root / (std::string(".igs-save-") + id);
    fs::create_directories(root);
    if (!fs::create_directory(stage)) throw std::runtime_error("Checkpoint staging directory exists");

    struct File {
        fs::path target, staged, previous;
        bool backed_up = false;
        bool published = false;
    };
    std::vector<File> files;
    std::error_code ec;
    try {
        save_instantgs_metadata(stage.string(), scene, compact_box_mult, cfg.white_background, eval_split);
        trainer.export_ply((stage / "point_cloud.ply").string(), save_resume ? id : "");
        if (save_resume) {
            trainer.save_optimizer_state((stage / "optimizer.bin").string(),
                (cfg.opt_poses || cfg.opt_pp) ? &scene.train_views : nullptr, &scene.train_views, id, eval_split);
        }

        // Stage on the destination volume so publication needs only renames.
        // Leave the previous checkpoint intact until every writer has closed.
        fs::create_directories(root / relative);
        auto add = [&](const fs::path& path) {
            const auto target = root / path;
            const auto status = fs::symlink_status(target);
            if (fs::exists(status) && !fs::is_regular_file(status))
                throw std::runtime_error("Refusing to replace non-file checkpoint target: " + target.string());
            files.push_back({target, stage / path.filename(), stage / ("old-" + path.filename().string())});
        };
        add("config.json");
        add("cameras.json");
        if (!scene.points_xyz.empty()) add("input.ply");
        // Even a PLY-only save must retire any prior optimizer at this iteration.
        add(relative / "optimizer.bin");
        add(relative / "point_cloud.ply");
        for (auto& file : files) {
            if (fs::exists(file.target)) {
                fs::rename(file.target, file.previous);
                file.backed_up = true;
            }
            if (fs::exists(file.staged)) {
                fs::rename(file.staged, file.target);
                file.published = true;
            }
        }
    } catch (...) {
        bool restored = true;
        for (auto it = files.rbegin(); it != files.rend(); ++it) {
            if (it->backed_up) fs::rename(it->previous, it->target, ec);
            else if (it->published) fs::remove(it->target, ec);
            if (ec) restored = false;
        }
        if (!restored)
            throw std::runtime_error("Checkpoint rollback incomplete. Recovery files retained at " + stage.string());
        fs::remove_all(stage, ec);
        throw;
    }
    fs::remove_all(stage, ec);
}

}  // namespace igs_metal
