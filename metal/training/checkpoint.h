#pragma once

#include <cstdint>
#include <string>

namespace igs_metal {

class MetalTrainer;
struct ColmapScene;
struct TrainConfig;

// Publish only the files owned by this checkpoint. Other iterations and
// unrelated files in the destination must survive both success and failure.
void save_training_checkpoint(const std::string& model_dir, uint32_t iteration,
                              const MetalTrainer& trainer, const ColmapScene& scene,
                              const TrainConfig& cfg, float compact_box_mult,
                              bool eval_split, bool save_resume);

}  // namespace igs_metal
