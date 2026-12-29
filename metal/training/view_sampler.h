#pragma once

#include <algorithm>
#include <cstddef>
#include <numeric>
#include <random>
#include <vector>

namespace igs_metal {

// Shuffled passes restart at each resolution. A complete pass visits every
// training camera once, even when the pass ends in the middle of a batch.
class TrainingViewSampler {
public:
    explicit TrainingViewSampler(bool shuffle_passes = false) : shuffle_(shuffle_passes) {}

    size_t next(std::mt19937& rng, size_t count, int level) {
        if (!shuffle_) return std::uniform_int_distribution<size_t>(0, count - 1)(rng);
        if (level != level_ || order_.size() != count || cursor_ == count) {
            order_.resize(count);
            std::iota(order_.begin(), order_.end(), size_t{0});
            std::shuffle(order_.begin(), order_.end(), rng);
            cursor_ = 0;
            level_ = level;
        }
        return order_[cursor_++];
    }

    // Read-ahead must not advance the sampler or the background jitter RNG.
    template <class Visit>
    void preview_full_res(const std::mt19937& rng, size_t count, size_t batch, Visit visit) const {
        if (level_ == 0 && order_.size() == count && batch <= count - cursor_) {
            for (size_t i = 0; i < batch; ++i) visit(order_[cursor_ + i]);
            return;
        }
        auto preview = *this;
        auto next_rng = rng;
        for (size_t i = 0; i < batch; ++i) visit(preview.next(next_rng, count, 0));
    }

private:
    bool shuffle_;
    int level_ = -1;
    size_t cursor_ = 0;
    std::vector<size_t> order_;
};

}  // namespace igs_metal
