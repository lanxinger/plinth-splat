#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace igs_metal {

// Reserve space for decoded, oriented and encoded buffers plus ImageIO/depth
// scratch space. Unknown dimensions must never raise the concurrency limit.
inline uint64_t staging_photo_bytes(uint64_t width, uint64_t height) {
    constexpr uint64_t overhead = 32ull << 20;
    constexpr uint64_t max_bytes = std::numeric_limits<uint64_t>::max();
    if (!width || !height || width > (max_bytes - overhead) / 16 / height) return max_bytes;
    return std::max<uint64_t>(192ull << 20, overhead + 16 * width * height);
}

inline size_t staging_workers(size_t photos, size_t cpus, uint64_t physical,
                              uint64_t available, uint64_t largest_photo) {
    if (!photos) return 0;
    if (!largest_photo) return 1;
    // Keep headroom for the app, file cache and other unified-memory users.
    const uint64_t budget = std::min(physical / 8, available / 2);
    return std::max<size_t>(1, std::min<size_t>({12, photos, cpus, size_t(budget / largest_photo)}));
}

}  // namespace igs_metal
