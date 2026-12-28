#include "metal/cli/staging_concurrency.h"

#include <iostream>

int main() {
    using namespace igs_metal;
    constexpr uint64_t gb = 1ull << 30;
    const auto normal = staging_photo_bytes(4032, 3024);
    const auto large = staging_photo_bytes(8064, 6048);
    int failures = 0;
    auto check = [&](size_t expected, size_t count, size_t cpu, uint64_t physical,
                     uint64_t available, uint64_t bytes) {
        const auto actual = staging_workers(count, cpu, physical, available, bytes);
        if (actual != expected) {
            std::cerr << "Expected " << expected << " workers, got " << actual << "\n";
            ++failures;
        }
    };
    check(0, 0, 12, 24 * gb, 12 * gb, normal);
    check(3, 3, 12, 24 * gb, 12 * gb, normal);
    check(6, 90, 6, 24 * gb, 12 * gb, normal);
    check(12, 90, 32, 64 * gb, 32 * gb, normal);
    check(12, 90, 12, 24 * gb, 12 * gb, normal);
    check(3, 90, 12, 24 * gb, 12 * gb, large);
    check(4, 90, 12, 8 * gb, 6 * gb, normal);
    check(2, 90, 12, 24 * gb, gb, normal);
    check(1, 90, 12, 24 * gb, 0, normal);
    check(1, 90, 12, 24 * gb, 12 * gb, 0);
    check(1, 90, 12, 24 * gb, 12 * gb, staging_photo_bytes(0, 100));
    check(1, 90, 12, 24 * gb, 12 * gb, staging_photo_bytes(UINT64_MAX, UINT64_MAX));
    return failures != 0;
}
