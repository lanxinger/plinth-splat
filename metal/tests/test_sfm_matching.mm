#import <AppKit/AppKit.h>
#include <ColmapSparse.h>

#include <cstdio>
#include <filesystem>
#include <random>
#include <thread>
#include <vector>

extern "C" void plinth_set_verification_threads(cm_sparse_job*, uint32_t);

namespace fs = std::filesystem;

struct Progress {
    cm_sparse_job* job = nullptr;
    std::thread::id caller = std::this_thread::get_id();
    uint32_t next = 0;
    uint32_t cancel_at = 0;
    bool ordered = true;
};

static void progress(void* context, cm_sparse_stage stage, uint32_t completed, uint32_t total) {
    if (stage != CM_SPARSE_MATCHING) return;
    auto& p = *static_cast<Progress*>(context);
    if (p.caller != std::this_thread::get_id() || completed != p.next || total != 28) p.ordered = false;
    ++p.next;
    if (completed == p.cancel_at) cm_sparse_job_cancel(p.job);
}

// Use a repeatable texture and one featureless image. Exercise both queued
// estimates and empty pairs without requiring a reconstructable scene.
static bool run(const fs::path& dir, const char* metallib, uint32_t threads, uint32_t cancel_at) {
    const auto texture = dir / "texture.png";
    const auto blank = dir / "blank.png";
    const auto output = dir / "result";
    std::vector<cm_sparse_image> images;
    cm_sparse_camera camera{1, CM_SPARSE_PINHOLE, 256, 256, {250, 250, 128, 128}};
    for (int i = 0; i < 8; ++i) {
        images.push_back({i == 3 ? blank.c_str() : texture.c_str(), camera});
    }

    auto options = cm_sparse_default_options();
    options.num_threads = threads > 4 ? 4 : threads;
    options.sequential_overlap = 7;
    Progress p;
    p.cancel_at = cancel_at;
    char error[512] = {};
    if (cm_sparse_job_create(images.data(), images.size(), &options, output.c_str(),
                             metallib, &p.job, error, sizeof(error)) != CM_SPARSE_SUCCESS) {
        std::fprintf(stderr, "%s\n", error);
        return false;
    }
    plinth_set_verification_threads(p.job, threads);
    cm_sparse_result result{};
    const auto status = cm_sparse_job_run(p.job, progress, &p, &result);
    const bool ok = status == CM_SPARSE_CANCELLED && p.ordered &&
                    p.next == cancel_at + 1 && !fs::exists(output);
    if (!ok) std::fprintf(stderr, "Matching stopped at %u (%s)\n", p.next, cm_sparse_job_error(p.job));
    cm_sparse_job_destroy(p.job);
    return ok;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc != 2) return 1;
        const auto dir = fs::temp_directory_path() / NSUUID.UUID.UUIDString.UTF8String;
        if (!fs::create_directory(dir)) return 1;
        NSBitmapImageRep* image = [[NSBitmapImageRep alloc] initWithBitmapDataPlanes:nil
            pixelsWide:256 pixelsHigh:256 bitsPerSample:8 samplesPerPixel:1 hasAlpha:NO isPlanar:NO
            colorSpaceName:NSDeviceWhiteColorSpace bytesPerRow:256 bitsPerPixel:8];
        bool ok = image != nil;
        std::mt19937 rng(42);
        for (NSString* name in @[@"blank.png", @"texture.png"]) {
            if (!ok) break;
            const bool blank = [name isEqualToString:@"blank.png"];
            auto* pixels = image.bitmapData;
            for (int i = 0; i < 256 * 256; ++i) pixels[i] = blank ? 0 : rng() & 255;
            NSData* png = [image representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
            ok = [png writeToFile:[NSString stringWithUTF8String:(dir / name.UTF8String).c_str()] atomically:YES];
        }
        // Stop with workers in flight, then drain the last partial window.
        ok = ok && run(dir, argv[1], 8, 3) && run(dir, argv[1], 8, 28)
                && run(dir, argv[1], 4, 3) && run(dir, argv[1], 4, 28) && run(dir, argv[1], 1, 28);
        fs::remove_all(dir);
        return ok ? 0 : 1;
    }
}
