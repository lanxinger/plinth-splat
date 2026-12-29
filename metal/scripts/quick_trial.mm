// One fresh Studio session for benchmark_quick.py. No viewport, export or checkpoints.
#import "metal/studio/Bridge/IGSStudioEngine.h"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    @autoreleasepool {
        if (argc != 7) {
            std::fprintf(stderr, "Usage: instantgs-quick-trial SCENE OUT SEED SHUFFLE PRUNE_FRACTION MULTIVIEW\n");
            return 2;
        }
        NSError* error = nil;
        NSString* dir = NSProcessInfo.processInfo.arguments.firstObject.stringByDeletingLastPathComponent;
        auto engine = [[IGSStudioEngine alloc] initWithMetallibPath:
            [dir stringByAppendingPathComponent:@"instantgs_metal.metallib"] error:&error];
        auto cfg = [IGSTrainConfig new];
        cfg.sourcePath = [NSString stringWithUTF8String:argv[1]];
        cfg.outputDir = [NSString stringWithUTF8String:argv[2]];
        cfg.iterations = 3000;
        cfg.resolution = -2;
        cfg.maxGaussians = 500000;
        cfg.qualityPreset = 0;
        cfg.progressive = YES;
        cfg.useBilaGrid = NO;
        cfg.exifExposure = YES;
        cfg.depthsDir = @"none";
        cfg.masksDir = @"none";
        cfg.visualHullCull = YES;
        cfg.evalSplit = YES;
        cfg.evalEvery = 0;
        cfg.trainingSeed = uint32_t(std::strtoul(argv[3], nullptr, 10));
        cfg.shuffleViews = std::atoi(argv[4]) != 0;
        cfg.optimizerPruneFraction = std::strtof(argv[5], nullptr);
        cfg.multiviewError = std::atoi(argv[6]) != 0;
        if (!engine || ![engine startTrainingWithConfig:cfg error:&error]) {
            NSLog(@"%@", error);
            return 1;
        }
        auto before = [engine currentSnapshot];
        for (NSString* path in [engine trainViewImagePaths])
            std::printf("TRAIN %s\n", path.lastPathComponent.UTF8String);
        for (IGSPhotoDiagnostic* photo in [engine currentViewDiagnostics])
            if (photo.status == 4) std::printf("TEST %s\n", photo.fileName.UTF8String);
        // Interactive Studio synchronizes the GPU every four training steps.
        IGSTrainingSnapshot* s = nil;
        for (uint32_t i = 0; i < cfg.iterations; i += 4) {
            @autoreleasepool {
                s = [engine stepTraining:4 error:&error];
                if (!s || s.iteration != i + 4) {
                    NSLog(@"Training stopped at %u: %@", s.iteration, error);
                    return 1;
                }
            }
        }
        if (!s.isFinished || s.lastEvalIter != cfg.iterations) return 1;
        std::printf("SCORE %u %u %ld %ld %.9f %.9f %.6f\n", before.gaussianCount, s.gaussianCount,
                    long(s.cameraCount), long(s.testCameraCount), s.lastEvalPSNR, s.lastEvalSSIM, s.elapsedSec);
    }
}
