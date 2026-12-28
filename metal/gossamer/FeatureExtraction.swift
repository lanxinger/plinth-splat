import Foundation
import Metal

/// Feature positions depend on the matching resolution, not on the predicted poses.
/// The caller still owns the original PhotoSet for a full sequential retry.
enum PlinthFeatureExtraction {
    typealias Job = PlinthMatchJob<[Features]?>

    static func start(_ photos: PhotoSet, longestSide: Int, limit: Int, frames: Int) -> Job? {
        guard (1...1600).contains(longestSide), let snapshot = photos.cachedSnapshot() else {
            print("GOSSAMER_FEATURES sequential reason=unsupported-or-uncached")
            return nil
        }
        let all = Array(photos.infos.indices)
        let pixels = all.map {
            let size = photos.size($0, longestSide: longestSide)
            return size.width * size.height
        }.max() ?? 0
        let device = photos.processor.gpu.device
        let initial = device.currentAllocatedSize
        @Sendable func room(_ allocated: UInt64 = 0) -> Bool {
            PlinthCameraMemory.current.canOverlapFeatures(photos: all.count, pixels: pixels, limit: limit,
                                                          frames: frames, allocated: allocated)
        }
        guard room() else {
            print("GOSSAMER_FEATURES sequential reason=resources")
            return nil
        }

        let interrupted = Interruption.check
        print("GOSSAMER_FEATURES overlap photos=\(all.count) limit=\(limit)")
        return Job { check in
            // GPU.run checks this before resizing and before each SIFT pass.
            @Sendable func checkBatch() throws {
                try check()
                do { try interrupted() } catch { throw CancellationError() }
                let growth = max(0, device.currentAllocatedSize - initial)
                guard room(UInt64(growth)) else { throw GossamerError.gpu("insufficient memory for concurrent SIFT") }
            }
            return try Interruption.$check.withValue(checkBatch) {
                try checkBatch()
                let gpu = try GPU(device: device)
                let local = try snapshot(gpu)
                let finder = try FeatureFinder(gpu: gpu)
                var found = [Features]()
                found.reserveCapacity(all.count)
                try local.resized(all, longestSide: longestSide) { batch in
                    found += try finder.find(batch.map(\.image), limit: limit)
                }
                guard found.count == all.count else { throw GossamerError.scene("incomplete SIFT batch") }
                return found
            }
        }
    }
}
