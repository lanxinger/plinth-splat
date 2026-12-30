import Foundation
import Metal

/// A single worker owns its Metal queue and scratch. The foreground PhotoSet
/// retains the ordinary stills for the existing sequential path on any failure.
final class PlinthFeatureExtraction {
    private let feed: PlinthBatchFeed<PhotoSet.Snapshot>
    private let job: PlinthMatchJob<[Features]?>

    init?(_ photos: PhotoSet, longestSide: Int, limit: Int, frames: Int) {
        guard (1...1600).contains(longestSide), let reserve = photos.pendingPhotoBytes else { return nil }
        let count = photos.infos.count
        let pixels = photos.infos.indices.map {
            let size = photos.size($0, longestSide: longestSide)
            return size.width * size.height
        }.max() ?? 0
        let device = photos.processor.gpu.device
        let initial = device.currentAllocatedSize
        guard PlinthCameraMemory.hasMetalHeadroom(allocated: initial,
                                                 recommended: device.recommendedMaxWorkingSetSize) else { return nil }
        let feed = PlinthBatchFeed<PhotoSet.Snapshot>(pendingPhotos: reserve)
        @Sendable func room() -> Bool {
            let pending = feed.pendingPhotos
            let growth = UInt64(max(0, device.currentAllocatedSize - initial))
            let decoded = reserve - min(reserve, pending)
            return PlinthCameraMemory.current.canOverlapFeatures(
                photos: count, pixels: pixels, limit: limit, frames: frames,
                allocated: growth - min(growth, decoded), pendingPhotos: pending)
        }
        guard room() else { return nil }

        self.feed = feed
        let interrupted = Interruption.check
        print("GOSSAMER_FEATURES overlap photos=\(count) limit=\(limit) pending_bytes=\(reserve)")
        job = PlinthMatchJob { check in
            @Sendable func checkBatch() throws {
                try check()
                do { try interrupted() } catch { throw CancellationError() }
                guard room() else { throw GossamerError.gpu("insufficient memory for concurrent SIFT") }
            }
            return try Interruption.$check.withValue(checkBatch) {
                try checkBatch()
                let gpu = try GPU(device: device)
                let processor = try ImageProcessor(gpu: gpu)
                let finder = try FeatureFinder(gpu: gpu)
                var found = [Features]()
                found.reserveCapacity(count)
                while found.count < count, let snapshot = feed.next() {
                    try checkBatch()
                    let local = snapshot(processor)
                    try local.resized(Array(local.infos.indices), longestSide: longestSide) { batch in
                        found += try finder.find(batch.map(\.image), limit: limit)
                    }
                }
                guard found.count == count else { throw GossamerError.scene("incomplete SIFT batch") }
                return found
            }
        }
    }

    func submit(_ photos: PhotoSet, _ range: Range<Int>) -> Bool {
        guard let pending = photos.pendingPhotoBytes, let snapshot = photos.cachedSnapshot(range) else { return false }
        feed.submit(snapshot, pendingPhotos: pending)
        return true
    }

    func cancelAndWait() {
        feed.close()
        job.cancelAndWait()
    }

    func finish() throws -> [Features]? {
        feed.close()
        return try job.finish(check: Interruption.check) { error in
            print("GOSSAMER_FEATURES retry sequential reason=\(error)")
            return nil
        }
    }
}
