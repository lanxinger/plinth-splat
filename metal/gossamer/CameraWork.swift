import Foundation
import Synchronization
import simd

/// Extra work must fit alongside the photo cache, Vision and other unified-memory users.
struct PlinthCameraMemory {
    let physical: UInt64
    let available: UInt64
    let processors: Int

    static var current: Self {
        let host = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, host) }
        var stats = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(MemoryLayout.size(ofValue: stats) / MemoryLayout<integer_t>.stride)
        let status = withUnsafeMutablePointer(to: &stats) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
                host_statistics64(host, HOST_VM_INFO64, $0, &count)
            }
        }
        // Same conservative estimate as the photo staging helper. Free includes speculative pages.
        let pages = UInt64(stats.free_count) + UInt64(min(stats.inactive_count, stats.external_page_count))
        let info = ProcessInfo.processInfo
        return Self(physical: info.physicalMemory, available: status == KERN_SUCCESS ? pages * UInt64(getpagesize()) : 0,
                    processors: info.activeProcessorCount)
    }

    private var budget: UInt64 { min(physical / 8, available / 2) }

    func canOverlapFeatures(photos: Int, pixels: Int, limit: Int, frames: Int, allocated: UInt64 = 0) -> Bool {
        guard processors >= 4, (3...256).contains(photos), (1...min(100, photos)).contains(frames),
              (1...1600 * 1600).contains(pixels), (1...16384).contains(limit) else { return false }
        // Decoded images are already resident. Budget four doubled SIFT pyramids
        // (six float planes, geometric series of octaves), two temporary planes
        // and 16 resized RGBA photos. Scratch grows by up to 50% on replacement.
        let planes = pixels * 4 * (4 * 6 * 4 / 3 + 2) * 4
        let images = pixels * 16 * 4
        let features = photos * limit * 160
        let worker = UInt64(planes + planes / 2 + images + features + (128 << 20))
        // Reserve additional space for VGGT-μ weights, encoder and attention
        // batches at the pinned 256-pixel input size, alongside the worker.
        let network = UInt64(768 + frames * 16) << 20
        // Available memory already excludes resident buffers. Credit only growth
        // since admission, capped at one set of planes. Keep the network reserve
        // even if the device reports more allocations than are actually resident.
        let remaining = worker - min(allocated, UInt64(planes))
        return worker <= physical / 8 && remaining <= available / 2 && remaining + network <= available
    }

    func canOverlap(photos: Int, lenses: Int, maxFeatures: Int, remaining: Int) -> Bool {
        // Bound the products by the helper's input limits. Include the descriptor bank,
        // active tile workspace, 32-pair output, worst-case remaining matches and the
        // solver's ten dense systems plus workspace. Reserve another 256 MiB for tracks.
        guard processors >= 4, (3...256).contains(photos), (1...photos).contains(lenses),
              (1...16384).contains(maxFeatures), (1...32640).contains(remaining) else { return false }
        let n = (maxFeatures + 31) & ~31
        let descriptors = photos * n * 128
        let scratch = n * n / 2 + 2 * n * 256 + 32 * n * 24
        let matches = remaining * n * 24
        let dimension = photos * 8 + lenses * 4
        let solver = 13 * dimension * dimension * MemoryLayout<Double>.stride
        return UInt64(descriptors + scratch + matches + solver + (256 << 20)) <= budget
    }

    func canCache(points: Int) -> Bool {
        guard points > 0, available >= 512 << 20 else { return false }
        return UInt64(points) <= min(budget / 8, 64 << 20) / UInt64(MemoryLayout<PlinthPointCache.Block>.stride)
    }

    func canCalibrateInParallel(photos: Int, tracks: Int, observations: Int) -> Bool {
        // Bound the products by the maximum number of features in a still set.
        // Budget all three channels, including per-track Swift array overhead,
        // samples and growth, a dense system and its factorization workspace.
        guard processors >= 4, (3...256).contains(photos),
              (1...photos * 16384).contains(observations),
              (1...observations).contains(tracks) else { return false }
        let channel = tracks * 96 + observations * 48 + photos * photos * 16
        return UInt64(3 * channel + (64 << 20)) <= budget
    }
}

/// Partition by original pair index. Lens search and the first solve only read
/// pairs for which both starting cameras are present.
struct PlinthPairPlan: Sendable {
    let initial: [Int]
    let remaining: [Int]

    init(pairs: [(Int, Int)], placed: [Bool]) {
        var early = [Int](), late = [Int]()
        for (i, pair) in pairs.enumerated() {
            if placed[pair.0] && placed[pair.1] { early.append(i) } else { late.append(i) }
        }
        initial = early
        remaining = late
    }

    static func restore<T>(_ values: [T], at indices: [Int], into all: inout [T]) {
        precondition(values.count == indices.count)
        for (i, value) in zip(indices, values) { all[i] = value }
    }
}

/// One optional background batch stream. Only the worker touches its Metal
/// queue and scratch. The caller joins before consuming results or unwinding.
final class PlinthMatchJob<Value: Sendable>: Sendable {
    private let done = DispatchGroup()
    private let stopped = Mutex(false)
    private let result = Mutex<Result<Value, Error>?>(nil)

    init(_ work: @escaping @Sendable (_ check: @escaping @Sendable () throws -> Void) throws -> Value) {
        done.enter()
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            defer { done.leave() }
            let outcome = Result {
                try autoreleasepool {
                    try work {
                        if self.stopped.withLock({ $0 }) { throw CancellationError() }
                    }
                }
            }
            result.withLock { $0 = outcome }
        }
    }

    func cancelAndWait() {
        stopped.withLock { $0 = true }
        done.wait()
    }

    func finish(check: () throws -> Void, retry: (Error) throws -> Value) throws -> Value {
        done.wait()
        try check()
        let outcome = result.withLock { $0! }
        switch outcome {
        case .success(let value): return value
        case .failure(let error) where error is CancellationError: throw error
        case .failure(let error): return try retry(error)
        }
    }
}

/// A separate buffer per solver slice. A failed allocation selects recomputation.
final class PlinthPointCache {
    struct Block {
        let inverse: simd_double3x3
        let gradient: SIMD3<Double>
        // pointBlock only accepts inverses with a finite first entry.
        static let invalid = Block(inverse: simd_double3x3(.nan), gradient: .zero)
        var valid: Bool { inverse[0][0].isFinite }
    }

    let blocks: UnsafeMutableBufferPointer<Block>

    init?(count: Int) {
        let (bytes, overflow) = count.multipliedReportingOverflow(by: MemoryLayout<Block>.stride)
        guard !overflow, count > 0, let raw = malloc(bytes) else { return nil }
        blocks = UnsafeMutableBufferPointer(start: raw.bindMemory(to: Block.self, capacity: count), count: count)
        blocks.initialize(repeating: .invalid)
    }

    deinit {
        blocks.deinitialize()
        free(blocks.baseAddress)
    }
}
