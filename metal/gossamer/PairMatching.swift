import Foundation
import Metal

/// The first solve cannot place new cameras. All its reads are restricted to
/// the initial pairs. Restore every other result before calling placement.
struct PlinthPairMatching {
    typealias Matches = [[FeatureMatcher.Match]]
    private(set) var matches: Matches
    private var worker: PlinthMatchJob<Matches>?
    private var remaining = [Int]()

    init(gpu: GPU, features: [Features], pairs: [(Int, Int)], placed: [Bool], lenses: Int,
         ordinary: Bool, progress: (Double) throws -> Void) throws {
        let plan = PlinthPairPlan(pairs: pairs, placed: placed)
        let device = gpu.device
        let photos = features.count, maximum = features.map(\.count).max() ?? 0
        let late = plan.remaining.count
        @Sendable func room() -> Bool {
            PlinthCameraMemory.current.canOverlap(photos: photos, lenses: lenses, maxFeatures: maximum, remaining: late)
        }
        let early: Matches
        do {
            defer { gpu.forget() }
            let matcher = try FeatureMatcher(gpu: gpu, features: features)
            let supported = ordinary && matcher.supportsOverlap
            let split = !plan.initial.isEmpty && late > 0
            guard supported, split,
                  PlinthCameraMemory.hasMetalHeadroom(allocated: device.currentAllocatedSize,
                                                      recommended: device.recommendedMaxWorkingSetSize),
                  room() else {
                let reason = !supported ? "backend-or-rig" : (split ? "resources" : "one-group")
                print("GOSSAMER_PAIRS sequential total=\(pairs.count) reason=\(reason)")
                matches = try matcher.match(pairs, progress: progress)
                return
            }
            early = try matcher.match(plan.initial.map { pairs[$0] }, progress: progress)
        }
        matches = Matches(repeating: [], count: pairs.count)
        PlinthPairPlan.restore(early, at: plan.initial, into: &matches)
        remaining = plan.remaining
        let pending = remaining.map { pairs[$0] }
        let interrupted = Interruption.check
        print("GOSSAMER_PAIRS overlap initial=\(early.count) remaining=\(late)")
        // Share only immutable features and the device. The worker's separate
        // queue, pipelines and scratch are destroyed before a sequential retry.
        worker = PlinthMatchJob { check in
            func checkBatch() throws {
                try check()
                do { try interrupted() } catch { throw CancellationError() }
                guard room() else { throw GossamerError.gpu("insufficient memory for concurrent matching") }
            }
            try checkBatch()
            let engine = try FeatureMatcher(gpu: GPU(device: device), features: features)
            guard engine.supportsOverlap else { throw GossamerError.gpu("transpose unavailable on worker") }
            return try engine.match(pending) { _ in try checkBatch() }
        }
    }

    func cancelAndWait() { worker?.cancelAndWait() }

    mutating func finish(gpu: GPU, features: [Features], pairs: [(Int, Int)]) throws {
        guard let job = worker else { return }
        let rows = try job.finish(check: Interruption.check) { error in
            // The joined worker can also report Metal pipeline creation errors.
            // finish propagates cancellation without entering this retry.
            print("GOSSAMER_PAIRS retry remaining=\(remaining.count) reason=\(error)")
            defer { gpu.forget() }
            let engine = try FeatureMatcher(gpu: gpu, features: features)
            return try engine.match(remaining.map { pairs[$0] })
        }
        PlinthPairPlan.restore(rows, at: remaining, into: &matches)
        worker = nil
    }
}
