import Foundation
import Synchronization

/// Red, green and blue have separate systems. Always return them in RGB order.
enum PlinthColorCalibration {
    private enum Failure: Error { case memoryPressure, invalidResult }

    static func solve(photos: Int, tracks: Int, observations: Int,
                      memory: @escaping @Sendable () -> PlinthCameraMemory = { .current },
                      check: @escaping @Sendable () throws -> Void,
                      channel: @Sendable (Int, () throws -> Void) throws -> [Double]) throws -> [[Double]] {
        @Sendable func room() -> Bool {
            memory().canCalibrateInParallel(photos: photos, tracks: tracks, observations: observations)
        }
        @Sendable func run(_ c: Int, parallel: Bool) throws -> [Double] {
            let values = try channel(c) {
                try check()
                if parallel && !room() { throw Failure.memoryPressure }
            }
            guard values.count == photos, values.allSatisfy(\.isFinite) else { throw Failure.invalidResult }
            return values
        }
        func serial() throws -> [[Double]] {
            try (0..<3).map { try run($0, parallel: false) }
        }
        try check()
        guard room() else {
            print("GOSSAMER_COLOR sequential")
            return try serial()
        }

        // Join all workers before retrying. No channel publishes partial gains.
        let results = Mutex([Result<[Double], Error>](repeating: .failure(Failure.invalidResult), count: 3))
        DispatchQueue.concurrentPerform(iterations: 3) { c in
            let result = Result { try run(c, parallel: true) }
            results.withLock { $0[c] = result }
        }
        try check()
        do {
            let logs = try results.withLock { try $0.map { try $0.get() } }
            print("GOSSAMER_COLOR parallel")
            return logs
        } catch let reason as Failure {
            print("GOSSAMER_COLOR retry sequential", reason)
            return try serial()
        }
    }

    typealias Sample = (photo: Int, value: Double)

    /// One contiguous allocation per channel, grouped by the original tracks.
    struct Tracks {
        private var samples: [Sample] = []
        private var ends: [Int] = []

        init(tracks: Int, observations: Int) {
            samples.reserveCapacity(observations)
            ends.reserveCapacity(tracks)
        }

        var isEmpty: Bool { ends.isEmpty }

        mutating func append(photo: Int, value: Double) {
            samples.append((photo, value))
        }

        mutating func finishTrack() {
            let start = ends.last ?? 0
            if samples.count - start >= 2 {
                ends.append(samples.count)
            } else if samples.count > start {
                samples.removeLast()
            }
        }

        func accumulate(gains: [Double], scale: Double, scratch: inout Scratch,
                        matrix: inout [Double], rhs: inout [Double]) {
            samples.withUnsafeBufferPointer { buffer in
                var start = 0
                for end in ends {
                    scratch.add(UnsafeBufferPointer(rebasing: buffer[start..<end]), gains: gains,
                                scale: scale, matrix: &matrix, rhs: &rhs)
                    start = end
                }
            }
        }
    }

    /// One scratch set per channel. Preserve the upper median, observation order
    /// and scalar sums of the original robust exposure fit.
    struct Scratch {
        private var values: [Double] = []
        private var sorted: [Double] = []
        private var weights: [Double] = []

        mutating func add(_ samples: UnsafeBufferPointer<Sample>, gains: [Double], scale: Double,
                          matrix: inout [Double], rhs: inout [Double]) {
            values.removeAll(keepingCapacity: true)
            sorted.removeAll(keepingCapacity: true)
            weights.removeAll(keepingCapacity: true)
            for sample in samples {
                let value = sample.value + gains[sample.photo]
                values.append(value)
                sorted.append(value)
            }
            sorted.sort()
            let middle = sorted[samples.count / 2]
            var total = 0.0, sum = 0.0
            for i in samples.indices {
                let weight = 1 / (1 + pow((values[i] - middle) / scale, 2))
                weights.append(weight)
                total += weight
                sum += weight * samples[i].value
            }
            let mean = sum / total
            for (i, w) in zip(samples, weights) {
                rhs[i.photo] += w * (mean - i.value)
                let row = i.photo * gains.count
                matrix[row + i.photo] += w
                // solveSymmetric reads only the lower triangle. Equal indices can
                // occur more than once for the different faces of a single lens.
                for (j, v) in zip(samples, weights) where j.photo <= i.photo {
                    matrix[row + j.photo] -= w * v / total
                }
            }
        }
    }
}
