import Foundation
import Synchronization
import simd

@main
struct CameraSolverTests {
    typealias Solver = PlinthCameraSolver

    static func checkOrder(_ angles: [Float], count: Int) {
        var links: [Solver.Link] = (0..<count).map { i in
            (angles[i % angles.count], Int32(i), Int32(count - i))
        }
        let expected = links.sorted { $0.angle < $1.angle }
        Solver.orderLinks(&links)
        precondition(links.count == expected.count)
        for i in links.indices {
            precondition(links[i] == expected[i], "Link \(i) out of order for \(count) matches")
        }
    }

    static func checkMatrix(_ actual: [Double], _ expected: [Double], _ label: String) {
        for i in expected.indices {
            precondition(actual[i].bitPattern == expected[i].bitPattern, "\(label) differs at \(i)")
        }
    }

    // Deterministic non-integer values make changes to rounding visible.
    struct Fixture {
        var state: UInt32 = 4909

        mutating func value() -> Double {
            state = state &* 1664525 &+ 1013904223
            return Double(state) / Double(UInt32.max) - 0.5
        }

        mutating func matrix() -> simd_double3x3 {
            simd_double3x3(columns: (SIMD3(value(), value(), value()), SIMD3(value(), value(), value()),
                                     SIMD3(value(), value(), value())))
        }
    }

    static func checkBlocks(shifts: Bool, rigs: [Int]) {
        let size = shifts ? 8 : 6
        let places = rigs.map { $0 * size }
        let n = places.max()! + size + 4  // Include lens entries that must remain untouched.
        var data = Fixture()
        let inverse = data.matrix()
        let blocks: [Solver.Block] = rigs.map { _ in (data.matrix(), data.matrix(), data.matrix()) }
        var actual = (0..<(n * n)).map { _ in data.value() }
        var expected = actual
        // Reference E_i C^-1 E_j^T in the original column-major orientation.
        let groups = blocks.map { shifts ? [$0.turn, $0.shift, $0.center] : [$0.turn, $0.shift] }
        for i in blocks.indices {
            for j in blocks.indices where places[j] <= places[i] {
                for (u, a) in groups[i].enumerated() {
                    for (v, b) in groups[j].enumerated() {
                        let product = (a * inverse) * b.transpose
                        let base = (places[i] + 3 * u) * n + places[j] + 3 * v
                        for row in 0..<(u == 2 ? 2 : 3) {
                            for col in 0..<(v == 2 ? 2 : 3) {
                                expected[base + row * n + col] -= product[col][row]
                            }
                        }
                    }
                }
            }
        }
        actual.withUnsafeMutableBufferPointer { matrix in
            for i in blocks.indices {
                Solver.subtractPoint(i, blocks: blocks, places: places, inverse: inverse,
                                     shifts: shifts, matrix: matrix, stride: n)
            }
        }
        checkMatrix(actual, expected, "Camera blocks for \(rigs), shifts=\(shifts)")
    }

    static func checkLenses(shifts: Bool) {
        let size = shifts ? 8 : 6
        let first = 3 * size, n = first + 8
        var data = Fixture()
        var actual = (0..<(n * n)).map { _ in data.value() }
        var expected = actual
        actual.withUnsafeMutableBufferPointer { matrix in
            // Multiple observations, shared lenses, unaligned rows and the last four columns.
            for (camera, lens) in [(0, first), (1, first + 4), (2, first), (0, first)] {
                let at = camera * size
                let a: Solver.Block = (data.matrix(), data.matrix(), data.matrix())
                let c = data.matrix()
                let reduced = simd_double4x3(columns: (c[0], c[1], c[2], data.matrix()[0]))
                let x = SIMD4(data.value(), data.value(), data.value(), data.value())
                let y = SIMD4(data.value(), data.value(), data.value(), data.value())
                for row in Array(at..<(at + size)) + Array(lens..<(lens + 4)) {
                    let u = data.value(), v = data.value()
                    Solver.addLens(u * x + v * y, row: row, lens: lens, matrix: matrix, stride: n)
                    for m in 0..<4 { expected[row * n + lens + m] += u * x[m] + v * y[m] }
                }
                for m in 0..<4 {
                    let top = a.turn * reduced[m], bottom = a.shift * reduced[m], center = a.center * reduced[m]
                    for k in 0..<3 {
                        expected[(at + k) * n + lens + m] -= top[k]
                        expected[(at + k + 3) * n + lens + m] -= bottom[k]
                    }
                    if shifts { for k in 0..<2 { expected[(at + k + 6) * n + lens + m] -= center[k] } }
                }
                Solver.subtractLens(a, at: at, reduced: reduced, lens: lens, shifts: shifts, matrix: matrix, stride: n)
            }
        }
        checkMatrix(actual, expected, "Lens columns, shifts=\(shifts)")
    }

    static func checkPanel(start: Int, width: Int, height: Int) {
        let columns = start..<(start + width)
        let first = columns.upperBound + 2
        let rows = first..<(first + height)
        let n = rows.upperBound + 1
        var data = Fixture()
        var actual = (0..<(n * n)).map { _ in data.value() }
        for j in columns { actual[j * n + j] += 2 }
        var expected = actual
        for i in rows {
            for j in columns {
                var v = expected[i * n + j]
                for k in start..<j { v -= expected[i * n + k] * expected[j * n + k] }
                expected[i * n + j] = v / expected[j * n + j]
            }
        }
        actual.withUnsafeMutableBufferPointer {
            Solver.solvePanel($0.baseAddress!, stride: n, columns: columns, rows: rows)
        }
        checkMatrix(actual, expected, "Panel \(columns) rows \(rows)")
    }

    static func checkPairEquations() {
        var fixture = Fixture()
        var equations = Solver.PairEquations()
        var ata = [Double](repeating: 0, count: 36), atb = [Double](repeating: 0, count: 6)
        for i in 0..<257 {
            let j = (0..<6).map { _ in fixture.value() }
            let weight = i == 0 ? 0 : abs(fixture.value()), r = fixture.value()
            equations.add(SIMD2(j[0], j[1]), SIMD2(j[2], j[3]), SIMD2(j[4], j[5]), weight: weight, residual: r)
            for k in 0..<6 {
                atb[k] -= weight * j[k] * r
                for l in 0...k { ata[k * 6 + l] += weight * j[k] * j[l] }
            }
        }
        checkMatrix(equations.matrix, ata, "Pair verification matrix")
        checkMatrix(equations.rhs, atb, "Pair verification RHS")
    }

    static func checkMemory() {
        precondition(PlinthCameraMemory.hasMetalHeadroom(allocated: (4 << 30) - 1, recommended: 8 << 30))
        precondition(!PlinthCameraMemory.hasMetalHeadroom(allocated: 4 << 30, recommended: 8 << 30))
        precondition(!PlinthCameraMemory.hasMetalHeadroom(allocated: 0, recommended: 0))
        func memory(_ available: UInt64, _ cpus: Int = 12) -> PlinthCameraMemory {
            PlinthCameraMemory(physical: 24 << 30, available: available, processors: cpus)
        }
        func overlap(_ m: PlinthCameraMemory, _ remaining: Int = 1717) -> Bool {
            m.canOverlap(photos: 168, lenses: 1, maxFeatures: 8192, remaining: remaining)
        }
        let large = memory(8 << 30)
        func colors(_ m: PlinthCameraMemory) -> Bool {
            m.canCalibrateInParallel(photos: 168, tracks: 86615, observations: 342213)
        }
        precondition(colors(large) && !colors(memory(0)) && !colors(memory(8 << 30, 2)))
        precondition(!colors(memory(256 << 20)))
        precondition(!large.canCalibrateInParallel(photos: 257, tracks: 1, observations: 2))
        precondition(!large.canCalibrateInParallel(photos: 168, tracks: 0, observations: 0))
        precondition(!large.canCalibrateInParallel(photos: 168, tracks: .max, observations: .max))
        func features(_ m: PlinthCameraMemory, _ pixels: Int = 1600 * 1200, _ limit: Int = 8192) -> Bool {
            m.canOverlapFeatures(photos: 168, pixels: pixels, limit: limit, frames: 100)
        }
        precondition(features(large) && features(large, 1600 * 1600, 16384))
        precondition(!features(memory(0)) && !features(memory(3 << 30)) && !features(memory(8 << 30, 2)))
        precondition(!features(PlinthCameraMemory(physical: 8 << 30, available: 8 << 30, processors: 8)))
        precondition(!features(large, .max) && !features(large, 0) && !features(large, 100, .max))
        let active = memory(4 << 30)
        precondition(!features(active))
        precondition(active.canOverlapFeatures(photos: 168, pixels: 1600 * 1200, limit: 8192, frames: 100, allocated: 768 << 20))
        precondition(!memory(2 << 30).canOverlapFeatures(photos: 168, pixels: 1600 * 1200, limit: 8192, frames: 100, allocated: .max))
        func streaming(_ pending: UInt64) -> Bool {
            large.canOverlapFeatures(photos: 168, pixels: 1600 * 1200, limit: 8192, frames: 100,
                                     pendingPhotos: pending)
        }
        precondition(streaming(2 << 30) && !streaming(5 << 30))
        precondition(!streaming(large.available) && !streaming(.max))
        precondition(!large.canOverlapFeatures(photos: .max, pixels: 1, limit: 1, frames: 1))
        precondition(!large.canOverlapFeatures(photos: 4, pixels: 1, limit: 1, frames: 5))
        precondition(overlap(large) && !overlap(large, 0) && !overlap(large, .max))
        precondition(!overlap(memory(0)) && !overlap(memory(8 << 30, 2)))
        precondition(!overlap(memory(1 << 30)) && memory(1 << 30).canCache(points: 62660))
        precondition(!overlap(PlinthCameraMemory(physical: 4 << 30, available: 4 << 30, processors: 8)))
        precondition(!memory(0).canCache(points: 100) && !large.canCache(points: .max))
        precondition(!large.canOverlap(photos: .max, lenses: 1, maxFeatures: 8192, remaining: 10))
        precondition(PlinthPointCache(count: .max) == nil && PlinthPointCache(count: 0) == nil)
        let cache = PlinthPointCache(count: 2)!
        precondition(!cache.blocks[0].valid)
        cache.blocks[0] = .init(inverse: matrix_identity_double3x3, gradient: .zero)
        precondition(cache.blocks[0].valid && !cache.blocks[1].valid)
        cache.blocks[0] = .invalid
        precondition(!cache.blocks[0].valid)
    }

    static func checkBatchFeed() throws {
        let feed = PlinthBatchFeed<[Int]>(pendingPhotos: 2048)
        let first = DispatchSemaphore(value: 0)
        let worker = PlinthMatchJob { check in
            var photos = [Int]()
            while let batch = feed.next() {
                try check()
                photos += batch
                first.signal()
            }
            return photos
        }
        feed.submit([0, 1], pendingPhotos: 1024)
        precondition(first.wait(timeout: .now() + 5) == .success && feed.pendingPhotos == 1024)
        feed.submit([2, 3], pendingPhotos: 128)
        feed.submit([4], pendingPhotos: 0)
        feed.close()
        let result = try worker.finish(check: {}) { _ in fatalError("Unexpected retry") }
        precondition(result == Array(0...4) && feed.pendingPhotos == 0)

        // A producer error must release a worker waiting for the next batch.
        let empty = PlinthBatchFeed<Int>(pendingPhotos: 4096)
        let finished = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            precondition(empty.next() == nil)
            finished.signal()
        }
        empty.close()
        precondition(finished.wait(timeout: .now() + 5) == .success)
    }

    static func checkScheduling() throws {
        let pairs = [(0, 1), (0, 2), (1, 2), (1, 3), (2, 3)]
        let plan = PlinthPairPlan(pairs: pairs, placed: [true, false, true, true])
        precondition(plan.initial == [1, 4] && plan.remaining == [0, 2, 3])
        precondition(PlinthPairPlan(pairs: pairs, placed: [true, true, true, true]).remaining.isEmpty)
        precondition(PlinthPairPlan(pairs: pairs, placed: [false, false, false, false]).initial.isEmpty)
        var rows = [Int](repeating: -1, count: pairs.count)
        PlinthPairPlan.restore([11, 14], at: plan.initial, into: &rows)
        let job = PlinthMatchJob { check in try check(); return [10, 12, 13] }
        let result = try job.finish(check: {}) { _ in fatalError("Unexpected retry") }
        PlinthPairPlan.restore(result, at: plan.remaining, into: &rows)
        precondition(rows == [10, 11, 12, 13, 14])

        enum Failure: Error { case gpu }
        let failed = PlinthMatchJob<Int> { _ in throw Failure.gpu }
        var retries = 0
        let recovered = try failed.finish(check: {}) { _ in retries += 1; return 42 }
        precondition(retries == 1 && recovered == 42)

        let cancelled = PlinthMatchJob<Int> { check in
            for _ in 0..<1000 {
                try check()
                Thread.sleep(forTimeInterval: 0.001)
            }
            return 0
        }
        cancelled.cancelAndWait()
        do {
            _ = try cancelled.finish(check: {}) { _ in fatalError("Retried cancelled worker") }
            fatalError("Cancellation ignored")
        } catch is CancellationError {}
        do {
            _ = try failed.finish(check: { throw CancellationError() }) { _ in fatalError("Retried after cancellation") }
            fatalError("Caller cancellation ignored")
        } catch is CancellationError {}
    }

    static func checkColorEquations() {
        var scratch = PlinthColorCalibration.Scratch()
        let gains = [0.2, -0.1, 0.7, -0.025]
        var matrix = [Double](repeating: 0, count: 16), rhs = [Double](repeating: 0, count: 4)
        var expected = matrix, target = rhs
        // Use the original allocation-heavy equations as a reference. Vary
        // track length, include ties and repeat a camera within one group.
        let samples: [(photo: Int, value: Double)] = [
            (2, -1.237), (3, -0.02), (0, -0.5), (1, -0.2), (3, -2.812), (2, -1.237)
        ]
        var tracks = PlinthColorCalibration.Tracks(tracks: 8, observations: 24)
        tracks.finishTrack()
        tracks.append(photo: 1, value: 100)
        tracks.finishTrack()
        precondition(tracks.isEmpty)
        let lengths = [2, 6, 3, 5, 4, 2]
        for n in lengths {
            for sample in samples.prefix(n) { tracks.append(photo: sample.photo, value: sample.value) }
            tracks.finishTrack()
        }
        for scale in [1.0, 0.15] {
            for n in lengths {
                let list = Array(samples.prefix(n))
                let values = list.map { $0.value + gains[$0.photo] }
                let middle = values.sorted()[n / 2]
                let weights = values.map { 1 / (1 + pow(($0 - middle) / scale, 2)) }
                let total = weights.reduce(0, +)
                let mean = zip(weights, list).map { $0 * $1.value }.reduce(0, +) / total
                for (i, w) in zip(list, weights) {
                    target[i.photo] += w * (mean - i.value)
                    expected[i.photo * 4 + i.photo] += w
                    for (j, v) in zip(list, weights) where j.photo <= i.photo { expected[i.photo * 4 + j.photo] -= w * v / total }
                }
            }
            tracks.accumulate(gains: gains, scale: scale, scratch: &scratch, matrix: &matrix, rhs: &rhs)
            checkMatrix(matrix, expected, "Color matrix")
            checkMatrix(rhs, target, "Color RHS")
        }
    }

    static func checkColorScheduling() throws {
        let high = PlinthCameraMemory(physical: 16 << 30, available: 8 << 30, processors: 8)
        let low = PlinthCameraMemory(physical: 16 << 30, available: 0, processors: 8)
        let expected = (0..<3).map { [Double($0), 0, 1] }
        enum Mode: CaseIterable { case parallel, sequential, pressure, incomplete, invalid, cancel }
        for mode in Mode.allCases {
            let calls = Mutex([0, 0, 0])
            let probes = Mutex(0)
            do {
                let actual = try PlinthColorCalibration.solve(photos: 3, tracks: 2, observations: 6, memory: {
                    let probe = probes.withLock { $0 += 1; return $0 }
                    return mode == .sequential || (mode == .pressure && probe > 1) ? low : high
                }, check: {}) { channel, check in
                    let attempt = calls.withLock { $0[channel] += 1; return $0[channel] }
                    try check()
                    if channel == 1 && attempt == 1 {
                        if mode == .incomplete { return [1, 0] }
                        if mode == .invalid { return [1, .nan, 2] }
                        if mode == .cancel { throw CancellationError() }
                    }
                    return expected[channel]
                }
                precondition(mode != .cancel && actual == expected)
            } catch is CancellationError {
                precondition(mode == .cancel)
            }
            let retried = mode == .pressure || mode == .invalid || mode == .incomplete
            precondition(calls.withLock { $0 } == [Int](repeating: retried ? 2 : 1, count: 3))
            precondition((probes.withLock { $0 } == 1) == (mode == .sequential))
        }
        do {
            _ = try PlinthColorCalibration.solve(photos: 3, tracks: 2, observations: 6,
                                                 check: { throw CancellationError() }) { _, _ in
                fatalError("Started calibration after cancellation")
            }
            fatalError("Cancellation ignored")
        } catch is CancellationError {}
    }

    static func main() throws {
        checkColorEquations()
        try checkColorScheduling()
        checkPairEquations()
        checkMemory()
        try checkBatchFeed()
        try checkScheduling()
        for count in [0, 1, 4095, 4096, 10003] {
            checkOrder([Float(1).nextDown, 0.5, 0, 0.5, 0.25], count: count)
            checkOrder([0.5], count: count)
            checkOrder([Float(0.5).nextUp, 0.5, 0.25], count: count)
            checkOrder([1, 0.2, 0.1], count: count)
            checkOrder([0, -0.5, 0.5], count: count)
        }
        for shifts in [false, true] {
            checkLenses(shifts: shifts)
            for rigs in [[0, 1], [1, 1], [6, 0, 4, 1, 4, 6], (0..<43).map { $0 * 5 % 17 }] {
                checkBlocks(shifts: shifts, rigs: rigs)
            }
        }
        for (start, width) in [(0, 1), (2, 7), (0, 64), (64, 64)] {
            for height in [0, 1, 2, 3, 4, 5, 7, 8, 31, 64, 67] {
                checkPanel(start: start, width: width, height: height)
            }
        }
        print("Camera scheduling, memory limits, fallback, cancellation and bitwise solver checks passed.")
    }
}
