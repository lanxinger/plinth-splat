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

    static func main() {
        for count in [0, 1, 4095, 4096, 10003] {
            checkOrder([Float(1).nextDown, 0.5, 0, 0.5, 0.25], count: count)
            checkOrder([0.5], count: count)
            checkOrder([Float(0.5).nextUp, 0.5, 0.25], count: count)
            checkOrder([1, 0.2, 0.1], count: count)
            checkOrder([0, -0.5, 0.5], count: count)
        }
        for shifts in [false, true] {
            for rigs in [[0, 1], [1, 1], [6, 0, 4, 1, 4, 6], (0..<43).map { $0 * 5 % 17 }] {
                checkBlocks(shifts: shifts, rigs: rigs)
            }
        }
        for (start, width) in [(0, 1), (2, 7), (0, 64), (64, 64)] {
            for height in [0, 1, 2, 3, 4, 5, 7, 8, 31, 64, 67] {
                checkPanel(start: start, width: width, height: height)
            }
        }
        print("Stable link order and bitwise camera block and panel comparisons passed.")
    }
}
