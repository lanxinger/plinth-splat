import simd

/// Inner loops for the pinned Gossamer camera refiner and bundle adjuster.
enum PlinthCameraSolver {
    typealias Link = (angle: Float, a: Int32, b: Int32)
    typealias Block = (turn: simd_double3x3, shift: simd_double3x3, center: simd_double3x3)

    /// Normal equations for the six motion parameters in pair verification.
    /// Each SIMD lane accumulates a separate entry in the original sample order.
    struct PairEquations {
        private var g0 = SIMD2<Double>.zero, g1 = SIMD2<Double>.zero, g2 = SIMD2<Double>.zero
        private var a0 = SIMD2<Double>.zero, a1 = SIMD2<Double>.zero
        private var a2 = SIMD4<Double>.zero, a3 = SIMD4<Double>.zero
        private var a4 = SIMD4<Double>.zero, a5 = SIMD4<Double>.zero
        private var a4hi = SIMD2<Double>.zero, a5hi = SIMD2<Double>.zero

        @inline(__always)
        mutating func add(_ j0: SIMD2<Double>, _ j1: SIMD2<Double>, _ j2: SIMD2<Double>,
                          weight: Double, residual: Double) {
            let lo = SIMD4(lowHalf: j0, highHalf: j1)
            let w0 = weight * j0, w1 = weight * j1, w2 = weight * j2
            g0 -= w0 * residual
            g1 -= w1 * residual
            g2 -= w2 * residual
            a0 += w0.x * j0
            a1 += w0.y * j0
            a2 += w1.x * lo
            a3 += w1.y * lo
            a4 += w2.x * lo
            a5 += w2.y * lo
            a4hi += w2.x * j2
            a5hi += w2.y * j2
        }

        // solveSymmetric reads only the lower triangle.
        var matrix: [Double] {
            [a0.x, 0,    0,    0,    0,      0,
             a1.x, a1.y, 0,    0,    0,      0,
             a2.x, a2.y, a2.z, 0,    0,      0,
             a3.x, a3.y, a3.z, a3.w, 0,      0,
             a4.x, a4.y, a4.z, a4.w, a4hi.x, 0,
             a5.x, a5.y, a5.z, a5.w, a5hi.x, a5hi.y]
        }

        var rhs: [Double] { [g0.x, g0.y, g1.x, g1.y, g2.x, g2.y] }
    }

    static func orderLinks(_ links: inout [Link]) {
        // The track builder consumes tied matches in their original order.
        if links.count >= 4096, let sorted = bucketOrder(links) {
            links = sorted
        } else {
            links.sort { $0.angle < $1.angle }
        }
    }

    // The forward matcher usually produces a small set of repeated angles.
    // Use buckets only as addresses. Two distinct angles in the same bucket
    // require the original comparison sort, even if they differ by one ULP.
    private static func bucketOrder(_ links: [Link]) -> [Link]? {
        let capacity = 2048
        var offsets = [Int](repeating: 0, count: capacity)
        var angles = [Float](repeating: 0, count: capacity)
        for link in links {
            guard link.angle >= 0, link.angle < 1 else { return nil }
            let bucket = Int(link.angle * Float(capacity))
            if offsets[bucket] == 0 {
                angles[bucket] = link.angle
            } else if angles[bucket] != link.angle {
                return nil
            }
            offsets[bucket] += 1
        }
        var start = 0
        for i in offsets.indices {
            let count = offsets[i]
            offsets[i] = start
            start += count
        }
        var sorted = [Link](repeating: (0, 0, 0), count: links.count)
        for link in links {
            let bucket = Int(link.angle * Float(capacity))
            sorted[offsets[bucket]] = link
            offsets[bucket] += 1
        }
        return sorted
    }

    /// Subtract one observation's camera blocks in the Schur complement.
    /// The caller owns a private row-major matrix for this chunk of points.
    @inline(__always)
    static func subtractPoint(_ j: Int, blocks: [Block], places: [Int], inverse: simd_double3x3,
                              shifts: Bool, matrix: UnsafeMutableBufferPointer<Double>, stride n: Int) {
        let a = blocks[j], at = places[j]
        let size = shifts ? 8 : 6
        precondition(at >= 0 && at + size <= n && (at + size) * n <= matrix.count)
        let turn = (a.turn * inverse).transpose
        let shift = (a.shift * inverse).transpose
        let center = shifts ? (a.center * inverse).transpose : simd_double3x3(0)
        // Only the lower block triangle is consumed. Equal offsets can
        // represent distinct observations from cameras on the same rig.
        for k in blocks.indices where places[k] <= at {
            let b = blocks[k], to = places[k]
            precondition(to >= 0)
            // Pack coefficients by output column, preserving each three-term
            // dot product. The second group has only two live lanes without shifts.
            @inline(__always)
            func pack(_ axis: Int) -> (SIMD4<Double>, SIMD4<Double>) {
                let v = b.turn[axis], w = b.shift[axis], u = b.center[axis]
                return (SIMD4(v.x, v.y, v.z, w.x), SIMD4(w.y, w.z, u.x, u.y))
            }
            let x = pack(0), y = pack(1), z = pack(2)
            let left = simd_double3x4(columns: (x.0, y.0, z.0))
            let right = simd_double3x4(columns: (x.1, y.1, z.1))
            let start = matrix.baseAddress! + at * n + to
            @inline(__always)
            func subtract(_ row: SIMD3<Double>, _ i: Int) {
                // Six-parameter cameras can put a four-double group on a
                // two-double boundary. Never touch the next block in that case.
                let address = start + i * n
                let low = UnsafeMutableRawPointer(address), high = UnsafeMutableRawPointer(address + 4)
                let lo = left * row, hi = right * row
                low.storeBytes(of: low.loadUnaligned(as: SIMD4<Double>.self) - lo, as: SIMD4<Double>.self)
                if shifts {
                    high.storeBytes(of: high.loadUnaligned(as: SIMD4<Double>.self) - hi, as: SIMD4<Double>.self)
                } else {
                    high.storeBytes(of: high.loadUnaligned(as: SIMD2<Double>.self) - hi.lowHalf, as: SIMD2<Double>.self)
                }
            }
            subtract(turn[0], 0)
            subtract(turn[1], 1)
            subtract(turn[2], 2)
            subtract(shift[0], 3)
            subtract(shift[1], 4)
            subtract(shift[2], 5)
            if shifts { subtract(center[0], 6); subtract(center[1], 7) }
        }
    }

    /// The four lens coefficients are adjacent in every row of the dense system.
    @inline(__always)
    static func addLens(_ delta: SIMD4<Double>, row: Int, lens: Int,
                        matrix: UnsafeMutableBufferPointer<Double>, stride n: Int) {
        let offset = row * n + lens
        precondition(offset >= 0 && offset + 4 <= matrix.count)
        let p = UnsafeMutableRawPointer(matrix.baseAddress! + offset)
        p.storeBytes(of: p.loadUnaligned(as: SIMD4<Double>.self) + delta, as: SIMD4<Double>.self)
    }

    @inline(__always)
    static func subtractLens(_ block: Block, at: Int, reduced: simd_double4x3, lens: Int,
                             shifts: Bool, matrix: UnsafeMutableBufferPointer<Double>, stride n: Int) {
        let columns = reduced.transpose
        for i in 0..<3 {
            addLens(-(columns * block.turn.transpose[i]), row: at + i, lens: lens, matrix: matrix, stride: n)
            addLens(-(columns * block.shift.transpose[i]), row: at + 3 + i, lens: lens, matrix: matrix, stride: n)
        }
        if shifts {
            for i in 0..<2 {
                addLens(-(columns * block.center.transpose[i]), row: at + 6 + i, lens: lens, matrix: matrix, stride: n)
            }
        }
    }

    /// Solve the rows below a Cholesky diagonal block. Workers share the
    /// read-only diagonal block and each write a disjoint range of rows.
    static func solvePanel(_ matrix: UnsafeMutablePointer<Double>, stride n: Int,
                           columns: Range<Int>, rows: Range<Int>) {
        precondition(columns.lowerBound >= 0 && columns.upperBound <= rows.lowerBound && rows.upperBound <= n)
        var i = rows.lowerBound
        var stripe = [SIMD4<Double>](repeating: .zero, count: columns.count)
        // Vectorize across independent rows, never across a reduction.
        while i + 4 <= rows.upperBound {
            let p = matrix + i * n
            for j in stripe.indices {
                let column = columns.lowerBound + j
                var v = SIMD4(p[column], p[n + column], p[2 * n + column], p[3 * n + column])
                let row = matrix + column * n + columns.lowerBound
                for k in 0..<j { v -= stripe[k] * row[k] }
                v /= row[j]
                stripe[j] = v
                p[column] = v[0]
                p[n + column] = v[1]
                p[2 * n + column] = v[2]
                p[3 * n + column] = v[3]
            }
            i += 4
        }
        for row in i..<rows.upperBound {
            for j in columns {
                var v = matrix[row * n + j]
                for k in columns.lowerBound..<j { v -= matrix[row * n + k] * matrix[j * n + k] }
                matrix[row * n + j] = v / matrix[j * n + j]
            }
        }
    }
}
