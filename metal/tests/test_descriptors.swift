import Foundation
import Metal

@main
struct DescriptorTests {
    struct Record: Equatable {
        var index: UInt32 = 0
        var best: Float = -1
        var second: Float = -1

        mutating func add(_ score: Float, _ candidate: Int) {
            if score > best {
                second = best
                best = score
                index = UInt32(candidate)
            } else if score > second {
                second = score
            }
        }
    }

    static func main() throws {
        let device = MTLCreateSystemDefaultDevice()!
        let queue = device.makeCommandQueue()!
        let url = URL(fileURLWithPath: CommandLine.arguments[1])
        let source = try String(contentsOf: url, encoding: .utf8)
        let library = try device.makeLibrary(source: source, options: nil)
        enum Missing: Error { case kernel }
        func matcher(missing: String? = nil) throws -> PlinthDescriptorMatcher {
            try PlinthDescriptorMatcher { name in
                guard name != missing, let fn = library.makeFunction(name: name) else { throw Missing.kernel }
                return try device.makeComputePipelineState(function: fn)
            }
        }
        let compact = try matcher()
        let fallback = try matcher(missing: "descriptorPreparePair")
        let missingTiles = try matcher(missing: "descriptorTilesTransposed")
        precondition(compact.usesTranspose && compact.bytesPerRow == 128)
        precondition(!fallback.usesTranspose && !missingTiles.usesTranspose && fallback.bytesPerRow == 256)
        let stride = MemoryLayout<Record>.stride
        precondition(stride == 12 && PlinthDescriptorMatcher.columnOffset(8192, 8192) == 32 << 20)
        precondition(compact.scratchBytes(8192, 8192, stride: stride) == 36 << 20)
        precondition(fallback.scratchBytes(8192, 8192, stride: stride) == (32 << 20) + 8192 * stride)
        let lookup = (0...255).map { (Float16($0) / 512).bitPattern }
        func buffer(_ bytes: Int) -> MTLBuffer {
            device.makeBuffer(length: bytes, options: .storageModeShared)!
        }
        var state: UInt32 = 124391
        func features(_ count: Int) -> [UInt8] {
            (0..<(count * 128)).map { _ in
                state = state &* 1664525 &+ 1013904223
                return UInt8((state >> 16) % 79)
            }
        }
        func check(_ matcher: PlinthDescriptorMatcher, _ a: [UInt8], _ b: [UInt8]) throws {
            let n = a.count / 128, m = b.count / 128
            let start = 256, second = start + PlinthDescriptorMatcher.padded(n) * matcher.bytesPerRow
            let packed = buffer(second + PlinthDescriptorMatcher.padded(m) * matcher.bytesPerRow)
            // Poison the padding to catch accidental reads from the next photo.
            memset(packed.contents(), 0xff, packed.length)
            for (bytes, offset) in [(a, start), (b, second)] {
                let ptr = packed.contents() + offset
                matcher.pack(bytes, into: ptr, lookup: lookup)
                if matcher.usesTranspose {
                    let size = PlinthDescriptorMatcher.padded(bytes.count / 128) * matcher.bytesPerRow
                    let raw = UnsafeRawBufferPointer(start: ptr, count: size)
                    precondition(raw.prefix(bytes.count).elementsEqual(bytes))
                    precondition(raw.dropFirst(bytes.count).allSatisfy { $0 == 0 })
                }
            }
            let scratch = buffer(matcher.scratchBytes(n, m, stride: stride))
            let output = buffer((2 * n + 1) * stride)
            let command = queue.makeCommandBuffer()!
            let encoder = command.makeComputeCommandEncoder()!
            matcher.encode(encoder, descriptors: packed, first: start, second: second, n: n, m: m,
                           scratch: scratch, output: output, rows: stride, stride: stride)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            precondition(command.status == .completed)

            var forward = [Record](repeating: Record(), count: n)
            var reverse = [Record](repeating: Record(), count: m)
            for i in 0..<n {
                for j in 0..<m {
                    var dot = 0
                    for k in 0..<128 { dot += Int(a[i * 128 + k]) * Int(b[j * 128 + k]) }
                    let score = Float(dot) / 262144
                    forward[i].add(Float(Float16(score)), j)
                    reverse[j].add(score, i)
                }
            }
            let rows = (output.contents() + stride).assumingMemoryBound(to: Record.self)
            let columns = (scratch.contents() + PlinthDescriptorMatcher.columnOffset(n, m)).assumingMemoryBound(to: Record.self)
            for i in 0..<n {
                precondition(rows[i] == forward[i])
                precondition(rows[n + i] == reverse[Int(forward[i].index)])
            }
            for j in 0..<m { precondition(columns[j] == reverse[j]) }
        }

        func checkBoth(_ a: [UInt8], _ b: [UInt8]) throws {
            try check(compact, a, b)
            try check(fallback, a, b)
        }
        for (n, m) in [(1, 1), (31, 33), (32, 63), (65, 64), (97, 129),
                       (255, 256), (257, 289), (8192, 1), (2, 8191)] {
            try checkBoth(features(n), features(m))
        }
        // Equal scores within and across tiles must consume both ranks.
        try checkBoth(Array(repeating: 0, count: 33 * 128), Array(repeating: 255, count: 39 * 128))
        try checkBoth(Array(repeating: 255, count: 64 * 128), Array(repeating: 255, count: 65 * 128))
        // Two distinct products collapse to the same half. The reverse
        // comparison must still see the difference.
        var tied = [UInt8](repeating: 45, count: 33 * 128)
        tied[0] = 1
        tied[32 * 128] = 2
        let single = Array(tied.prefix(128))
        for i in 1..<32 { tied[i * 128] = 0 }
        try checkBoth(tied, single)
        try checkBoth(single, tied)
        print("GPU transpose and CPU-packed descriptor ranks and reverse checks passed")
    }
}
