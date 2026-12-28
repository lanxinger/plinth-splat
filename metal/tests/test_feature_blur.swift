import Foundation
import Metal

@main
struct FeatureBlurTests {
    static func main() throws {
        let device = MTLCreateSystemDefaultDevice()!
        let queue = device.makeCommandQueue()!
        let directory = URL(fileURLWithPath: CommandLine.arguments[1])
        func source(_ file: String) throws -> String {
            try String(contentsOf: directory.appendingPathComponent(file + ".metal"), encoding: .utf8)
        }
        func pipeline(_ file: String, _ name: String) throws -> MTLComputePipelineState {
            let shader = try source("Common") + "\n#line 1\n" + source(file)
            let library = try device.makeLibrary(source: shader, options: nil)
            return try device.makeComputePipelineState(function: library.makeFunction(name: name)!)
        }
        let scalar = try pipeline("Features", "blur")
        let paired = try pipeline("FeatureBlur", "plinthBlurPairs")

        // Use the original first-octave and incremental scales, in both directions.
        let base: Float = 1.6
        var sigmas = [Float(0.5), 1].map { (base * base - $0 * $0).squareRoot() }
        for level in 1...5 {
            let before = base * exp2(Float(level - 1) / 3), after = base * exp2(Float(level) / 3)
            sigmas.append((after * after - before * before).squareRoot())
        }
        var state: UInt32 = 411768
        for (width, height) in [(1, 1), (2, 1), (3, 5), (31, 32), (32, 31), (33, 17), (65, 63), (1601, 1201)] {
            // Offset by a single float to cover odd-sized pyramid planes. Keep a guard at both ends.
            let length = (width * height + 2) * 4
            let input = device.makeBuffer(length: length, options: .storageModeShared)!
            let pixels = input.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<(length / 4) {
                state = state &* 1664525 &+ 1013904223
                pixels[i] = Float(state >> 8) / 16777216
            }
            let reference = device.makeBuffer(length: length, options: .storageModeShared)!
            let output = device.makeBuffer(length: length, options: .storageModeShared)!
            var size = SIMD2(UInt32(width), UInt32(height))
            for sigma in sigmas {
                var radius = Int32(ceil(4 * sigma))
                let taps = (-radius...radius).map { exp(-Float($0 * $0) / (2 * sigma * sigma)) }
                let sum = taps.reduce(0, +), weights = taps.map { $0 / sum }
                for var direction in [SIMD2<Int32>(1, 0), SIMD2<Int32>(0, 1)] {
                    let cmd = queue.makeCommandBuffer()!
                    let encoder = cmd.makeComputeCommandEncoder()!
                    for (p, dest, columns) in [(scalar, reference, width), (paired, output, (width + 1) / 2)] {
                        memset(dest.contents(), 0xdd, length)
                        encoder.setComputePipelineState(p)
                        encoder.setBuffer(input, offset: 4, index: 0)
                        encoder.setBytes(&size, length: 8, index: 1)
                        encoder.setBytes(&radius, length: 4, index: 2)
                        encoder.setBytes(weights, length: 4 * weights.count, index: 3)
                        encoder.setBytes(&direction, length: 8, index: 4)
                        encoder.setBuffer(dest, offset: 4, index: 5)
                        encoder.dispatchThreads(.init(width: columns, height: height, depth: 1),
                                                threadsPerThreadgroup: .init(width: 32, height: 8, depth: 1))
                    }
                    encoder.endEncoding()
                    cmd.commit()
                    cmd.waitUntilCompleted()
                    precondition(cmd.status == .completed)
                    precondition(memcmp(reference.contents(), output.contents(), length) == 0,
                                 "Blur mismatch at \(width) × \(height), sigma \(sigma), direction \(direction)")
                }
            }
        }
    }
}
