import Foundation
import Metal

@main
struct FeatureDescriptorTests {
    struct Keypoint {
        var x, y, blur, angle: Float
        var octave, level: UInt32
    }

    static func main() throws {
        let device = MTLCreateSystemDefaultDevice()!
        let queue = device.makeCommandQueue()!
        let directory = URL(fileURLWithPath: CommandLine.arguments[1])
        func source(_ file: String) throws -> String {
            try String(contentsOf: directory.appendingPathComponent(file + ".metal"), encoding: .utf8)
        }
        let common = try source("Common") + "\n#line 1\n"
        let reference = try device.makeLibrary(source: common + source("Features"), options: nil)
        let compact = try device.makeLibrary(source: common + source("FeatureDescriptors"), options: nil)
        func buffer<T>(_ values: [T]) -> MTLBuffer {
            values.withUnsafeBytes {
                device.makeBuffer(bytes: $0.baseAddress!, length: $0.count, options: .storageModeShared)!
            }
        }

        var seed: UInt32 = 3257
        func random() -> Float {
            seed = 1664525 &* seed &+ 1013904223
            return Float(seed >> 8) / 16777216
        }
        let width = 131, height = 97, plane = width * height
        let image = buffer((0..<(plane * 3 + 1)).map { $0 <= plane ? Float(0.5) : random() })
        // An odd offset, a flat first level and textured levels with nonzero gradients.
        let octave = [UInt32(width), UInt32(height), 1, 0]
        let angles: [Float] = [0, .pi / 2, .pi, 3 * .pi / 2, 0.00000001, -.pi / 4, .pi.nextUp]
        var points = (0..<1025).map { i -> Keypoint in
            let x = i % 8 == 1 ? 1.2 : random() * Float(width - 2) + 0.5
            let y = i % 8 == 2 ? Float(height) - 1.6 : random() * Float(height - 2) + 0.5
            let angle = i % 2 == 0 ? angles[i % angles.count] : random() * (2 * .pi)
            return Keypoint(x: x, y: y, blur: Float(i % 11) * 0.25 + 1.6, angle: angle, octave: 0, level: UInt32(i % 3))
        }
        // These samples straddle byte boundaries if out-of-window corners are
        // skipped with a branch and the compiler reassociates interpolation.
        points[0] = Keypoint(x: 58.24646, y: 95.4, blur: 2.1, angle: .pi, octave: 0, level: 2)
        points[1] = Keypoint(x: 97.07799, y: 54.74319, blur: 3.1, angle: 2.6566944, octave: 0, level: 1)
        let keys = buffer(points)
        let scalar = try device.makeComputePipelineState(function: reference.makeFunction(name: "descriptors")!)
        let fast = try device.makeComputePipelineState(function: compact.makeFunction(name: "plinthDescriptors")!)
        for count in [1, 2, 31, 32, 33, 99, points.count] {
            let size = count * 128 + 32
            let command = queue.makeCommandBuffer()!
            let encoder = command.makeComputeCommandEncoder()!
            func run(_ pipeline: MTLComputePipelineState) -> MTLBuffer {
                let result = device.makeBuffer(length: size, options: .storageModeShared)!
                memset(result.contents(), 0xaa, size)
                encoder.setComputePipelineState(pipeline)
                encoder.setBuffer(image, offset: 0, index: 0)
                encoder.setBytes(octave, length: 16, index: 1)
                encoder.setBuffer(keys, offset: 0, index: 2)
                encoder.setBuffer(result, offset: 16, index: 3)
                encoder.dispatchThreads(.init(width: count, height: 1, depth: 1),
                                        threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
                return result
            }
            let expected = run(scalar)
            let actual = run(fast)
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            precondition(command.status == .completed)
            precondition(memcmp(expected.contents(), actual.contents(), size) == 0, "Descriptor mismatch at \(count) points")
        }
        print("SIFT descriptors match the scalar kernel.")
    }
}
