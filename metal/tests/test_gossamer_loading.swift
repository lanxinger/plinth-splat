import Foundation
import ImageIO
import Metal

@main
struct GossamerLoadingTests {
    static func testForegroundMasks(_ folder: URL) throws {
        let photo = folder.appending(path: "Dragon.jpg")
        let url = folder.appending(path: "dragon.JPG.png")
        func write(_ bytes: [UInt8], to file: URL) throws {
            let provider = CGDataProvider(data: Data(bytes) as CFData)!
            let image = CGImage(width: 4, height: 2, bitsPerComponent: 8, bitsPerPixel: 8,
                                bytesPerRow: 4, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: [],
                                provider: provider, decode: nil, shouldInterpolate: false, intent: .defaultIntent)!
            let output = CGImageDestinationCreateWithURL(file as CFURL, "public.png" as CFString, 1, nil)!
            CGImageDestinationAddImage(output, image, nil)
            precondition(CGImageDestinationFinalize(output))
        }
        func load(_ invert: Bool = false) throws -> PlinthForegroundMask {
            let sources = try PlinthForegroundMask.sources(for: [photo], directory: folder, invert: invert)
            return try PlinthForegroundMask(sources[0])
        }
        func expectFailure() {
            do { _ = try load(); preconditionFailure("Accepted an invalid mask") }
            catch { precondition(error is PlinthForegroundMask.Failure) }
        }
        expectFailure()
        try Data([1, 2, 3]).write(to: url)
        expectFailure()
        try write(Array(repeating: 0, count: 8), to: url)
        expectFailure()
        try write([0, 255, 0, 0, 0, 0, 255, 0], to: url)
        let mask = try load(), inverted = try load(true)
        precondition(mask.contains([0.375, 0.25]) && !mask.contains([0.375, 0.75]))
        precondition(!inverted.contains([0.375, 0.25]) && inverted.contains([0.375, 0.75]))
        precondition(!inverted.contains([-0.01, 0.5]) && !mask.contains([1, 0]))

        // Center crop from an upright 400x200 photo with a 4x2 mask.
        let color = SIMD4<UInt8>(1, 2, 3, 255), gray = SIMD4<UInt8>(128, 128, 128, 255)
        var pixels = Array(repeating: color, count: 4)
        mask.maskNetworkInput(&pixels, width: 2, height: 2, origin: [100, 0],
                              size: [200, 200], photoSize: [400, 200])
        precondition(pixels == [color, gray, gray, color])
        let stem = folder.appending(path: "dragon.png")
        try FileManager.default.moveItem(at: url, to: stem)
        _ = try load()
        let nested = folder.appending(path: "other")
        try FileManager.default.createDirectory(at: nested, withIntermediateDirectories: false)
        try FileManager.default.copyItem(at: stem, to: nested.appending(path: "dragon.png"))
        expectFailure()

        // Matching the same detail in many neighbors must not inflate support.
        let features = Array(0..<399) + Array(repeating: 0, count: 300)
        let candidates = Array(features.indices)
        precondition(PlinthForegroundMask.supportsPlacement(features: features, inliers: candidates) { $0 < 200 })
        precondition(!PlinthForegroundMask.supportsPlacement(features: features, inliers: candidates) { $0 < 199 || $0 >= 399 })
        precondition(!PlinthForegroundMask.supportsPlacement(features: Array(0..<400), inliers: Array(0..<200)) { _ in true })
    }

    static func main() throws {
        let device = MTLCreateSystemDefaultDevice()!
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }
        try testForegroundMasks(folder)

        // Align the payload to exercise the asynchronous, whole-file F16 path too.
        func file(_ type: String, _ shape: [Int], _ start: Int, _ end: Int, _ payload: Data) throws -> URL {
            var header = #"{"w":{"dtype":"\#(type)","shape":\#(shape),"data_offsets":[\#(start),\#(end)]}}"#
            header += String(repeating: " ", count: 248 - header.utf8.count)
            var data = withUnsafeBytes(of: UInt64(header.utf8.count).littleEndian) { Data($0) }
            data.append(contentsOf: header.utf8)
            data.append(payload)
            let url = folder.appending(path: UUID().uuidString)
            try data.write(to: url)
            return url
        }

        let values: [Float] = [1, -2, 0.125, 0.5, 0, 3]
        let shape = [2, 3]
        for half in [true, false] {
            let payload = half ? values.map { Float16($0) }.withUnsafeBytes { Data($0) } : values.withUnsafeBytes { Data($0) }
            let type = half ? "F16" : "F32"
            let bytes = payload.count
            let url = try file(type, shape, 0, bytes, payload)
            let model = try SafeTensors(contentsOf: url)
            let decoded = try model.floats("w", shape: shape)
            precondition(decoded == values)
            for preload in [false, true] {
                if preload {
                    try model.startLoading(device: device)
                    try model.waitUntilLoaded()
                }
                let location = try model.place("w", shape: shape, half: true, device: device)
                precondition(location.offset == (preload && half ? 256 : 0))
                let ptr = (location.buffer.contents() + location.offset).assumingMemoryBound(to: Float16.self)
                precondition(values.indices.allSatisfy { Float(ptr[$0]) == values[$0] })
            }

            let cases: [([Int], Int, Int)] = [
                (shape, -1, bytes - 1), (shape, 1, 0), (shape, 0, Int.max), (shape, Int.max - bytes, Int.max),
                (shape, 0, bytes - 2), (shape, 0, bytes + 2), (shape, 3, bytes + 3),
                ([Int.max, 2], 0, bytes), ([2, -3], 0, bytes), ([0], 0, 0)
            ]
            for (dims, start, end) in cases {
                let bad = try file(type, dims, start, end, payload + Data(count: 2))
                do {
                    _ = try SafeTensors(contentsOf: bad)
                    fatalError("Accepted invalid \(type) shape \(dims) or offsets \(start), \(end)")
                } catch GossamerError.model {}
            }
        }
        print("Gossamer model size, offset and Metal loading checks passed.")
    }
}
