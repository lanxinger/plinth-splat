import Foundation
import Metal

@main
struct GossamerLoadingTests {
    static func main() throws {
        let device = MTLCreateSystemDefaultDevice()!
        let folder = FileManager.default.temporaryDirectory.appending(path: UUID().uuidString)
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: folder) }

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
