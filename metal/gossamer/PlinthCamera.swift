// Plinth's entry point for the pinned GossamerCore camera finder.
import Foundation
import Metal
import simd

struct PlinthObservation: Sendable {
    let photo: Int
    let uv: SIMD2<Float>  // measured, distorted feature location divided by matching dimensions
}

private extension Data {
    // All supported Metal hosts are little-endian. Append scalars without struct padding.
    mutating func put<T: BitwiseCopyable>(_ value: T) {
        Swift.withUnsafeBytes(of: value) { append(contentsOf: $0) }
    }
}

@main
enum PlinthCamera {
    static func shader(_ name: String) -> URL? {
        let bin = URL(fileURLWithPath: CommandLine.arguments[0]).standardizedFileURL.deletingLastPathComponent()
        let root = bin.lastPathComponent == "MacOS" ? bin.deletingLastPathComponent().appending(path: "Resources") : bin
        let url = root.appending(path: "Gossamer/Shaders/\(name).metal")
        return FileManager.default.isReadableFile(atPath: url.path) ? url : nil
    }

    private static func log(_ message: String) {
        FileHandle.standardOutput.write(Data((message + "\n").utf8))
    }

    static func main() {
        do {
            let args = CommandLine.arguments
            guard args.count == 6 || (args.count == 8 && args[6] == "--masks") ||
                  (args.count == 9 && args[6] == "--masks" && args[8] == "--invert-masks"),
                  let count = Int(args[4]), (3...256).contains(count),
                  let device = MTLCreateSystemDefaultDevice() else {
                throw GossamerError.scene("Expected images, weights, output, photo count and match mode on Apple Silicon")
            }
            let mode = MatchCount(rawValue: args[5])
            let (collected, unreadable) = PhotoInfo.collect([URL(fileURLWithPath: args[1])], lens: .normal)
            var infos = collected
            guard let mode, infos.count == count, unreadable.isEmpty, Set(infos.map { $0.url.lastPathComponent }).count == count else {
                throw GossamerError.scene("Unsupported photo set or match mode")
            }
            if args.count > 6 {
                let sources = try PlinthForegroundMask.sources(for: infos.map(\.url),
                    directory: URL(fileURLWithPath: args[7]), invert: args.count == 9)
                for i in infos.indices { infos[i].foregroundMask = sources[i] }
                log("GOSSAMER_MASKS foreground=\(sources.count) inverted=\(args.count == 9)")
            }
            let photos = try PhotoSet(infos, device: device)
            var settings = CameraFinder.Settings()
            settings.matches = mode
            let finder = try CameraFinder(device: device, model: URL(fileURLWithPath: args[2]), settings: settings)
            var last = -1
            func progress(_ percent: Double) {
                let value = Int(percent.rounded(.down))
                if value > last { last = value; log("GOSSAMER_PROGRESS \(value)") }
            }
            let scene: Reconstruction
            do {
                defer {
                    for (stage, seconds) in finder.timings { log("GOSSAMER_TIME \(seconds) \(stage)") }
                    for line in finder.log { log("[Gossamer] \(line)") }
                }
                scene = try finder.find(photos, guessing: { progress(20 * $0) }, placing: { progress(20 + 79 * $0) })
            }
            let out = URL(fileURLWithPath: args[3], isDirectory: true)
            let report = try export(scene, infos: infos, to: out)
            try JSONEncoder().encode(report).write(to: out.appending(path: "report.json"), options: .atomic)
            log("GOSSAMER_RESULT registered=\(report.registered) input=\(count) points=\(report.points) median_px=\(report.medianError) min_support=\(report.minSupport) median_support=\(report.medianSupport)")
        } catch {
            log("GOSSAMER_ERROR \(error)")
            exit(1)
        }
    }

    private struct Observation {
        let point: UInt64
        let xy: SIMD2<Float>
    }

    // Write COLMAP's OPENCV model with the two radial terms and no tangential
    // distortion. Gossamer keeps the optical center of every photo independent.
    static func export(_ result: Reconstruction, infos: [PhotoInfo], to out: URL) throws -> GossamerCameraReport {
        let shots = result.shots
        guard shots.count >= 3, result.medianError.isFinite, !result.points.isEmpty else {
            throw GossamerError.scene("Insufficient camera solution")
        }
        var indices: [Int: Int] = [:]
        var cameras = Data(), images = Data(), cloud = Data()
        cameras.put(UInt64(shots.count))
        images.put(UInt64(shots.count))
        cloud.put(UInt64(result.points.count))
        for (i, shot) in shots.enumerated() {
            let c = shot.camera
            let terms = [c.focal.x, c.focal.y, c.center.x, c.center.y, shot.distortion.k1, shot.distortion.k2, 0, 0]
            guard infos.indices.contains(shot.photo), indices.updateValue(i, forKey: shot.photo) == nil,
                  shot.fisheye == nil, terms.allSatisfy(\.isFinite), c.focal.min() > 0,
                  c.width == infos[shot.photo].width, c.height == infos[shot.photo].height,
                  (0...Float(c.width)).contains(c.center.x), (0...Float(c.height)).contains(c.center.y) else {
                throw GossamerError.scene("Invalid camera intrinsics")
            }
            cameras.put(UInt32(i + 1))
            cameras.put(Int32(4))
            cameras.put(UInt64(c.width))
            cameras.put(UInt64(c.height))
            for term in terms { cameras.put(Double(term)) }
        }

        // Preserve the actual feature tracks for reprojection diagnostics,
        // per-photo support and metric depth alignment. Indices are zero-based.
        var observations = Array(repeating: [Observation](), count: shots.count)
        for (k, point) in result.points.enumerated() {
            let id = UInt64(k + 1)
            cloud.put(id)
            for axis in 0..<3 {
                guard point.position[axis].isFinite else { throw GossamerError.scene("Invalid sparse point") }
                cloud.put(Double(point.position[axis]))
            }
            for channel in 0..<3 { cloud.put(point.color[channel]) }
            var sum = 0.0
            let track = point.observations
            guard track.count >= 2 else { throw GossamerError.scene("Incomplete point track") }
            for measurement in track {
                guard let i = indices[measurement.photo], let projected = shots[i].camera.project(point.position) else {
                    throw GossamerError.scene("Observation has no valid projection")
                }
                let c = shots[i].camera
                let xy = measurement.uv * SIMD2(Float(c.width), Float(c.height))
                let bent = shots[i].distortion.apply((projected - c.center) / c.focal) * c.focal + c.center
                sum += Double(simd_distance(xy, bent))
                observations[i].append(Observation(point: id, xy: xy))
            }
            guard sum.isFinite else { throw GossamerError.scene("Invalid projection error") }
            cloud.put(sum / Double(track.count))
            cloud.put(UInt64(track.count))
            for measurement in track {
                let i = indices[measurement.photo]!
                cloud.put(UInt32(i + 1))
                cloud.put(UInt32(observations[i].count - 1))
            }
        }

        for (i, shot) in shots.enumerated() {
            let c = shot.camera
            let rotation = simd_double3x3(rows: [SIMD3(c.rotation.0), SIMD3(c.rotation.1), SIMD3(c.rotation.2)])
            let q = simd_normalize(simd_quatd(rotation))
            let pose = [q.real, q.imag.x, q.imag.y, q.imag.z] + (0..<3).map { Double(c.translation[$0]) }
            guard pose.allSatisfy(\.isFinite), observations[i].count == shot.support else {
                throw GossamerError.scene("Invalid camera pose or support")
            }
            images.put(UInt32(i + 1))
            for value in pose { images.put(value) }
            images.put(UInt32(i + 1))
            images.append(contentsOf: infos[shot.photo].url.lastPathComponent.utf8)
            images.put(UInt8(0))
            images.put(UInt64(observations[i].count))
            for observation in observations[i] {
                images.put(Double(observation.xy.x))
                images.put(Double(observation.xy.y))
                images.put(observation.point)
            }
        }
        let target = out.appending(path: "sparse/0")
        try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
        try cameras.write(to: target.appending(path: "cameras.bin"))
        try images.write(to: target.appending(path: "images.bin"))
        try cloud.write(to: target.appending(path: "points3D.bin"))
        let support = observations.map(\.count).sorted()
        let missing = infos.indices.filter { indices[$0] == nil }.map { infos[$0].url.lastPathComponent }
        return GossamerCameraReport(input: infos.count, registered: shots.count, points: result.points.count,
                                    medianError: Double(result.medianError), minSupport: support[0],
                                    medianSupport: support[support.count / 2], missing: missing)
    }
}
