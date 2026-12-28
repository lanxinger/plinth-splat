import CoreMedia
import CoreML
import Foundation

@main
struct PreparationTests {
    static func main() throws {
        try testCameraOutputs()
        testPhotoDiagnostics()
        try testThumbnailCache()
        try testVideoMotion()
        try testGossamer()
        print("Image preparation tests passed")
    }

    static func testGossamer() throws {
        var p = PreprocessOptions()
        func uses(_ n: Int, ordered: Bool = false, wide: Bool = false) -> Bool {
            p.shouldTryGossamer(imageCount: n, ordered: ordered, isWideRig: wide)
        }
        precondition(!uses(32) && uses(33) && uses(256) && !uses(257))
        p.sfmRefinePrincipalPoint = false
        precondition(!uses(84))
        p.sfmRefinePrincipalPoint = true
        p.sfmMatcher = .visionPairs
        precondition(!uses(84))
        p.sfmMatcher = .auto
        p.poseBackend = .colmapSparse
        precondition(!uses(84))
        p.poseBackend = .gossamer
        precondition(!uses(2) && uses(3) && uses(16) && uses(256) && !uses(257))
        precondition(!uses(84, ordered: true) && !uses(84, wide: true))
        p.turntableMode = true
        precondition(!uses(84))

        func accepts(_ n: Int = 95, minimum: Int = 50, points: Int = 5000,
                     error: Double = 0.4, low: Int = 80, median: Int = 150) -> Bool {
            let r = GossamerCameraReport(input: 100, registered: n, points: points,
                                         medianError: error, minSupport: low, medianSupport: median,
                                         missing: (n..<100).map { "photo_\($0).jpg" })
            return r.rejection(imageCount: 100, minimum: minimum) == nil
        }
        precondition(accepts() && accepts(100, minimum: 100))
        precondition(!accepts(94) && !accepts(99, minimum: 100))
        precondition(!accepts(points: 99) && !accepts(low: 29) && !accepts(median: 99))
        precondition(!accepts(error: .nan) && !accepts(error: 1.51) && !accepts(error: -1))
        let kind = CoreMLModelKind.gossamer
        precondition(kind.requiresLicenseAcceptance && kind.expectedSHA256.count == 64)
        precondition(kind.installFileName != CoreMLModelKind.vggtmu.installFileName)
        let fm = FileManager.default
        let dir = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let images = dir.appendingPathComponent("images")
        try fm.createDirectory(at: images, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: dir) }
        let source = images.appendingPathComponent("input.jpg")
        try Data([0, 1, 2]).write(to: source)
        precondition(!NativeCoreMLRunner.isValidModel(kind, at: source))
        do {
            _ = try NativeCapturePipeline.runGossamer(workDir: dir, imageCount: 3, minimum: 2,
                executable: URL(fileURLWithPath: "/usr/bin/false"), model: source,
                cancelToken: NativePipelineCancelToken(), onStatus: { _ in }, onLog: { _ in }, onProgress: nil)
            preconditionFailure("Accepted invalid model")
        } catch {
            precondition(error.localizedDescription.contains("checksum mismatch"))
        }
        let after = try fm.contentsOfDirectory(atPath: dir.path)
        let unchanged = try Data(contentsOf: source)
        precondition(after == ["images"] && unchanged == Data([0, 1, 2]))
    }

    static func testCameraOutputs() throws {
        let output = try MLMultiArray(shape: [2], dataType: .float32)
        output[0] = 1
        output[1] = 2
        let valid = try VGGTMuRunner.readFloats(output, count: 2, name: "feat")
        precondition(valid == [1, 2])
        for value in [Float.nan, .infinity, -.infinity] {
            output[1] = NSNumber(value: value)
            do {
                _ = try VGGTMuRunner.readFloats(output, count: 2, name: "feat")
                preconditionFailure("Accepted an invalid embedding")
            } catch {
                precondition(error.localizedDescription.contains("feat"))
            }
        }
        for count in [-1, 0, 3] {
            do {
                _ = try VGGTMuRunner.readFloats(output, count: count, name: "tokens")
                preconditionFailure("Accepted an invalid tensor length")
            } catch { precondition(error.localizedDescription.contains("incomplete")) }
        }
    }

    static func testPhotoDiagnostics() {
        func photo(_ path: String, _ index: Int) -> IGSPhotoDiagnostic {
            let d = IGSPhotoDiagnostic()
            d.imagePath = path
            d.fileName = URL(fileURLWithPath: path).lastPathComponent
            d.cameraIndex = index
            d.status = (index < 0 ? PhotoDiagnosticStatus.heldOut : .used).rawValue
            return d
        }
        // Identical filenames must not give a held-out view its sibling's training index.
        let live = [photo("/left/a.jpg", -1), photo("/right/a.jpg", 0), photo("/images_2/b.jpg", 1)]
        let previous = [
            PhotoDiagnosticItem(id: "b", imagePath: "/images/b.jpg", fileName: "b.jpg", status: .used,
                                reason: "", supportPoints: 52, exposureGain: 1, cameraIndex: 2),
            PhotoDiagnosticItem(id: "a", imagePath: "/left/a.jpg", fileName: "a.jpg", status: .doubtful,
                                reason: "few_points", supportPoints: 17, exposureGain: 1, cameraIndex: 1),
            PhotoDiagnosticItem(id: "c", imagePath: "/c.jpg", fileName: "c.jpg", status: .leftOut,
                                reason: "no_overlap", supportPoints: 0, exposureGain: 1, cameraIndex: -1)
        ]
        let photos = PhotoDiagnosticItem.trainingDiagnostics(live, previous: previous)
        precondition(photos.map(\.cameraIndex) == [1, -1, -1, 0])
        precondition(photos[0].supportPoints == 52 && photos[0].imagePath == "/images/b.jpg")
        precondition(photos[1].status == .heldOut && !photos[1].needsAttention)
        precondition(photos[2].status == .leftOut && photos[2].needsAttention)
        precondition(photos[3].imagePath == "/right/a.jpg")
    }

    static func testThumbnailCache() throws {
        let fm = FileManager.default
        let url = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString + ".png")
        defer { try? fm.removeItem(at: url) }
        try NativeCoreMLRunner.saveGrayscalePNG(Array(0...255), width: 16, height: 16, to: url)
        let image = ThumbnailCache.image(path: url.path, maxPixel: 16)
        precondition(image?.width == 16 && image === ThumbnailCache.image(path: url.path, maxPixel: 16))
        precondition(ThumbnailCache.image(path: url.path, maxPixel: 8)?.width == 8)
        precondition(image !== ThumbnailCache.image(path: url.path, maxPixel: 16, revision: 1))
        try NativeCoreMLRunner.saveGrayscalePNG(Array(0...127), width: 8, height: 16, to: url)
        precondition(ThumbnailCache.image(path: url.path, maxPixel: 16)?.width == 8)
        try fm.removeItem(at: url)
        precondition(ThumbnailCache.image(path: url.path, maxPixel: 16) == nil)
    }

    static func testVideoMotion() throws {
        // Move irregular blocks across a 640-pixel window. At 240 fps even
        // the faster pan is sub-cell motion on the scanner's 64-column grid.
        let stride = 1440
        var pixels = [UInt8](repeating: 0, count: stride * 360)
        var state: UInt32 = 123
        for y in 0..<360 {
            for x in 0..<stride {
                if x % 19 == 0 { state = state &* 1664525 &+ 1013904223 }
                pixels[y * stride + x] = y % 17 == 0 ? UInt8(state >> 24) : pixels[(y - 1) * stride + x]
            }
        }
        for rate in [30, 60, 240] {
            var motion = NativeCapturePipeline.VideoMotion(frameRate: Double(rate))
            var frames: [(time: CMTime, way: Float, sharpness: Float)] = []
            var position = 0.0, way: Float = 0
            for speed in [40, 0, 600, 40] {
                var measured: Float = 0
                for i in 0..<rate {
                    position += Double(speed) / Double(rate)
                    let grid = pixels.withUnsafeBufferPointer {
                        NativeCapturePipeline.yPlaneMotionGrid(base: $0.baseAddress! + Int(position.rounded()),
                                                               width: 640, height: 360, stride: stride)
                    }
                    let distance = motion.add(grid)
                    if i >= (rate + 3) / 4 { measured += distance * 640 }
                    way += distance
                    frames.append((CMTime(value: Int64(frames.count), timescale: Int32(rate)), way, 1))
                }
                let expected = Float(speed) * Float(rate - (rate + 3) / 4) / Float(rate)
                precondition(abs(measured - expected) <= (speed == 0 ? 0.001 : 0.15 * expected))
            }
            let indices = NativeCapturePipeline.selectMotionSpacedFrames(frames: frames, maxFrames: 32)
            precondition((2...32).contains(indices.count) && indices.first! < rate && indices.last! >= 3 * rate)
            precondition(indices == Array(Set(indices)).sorted())
        }

        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? FileManager.default.removeItem(at: root) }
        let movie = root.appendingPathComponent("broken.mov")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try Data([0, 1, 2]).write(to: movie)
        for cancelled in [false, true] {
            let token = NativePipelineCancelToken()
            if cancelled { token.cancel() }
            do {
                _ = try NativeCapturePipeline.extractSharpVideoFrames(videoURL: movie, outDir: root, fps: 2,
                    maxFrames: 10, cancelToken: token, onStatus: { _ in }, onLog: { _ in })
                preconditionFailure("Accepted an invalid movie")
            } catch {
                precondition(error.localizedDescription.contains(cancelled ? "Cancelled" : movie.lastPathComponent))
            }
        }
    }
}
