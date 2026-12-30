import AVFoundation
import CoreMedia
import CoreML
import Foundation
import ImageIO
import Metal
import UniformTypeIdentifiers

@main
struct PreparationTests {
    static func main() throws {
        testPresets()
        testMatchingScope()
        try testCheckpointTargets()
        try testStudioProject()
        try testCameraOutputs()
        testPhotoDiagnostics()
        try testThumbnailCache()
        try testVideoMotion()
        try testVideoTrim()
        try testMaskWriter()
        try testParallelStaging()
        try testMaskPrefetch()
        try testVisionInputs()
        try testMatchRows()
        try testGossamer()
        try testAlignmentLog()
        try testFisheyeConsensus()
        try testCameraReuse()
        try testCameraExport()
        testDepthPercentile()
        print("Image preparation tests passed")
    }

    static func testStudioProject() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: root, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: root) }
        let project = root.appendingPathComponent("Run.plinthsplat")
        let dataset = root.appendingPathComponent("original")
        var settings = TrainingParams()
        settings.apply(.quick)
        settings.useDepthSupervision = true
        settings.depthsDir = dataset.appendingPathComponent("depths").path
        settings.outputDir = "/unused"
        let training = StudioProject.Training(dataset: dataset, mode: .environment, settings: settings)
        let run = StudioProject(iteration: 3_000, training: training)
        func writeFixture(_ dir: URL) throws {
            let model = run.checkpoint(in: dir)
            try fm.createDirectory(at: model, withIntermediateDirectories: true)
            for name in ["config.json", "cameras.json"] { try Data("{}".utf8).write(to: dir.appendingPathComponent(name)) }
            for name in ["point_cloud.ply", "optimizer.bin"] { try Data("fixture".utf8).write(to: model.appendingPathComponent(name)) }
        }
        try run.write(to: project, modelWriter: writeFixture)
        try run.write(to: project, modelWriter: writeFixture)
        let loaded = try StudioProject.read(from: project)
        precondition(loaded.training?.mode == .environment && loaded.training?.settings.outputDir.isEmpty == true)
        let probe = IGSStudioEngine.probeInput(atPath: project.path)
        precondition(probe.isTrainedScene && probe.kind == "PlinthProject")
        let moved = root.appendingPathComponent("moved")
        let p = try loaded.resumeSettings(in: project, dataset: moved, output: "new-output")
        precondition(p.outputDir == "new-output" && p.depthsDir == moved.appendingPathComponent("depths").path)
        precondition(p.iterations == 6_000 && p.strategies == settings.strategies)
        precondition(p.minimumIterations == 3_500 && p.maxGaussians == 500_000)
        var manual = p
        manual.resumePath = "/different"
        precondition(manual.projectResume == nil && manual.maxGaussians == 0 && manual.minimumIterations == 500)
        precondition(p.resumePath == run.checkpoint(in: project).appendingPathComponent("point_cloud.ply").path)
        do {
            try run.write(to: project) { _ in throw CocoaError(.fileWriteOutOfSpace) }
            preconditionFailure("Failed project save published")
        } catch { }
        let snapshot = StudioProject(iteration: 0, training: nil)
        func snapshotWriter(_ dir: URL) throws { try Data("scene".utf8).write(to: dir.appendingPathComponent("scene_edited.ply")) }
        do {
            try snapshot.write(to: project, modelWriter: snapshotWriter)
            preconditionFailure("Scene-only save overwrote training state")
        } catch { }
        let retained = try StudioProject.read(from: project)
        precondition(retained.iteration == 3_000)
        let copy = root.appendingPathComponent("Scene.plinthsplat")
        try snapshot.write(to: copy, modelWriter: snapshotWriter)
        let scene = try StudioProject.read(from: copy)
        precondition(scene.training == nil && scene.scene(in: copy).lastPathComponent == "scene_edited.ply")
        let files = try fm.contentsOfDirectory(atPath: root.path)
        precondition(!files.contains { $0.hasPrefix(".plinth-save-") })
    }

    static func testCheckpointTargets() throws {
        let fm = FileManager.default
        let folder = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: folder) }
        try fm.createDirectory(at: folder, withIntermediateDirectories: true)
        let files = ExportJobSelection.checkpointTargets(in: folder, iteration: 42)
        func collisions() -> [String] {
            files.filter { fm.fileExists(atPath: $0.path) }.map(\.lastPathComponent)
        }
        precondition(collisions().isEmpty)
        for name in ["config.json", "cameras.json", "input.ply"] {
            try Data().write(to: folder.appendingPathComponent(name))
        }
        precondition(collisions() == ["config.json", "cameras.json", "input.ply"])
        let step = folder.appendingPathComponent("point_cloud/iteration_42")
        try fm.createDirectory(at: step, withIntermediateDirectories: true)
        try Data().write(to: step.appendingPathComponent("optimizer.bin"))
        precondition(collisions().last == "optimizer.bin")
        try Data().write(to: step.appendingPathComponent("point_cloud.ply"))
        precondition(collisions().count == 5)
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
        let work = root.appendingPathComponent("video_work")
        let images = work.appendingPathComponent("images")
        let original = images.appendingPathComponent("previous.jpg")
        try FileManager.default.createDirectory(at: images, withIntermediateDirectories: true)
        try Data([42]).write(to: original)
        do {
            _ = try NativeCapturePipeline.extractSharpVideoFrames(videoURL: movie, outDir: root, fps: 2,
                maxFrames: 10, cancelToken: NativePipelineCancelToken(), onStatus: { _ in }, onLog: { _ in })
            preconditionFailure("Accepted an unowned video folder")
        } catch {
            precondition(error.localizedDescription.contains("unowned"))
        }
        try Data("instantgs\n".utf8).write(to: work.appendingPathComponent(".instantgs_sfm_work"))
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
            let preserved = try Data(contentsOf: original)
            let files = try FileManager.default.contentsOfDirectory(atPath: root.path)
            precondition(preserved == Data([42]) && !files.contains { $0.hasPrefix(".video_work_stage_") })
        }
    }

    static func testVideoTrim() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let movie = root.appendingPathComponent("variable.mp4")
        let finished = DispatchSemaphore(value: 0)
        var video: VideoTimeline?
        var failure: Error?
        Task {
            defer { finished.signal() }
            do {
                // A one-second empty edit followed by alternating 3/8 and
                // 1/8 second frames. Movie time and media time differ.
                // Keep the index intact when damaging the video payload below.
                let writer = try AVAssetWriter(outputURL: movie, fileType: .mp4)
                writer.shouldOptimizeForNetworkUse = true
                let input = AVAssetWriterInput(mediaType: .video, outputSettings: [
                    AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: 64, AVVideoHeightKey: 64,
                    AVVideoCompressionPropertiesKey: [AVVideoMaxKeyFrameIntervalKey: 1]
                ])
                let pixels = CVPixelBufferCreationAttributes(pixelFormatType: .init(rawValue: kCVPixelFormatType_32BGRA),
                                                             size: .init(width: 64, height: 64))
                let receiver = writer.inputPixelBufferReceiver(for: input, pixelBufferAttributes: pixels)
                try writer.start()
                writer.startSession(atSourceTime: .zero)
                for i in 0..<40 {
                    var image = try CVMutablePixelBuffer(pixels)
                    image.accessUnsafeMutableRawPlaneBytes { planes in
                        let level = i == 1 ? 64 : i == 2 ? 192 : 20 + i * 5
                        _ = planes[0].bytes.initializeMemory(as: UInt8.self, repeating: UInt8(level))
                    }
                    let pts = CMTime(value: Int64(8 + i * 2 + i % 2), timescale: 8)
                    try await receiver.append(CVReadOnlyPixelBuffer(image), with: pts)
                }
                writer.endSession(atSourceTime: CMTime(value: 11, timescale: 1))
                receiver.finish()
                await writer.finishWriting()
                if let error = writer.error { throw error }
                video = try await VideoTimeline(url: movie)
            } catch { failure = error }
        }
        finished.wait()
        if let failure { throw failure }
        let timeline = video!
        let t = { (value: Int64) in CMTime(value: 8 + value, timescale: 8) }
        precondition(timeline.range.start == t(0) && timeline.range.end == t(80))
        let first = timeline.frame(at: .zero)!
        precondition(first.start == t(0) && first.end == t(3))
        let second = timeline.frame(at: first.start, step: 1)!
        precondition(second.start == t(3) && second.end == t(4))
        precondition(timeline.frame(at: second.start, step: -1) == first)
        precondition((try? timeline.checkedRange(second)) == nil)
        precondition((try? timeline.checkedRange(CMTimeRange(start: t(1), end: t(8)))) == nil)

        var options = PreprocessOptions()
        let original = AlignmentSignature(preprocess: options, invertMasks: false)
        let masks = MaskingSignature(preprocess: options, invertMasks: false)
        options.videoTrim = CMTimeRange(start: t(3), end: t(7))
        precondition(original != AlignmentSignature(preprocess: options, invertMasks: false))
        precondition(masks != MaskingSignature(preprocess: options, invertMasks: false))

        let code = VideoTimecode(startFrame: 1799, origin: t(3), frameDuration: CMTime(value: 1001, timescale: 30000),
                                 fps: 30, dropFrame: true)
        precondition(code.label(at: t(3)) == "00:00:59;29")
        precondition(code.label(at: t(3) + code.frameDuration) == "00:01:00;02")
        let midnight = VideoTimecode(startFrame: 24 * 3600 * 25 - 1, origin: .zero,
                                     frameDuration: CMTime(value: 1, timescale: 25), fps: 25, dropFrame: false)
        precondition(midnight.label(at: midnight.frameDuration) == "00:00:00:00")
        let fine = VideoTimecode(startFrame: 239, origin: .zero, frameDuration: CMTime(value: 1, timescale: 240),
                                 fps: 240, dropFrame: false)
        precondition(fine.label(at: fine.frameDuration) == "00:00:01:000")
        precondition(VideoTimecode.elapsed(t(3) - t(0)) == "00:00:00.375")

        func extract(_ url: URL, _ clip: CMTimeRange?, fast: Bool = false) throws -> Int {
            try NativeCapturePipeline.extractSharpVideoFrames(videoURL: url, outDir: root, fps: 2, maxFrames: 8,
                isEquirectangular: fast, trim: clip, cancelToken: NativePipelineCancelToken(),
                onStatus: { _ in }, onLog: { _ in }).frameCount
        }
        let pair = try extract(movie, options.videoTrim)
        precondition(pair == 2)
        // Verify that the two JPEGs are precisely the marked frames, in
        // presentation order. Allow for the video and JPEG color transforms.
        for (index, level) in [64, 192].enumerated() {
            let file = root.appendingPathComponent("video_work/images/frame_0000\(index + 1).jpg")
            let source = CGImageSourceCreateWithURL(file as CFURL, nil)!
            let image = CGImageSourceCreateImageAtIndex(source, 0, nil)!
            let ctx = CGContext(data: nil, width: 1, height: 1, bitsPerComponent: 8, bytesPerRow: 1,
                                space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)!
            ctx.draw(image, in: CGRect(x: 0, y: 0, width: 1, height: 1))
            precondition(abs(Int(ctx.data!.load(as: UInt8.self)) - level) < 15)
        }
        let interval = CMTimeRange(start: t(8), end: t(72))
        for fast in [false, true] {
            let count = try extract(movie, interval, fast: fast)
            precondition((2...8).contains(count))
        }

        // A readable prefix does not make the entire movie usable.
        var data = try Data(contentsOf: movie)
        let payload = data.range(of: Data("mdat".utf8))!.upperBound
        let damage = (payload + data.count) / 2
        data.replaceSubrange(damage..., with: Data(repeating: 0xa5, count: data.count - damage))
        let broken = root.appendingPathComponent("damaged.mp4")
        try data.write(to: broken)
        let prefix = try extract(broken, options.videoTrim)
        precondition(prefix == 2)
        let sentinel = root.appendingPathComponent("video_work/images/frame_00001.jpg")
        let previous = try Data(contentsOf: sentinel)
        for fast in [false, true] {
            do {
                _ = try extract(broken, nil, fast: fast)
                preconditionFailure("Accepted a partially decoded movie")
            } catch {
                precondition(error.localizedDescription.contains(broken.lastPathComponent))
            }
            let kept = try Data(contentsOf: sentinel)
            let files = try fm.contentsOfDirectory(atPath: root.path)
            precondition(kept == previous && !files.contains { $0.hasPrefix(".video_work_stage_") })
        }
    }

    static func testParallelStaging() throws {
        guard let helper = NativeCapturePipeline.findBundledBinary("instantgs-heic-extract") else { return }
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let source = root.appendingPathComponent("source.png")
        try NativeCoreMLRunner.saveGrayscalePNG(Array(0...255), width: 16, height: 16, to: source)
        func run(_ name: String, parallel: Bool, fail: Bool = false) throws -> [Data] {
            let dir = root.appendingPathComponent(name)
            try fm.createDirectory(at: dir, withIntermediateDirectories: true)
            let files = (0..<53).map { dir.appendingPathComponent("img_\($0).jpg") }
            let items = files.enumerated().map { i, file in
                ["src": fail && i == 7 ? dir.appendingPathComponent("absent.png").path : source.path,
                 "dst_image": file.path, "stem": "img_\(i)"]
            }
            let manifest = dir.appendingPathComponent("jobs.json")
            let meta = dir.appendingPathComponent("meta.json")
            try JSONSerialization.data(withJSONObject: items).write(to: manifest)
            let rc = try NativeCapturePipeline.runSubprocess(executable: helper,
                arguments: ["--batch-manifest", manifest.path, "--out-meta", meta.path] + (parallel ? ["--parallel"] : []),
                cancelToken: NativePipelineCancelToken())
            if fail {
                precondition(rc != 0 && !fm.fileExists(atPath: meta.path))
                if !parallel { precondition(!fm.fileExists(atPath: files[8].path)) }
                return []
            }
            precondition(rc == 0)
            return try (files + [meta]).map { try Data(contentsOf: $0) }
        }
        let serial = try run("serial", parallel: false)
        let parallel = try run("parallel", parallel: true)
        precondition(serial == parallel)
        _ = try run("failed", parallel: true, fail: true)
        _ = try run("serial-failed", parallel: false, fail: true)
    }

    static func testMaskPrefetch() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let scratch = root.appendingPathComponent("trial")
        let output = root.appendingPathComponent("ready")
        defer { try? fm.removeItem(at: root) }
        let masks = NativeCapturePipeline.VisionMaskPrefetch { _ in
            try fm.createDirectory(at: scratch, withIntermediateDirectories: true)
            for name in ["kept", "dropped"] {
                try Data([1]).write(to: scratch.appendingPathComponent(name + ".png"))
            }
            return scratch
        }
        try masks.publish(to: output, excluding: [root.appendingPathComponent("dropped.jpg")])
        let contents = try fm.contentsOfDirectory(atPath: output.path)
        precondition(contents == ["kept.png"])
        let stopped = DispatchSemaphore(value: 0)
        let cancelled = NativeCapturePipeline.VisionMaskPrefetch { stop in
            while !stop() { Thread.sleep(forTimeInterval: 0.001) }
            stopped.signal()
            throw NativePipelineError.message("cancelled")
        }
        cancelled.cancelAndWait()
        precondition(stopped.wait(timeout: .now()) == .success)
        do {
            try cancelled.publish(to: scratch, excluding: [])
            preconditionFailure("Published a cancelled mask job")
        } catch {
            precondition(!fm.fileExists(atPath: scratch.path))
        }
    }

    static func testMatchRows() throws {
        #if arch(arm64)
        guard let helper = NativeCapturePipeline.findBundledBinary("instantgs-gossamer") else { return }
        let dir = helper.deletingLastPathComponent().appendingPathComponent("Gossamer/Shaders")
        let source = try ["Common", "Matching"].map {
            try String(contentsOf: dir.appendingPathComponent($0 + ".metal"), encoding: .utf8)
        }.joined(separator: "\n")
        let device = MTLCreateSystemDefaultDevice()!
        let library = try device.makeLibrary(source: source, options: nil)
        let pipeline = try device.makeComputePipelineState(function: library.makeFunction(name: "bestInRow")!)
        let queue = device.makeCommandQueue()!
        precondition(pipeline.threadExecutionWidth == 32)
        struct Match { var index: UInt32; var best, second: Float }
        // Odd row counts, incomplete four-column packs, tied scores in different
        // lanes and a runner-up in the same lane as the winner.
        for width in [1, 3, 5, 127, 128, 129, 263, 8192] {
            var data = [Float16](repeating: 0.25, count: 3 * width)
            data[width - 1] = 1
            data[width] = 1
            data[2 * width - 1] = 1
            if width > 128 { data[2 * width + 128] = 0.75 }
            data[2 * width] = 1
            let input = device.makeBuffer(bytes: data, length: data.count * 2, options: .storageModeShared)!
            let output = device.makeBuffer(length: 3 * MemoryLayout<Match>.stride, options: .storageModeShared)!
            let list = device.makeBuffer(length: 12, options: .storageModeShared)!
            let counter = device.makeBuffer(length: 4, options: .storageModeShared)!
            counter.contents().storeBytes(of: UInt32(0), as: UInt32.self)
            let buffer = queue.makeCommandBuffer()!
            let encoder = buffer.makeComputeCommandEncoder()!
            var size = SIMD2<UInt32>(3, UInt32(width))
            var limits = SIMD2<Float>(0.8, 0.85) * 1.001
            encoder.setComputePipelineState(pipeline)
            encoder.setBuffer(input, offset: 0, index: 0)
            encoder.setBytes(&size, length: 8, index: 1)
            encoder.setBuffer(output, offset: 0, index: 2)
            encoder.setBytes(&limits, length: 8, index: 4)
            encoder.setBuffer(list, offset: 0, index: 5)
            encoder.setBuffer(counter, offset: 0, index: 6)
            encoder.dispatchThreads(.init(width: 96, height: 1, depth: 1),
                                    threadsPerThreadgroup: .init(width: 64, height: 1, depth: 1))
            encoder.endEncoding()
            buffer.commit()
            buffer.waitUntilCompleted()
            precondition(buffer.status == .completed)
            let rows = output.contents().assumingMemoryBound(to: Match.self)
            for i in 0..<3 {
                let values = Array(data[i * width..<(i + 1) * width])
                let ordered = values.sorted(by: >)
                precondition(Int(rows[i].index) == values.firstIndex(of: ordered[0]))
                precondition(rows[i].best == Float(ordered[0]) && rows[i].second == (width == 1 ? -1 : Float(ordered[1])))
            }
            precondition(counter.contents().load(as: UInt32.self) == (width == 1 ? 3 : 2))
        }
        #endif
    }

    static func testMaskWriter() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        let writer = NativeCoreMLRunner.MaskWriter()
        let pixels: [UInt8] = [255, 0, 0, 255]
        let first = root.appendingPathComponent("first.png")
        let second = root.appendingPathComponent("second.png")
        try writer.submit(pixels, width: 2, height: 2, to: first)
        try writer.submit(pixels, width: 2, height: 2, to: second)
        precondition(fm.fileExists(atPath: first.path))
        try writer.finish()
        let a = try Data(contentsOf: first)
        let b = try Data(contentsOf: second)
        precondition(!a.isEmpty && a == b)
        // The parent is an ordinary file. A deferred failure must prevent
        // both further work and publication of a successful cache manifest.
        try writer.submit(pixels, width: 2, height: 2, to: first.appendingPathComponent("bad.png"))
        do {
            try writer.finish()
            preconditionFailure("Failed mask write was not surfaced")
        } catch { }
        do {
            try writer.submit(pixels, width: 2, height: 2, to: second)
            preconditionFailure("Accepted another mask after a write failure")
        } catch { }
    }

    static func testVisionInputs() throws {
        let high = PlinthCameraMemory(physical: 24 << 30, available: 8 << 30, processors: 12)
        let low = PlinthCameraMemory(physical: 24 << 30, available: 16 << 20, processors: 12)
        let small = PlinthCameraMemory(physical: 8 << 30, available: 8 << 30, processors: 2)
        precondition(high.canPrefetch(width: 4032, height: 3024))
        precondition(high.signatureWorkers == 4 && high.canVerifyDuringStaging)
        for memory in [low, small] {
            precondition(!memory.canPrefetch(width: 640, height: 480))
            precondition(memory.signatureWorkers == 1 && !memory.canVerifyDuringStaging)
        }
        precondition(!high.canPrefetch(width: Int.max, height: 10))
        precondition(!high.canPrefetch(width: 0, height: 0))

        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let images = root.appendingPathComponent("images")
        let masks = NativeCoreMLRunner.captureMaskDirectory(in: root)
        defer { try? fm.removeItem(at: root) }
        for url in [images, masks] {
            try fm.createDirectory(at: url, withIntermediateDirectories: true)
        }
        var frames: [String: [String: Any]] = [:]
        var urls = [URL]()
        for i in 0..<9 {
            let url = images.appendingPathComponent("view_\(i).png")
            try NativeCoreMLRunner.saveGrayscalePNG([UInt8](repeating: UInt8(i), count: 256),
                                                   width: 16, height: 16, to: url)
            try fm.copyItem(at: url, to: masks.appendingPathComponent(url.lastPathComponent))
            frames["view_\(i)"] = NativeCoreMLRunner.fileSignature(for: url)
            urls.append(url)
        }
        let missing = root.appendingPathComponent("missing.png")
        let signatures = NativeCoreMLRunner.maskSignatures([urls[2], missing, urls[0], urls[1]])
        precondition(signatures[1] == nil)
        for (slot, i) in [(0, 2), (2, 0), (3, 1)] {
            precondition(NSDictionary(dictionary: signatures[slot]!.manifest).isEqual(to: frames["view_\(i)"]!))
        }
        let next = NativeCoreMLRunner.VisionInput()
        next.submit(missing)
        precondition(next.take() == nil)
        next.submit(urls[0])
        let decoded = next.take() ?? NativeCoreMLRunner.loadOrientedCGImage(from: urls[0])
        precondition(decoded?.width == 16 && decoded?.height == 16 && next.take() == nil)

        // Verify two full signature groups and a short tail using a real manifest.
        let config: [String: Any] = ["backend": "apple_vision", "coreml_output": "", "res": 0,
                                     "threshold": 0.5, "dilate": 0, "erode": 0, "soft": false]
        let manifest = masks.appendingPathComponent(".birefnet_cache_manifest.json")
        try JSONSerialization.data(withJSONObject: ["config": config, "frames": frames]).write(to: manifest)
        var hits = [Int]()
        _ = try NativeCoreMLRunner.generateMasks(datasetURL: root, outDir: root, backend: .appleVision,
            coremlPath: "", shouldCancel: { false }, onProgress: { i, _, text in
                if text.contains("(cached)") { hits.append(i) }
            })
        precondition(hits == Array(1...9))
        do {
            _ = try NativeCoreMLRunner.generateMasks(datasetURL: root, outDir: root, backend: .appleVision,
                coremlPath: "", shouldCancel: { true }, onProgress: { _, _, _ in })
            preconditionFailure("Accepted cancelled mask validation")
        } catch { precondition(error.localizedDescription.contains("cancelled")) }
    }

    static func testAlignmentLog() throws {
        precondition(PoseBackend(rawValue: "gossamer") == .gossamer)
        precondition(CoreMLModelKind.gossamer.displayName == "Metal Alignment")
        for status in [0, 1] {
            var log: [String] = []
            var progress: [Int] = []
            let warning = "Failed to import MPS module"
            let script = """
                echo '\(warning)' >&2
                echo 'GOSSAMER_PROGRESS 45'
                echo 'GOSSAMER_POINTS cached 123'
                echo '[Gossamer] 15 cameras'
                echo '  \(warning)  ' >&2
                echo '\(warning) with details' >&2
                printf 'GOSSAMER_ERROR GPU failed' >&2
                exit \(status)
                """
            do {
                try NativeCapturePipeline.runAlignmentHelper(executable: URL(fileURLWithPath: "/bin/sh"),
                    arguments: ["-c", script], cancelToken: NativePipelineCancelToken(),
                    onLog: { log.append($0) }, progress: { progress.append($0) })
                precondition(status == 0)
            } catch {
                precondition(status == 1 && error.localizedDescription == "Metal Alignment exited with status 1")
            }
            precondition(progress == [45])
            precondition(log == ["ALIGNMENT_POINTS cached 123", "[Metal Alignment] 15 cameras",
                                 "\(warning) with details", "ALIGNMENT_ERROR GPU failed"] + (status == 0 ? [] : [warning]))
        }
    }

    static func testGossamer() throws {
        var p = PreprocessOptions()
        func uses(_ n: Int, ordered: Bool = false, wide: Bool = false) -> Bool {
            p.shouldTryGossamer(imageCount: n, ordered: ordered, isWideRig: wide)
        }
        precondition(!uses(15) && uses(16) && uses(32) && uses(33) && uses(256) && !uses(257))
        precondition(!uses(16, ordered: true) && !uses(16, wide: true))
        p.reuseReconstruction = false
        precondition(uses(16) && uses(84))
        p.apply(.balanced)
        precondition(!uses(84))
        p.apply(.maximumQuality)
        precondition(!uses(84))
        p.apply(.fast)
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
        precondition(uses(3) && uses(248) && !uses(257))
        precondition(!uses(248, ordered: true) && !uses(248, wide: true))
        p.apply(.fast)
        precondition(!uses(15) && uses(16) && uses(248) && uses(256) && !uses(257))
        precondition(!p.canLimitVisionMatching(imageCount: 248, ordered: false, isWideRig: false))
        precondition(!p.canReuseReconstruction)
        p.apply(.balanced)
        precondition(!uses(248))
        p.poseBackend = .colmapMetal
        precondition(!uses(248))

        func accepts(_ n: Int = 95, of count: Int = 100, minimum: Int = 2, points: Int = 5000,
                     error: Double = 0.4, low: Int = 80, median: Int = 150) -> Bool {
            let r = GossamerCameraReport(input: count, registered: n, points: points,
                                         medianError: error, minSupport: low, medianSupport: median,
                                         missing: (n..<count).map { "photo_\($0).jpg" })
            return r.rejection(imageCount: count, minimum: minimum) == nil
        }
        precondition(!accepts(14, of: 15) && accepts(15, of: 15))
        precondition(accepts(15, of: 16) && !accepts(14, of: 16) && !accepts(15, of: 16, minimum: 16))
        precondition(!accepts(15, of: 16, low: 29) && !accepts(15, of: 16, error: 1.51))
        precondition(accepts(18, of: 19) && accepts(19, of: 20) && !accepts(18, of: 20))
        precondition(!accepts(37, of: 39) && accepts(38, of: 40))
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
        let original = NativeCapturePipeline.GossamerWeightCheck.Identity(source)
        precondition(original != nil && original == NativeCapturePipeline.GossamerWeightCheck.Identity(source))
        try Data([0, 1, 2]).write(to: source, options: .atomic)
        precondition(original != NativeCapturePipeline.GossamerWeightCheck.Identity(source))
        let check = NativeCapturePipeline.GossamerWeightCheck(model: source, cancelToken: NativePipelineCancelToken())
        defer { check.cancelAndWait() }
        precondition(!check.matches(source))
        do {
            _ = try NativeCapturePipeline.runGossamer(workDir: dir, imageCount: 3, minimum: 2,
                executable: URL(fileURLWithPath: "/usr/bin/false"), model: source,
                weightCheck: check,
                cancelToken: NativePipelineCancelToken(), onStatus: { _ in }, onLog: { _ in }, onProgress: nil)
            preconditionFailure("Accepted invalid model")
        } catch {
            precondition(error.localizedDescription.contains("checksum mismatch"))
        }
        let after = try fm.contentsOfDirectory(atPath: dir.path)
        let unchanged = try Data(contentsOf: source)
        precondition(after == ["images"] && unchanged == Data([0, 1, 2]))
    }

    static func testFisheyeConsensus() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try fm.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? fm.removeItem(at: root) }
        let ctx = CGContext(data: nil, width: 256, height: 256, bitsPerComponent: 8,
                            bytesPerRow: 256, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)!
        func frame(_ i: Int, circular: Bool) {
            let file = root.appendingPathComponent("\(i).png")
            let dst = CGImageDestinationCreateWithURL(file as CFURL, UTType.png.identifier as CFString, 1, nil)!
            ctx.setFillColor(gray: circular ? 0 : 1, alpha: 1)
            ctx.fill(CGRect(x: 0, y: 0, width: 256, height: 256))
            ctx.setFillColor(gray: 1, alpha: 1)
            ctx.fillEllipse(in: CGRect(x: 24, y: 24, width: 208, height: 208))
            CGImageDestinationAddImage(dst, ctx.makeImage()!, nil)
            precondition(CGImageDestinationFinalize(dst))
        }
        for i in 0..<5 { frame(i, circular: i == 0) }
        func projection() -> String {
            IGSStudioEngine.probeProjection(atPath: root.path, allowHeuristic: true)["kind"] as! String
        }
        precondition(projection() == "flat")
        frame(0, circular: false)
        for i in 2..<5 { frame(i, circular: true) }
        precondition(projection() == "fisheye")
    }

    static func testCameraExport() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        defer { try? fm.removeItem(at: root) }
        for (path, ext) in [("colmap/sparse/0", "txt"), ("sparse", "bin")] {
            let dataset = root.appendingPathComponent(ext)
            let sparse = dataset.appendingPathComponent(path)
            let folder = root.appendingPathComponent("export-\(ext)")
            try fm.createDirectory(at: sparse, withIntermediateDirectories: true)
            let manifest = (ext == "txt" ? dataset.appendingPathComponent("colmap") : dataset)
                .appendingPathComponent("rig_manifest.json")
            try Data(#"{"frames":[]}"#.utf8).write(to: manifest)
            let names = ["cameras", "images", "rigs", "frames", "points3D"]
            for name in names {
                precondition(CameraExport.source(for: dataset) == nil)
                let bytes = ext == "txt" ? Data("# \(name) 01 left/photo 1.jpg\n".utf8) : Data([0, 255, UInt8(name.count)])
                try bytes.write(to: sparse.appendingPathComponent("\(name).\(ext)"))
            }
            try Data([1]).write(to: sparse.appendingPathComponent("unrelated.jpg"))
            let source = CameraExport.source(for: dataset)!
            precondition(source.path == sparse.path)
            try CameraExport.save(source: source, to: folder)
            let saved = folder.appendingPathComponent("sparse/0")
            let exported = try fm.contentsOfDirectory(atPath: saved.path)
            precondition(Set(exported) == Set(names.map { "\($0).\(ext)" }))
            for file in exported {
                precondition(fm.contentsEqual(atPath: sparse.appendingPathComponent(file).path,
                                              andPath: saved.appendingPathComponent(file).path))
            }
            precondition(fm.contentsEqual(atPath: manifest.path, andPath: folder.appendingPathComponent("rig_manifest.json").path))
            do {
                try CameraExport.save(source: source, to: folder)
                preconditionFailure("Replaced an existing camera export")
            } catch CocoaError.fileWriteFileExists {}
            if ext == "txt" {
                // A higher-priority camera pair with only a PLY must not
                // accidentally export an older, complete nested solve.
                let active = dataset.appendingPathComponent("sparse")
                try fm.createDirectory(at: active, withIntermediateDirectories: false)
                for file in ["cameras.bin", "images.bin", "points3D.ply"] {
                    try Data([1]).write(to: active.appendingPathComponent(file))
                }
                precondition(CameraExport.source(for: dataset) == nil)
            }
            try fm.removeItem(at: sparse.appendingPathComponent("images.\(ext)"))
            let other = root.appendingPathComponent("incomplete")
            do {
                try CameraExport.save(source: source, to: other)
                preconditionFailure("Exported an incomplete camera model")
            } catch CocoaError.fileReadCorruptFile {}
            precondition(!fm.fileExists(atPath: other.path))
        }
    }

    static func testCameraReuse() throws {
        let fm = FileManager.default
        let root = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        let photos = root.appendingPathComponent("images")
        let sparse = root.appendingPathComponent("colmap/sparse/0")
        let work = root.appendingPathComponent("out/sfm_work")
        defer { try? fm.removeItem(at: root) }
        for dir in [photos, sparse, work] { try fm.createDirectory(at: dir, withIntermediateDirectories: true) }
        let context = CGContext(data: nil, width: 64, height: 48, bitsPerComponent: 8,
                                bytesPerRow: 64, space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0)!
        func photo(_ name: String, lens: String = "") {
            let file = photos.appendingPathComponent(name)
            let dst = CGImageDestinationCreateWithURL(file as CFURL, UTType.jpeg.identifier as CFString, 1, nil)!
            let props = [kCGImagePropertyExifDictionary: [kCGImagePropertyExifLensModel: lens]]
            CGImageDestinationAddImage(dst, context.makeImage()!, props as CFDictionary)
            precondition(CGImageDestinationFinalize(dst))
        }
        photo("a.jpg")
        photo("b.jpg", lens: "8mm Fish-Eye")
        let info = IGSStudioEngine.probeProjection(atPath: photos.path, allowHeuristic: true)
        precondition(info["kind"] as? String == "fisheye")
        photo("b.jpg")
        let cameras = sparse.appendingPathComponent("cameras.txt")
        let poses = sparse.appendingPathComponent("images.txt")
        let points = sparse.appendingPathComponent("points3D.txt")
        let camera = "1 OPENCV_FISHEYE 64 48 30 30 32 24 0 0 0 0\n"
        let lines = "1 1 0 0 0 0 0 0 1 a.jpg\n20 20 1\n2 1 0 0 0 -1 0 0 1 b.jpg\n10 20 1\n"
        func checkSource(_ path: URL?, kind: String = "") {
            let probe = IGSStudioEngine.probeInput(atPath: photos.path)
            precondition(probe.reconstructionPath == (path?.path ?? ""))
            precondition(probe.reconstructionKind == kind)
            precondition(probe.reconstructionViews == (kind.isEmpty ? 0 : 2))
            if !kind.isEmpty { precondition(probe.detailSummary == "\(kind) cameras available") }
        }
        checkSource(nil)
        try Data(camera.utf8).write(to: cameras)
        try Data(lines.utf8).write(to: poses)
        func detected() -> Bool { IGSStudioEngine.existingReconstruction(atPath: photos.path) != nil }
        precondition(!detected())
        checkSource(sparse) // Missing point cloud can be revealed, never reused.
        try Data("1 0 0 3 120 90 60 0.1 1 0 2 0\n".utf8).write(to: points)
        precondition(detected())
        checkSource(sparse, kind: "COLMAP")
        let selected = IGSStudioEngine.probeInput(atPath: photos.path)
        precondition(selected.reconstructionKind == "COLMAP" && selected.projectionKind == "fisheye")
        let parent = IGSStudioEngine.probeInput(atPath: root.path)
        precondition(parent.kind == "COLMAP" && parent.hasSparsePoints && parent.viewCount == 2)
        let token = NativePipelineCancelToken()
        var options = PreprocessOptions()
        options.autoMaskMode = .off
        func reuse() throws -> NativePrepResult {
            try NativeCapturePipeline.runNativePreparation(
                src: photos, outDir: root.appendingPathComponent("out"), probeKind: "UnposedImages",
                isVideo: false, preprocess: options, explicitMasksDir: "", invertMasks: false,
                cancelToken: token, onStatus: { _ in }, onLog: { _ in })
        }
        let result = try reuse()
        precondition(result.captureKind == "Existing+COLMAP" && result.registeredViews == 2)
        precondition(result.datasetDir.standardizedFileURL.path == root.standardizedFileURL.path)
        precondition(result.depthsDir == nil && result.depthMode == nil)

        // Opening images/ must preserve the depth representation without re-running alignment.
        let depths = root.appendingPathComponent("depths")
        try fm.createDirectory(at: depths, withIntermediateDirectories: false)
        let raster = depths.appendingPathComponent("a.npy")
        let pixels = [Float](repeating: 2, count: 64 * 48)
        try IGSStudioEngine.writeNpyFloat32(pixels.withUnsafeBytes { Data($0) }, width: 64, height: 48, toPath: raster.path)
        let originalDepth = try Data(contentsOf: raster)
        let meta = root.appendingPathComponent("plinth_meta.json")
        func writeMetadata(metric: Bool, disparity: Bool) throws {
            let frame = ["has_depth": true, "is_metric_depth": metric, "is_disparity": disparity]
            let capture: [String: Any] = ["has_depth": true, "has_metric_depth": metric, "by_stem": ["a": frame]]
            try JSONSerialization.data(withJSONObject: capture).write(to: meta)
        }
        func checkMode(_ expected: String) throws {
            let reused = try reuse()
            precondition(reused.depthsDir?.path == depths.path)
            precondition(reused.depthMode == expected, "Expected \(expected), got \(reused.depthMode ?? "nil")")
            let saved = try Data(contentsOf: root.appendingPathComponent("out/_prepared_dataset.json"))
            let json = try JSONSerialization.jsonObject(with: saved) as? [String: Any]
            precondition(json?["depth_mode"] as? String == expected)
        }
        try writeMetadata(metric: true, disparity: false)
        try checkMode("metric")
        // Even a metric sensor can have an unscaled solve. Its saved alignment result wins.
        let prepared = root.appendingPathComponent("_prepared_dataset.json")
        var saved = ["dataset_dir": root.path, "depths_dir": depths.path, "depth_mode": "pearson"]
        try JSONSerialization.data(withJSONObject: saved).write(to: prepared)
        try checkMode("pearson")
        saved["dataset_dir"] = work.path
        try JSONSerialization.data(withJSONObject: saved).write(to: prepared)
        try checkMode("metric")
        try writeMetadata(metric: false, disparity: false)
        try checkMode("pearson")
        try writeMetadata(metric: false, disparity: true)
        try checkMode("pearson_disp")
        let afterDepth = try Data(contentsOf: raster)
        precondition(originalDepth == afterDepth)
        try fm.removeItem(at: prepared)
        // A copied Studio solve can retain its cache record without its parent manifest.
        let cached = CameraReuse(input: "original", output: try CameraReuse.outputKey(root, cancel: token),
                                 imageCount: 2, registeredViews: 2, depthMode: "inv", hasGravity: false, solver: "test")
        let recordURL = root.appendingPathComponent(CameraReuse.filename)
        try JSONEncoder().encode(cached).write(to: recordURL)
        try checkMode("inv")
        try fm.removeItem(at: meta)
        try checkMode("pearson") // Changed outputs invalidate the record.
        try fm.removeItem(at: recordURL)
        let da3 = depths.appendingPathComponent(".da3_cache_manifest.json")
        try Data("{}".utf8).write(to: da3)
        try checkMode("pearson_disp")
        try fm.removeItem(at: raster)
        let empty = try reuse()
        precondition(empty.depthsDir == nil && empty.depthMode == nil)
        let after = try String(contentsOf: poses, encoding: .utf8)
        precondition(after == lines)
        photo("extra.jpg")
        precondition(!detected())
        checkSource(sparse)
        // Opening a partial COLMAP dataset directly is intentional.
        let direct = root.appendingPathComponent("sparse")
        try fm.moveItem(at: sparse.deletingLastPathComponent(), to: direct)
        checkSource(direct.appendingPathComponent("0"))
        let partial = IGSStudioEngine.probeInput(atPath: root.path)
        precondition(partial.kind == "COLMAP" && partial.reconstructionPath.isEmpty)
        try fm.moveItem(at: direct, to: sparse.deletingLastPathComponent())
        try fm.removeItem(at: photos.appendingPathComponent("extra.jpg"))
        for invalid in ["a.jpg", "../b.jpg", "missing.jpg"] {
            try Data(lines.replacingOccurrences(of: "b.jpg", with: invalid).utf8).write(to: poses)
            precondition(!detected())
        }
        try Data(lines.utf8).write(to: poses)
        try Data(camera.replacingOccurrences(of: "64 48", with: "32 48").utf8).write(to: cameras)
        precondition(!detected())
        try fm.removeItem(at: sparse)
        let tf = root.appendingPathComponent("transforms.json")
        let matrix = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1]]
        for names in [["a.jpg"], ["a.jpg", "b.jpg"]] {
            let frames = names.map { ["file_path": "images/" + $0, "transform_matrix": matrix] as [String: Any] }
            let obj: [String: Any] = ["frames": frames, "fl_x": 42, "camera_model": "OPENCV_FISHEYE",
                                      "depth_unit_scale_factor": 0.001]
            try JSONSerialization.data(withJSONObject: obj).write(to: tf)
            precondition(detected() == (names.count == 2))
            checkSource(tf, kind: names.count == 2 ? "Transforms" : "")
        }
        let singular = root.appendingPathComponent("depth")
        try fm.createDirectory(at: singular, withIntermediateDirectories: false)
        try originalDepth.write(to: singular.appendingPathComponent("a.npy"))
        let transforms = try reuse()
        precondition(transforms.captureKind == "Existing+Transforms" && transforms.datasetDir.path == tf.path)
        precondition(transforms.depthMode == "metric" && transforms.depthsDir?.path == singular.path)
        var invalidMatrix = matrix
        invalidMatrix[2] = invalidMatrix[0]
        let invalidFrames = ["a.jpg", "b.jpg"].map {
            ["file_path": "images/" + $0, "transform_matrix": invalidMatrix] as [String: Any]
        }
        let invalid: [String: Any] = ["frames": invalidFrames, "fl_x": 42]
        try JSONSerialization.data(withJSONObject: invalid).write(to: tf)
        precondition(!detected())
        let signature = AlignmentSignature(preprocess: options, invertMasks: false)
        precondition(options.canReuseReconstruction)
        precondition(options.cameraReuseBlocker == nil)
        options.reuseReconstruction = false
        precondition(!options.canReuseReconstruction && signature != AlignmentSignature(preprocess: options, invertMasks: false))
        precondition(options.cameraReuseBlocker == nil)
        options.reuseReconstruction = true
        options.lensMode = .normal
        precondition(!options.canReuseReconstruction && options.cameraReuseBlocker?.contains("Lens Projection") == true)
        options.lensMode = .auto
        let input = try CameraReuse.inputKey(photos, options: options, cancel: token)
        options.apply(.balanced)
        let balanced = try CameraReuse.inputKey(photos, options: options, cancel: token)
        precondition(input == balanced)
        options.apply(.maximumQuality)
        let full = try CameraReuse.inputKey(photos, options: options, cancel: token)
        precondition(input != full)
        options.apply(.fast)
        try Data("gravity".utf8).write(to: photos.appendingPathComponent("a_gravity.TXT"))
        let changed = try CameraReuse.inputKey(photos, options: options, cancel: token)
        precondition(input != changed)
        let output = try CameraReuse.outputKey(work, cancel: token)
        let record = CameraReuse(input: input, output: output, imageCount: 2, registeredViews: 2,
                                 depthMode: nil, hasGravity: false, solver: "test")
        try JSONEncoder().encode(record).write(to: work.appendingPathComponent(CameraReuse.filename))
        precondition(CameraReuse.load(work, input: input, cancel: token) != nil)
        precondition(CameraReuse.load(work, input: changed, cancel: token) == nil)
        try Data("changed".utf8).write(to: work.appendingPathComponent("gravity.json"))
        precondition(CameraReuse.load(work, input: input, cancel: token) == nil)
    }

    static func testPresets() {
        let enabled = TrainingStrategies(shuffleViews: true, optimizerPruning: true, multiviewError: true)
        let disabled = TrainingStrategies()
        var training = TrainingParams()
        precondition(training.preset == .standard && training.strategies == enabled)
        for preset in TrainingPreset.allCases {
            training.apply(preset)
            precondition(training.strategyOverride == nil && training.strategies == enabled)
            switch preset {
            case .quick:
                precondition(training.iterations == 3_000 && training.resolution == -2 && training.qualityPreset == 0)
                precondition(training.maxGaussians == 500_000)
            case .standard:
                precondition(training.iterations == 15_000 && training.resolution == -1 && training.qualityPreset == 2)
                precondition(training.maxGaussians == 0 && training.useBilaGrid && training.emaFinal && !training.optPP)
            case .highQuality:
                precondition(training.iterations == 30_000 && training.resolution == 1 && training.qualityPreset == 2)
                precondition(training.maxGaussians == 0 && training.useBilaGrid && training.emaFinal && training.optPP)
            }
            var custom = training
            custom.iterations -= 500
            precondition(custom.strategies == disabled)
            precondition(custom.maxGaussians == training.maxGaussians)
            custom.strategies.multiviewError = true
            precondition(custom.strategies == TrainingStrategies(multiviewError: true))

            custom = training
            custom.batchSize = 1
            precondition(custom.strategies == disabled)
            custom.batchSize = 0
            custom.progressive = false
            precondition(custom.strategies == disabled)
            custom.progressive = true
            custom.use2DGS = true
            precondition(custom.strategies == disabled)
            custom.use2DGS = false
            custom.resumePath = "/resumed"
            precondition(custom.maxGaussians == 0 && custom.strategies == disabled)
            custom.resumePath = ""
            custom.resolution = 2
            precondition(custom.maxGaussians == 0 && custom.strategies == disabled)
            custom = training
            custom.qualityPreset = preset == .quick ? 2 : 0
            precondition(custom.maxGaussians == 0 && custom.strategies == disabled)
            custom = training
            custom.useMCMC = true
            precondition(custom.maxGaussians == 0 && custom.strategies == disabled)

            training.strategies.shuffleViews = false
            precondition(training.strategies == TrainingStrategies(optimizerPruning: true, multiviewError: true))
            training.strategies.optimizerPruning = false
            training.strategies.multiviewError = false
            precondition(training.strategyOverride == disabled && training.strategies == disabled)
        }

        var options = PreprocessOptions()
        precondition(options.imagePreparationPreset == .fast)
        precondition(options.limitVisionPairs && options.limitSIFTFeatures)
        precondition(options.maskBackend == .appleVision && options.monoDepthMode == .off)

        options.apply(.balanced)
        precondition(options.imagePreparationPreset == .balanced)
        precondition(options.limitVisionPairs && options.limitSIFTFeatures)
        precondition(options.maskBackend == .birefnet && options.monoDepthMode == .auto)

        func signature() -> AlignmentSignature {
            AlignmentSignature(preprocess: options, invertMasks: false)
        }
        let balanced = signature()
        options.limitVisionPairs = false
        precondition(options.imagePreparationPreset == nil && signature() != balanced)
        options.limitVisionPairs = true
        options.limitSIFTFeatures = false
        precondition(options.imagePreparationPreset == nil && signature() != balanced)

        options.apply(.maximumQuality)
        precondition(options.imagePreparationPreset == .maximumQuality)
        precondition(!options.limitVisionPairs && !options.limitSIFTFeatures)
        precondition(options.maskBackend == .birefnet && options.monoDepthMode == .auto)
        options.apply(.balanced)
        precondition(signature() == balanced)

        options.sfmMatcher = .sequential
        precondition(options.imagePreparationPreset == nil)
        options.sfmMatcher = .auto
        options.poseBackend = .vggtmuHybrid
        precondition(options.imagePreparationPreset == nil)
        options.autoMaskMode = .off  // Environment capture
        options.photoMaxFrames = 75
        options.apply(.fast)
        precondition(options.imagePreparationPreset == .fast)
        precondition(options.poseBackend == .auto && options.sfmMatcher == .auto)
        precondition(options.limitVisionPairs && options.limitSIFTFeatures)
        precondition(options.maskBackend == .appleVision && options.monoDepthMode == .off)
        precondition(options.autoMaskMode == .off && options.photoMaxFrames == 75)
        options.maskBackend = .birefnet
        precondition(options.imagePreparationPreset == nil)
        options.monoDepthMode = .auto
        precondition(options.imagePreparationPreset == .balanced)
    }

    static func testMatchingScope() {
        var options = PreprocessOptions()
        func eligible(_ count: Int, ordered: Bool = false, wide: Bool = false) -> Bool {
            options.canLimitVisionMatching(imageCount: count, ordered: ordered, isWideRig: wide)
        }
        precondition(!eligible(32) && eligible(33) && eligible(256) && !eligible(257))
        precondition(!eligible(82, ordered: true) && !eligible(82, wide: true))
        options.turntableMode = true
        precondition(!eligible(82))
        options.turntableMode = false
        for backend in PoseBackend.allCases {
            options.poseBackend = backend
            for matcher in SfMMatcher.allCases {
                options.sfmMatcher = matcher
                let expected = [.auto, .colmapSparse].contains(backend) && [.auto, .visionPairs].contains(matcher)
                precondition(eligible(82) == expected)
            }
        }
    }

    static func testDepthPercentile() {
        func check(_ input: [Float]) {
            let valid = input.filter { $0.isFinite && $0 > 0 }.sorted()
            let expected: Float = valid.isEmpty ? 1 : valid[valid.count / 100]
            precondition(NativeCoreMLRunner.positiveDepthP1(input).bitPattern == expected.bitPattern)
        }
        check([])
        check([.nan, .infinity, -.infinity, -1, 0, -0.0])
        check([.leastNonzeroMagnitude, .greatestFiniteMagnitude, .infinity, .nan])
        var seed: UInt32 = 7478
        for count in [1, 2, 43, 99, 100, 101, 200, 1_000, 10_000, 100_000, 2_000_000] {
            check(Array(repeating: 1, count: count))
            check((0..<count).map { _ in
                seed = 1664525 &* seed &+ 1013904223
                return Float(bitPattern: seed)
            })
            check((0..<count).map { Float(bitPattern: 1 + UInt32($0 % 17)) })
        }
    }
}
