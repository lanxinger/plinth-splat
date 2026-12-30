import AVFoundation
import CoreGraphics
import Foundation
import ImageIO
import UniformTypeIdentifiers

final class NativePipelineCancelToken: @unchecked Sendable {
    private let lock = NSLock()
    private var cancelled = false
    private var activeProcess: Process?

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    func setProcess(_ proc: Process?) {
        lock.lock()
        let already = cancelled
        activeProcess = proc
        lock.unlock()
        if already, let p = proc, p.isRunning {
            p.terminate()
        }
    }

    func cancel() {
        lock.lock()
        cancelled = true
        let p = activeProcess
        lock.unlock()
        if let p = p, p.isRunning {
            let pid = p.processIdentifier
            if pid > 0 { kill(pid, SIGTERM) }
            p.terminate()
        }
    }
}

struct NativePrepResult {
    let datasetDir: URL
    let depthsDir: URL?
    let depthMode: String?
    let masksDir: URL?
    let captureKind: String
    let imageCount: Int
    let registeredViews: Int
    let hasGravity: Bool
    let recommendOptPoses: Bool
    let needsPythonNeuralFallback: Bool
    let fallbackReason: String?
    var sharpnessByName: [String: Double] = [:]
    var minFeatureDistByName: [String: Double] = [:]
}

enum NativePipelineError: LocalizedError {
    case message(String)
    var errorDescription: String? {
        switch self { case .message(let m): return m }
    }
}

enum NativeCapturePipeline {
    private static let colmapSparseModels: Set<String> = ["PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"]

    static func findBundledBinary(_ name: String) -> URL? {
        let fm = FileManager.default
        var cands: [URL] = []
        if let execURL = Bundle.main.executableURL {
            cands.append(execURL.deletingLastPathComponent().appendingPathComponent(name))
        }
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath, isDirectory: true)
        cands.append(cwd.appendingPathComponent("build/\(name)"))
        return cands.first { fm.isExecutableFile(atPath: $0.path) }
    }

    static func findColmapBinary() -> URL? {
        let fm = FileManager.default
        let env = ProcessInfo.processInfo.environment
        var cands: [String] = []
        if let e = env["COLMAP_BIN"], !e.isEmpty { cands.append(e) }
        if let cm = env["COLMAP_METAL_DIR"], !cm.isEmpty {
            cands.append(cm + "/build-mac/mvs-ON/src/colmap/exe/colmap")
            cands.append(cm + "/build/src/colmap/exe/colmap")
        }
        if let bundled = findBundledBinary("colmap") { cands.append(bundled.path) }
        let home = NSHomeDirectory()
        cands.append(home + "/GIT/colmap-metal/build-mac/mvs-ON/src/colmap/exe/colmap")
        cands.append(home + "/GIT/colmap-metal/build/src/colmap/exe/colmap")
        cands.append("/opt/homebrew/bin/colmap")
        cands.append("/usr/local/bin/colmap")
        if let found = cands.first(where: { fm.isExecutableFile(atPath: $0) }) {
            return URL(fileURLWithPath: found)
        }
        if let pathEnv = env["PATH"] {
            for d in pathEnv.split(separator: ":") {
                let p = "\(d)/colmap"
                if fm.isExecutableFile(atPath: p) { return URL(fileURLWithPath: p) }
            }
        }
        return nil
    }

    static func findGlomapBinary() -> URL? {
        let fm = FileManager.default
        for p in ["/opt/homebrew/bin/glomap", "/usr/local/bin/glomap"] {
            if fm.isExecutableFile(atPath: p) { return URL(fileURLWithPath: p) }
        }
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for d in pathEnv.split(separator: ":") {
                let p = "\(d)/glomap"
                if fm.isExecutableFile(atPath: p) { return URL(fileURLWithPath: p) }
            }
        }
        return nil
    }

    private static func probeColmapCapabilities(colmap: URL) -> (isMetal: Bool, hasGlobal: Bool) {
        let proc = Process()
        proc.executableURL = colmap
        proc.arguments = ["-h"]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        do {
            try proc.run()
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            let text = String(data: data, encoding: .utf8) ?? ""
            return (text.contains("with Metal"), text.contains("global_mapper"))
        } catch {
            return (false, false)
        }
    }

    @discardableResult
    static func runSubprocess(
        executable: URL,
        arguments: [String],
        cancelToken: NativePipelineCancelToken,
        onLine: ((String) -> Void)? = nil
    ) throws -> Int32 {
        if cancelToken.isCancelled {
            throw NativePipelineError.message("Cancelled")
        }
        let proc = Process()
        proc.executableURL = executable
        proc.arguments = arguments
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = pipe
        cancelToken.setProcess(proc)
        defer { cancelToken.setProcess(nil) }
        try proc.run()
        // Close the cancellation race between registering and launching the child.
        if cancelToken.isCancelled && proc.isRunning { proc.terminate() }
        // Drain on the calling worker so even the final diagnostics arrive before
        // the exit status. A read can split a line or a UTF-8 character.
        var pending = Data()
        while true {
            let chunk = pipe.fileHandleForReading.availableData
            if chunk.isEmpty { break }
            pending.append(chunk)
            while let end = pending.firstIndex(of: 0x0A) {
                if end > pending.startIndex { onLine?(String(decoding: pending[..<end], as: UTF8.self)) }
                pending.removeSubrange(...end)
            }
        }
        if !pending.isEmpty { onLine?(String(decoding: pending, as: UTF8.self)) }
        proc.waitUntilExit()
        return proc.terminationStatus
    }

    private static func laplacianVariance(cg: CGImage) -> Double {
        let maxSide = max(cg.width, cg.height)
        let scale = maxSide > 640 ? (640.0 / Double(maxSide)) : 1.0
        let w = max(8, Int(Double(cg.width) * scale))
        let h = max(8, Int(Double(cg.height) * scale))
        var gray = [UInt8](repeating: 0, count: w * h)
        guard let ctx = CGContext(
            data: &gray,
            width: w, height: h,
            bitsPerComponent: 8, bytesPerRow: w,
            space: CGColorSpaceCreateDeviceGray(),
            bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue).rawValue
        ) else { return 0 }
        ctx.interpolationQuality = .low
        ctx.draw(cg, in: CGRect(x: 0, y: 0, width: w, height: h))
        if w < 3 || h < 3 { return 0 }
        var sum = 0.0
        var sumSq = 0.0
        var count = 0.0
        for y in 1..<(h - 1) {
            let row = y * w
            for x in 1..<(w - 1) {
                let lap = 4.0 * Double(gray[row + x])
                    - Double(gray[(y - 1) * w + x])
                    - Double(gray[(y + 1) * w + x])
                    - Double(gray[row + x - 1])
                    - Double(gray[row + x + 1])
                sum += lap
                sumSq += lap * lap
                count += 1.0
            }
        }
        guard count > 0 else { return 0 }
        let mean = sum / count
        return max(0.0, sumSq / count - mean * mean)
    }

    private static func saveJPEG(_ cg: CGImage, to url: URL, quality: CGFloat = 0.95) throws {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        guard let dest = CGImageDestinationCreateWithURL(url as CFURL, UTType.jpeg.identifier as CFString, 1, nil) else {
            throw NativePipelineError.message("Failed creating JPEG destination \(url.path)")
        }
        CGImageDestinationAddImage(dest, cg, [kCGImageDestinationLossyCompressionQuality: quality] as CFDictionary)
        if !CGImageDestinationFinalize(dest) {
            throw NativePipelineError.message("Failed writing JPEG \(url.path)")
        }
    }

    // At video rates a slow pan can move less than half a grid cell per frame.
    // As in Gossamer's FrameScorer, measure over up to a quarter second, using
    // shorter spans to avoid searching beyond the grid's ±4-cell vertical reach.
    private static let gridWidth = 64
    private static let gridHeight = 36

    struct VideoMotion {
        private let spans: [Int]
        private var history: [[Int32]]
        private var frame = 0

        init(frameRate: Double) {
            let limit = frameRate.isFinite ? Int(min(60, max(1, (frameRate / 4).rounded()))) : 1
            var steps = [1]
            while let last = steps.last, last < limit { steps.append(min(4 * last, limit)) }
            spans = steps
            history = Array(repeating: [], count: limit)
        }

        mutating func add(_ grid: [Int32]) -> Float {
            var distance: Float = 0
            var measured = 1
            for span in spans where span <= frame {
                // Allow half a cell for rounding in the preceding measurement.
                if (distance + 0.5) * Float(span) > 4 * Float(measured) { break }
                let previous = history[(frame - span) % history.count]
                distance = estimateGridShift(prev: previous, cur: grid)
                measured = span
            }
            history[frame % history.count] = grid
            frame += 1
            return distance / Float(gridWidth * measured)
        }
    }

    static func selectMotionSpacedFrames(
        frames: [(time: CMTime, way: Float, sharpness: Float)],
        maxFrames: Int,
        minFrames: Int = 60
    ) -> [Int] {
        guard maxFrames > 0 else { return [] }
        guard maxFrames > 1, let totalWay = frames.last?.way, totalWay > 0 else {
            return frames.isEmpty ? [] : [0]
        }
        let spacing: Float = 0.05
        let smallestSpacing: Float = 0.015
        // The loop includes both endpoints, so count is the number of intervals.
        let count = min(maxFrames - 1, max(1, minFrames - 1, Int(totalWay / spacing)), max(2, Int(totalWay / smallestSpacing)))
        let step = totalWay / Float(count)

        var chosen: [Int] = []
        var i = 0
        for k in 0...count {
            let place = Float(k) * step
            while i < frames.count && frames[i].way < place - 0.5 * step { i += 1 }
            var best: Int?
            var j = i
            while j < frames.count && frames[j].way <= place + 0.5 * step {
                if let b = best {
                    if frames[j].sharpness > frames[b].sharpness { best = j }
                } else {
                    best = j
                }
                j += 1
            }
            if best == nil && i < frames.count { best = i }
            if let b = best, (chosen.last.map { $0 < b } ?? true) {
                chosen.append(b)
            }
        }
        let filtered = chosen.filter { idx in
            var best = frames[idx].sharpness
            for dir in [-1, 1] {
                var j = idx + dir
                while frames.indices.contains(j) && abs(frames[j].way - frames[idx].way) < spacing {
                    best = max(best, frames[j].sharpness)
                    j += dir
                }
            }
            return frames[idx].sharpness > 0.5 * best
        }
        return filtered.count >= 2 ? filtered : chosen
    }

    static func yPlaneMotionGrid(base: UnsafePointer<UInt8>, width: Int, height: Int, stride: Int) -> [Int32] {
        let gw = gridWidth, gh = gridHeight
        var grid = [Int32](repeating: 0, count: gw * gh)
        for gy in 0..<gh {
            let sy = min(height - 1, (gy * height) / gh)
            let row = base.advanced(by: sy * stride)
            let dst = gy * gw
            for gx in 0..<gw {
                let sx = min(width - 1, (gx * width) / gw)
                grid[dst + gx] = Int32(row[sx])
            }
        }
        return grid
    }

    private static func yPlaneLaplacianVariance(base: UnsafePointer<UInt8>, width: Int, height: Int, stride: Int) -> Float {
        guard width >= 4 && height >= 4 else { return 0 }
        let step = max(1, min(width, height) / 240)
        var sum = 0.0
        var sumSq = 0.0
        var count = 0.0
        var y = step
        while y < height - step {
            let rowC = base.advanced(by: y * stride)
            let rowU = base.advanced(by: (y - step) * stride)
            let rowD = base.advanced(by: (y + step) * stride)
            var x = step
            while x < width - step {
                let lap = 4.0 * Double(rowC[x]) - Double(rowU[x]) - Double(rowD[x]) - Double(rowC[x - step]) - Double(rowC[x + step])
                sum += lap
                sumSq += lap * lap
                count += 1.0
                x += step
            }
            y += step
        }
        guard count > 0 else { return 0 }
        let mean = sum / count
        return Float(max(0.0, sumSq / count - mean * mean))
    }

    private static func estimateGridShift(prev: [Int32], cur: [Int32]) -> Float {
        let gw = gridWidth, gh = gridHeight
        func sad(dx: Int, dy: Int) -> Int64 {
            var total: Int64 = 0
            var n: Int64 = 0
            let y0 = max(0, -dy), y1 = min(gh, gh - dy)
            let x0 = max(0, -dx), x1 = min(gw, gw - dx)
            for y in y0..<y1 {
                let rP = y * gw
                let rC = (y + dy) * gw
                for x in x0..<x1 {
                    total += Int64(abs(prev[rP + x] - cur[rC + x + dx]))
                    n += 1
                }
            }
            return n > 0 ? (total * 1000 / n) : Int64.max
        }
        let zeroSAD = sad(dx: 0, dy: 0)
        if zeroSAD < 1500 { return 0.0 } // nearly identical frame
        var bestDx = 0, bestDy = 0, bestSAD = zeroSAD
        // Coarse search [-6..6] x [-4..4] step 2
        for dy in stride(from: -4, through: 4, by: 2) {
            for dx in stride(from: -6, through: 6, by: 2) {
                if dx == 0 && dy == 0 { continue }
                let s = sad(dx: dx, dy: dy)
                if s < bestSAD { bestSAD = s; bestDx = dx; bestDy = dy }
            }
        }
        // Fine ±1 refinement
        let cdx = bestDx, cdy = bestDy
        for dy in (cdy - 1)...(cdy + 1) {
            for dx in (cdx - 1)...(cdx + 1) {
                guard abs(dx) <= 6 && abs(dy) <= 4 else { continue }
                let s = sad(dx: dx, dy: dy)
                if s < bestSAD { bestSAD = s; bestDx = dx; bestDy = dy }
            }
        }
        if bestDx == 0 && bestDy == 0 { return 0.0 }
        // Require at least 5% SAD reduction vs zero-shift to reject pure flicker/noise.
        if Double(bestSAD) >= Double(zeroSAD) * 0.95 { return 0.0 }
        return Float(hypot(Double(bestDx), Double(bestDy)))
    }

    private static let sfmWorkMarker = ".instantgs_sfm_work"

    private static func pathsOverlap(_ a: URL, _ b: URL) -> Bool {
        let ca = a.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let cb = b.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let n = min(ca.count, cb.count)
        return n > 0 && Array(ca.prefix(n)) == Array(cb.prefix(n))
    }

    private static func validateOwnedOrEmptyDir(_ workDir: URL) throws {
        let fm = FileManager.default
        guard fm.fileExists(atPath: workDir.path) else { return }
        let attributes = try fm.attributesOfItem(atPath: workDir.path)
        guard attributes[.type] as? FileAttributeType == .typeDirectory else {
            throw NativePipelineError.message("Refusing to overwrite unowned existing path \(workDir.path). Choose a fresh output directory.")
        }
        let marker = workDir.appendingPathComponent(sfmWorkMarker)
        if let attrs = try? fm.attributesOfItem(atPath: marker.path),
           attrs[.type] as? FileAttributeType == .typeRegular { return }
        if !(try fm.contentsOfDirectory(atPath: workDir.path)).isEmpty {
            throw NativePipelineError.message("Refusing to overwrite unowned existing directory \(workDir.path). Choose a fresh output directory.")
        }
    }

    private static func publishStagedWork(_ staged: URL, to workDir: URL) throws {
        let fm = FileManager.default
        try Data("instantgs\n".utf8).write(to: staged.appendingPathComponent(sfmWorkMarker))
        try validateOwnedOrEmptyDir(workDir)
        if fm.fileExists(atPath: workDir.path) {
            _ = try fm.replaceItemAt(workDir, withItemAt: staged, options: .usingNewMetadataOnly)
        } else {
            try fm.moveItem(at: staged, to: workDir)
        }
    }

    static func extractSharpVideoFrames(
        videoURL: URL,
        outDir: URL,
        fps: Double,
        maxFrames: Int,
        isEquirectangular: Bool = false,
        trim: CMTimeRange? = nil,
        cancelToken: NativePipelineCancelToken,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void
    ) throws -> (workDir: URL, frameCount: Int) {
        guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
        guard maxFrames >= 2 else { throw NativePipelineError.message("Video requires at least two frames") }
        let fm = FileManager.default
        let workDir = outDir.appendingPathComponent("video_work", isDirectory: true)
        if pathsOverlap(workDir, videoURL) {
            throw NativePipelineError.message("Output staging directory \(workDir.path) overlaps input video \(videoURL.path). Choose an output directory outside the input.")
        }
        try validateOwnedOrEmptyDir(workDir)
        let stageDir = outDir.appendingPathComponent(".video_work_stage_\(UUID().uuidString)", isDirectory: true)
        let imgDir = stageDir.appendingPathComponent("images", isDirectory: true)
        defer { try? fm.removeItem(at: stageDir) }
        try fm.createDirectory(at: imgDir, withIntermediateDirectories: true)

        let metaSem = DispatchSemaphore(value: 0)
        var timeline: VideoTimeline?
        var natSize = CGSize.zero
        var metadataError: Error?
        Task {
            defer { metaSem.signal() }
            do {
                let video = try await VideoTimeline(url: videoURL)
                timeline = video
                natSize = (try? await video.track.load(.naturalSize)) ?? .zero
            } catch {
                metadataError = error
            }
        }
        metaSem.wait()
        guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
        guard let video = timeline else {
            throw NativePipelineError.message("Cannot read \(videoURL.lastPathComponent). \(metadataError?.localizedDescription ?? "")")
        }
        let asset = video.asset, track = video.track
        let clip = try video.checkedRange(trim)
        let durSec = clip.duration.seconds
        if trim != nil {
            onLog("[native] Video range \(VideoTimecode.elapsed(clip.start)) to \(VideoTimecode.elapsed(clip.end))")
        }

        func timeAt(_ fraction: Double) -> CMTime {
            let time = clip.start + CMTime(seconds: durSec * fraction, preferredTimescale: 600_000)
            return video.frame(at: time)?.start ?? time
        }

        func decode(_ generator: AVAssetImageGenerator, _ time: CMTime) throws -> (CGImage, CMTime) {
            guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
            let sem = DispatchSemaphore(value: 0)
            var image: CGImage?
            var actual = CMTime.invalid
            var failure: Error?
            generator.generateCGImageAsynchronously(for: time) { cg, pts, error in
                image = cg
                actual = pts
                failure = error
                sem.signal()
            }
            sem.wait()
            guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
            guard let image, failure == nil, actual.isNumeric, clip.containsTime(actual) else {
                let reason = failure?.localizedDescription ?? "No frame in the selected range."
                throw NativePipelineError.message("Cannot read \(videoURL.lastPathComponent) at \(VideoTimecode.elapsed(time)). \(reason)")
            }
            return (image, actual)
        }

        // Fast single-pass Y-plane motion & sharpness scan:
        // Use keyframe sample-cursor fast scan for 4K+/360° long videos (avoids decoding every frame).
        var selectedTimes: [CMTime] = []
        var totalWay: Float = 0.0
        var scannedCount = 0
        var scannedToEnd = false
        let useKeyframeScan = (max(natSize.width, natSize.height) >= 3840 || isEquirectangular) && durSec >= 8.0
        if useKeyframeScan {
            onStatus("Scanning video keyframes…")
            var syncTimes: [CMTime] = []
            if let cursor = video.cursor(at: clip.start) {
                var stride = 1, syncCount = 0
                repeat {
                    if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                    let pts = video.presentationTime(of: cursor)
                    if pts >= clip.end { break }
                    if pts >= clip.start, cursor.currentSampleSyncInfo.sampleIsFullSync.boolValue {
                        if syncCount % stride == 0 { syncTimes.append(pts) }
                        syncCount += 1
                        if syncTimes.count == 800 {
                            syncTimes = syncTimes.enumerated().compactMap { $0.offset.isMultiple(of: 2) ? $0.element : nil }
                            stride *= 2
                        }
                    }
                } while cursor.stepInPresentationOrder(byCount: 1) == 1
            }
            let byDuration = Int(min(400, durSec * 2.0))
            let byCount = min(maxFrames, 200) * 2
            let minNeeded = min(byDuration, byCount)
            if syncTimes.count < max(2, minNeeded) {
                let nEven = max(byCount, byDuration)
                syncTimes = (0..<nEven).map { timeAt((Double($0) + 0.5) / Double(nEven)) }
            }
            let candCount = min(syncTimes.count, 400)
            let candTimes = (0..<candCount).map { syncTimes[$0 * syncTimes.count / candCount] }
            onLog(String(format: "[native] Keyframe fast scan: %d candidate frames (%.0fx%.0f, %.1fs, equirect=%@)",
                         candTimes.count, natSize.width, natSize.height, durSec, isEquirectangular ? "yes" : "no"))

            // Release each chunk before decoding another. A failed candidate
            // must stop extraction rather than silently shortening the movie.
            var scanned: [(time: CMTime, way: Float, sharpness: Float)] = []
            var prevGrid: [Int32]?
            var way: Float = 0.0
            let graySpace = CGColorSpaceCreateDeviceGray()
            let travelFloor: Float = isEquirectangular ? 0.0005 : 0.0
            let chunkSize = 32
            for start in stride(from: 0, to: candTimes.count, by: chunkSize) {
                if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                let end = min(candTimes.count, start + chunkSize)
                onStatus("Scanning keyframes (\(100 * start / candTimes.count)%)…")
                let workers = min(4, end - start)
                var decoded = [CGImage?](repeating: nil, count: end - start)
                let decodeLock = NSLock()
                var decodeError: Error?
                DispatchQueue.concurrentPerform(iterations: workers) { worker in
                    let generator = AVAssetImageGenerator(asset: asset)
                    generator.appliesPreferredTrackTransform = true
                    generator.maximumSize = CGSize(width: 640, height: 640)
                    let tolerance = trim == nil ? CMTime(seconds: 0.25, preferredTimescale: 600) : .zero
                    generator.requestedTimeToleranceBefore = tolerance
                    generator.requestedTimeToleranceAfter = tolerance
                    for i in stride(from: start + worker, to: end, by: workers) {
                        do {
                            let (image, _) = try decode(generator, candTimes[i])
                            decodeLock.withLock { decoded[i - start] = image }
                        } catch {
                            decodeLock.withLock { decodeError = error }
                            break
                        }
                    }
                }
                if let decodeError { throw decodeError }
                for (offset, optCG) in decoded.enumerated() {
                    if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                    guard let cg = optCG else { continue }
                    let idx = start + offset
                    let iw = max(16, min(640, cg.width))
                    let ih = max(16, min(640, cg.height))
                    var gray = [UInt8](repeating: 0, count: iw * ih)
                    if let gCtx = CGContext(data: &gray, width: iw, height: ih, bitsPerComponent: 8,
                                            bytesPerRow: iw, space: graySpace,
                                            bitmapInfo: CGImageAlphaInfo.none.rawValue) {
                        gCtx.interpolationQuality = .low
                        gCtx.draw(cg, in: CGRect(x: 0, y: 0, width: iw, height: ih))
                        gray.withUnsafeBufferPointer { bp in
                            guard let base = bp.baseAddress else { return }
                            let grid = yPlaneMotionGrid(base: base, width: iw, height: ih, stride: iw)
                            let sharp = yPlaneLaplacianVariance(base: base, width: iw, height: ih, stride: iw)
                            if let prev = prevGrid {
                                way += max(travelFloor, estimateGridShift(prev: prev, cur: grid) / Float(gridWidth))
                            }
                            prevGrid = grid
                            scanned.append((time: candTimes[idx], way: way, sharpness: sharp))
                        }
                    }
                }
            }
            scannedCount = scanned.count
            totalWay = way
            if scanned.count >= 2 && totalWay >= 0.03 {
                let idxs = selectMotionSpacedFrames(frames: scanned, maxFrames: maxFrames, minFrames: min(maxFrames, isEquirectangular ? 24 : 60))
                selectedTimes = idxs.map { scanned[$0].time }
            }
        } else if natSize.width > 0, natSize.height > 0 {
            let scale = min(1.0, 640.0 / max(natSize.width, natSize.height))
            let rw = max(16, Int(natSize.width * scale / 2.0) * 2)
            let rh = max(16, Int(natSize.height * scale / 2.0) * 2)
            let output = AVAssetReaderTrackOutput(track: track, outputSettings: [
                kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_420YpCbCr8BiPlanarFullRange,
                kCVPixelBufferWidthKey as String: rw,
                kCVPixelBufferHeightKey as String: rh,
            ])
            var started = false
            do {
                let reader = try AVAssetReader(asset: asset)
                reader.timeRange = clip
                guard reader.canAdd(output) else { throw NativePipelineError.message("Unsupported video pixel format") }
                let provider = reader.outputProvider(for: output)
                try reader.start()
                started = true
                defer { reader.cancelReading() }
                onStatus("Scanning video motion & sharpness…")
                var scanned: [(time: CMTime, way: Float, sharpness: Float)] = []
                var motion = VideoMotion(frameRate: video.nominalRate)
                var way: Float = 0.0
                var scanError: Error?
                let scanSem = DispatchSemaphore(value: 0)
                Task {
                    defer { scanSem.signal() }
                    do {
                        while let sample = try await provider.next() {
                            if cancelToken.isCancelled { break }
                            autoreleasepool {
                                sample.withUnsafeSampleBuffer { sb in
                                    let ts = CMSampleBufferGetPresentationTimeStamp(sb)
                                    guard ts.isNumeric, clip.containsTime(ts), let pb = CMSampleBufferGetImageBuffer(sb) else { return }
                                    CVPixelBufferLockBaseAddress(pb, .readOnly)
                                    defer { CVPixelBufferUnlockBaseAddress(pb, .readOnly) }
                                    guard let base = CVPixelBufferGetBaseAddressOfPlane(pb, 0) else { return }
                                    let w = CVPixelBufferGetWidthOfPlane(pb, 0)
                                    let h = CVPixelBufferGetHeightOfPlane(pb, 0)
                                    let stride = CVPixelBufferGetBytesPerRowOfPlane(pb, 0)
                                    let ptr = base.assumingMemoryBound(to: UInt8.self)
                                    let grid = yPlaneMotionGrid(base: ptr, width: w, height: h, stride: stride)
                                    let sharp = yPlaneLaplacianVariance(base: ptr, width: w, height: h, stride: stride)
                                    way += motion.add(grid)
                                    scanned.append((time: ts, way: way, sharpness: sharp))
                                    if scanned.count % 30 == 1 {
                                        let pct = Int(min(100.0, ((ts - clip.start).seconds / durSec) * 100.0))
                                        onStatus("Scanning video motion (\(pct)%)…")
                                    }
                                }
                            }
                        }
                    } catch {
                        scanError = error
                    }
                }
                scanSem.wait()
                if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                if let scanError { throw scanError }
                if reader.status == .failed {
                    throw reader.error ?? NativePipelineError.message("Video decoding failed.")
                }
                if let last = video.lastFrame(in: clip), (scanned.last?.time ?? .negativeInfinity) < last.start {
                    throw NativePipelineError.message("Video ended before \(VideoTimecode.elapsed(last.start)).")
                }
                scannedToEnd = true
                scannedCount = scanned.count
                totalWay = way
                if scanned.count >= 2 && totalWay >= 0.03 {
                    let idxs = selectMotionSpacedFrames(frames: scanned, maxFrames: maxFrames, minFrames: min(maxFrames, 60))
                    selectedTimes = idxs.map { scanned[$0].time }
                }
            } catch {
                if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                // Retry a format that cannot start the motion reader. After
                // reading starts, a decoder error means the clip is incomplete.
                if started {
                    throw NativePipelineError.message("Could not read \(videoURL.lastPathComponent) to the end of the selected video. \(error.localizedDescription)")
                }
                onLog("[native] Could not scan \(videoURL.lastPathComponent). \(error.localizedDescription) Trying time-based extraction.")
            }
        }

        guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
        let gen = AVAssetImageGenerator(asset: asset)
        gen.appliesPreferredTrackTransform = true
        gen.requestedTimeToleranceBefore = .zero
        gen.requestedTimeToleranceAfter = .zero
        // A sparse scan can succeed even when a movie breaks off between
        // its final keyframe and the selected out point.
        if !scannedToEnd, let last = video.lastFrame(in: clip) {
            gen.maximumSize = CGSize(width: 128, height: 128)
            _ = try decode(gen, last.start)
            gen.maximumSize = .zero
        }

        // On a very short trim, or two frames of unequal length, uniform
        // sample points can all land on the same frame.
        if selectedTimes.count < 2, trim != nil, let first = video.frame(at: clip.start),
           let last = video.lastFrame(in: clip), first.end == last.start || durSec * fps <= 2 {
            selectedTimes = [first.start, last.start]
        }
        var lastSaved = CMTime.negativeInfinity
        var saved = 0
        if selectedTimes.count >= 2 {
            onLog(String(format: "[native] Motion-spaced video extraction: total_travel=%.2f widths, scanned=%d -> selected=%d sharp frames",
                         totalWay, scannedCount, selectedTimes.count))
            onStatus("Extracting \(selectedTimes.count) motion-spaced frames…")
            for (idx, cm) in selectedTimes.enumerated() {
                let (cg, actual) = try decode(gen, cm)
                if actual > lastSaved {
                    lastSaved = actual
                    saved += 1
                    try saveJPEG(cg, to: imgDir.appendingPathComponent(String(format: "frame_%05d.jpg", saved)), quality: 0.95)
                }
                if saved % 10 == 0 || idx + 1 == selectedTimes.count {
                    onStatus("Extracted \(saved)/\(selectedTimes.count) motion-spaced frames…")
                }
            }
        } else {
            // Fallback for short or stationary clips: uniform time-binned sharpest frame selection.
            let targetBins = max(2, Int(min(Double(maxFrames), ceil(durSec * max(0.25, fps)))))
            let samplesPerBin = max(1, Int(min(3, ceil((durSec * 6.0) / Double(targetBins)))))
            onStatus("Extracting \(targetBins) sharp frames via AVFoundation…")
            onLog("[native] Time-binned video extraction (travel=\(String(format: "%.3f", totalWay))): \(String(format: "%.2fs", durSec)), \(targetBins) bins × \(samplesPerBin) samples")
            for b in 0..<targetBins {
                if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                var bestCG: CGImage?
                var bestTime = CMTime.invalid
                var bestScore = -1.0
                for s in 0..<samplesPerBin {
                    let frac = (Double(s) + 0.5) / Double(samplesPerBin)
                    let cm = timeAt((Double(b) + frac) / Double(targetBins))
                    let (cg, actual) = try decode(gen, cm)
                    guard actual > lastSaved else { continue }
                    let score = (samplesPerBin == 1) ? 1.0 : laplacianVariance(cg: cg)
                    if score > bestScore {
                        bestScore = score
                        bestCG = cg
                        bestTime = actual
                    }
                }
                if let cg = bestCG {
                    lastSaved = bestTime
                    saved += 1
                    try saveJPEG(cg, to: imgDir.appendingPathComponent(String(format: "frame_%05d.jpg", saved)), quality: 0.95)
                }
                if saved % 10 == 0 || b + 1 == targetBins {
                    onStatus("Extracted \(saved)/\(targetBins) frames…")
                }
            }
        }
        guard saved >= 2 else {
            throw NativePipelineError.message("\(videoURL.lastPathComponent) yielded fewer than 2 distinct frames (\(saved)).")
        }
        guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
        try publishStagedWork(stageDir, to: workDir)
        return (workDir, saved)
    }

    private static func prepareUnposedImages(
        srcDir: URL,
        outDir: URL,
        maxFrames: Int,
        blurFilter: Bool,
        cancelToken: NativePipelineCancelToken,
        onStaging: (Int) -> Void,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void
    ) throws -> (workDir: URL, imageCount: Int, sharpnessByName: [String: Double]) {
        let fm = FileManager.default
        let workDir = outDir.appendingPathComponent("sfm_work", isDirectory: true)

        let searchDir: URL = {
            let sub = srcDir.appendingPathComponent("images", isDirectory: true)
            var isDir: ObjCBool = false
            return (fm.fileExists(atPath: sub.path, isDirectory: &isDir) && isDir.boolValue) ? sub : srcDir
        }()
        var discovered = NativeCoreMLRunner.discoverImages(in: searchDir).map { $0.url }
        guard discovered.count >= 2 else {
            throw NativePipelineError.message("Need at least 2 images in \(srcDir.path)")
        }

        if pathsOverlap(workDir, srcDir) || pathsOverlap(workDir, searchDir) {
            throw NativePipelineError.message("Output staging directory \(workDir.path) overlaps input photos in \(srcDir.path). Choose an output directory outside the source photos.")
        }
        for u in discovered {
            if pathsOverlap(workDir, u) || pathsOverlap(workDir, u.deletingLastPathComponent()) {
                throw NativePipelineError.message("Output staging directory \(workDir.path) overlaps input photo \(u.path). Choose an output directory outside the source photos.")
            }
        }
        try validateOwnedOrEmptyDir(workDir)

        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        let stageDir = outDir.appendingPathComponent(".sfm_work_stage_\(UUID().uuidString)", isDirectory: true)
        let imgDir = stageDir.appendingPathComponent("images", isDirectory: true)
        let depDir = stageDir.appendingPathComponent("depths", isDirectory: true)
        let metaURL = stageDir.appendingPathComponent("plinth_meta.json")
        var sharpnessByName: [String: Double] = [:]
        do {
            try fm.createDirectory(at: imgDir, withIntermediateDirectories: true)

            if blurFilter && discovered.count >= 8 {
                onStatus("Filtering blurry photos…")
                let scored: [(URL, Double)] = discovered.map { u in
                    let score = NativeCoreMLRunner.loadOrientedCGImage(from: u).map(laplacianVariance) ?? 0
                    sharpnessByName[u.lastPathComponent] = score
                    return (u, score)
                }
                let sortedScores = scored.map { $0.1 }.sorted()
                let thr = sortedScores[max(0, Int(Double(sortedScores.count) * 0.15))]
                let kept = scored.filter { $0.1 >= thr }.map { $0.0 }
                if kept.count >= 2 {
                    onLog("[native] Blur filter dropped \(discovered.count - kept.count) outlier images")
                    discovered = kept
                }
            }
            if maxFrames > 0 && discovered.count > maxFrames {
                var sampled: [URL] = []
                for i in 0..<maxFrames {
                    let idx = Int(Double(i) * Double(discovered.count - 1) / Double(max(1, maxFrames - 1)))
                    sampled.append(discovered[idx])
                }
                discovered = sampled
            }

            onStaging(discovered.count)
            if let heicTool = findBundledBinary("instantgs-heic-extract") {
                onStatus("Staging \(discovered.count) photos & extracting HEIC depth/gravity…")
                try fm.createDirectory(at: depDir, withIntermediateDirectories: true)
                var entries: [[String: Any]] = []
                for (idx, u) in discovered.enumerated() {
                    let stem = String(format: "img_%05d", idx + 1)
                    let origExt = u.pathExtension.lowercased()
                    let isHEIC = ["heic", "heif"].contains(origExt)
                    let dstExt = isHEIC ? "jpg" : (origExt.isEmpty ? "jpg" : origExt)
                    let dstName = "\(stem).\(dstExt)"
                    let dstImg = imgDir.appendingPathComponent(dstName)
                    let dstDep = depDir.appendingPathComponent("\(stem).npy")
                    if let sc = sharpnessByName[u.lastPathComponent] { sharpnessByName[dstName] = sc }
                    entries.append([
                        "src": u.path,
                        "dst_image": dstImg.path,
                        "dst_depth": dstDep.path,
                        "stem": stem,
                    ])
                }
                let manifestURL = stageDir.appendingPathComponent("_heic_manifest.json")
                let mData = try JSONSerialization.data(withJSONObject: entries, options: [])
                try mData.write(to: manifestURL)
                let rc = try runSubprocess(
                    executable: heicTool,
                    arguments: ["--batch-manifest", manifestURL.path, "--out-meta", metaURL.path, "--quality", "95", "--parallel"],
                    cancelToken: cancelToken,
                    onLine: onLog
                )
                try? fm.removeItem(at: manifestURL)
                if rc != 0 {
                    throw NativePipelineError.message("instantgs-heic-extract failed with status \(rc)")
                }
                if let deps = try? fm.contentsOfDirectory(at: depDir, includingPropertiesForKeys: nil),
                   deps.filter({ $0.pathExtension == "npy" }).isEmpty {
                    try? fm.removeItem(at: depDir)
                }
            } else {
                // Fallback if instantgs-heic-extract is not bundled: copy/transcode via ImageIO with unique names
                onStatus("Staging \(discovered.count) photos…")
                for (idx, u) in discovered.enumerated() {
                    if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
                    let stem = String(format: "img_%05d", idx + 1)
                    let ext = u.pathExtension.lowercased()
                    let dstName: String
                    if ["heic", "heif"].contains(ext), let cg = NativeCoreMLRunner.loadOrientedCGImage(from: u) {
                        dstName = "\(stem).jpg"
                        try saveJPEG(cg, to: imgDir.appendingPathComponent(dstName))
                    } else {
                        let dstExt = ext.isEmpty ? "jpg" : ext
                        dstName = "\(stem).\(dstExt)"
                        try fm.copyItem(at: u, to: imgDir.appendingPathComponent(dstName))
                    }
                    if let sc = sharpnessByName[u.lastPathComponent] { sharpnessByName[dstName] = sc }
                }
            }

            guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
            try publishStagedWork(stageDir, to: workDir)
            return (workDir, discovered.count, sharpnessByName)
        } catch {
            try? fm.removeItem(at: stageDir)
            throw error
        }
    }

    private static func remapPlinthAfterColmapSparse(workDir: URL, nameMapURL: URL) {
        let fm = FileManager.default
        guard let data = try? Data(contentsOf: nameMapURL),
              let nameMap = try? JSONSerialization.jsonObject(with: data) as? [String: [String: String]] else { return }

        let depDir = workDir.appendingPathComponent("depths", isDirectory: true)
        var isDir: ObjCBool = false
        if fm.fileExists(atPath: depDir.path, isDirectory: &isDir), isDir.boolValue {
            let staged = workDir.appendingPathComponent("_depths_cs_remap", isDirectory: true)
            try? fm.removeItem(at: staged)
            try? fm.createDirectory(at: staged, withIntermediateDirectories: true)
            var copied = 0
            for (pubName, info) in nameMap {
                let origStem = info["orig_stem"] ?? ""
                let pubStem = URL(fileURLWithPath: pubName).deletingPathExtension().lastPathComponent
                let src = depDir.appendingPathComponent("\(origStem).npy")
                if fm.fileExists(atPath: src.path) {
                    try? fm.copyItem(at: src, to: staged.appendingPathComponent("\(pubStem).npy"))
                    copied += 1
                }
            }
            if copied > 0 {
                let old = workDir.appendingPathComponent("_depths_pre_cs", isDirectory: true)
                try? fm.removeItem(at: old)
                try? fm.moveItem(at: depDir, to: old)
                try? fm.moveItem(at: staged, to: depDir)
                try? fm.removeItem(at: old)
            } else {
                try? fm.removeItem(at: staged)
            }
        }

        let metaURL = workDir.appendingPathComponent("plinth_meta.json")
        guard let mData = try? Data(contentsOf: metaURL),
              var pm = try? JSONSerialization.jsonObject(with: mData) as? [String: Any] else { return }
        let origByName = (pm["by_name"] as? [String: [String: Any]]) ?? [:]
        let origByStem = (pm["by_stem"] as? [String: [String: Any]]) ?? [:]
        var newByName: [String: [String: Any]] = [:]
        var newByStem: [String: [String: Any]] = [:]
        for (pubName, info) in nameMap {
            let origName = info["orig_name"] ?? ""
            let origStem = info["orig_stem"] ?? ""
            let pubStem = URL(fileURLWithPath: pubName).deletingPathExtension().lastPathComponent
            guard var entry = origByName[origName] ?? origByStem[origStem] else { continue }
            entry["image_name"] = pubName
            entry["stem"] = pubStem
            if (entry["has_depth"] as? Bool) == true,
               fm.fileExists(atPath: depDir.appendingPathComponent("\(pubStem).npy").path) {
                entry["depth_name"] = "\(pubStem).npy"
            }
            newByName[pubName] = entry
            newByStem[pubStem] = entry
        }
        pm["by_name"] = newByName
        pm["by_stem"] = newByStem
        if let outData = try? JSONSerialization.data(withJSONObject: pm, options: [.prettyPrinted, .sortedKeys]) {
            try? outData.write(to: metaURL, options: .atomic)
        }
    }

    private static func remapMasksAfterColmapSparse(workDir: URL, srcMaskDir: URL) -> URL {
        let fm = FileManager.default
        let nmURL = workDir.appendingPathComponent("_cs_name_map.json")
        guard let data = try? Data(contentsOf: nmURL),
              let nameMap = try? JSONSerialization.jsonObject(with: data) as? [String: [String: String]] else {
            return srcMaskDir
        }
        let dstMasks = workDir.appendingPathComponent("masks", isDirectory: true)
        let sameDir = srcMaskDir.standardizedFileURL.resolvingSymlinksInPath() == dstMasks.standardizedFileURL.resolvingSymlinksInPath()
        let staged = workDir.appendingPathComponent("_masks_cs_remap", isDirectory: true)
        try? fm.removeItem(at: staged)
        try? fm.createDirectory(at: staged, withIntermediateDirectories: true)

        var byStem: [String: URL] = [:]
        for item in NativeCoreMLRunner.discoverImages(in: srcMaskDir) {
            byStem[item.url.lastPathComponent.lowercased()] = item.url
            byStem[item.url.deletingPathExtension().lastPathComponent.lowercased()] = item.url
        }
        var copied = 0
        for (pubName, info) in nameMap {
            let origName = (info["orig_name"] ?? "").lowercased()
            let origStem = (info["orig_stem"] ?? "").lowercased()
            let pubStem = URL(fileURLWithPath: pubName).deletingPathExtension().lastPathComponent
            guard let mp = byStem[origName] ?? byStem[origStem] ?? byStem["\(origName).png"] else { continue }
            let dst = staged.appendingPathComponent("\(pubStem).\(mp.pathExtension)")
            if sameDir {
                try? fm.copyItem(at: mp, to: dst)
            } else {
                try? fm.createSymbolicLink(at: dst, withDestinationURL: mp)
                if !fm.fileExists(atPath: dst.path) { try? fm.copyItem(at: mp, to: dst) }
            }
            copied += 1
        }
        if copied == 0 {
            try? fm.removeItem(at: staged)
            return srcMaskDir
        }
        let old = workDir.appendingPathComponent("_masks_pre_cs", isDirectory: true)
        try? fm.removeItem(at: old)
        if fm.fileExists(atPath: dstMasks.path) { try? fm.moveItem(at: dstMasks, to: old) }
        try? fm.moveItem(at: staged, to: dstMasks)
        try? fm.removeItem(at: old)
        return dstMasks
    }

    private static func stageColmapMasks(imgDir: URL, maskDir: URL, outDir: URL, invert: Bool) throws -> URL {
        let fm = FileManager.default
        try? fm.removeItem(at: outDir)
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        var byStem: [String: URL] = [:]
        for item in NativeCoreMLRunner.discoverImages(in: maskDir) {
            byStem[item.url.lastPathComponent.lowercased()] = item.url
            byStem[item.url.deletingPathExtension().lastPathComponent.lowercased()] = item.url
        }
        for item in NativeCoreMLRunner.discoverImages(in: imgDir) {
            let imgURL = item.url
            guard let imgCG = NativeCoreMLRunner.loadOrientedCGImage(from: imgURL) else { continue }
            let w = imgCG.width, h = imgCG.height
            let dst = outDir.appendingPathComponent("\(imgURL.lastPathComponent).png")
            let mp = byStem[imgURL.lastPathComponent.lowercased()] ?? byStem[imgURL.deletingPathExtension().lastPathComponent.lowercased()]
            var out = [UInt8](repeating: 255, count: w * h)
            if let mp = mp, let mCG = NativeCoreMLRunner.loadOrientedCGImage(from: mp) {
                var gray = [UInt8](repeating: 0, count: w * h)
                if let ctx = CGContext(
                    data: &gray, width: w, height: h,
                    bitsPerComponent: 8, bytesPerRow: w,
                    space: CGColorSpaceCreateDeviceGray(),
                    bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue).rawValue
                ) {
                    ctx.interpolationQuality = .none
                    ctx.draw(mCG, in: CGRect(x: 0, y: 0, width: w, height: h))
                    for i in 0..<(w * h) {
                        let v = invert ? (255 - gray[i]) : gray[i]
                        out[i] = v > 127 ? 255 : 0
                    }
                }
            }
            try NativeCoreMLRunner.saveGrayscalePNG(out, width: w, height: h, to: dst)
        }
        return outDir
    }

    private static func createMaskedSfmImages(imgDir: URL, maskDir: URL, outDir: URL, invert: Bool) throws -> URL {
        let fm = FileManager.default
        try? fm.removeItem(at: outDir)
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)
        var byStem: [String: URL] = [:]
        for item in NativeCoreMLRunner.discoverImages(in: maskDir) {
            byStem[item.url.lastPathComponent.lowercased()] = item.url
            byStem[item.url.deletingPathExtension().lastPathComponent.lowercased()] = item.url
        }
        for item in NativeCoreMLRunner.discoverImages(in: imgDir) {
            let imgURL = item.url
            let dst = outDir.appendingPathComponent(imgURL.lastPathComponent)
            guard let mp = byStem[imgURL.lastPathComponent.lowercased()] ?? byStem[imgURL.deletingPathExtension().lastPathComponent.lowercased()],
                  let imgCG = NativeCoreMLRunner.loadOrientedCGImage(from: imgURL),
                  let mCG = NativeCoreMLRunner.loadOrientedCGImage(from: mp) else {
                try? fm.copyItem(at: imgURL, to: dst)
                continue
            }
            let w = imgCG.width, h = imgCG.height
            var rgba = [UInt8](repeating: 0, count: w * h * 4)
            var mask = [UInt8](repeating: 0, count: w * h)
            if let rCtx = CGContext(
                data: &rgba, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w * 4,
                space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
            ), let mCtx = CGContext(
                data: &mask, width: w, height: h,
                bitsPerComponent: 8, bytesPerRow: w,
                space: CGColorSpaceCreateDeviceGray(),
                bitmapInfo: CGBitmapInfo(rawValue: CGImageAlphaInfo.none.rawValue).rawValue
            ) {
                rCtx.draw(imgCG, in: CGRect(x: 0, y: 0, width: w, height: h))
                mCtx.interpolationQuality = .none
                mCtx.draw(mCG, in: CGRect(x: 0, y: 0, width: w, height: h))
                for i in 0..<(w * h) {
                    let raw = invert ? (255 - mask[i]) : mask[i]
                    let a = Float(raw) / 255.0
                    let off = i * 4
                    rgba[off + 0] = UInt8(max(0, min(255, Int(Float(rgba[off + 0]) * a + 128.0 * (1.0 - a)))))
                    rgba[off + 1] = UInt8(max(0, min(255, Int(Float(rgba[off + 1]) * a + 128.0 * (1.0 - a)))))
                    rgba[off + 2] = UInt8(max(0, min(255, Int(Float(rgba[off + 2]) * a + 128.0 * (1.0 - a)))))
                }
                if let outCG = rCtx.makeImage() {
                    try saveJPEG(outCG, to: dst, quality: 0.95)
                    continue
                }
            }
            try? fm.copyItem(at: imgURL, to: dst)
        }
        return outDir
    }

    private static func restoreUnmaskedImages(workDir: URL, origImgDir: URL, nameMapURL: URL) {
        let fm = FileManager.default
        guard let data = try? Data(contentsOf: nameMapURL),
              let nameMap = try? JSONSerialization.jsonObject(with: data) as? [String: [String: String]] else { return }
        let pubDir = workDir.appendingPathComponent("images", isDirectory: true)
        for (pubName, info) in nameMap {
            guard let origName = info["orig_name"] else { continue }
            let src = origImgDir.appendingPathComponent(origName)
            let pub = pubDir.appendingPathComponent(pubName)
            guard fm.fileExists(atPath: src.path), fm.fileExists(atPath: pub.path),
                  let pubCG = NativeCoreMLRunner.loadOrientedCGImage(from: pub),
                  let srcCG = NativeCoreMLRunner.loadOrientedCGImage(from: src) else { continue }
            if srcCG.width == pubCG.width && srcCG.height == pubCG.height &&
                ["jpg", "jpeg"].contains(src.pathExtension.lowercased()) {
                try? fm.removeItem(at: pub)
                try? fm.copyItem(at: src, to: pub)
            } else {
                let w = pubCG.width, h = pubCG.height
                if let ctx = CGContext(
                    data: nil, width: w, height: h,
                    bitsPerComponent: 8, bytesPerRow: 0,
                    space: CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB(),
                    bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
                ) {
                    ctx.interpolationQuality = .high
                    ctx.draw(srcCG, in: CGRect(x: 0, y: 0, width: w, height: h))
                    if let scaled = ctx.makeImage() {
                        try? saveJPEG(scaled, to: pub, quality: 0.95)
                    }
                }
            }
        }
    }

    private static func countRegisteredImages(sparse0: URL) -> Int {
        let bin = sparse0.appendingPathComponent("images.bin")
        if let fh = try? FileHandle(forReadingFrom: bin),
           let d = try? fh.read(upToCount: 8), d.count == 8 {
            try? fh.close()
            return Int(d.withUnsafeBytes { $0.load(as: UInt64.self) })
        }
        let txt = sparse0.appendingPathComponent("images.txt")
        if let content = try? String(contentsOf: txt, encoding: .utf8) {
            let lines = content.split(separator: "\n").filter { !$0.trimmingCharacters(in: .whitespaces).hasPrefix("#") && !$0.trimmingCharacters(in: .whitespaces).isEmpty }
            return lines.count / 2
        }
        return 0
    }

    private static func selectLargestSparseComponent(sparseDir: URL) -> Int {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(at: sparseDir, includingPropertiesForKeys: [.isDirectoryKey]) else { return 0 }
        var bestURL: URL?
        var bestCount = 0
        for e in entries where e.lastPathComponent.allSatisfy({ $0.isNumber }) {
            let c = countRegisteredImages(sparse0: e)
            if c > bestCount { bestCount = c; bestURL = e }
        }
        guard let best = bestURL else { return 0 }
        let zero = sparseDir.appendingPathComponent("0", isDirectory: true)
        if best.lastPathComponent != "0" {
            let tmp = sparseDir.appendingPathComponent("_best_tmp", isDirectory: true)
            try? fm.removeItem(at: tmp)
            try? fm.moveItem(at: best, to: tmp)
            try? fm.removeItem(at: zero)
            try? fm.moveItem(at: tmp, to: zero)
        }
        return bestCount
    }

    private static func visionPairTopK(forImageCount count: Int) -> Int {
        guard count > 1 else { return 0 }
        return min(count - 1, min(20, max(12, count / 4)))
    }

    private static func writeVisionPairs(_ pairs: [(String, String)], to url: URL) throws {
        let content = pairs.map { "\($0.0) \($0.1)" }.joined(separator: "\n") + "\n"
        try content.write(to: url, atomically: true, encoding: .utf8)
    }

    private static func findNeuralPosePython() -> String? {
        let fm = FileManager.default
        let cands = [
            NativeCoreMLRunner.defaultNeuralPoseVenvURL.appendingPathComponent("bin/python").path,
            "/opt/homebrew/bin/python3",
            "/usr/local/bin/python3",
        ]
        return cands.first { fm.isExecutableFile(atPath: $0) }
    }

    private static func findScript(_ name: String) -> URL? {
        let fm = FileManager.default
        var cands: [URL] = []
        if let res = Bundle.main.resourceURL {
            cands.append(res.appendingPathComponent(name))
        }
        let exeDir = URL(fileURLWithPath: CommandLine.arguments[0]).deletingLastPathComponent()
        cands.append(exeDir.appendingPathComponent("../Resources/\(name)").standardized)
        cands.append(URL(fileURLWithPath: FileManager.default.currentDirectoryPath).appendingPathComponent("metal/scripts/\(name)"))
        return cands.first { fm.isReadableFile(atPath: $0.path) }
    }

    // Both Vision and Gossamer read the same staged photos. Keep provisional
    // masks inside the camera trial until the solve passes every check. A
    // rejected solve must stop this reader before COLMAP can rename photos.
    final class VisionMaskPrefetch: @unchecked Sendable {
        private let queue = DispatchQueue(label: "PlinthSplat.visionDuringPose", qos: .userInitiated)
        private let stop = NativePipelineCancelToken()
        private var result: Result<URL, Error>? // accessed only on queue

        init(generate: @escaping (@escaping () -> Bool) throws -> URL) {
            queue.async { [self] in
                result = Result { try generate { [stop] in stop.isCancelled } }
            }
        }

        func cancelAndWait() {
            stop.cancel()
            queue.sync {}
        }

        func publish(to destination: URL, excluding dropped: [URL]) throws {
            let directory = try queue.sync {
                guard let result else { throw NativePipelineError.message("Vision masks are unavailable") }
                return try result.get()
            }
            // Only locally enumerated, uniquely numbered staging names reach here.
            for file in dropped {
                let stem = file.deletingPathExtension().lastPathComponent
                try FileManager.default.removeItem(at: directory.appendingPathComponent("\(stem).png"))
            }
            // Never replace an existing cache. The normal post-pose pass checks
            // hashes and rebuilds the manifest for just the registered images.
            try FileManager.default.moveItem(at: directory, to: destination)
        }
    }

    // This result is private to one preparation. Re-stat the path after the
    // digest and immediately before use, including replacement at the same URL.
    final class GossamerWeightCheck: @unchecked Sendable {
        struct Identity: Equatable {
            let url: URL
            let device: dev_t
            let inode: ino_t
            let size: off_t
            let modifiedSeconds, modifiedNanos: Int
            let changedSeconds, changedNanos: Int

            init?(_ url: URL) {
                var info = stat()
                guard stat(url.path, &info) == 0 else { return nil }
                self.url = url
                device = info.st_dev
                inode = info.st_ino
                size = info.st_size
                modifiedSeconds = info.st_mtimespec.tv_sec
                modifiedNanos = info.st_mtimespec.tv_nsec
                changedSeconds = info.st_ctimespec.tv_sec
                changedNanos = info.st_ctimespec.tv_nsec
            }
        }

        private let queue = DispatchQueue(label: "PlinthSplat.verifyCameraModel", qos: .userInitiated)
        private let stop = NativePipelineCancelToken()
        private var verified: Identity? // Only accessed on queue.

        init(model: URL, cancelToken: NativePipelineCancelToken) {
            queue.async { [self] in
                guard let original = Identity(model) else { return }
                do {
                    try NativeCoreMLRunner.verifyChecksum(of: model, for: .gossamer) {
                        stop.isCancelled || cancelToken.isCancelled || !PlinthCameraMemory.current.canVerifyDuringStaging
                    }
                    if Identity(model) == original { verified = original }
                } catch {
                    // The foreground always verifies again if this speculative read failed.
                }
            }
        }

        func matches(_ model: URL) -> Bool {
            queue.sync {
                guard !stop.isCancelled, let verified else { return false }
                return Identity(model) == verified
            }
        }

        func cancelAndWait() {
            stop.cancel()
            queue.sync {}
        }
    }

    static func runAlignmentHelper(executable: URL, arguments: [String], cancelToken: NativePipelineCancelToken,
                                   onLog: @escaping (String) -> Void, progress: @escaping (Int) -> Void) throws {
        // MPSGraph can print this for each attention graph even when inference
        // succeeds. Keep one copy for a failed process and pass real errors through.
        let importWarning = "Failed to import MPS module"
        var sawImportWarning = false
        let rc = try runSubprocess(executable: executable, arguments: arguments, cancelToken: cancelToken) { line in
            if line.trimmingCharacters(in: .whitespacesAndNewlines) == importWarning {
                sawImportWarning = true
            } else if line.hasPrefix("GOSSAMER_PROGRESS "), let n = Int(line.dropFirst("GOSSAMER_PROGRESS ".count)) {
                progress(n)
            } else if line.hasPrefix("GOSSAMER_") {
                onLog("ALIGNMENT_" + line.dropFirst("GOSSAMER_".count))
            } else if line.hasPrefix("[Gossamer]") {
                onLog("[\(PoseBackend.alignmentName)]" + line.dropFirst("[Gossamer]".count))
            } else {
                onLog(line)
            }
        }
        guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
        guard rc == 0 else {
            if sawImportWarning { onLog(importWarning) }
            throw NativePipelineError.message("\(PoseBackend.alignmentName) exited with status \(rc)")
        }
    }

    // Work in a private directory until coverage, tracks and the exported
    // COLMAP model have all passed validation. A failed helper must leave every
    // staged image and all sensor metadata available to the fallback solver.
    static func runGossamer(workDir: URL, imageCount: Int, minimum: Int,
                            executable: URL, model: URL,
                            weightCheck: GossamerWeightCheck? = nil,
                            cancelToken: NativePipelineCancelToken,
                            onStatus: @escaping (String) -> Void, onLog: @escaping (String) -> Void,
                            onProgress: ((String, Int, Int) -> Void)?,
                            vision: (options: PreprocessOptions, output: URL)? = nil,
                            foregroundMasks: URL? = nil, invertMasks: Bool = false) throws -> GossamerCameraReport {
        let fm = FileManager.default
        let images = workDir.appendingPathComponent("images", isDirectory: true)
        let trial = workDir.appendingPathComponent("_gossamer_\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: trial, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: trial) }
        let name = PoseBackend.alignmentName
        onStatus("Checking \(name) weights…")
        if weightCheck?.matches(model) == true {
            onLog("[native] Verified \(name) weights during staging")
        } else {
            try NativeCoreMLRunner.verifyChecksum(of: model, for: .gossamer, cancelled: { cancelToken.isCancelled })
        }
        guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
        let masks = vision.map { settings in
            onLog("[native] Starting Apple Vision masks alongside \(name)")
            return VisionMaskPrefetch { stopped in
                try NativeCoreMLRunner.generateCaptureMasks(
                    dataset: workDir, output: trial, options: settings.options, prefetch: true,
                    shouldCancel: { stopped() || cancelToken.isCancelled }, onStatus: { _ in })
            }
        }
        defer { masks?.cancelAndWait() }
        var arguments = [images.path, model.path, trial.path, String(imageCount), "fast"]
        if let foregroundMasks {
            arguments += ["--masks", foregroundMasks.path]
            if invertMasks { arguments.append("--invert-masks") }
            onLog("[native] Using foreground masks for turntable alignment")
        }
        onStatus("Estimating cameras with \(name)…")
        try runAlignmentHelper(executable: executable, arguments: arguments,
            cancelToken: cancelToken, onLog: onLog) { n in
                onStatus("\(name) \(n)%…")
                onProgress?(name, n, 100)
            }
        let report = try JSONDecoder().decode(GossamerCameraReport.self,
                                               from: Data(contentsOf: trial.appendingPathComponent("report.json")))
        if let reason = report.rejection(imageCount: imageCount, minimum: minimum) {
            throw NativePipelineError.message(reason)
        }

        // Give the native reader exactly the set of images the solver claims
        // to have placed. Use only locally enumerated names for file operations.
        let missing = Set(report.missing)
        let check = trial.appendingPathComponent("images", isDirectory: true)
        try fm.createDirectory(at: check, withIntermediateDirectories: false)
        let files = NativeCoreMLRunner.discoverImages(in: images).map { $0.url }
        guard files.count == imageCount, missing.count == report.missing.count,
              missing.isSubset(of: Set(files.map(\.lastPathComponent))) else {
            throw NativePipelineError.message("Inconsistent registered filenames")
        }
        for file in files where !missing.contains(file.lastPathComponent) {
            if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
            let target = check.appendingPathComponent(file.lastPathComponent)
            // A symlink lives only in this temporary read-back directory.
            try fm.createSymbolicLink(at: target, withDestinationURL: file)
        }
        guard let inspected = IGSStudioEngine.existingReconstruction(atPath: trial.path),
              inspected["views"] as? Int == report.registered else {
            throw NativePipelineError.message("\(name) output failed camera and image validation")
        }
        guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
        try fm.moveItem(at: trial.appendingPathComponent("sparse"), to: workDir.appendingPathComponent("sparse"))
        let dropped = files.filter { missing.contains($0.lastPathComponent) }
        if let masks, let vision {
            do {
                try masks.publish(to: vision.output, excluding: dropped)
                onLog("[native] Prepared Vision masks for \(report.registered) registered photos during camera estimation")
            } catch {
                // Retry normally after solving, including the user's Auto/On error policy.
                onLog("[native] Deferring Vision masks until after camera estimation: \(error.localizedDescription)")
            }
        }
        guard !cancelToken.isCancelled else { throw NativePipelineError.message("Cancelled") }
        // Only discard unplaced files in the newly staged copy. Source photos
        // remain untouched. Unregistered views must not train or get masks.
        for file in dropped {
            try? fm.removeItem(at: file)
            onLog("[native] \(name) left \(file.lastPathComponent) unregistered")
        }
        onProgress?(name, 100, 100)
        return report
    }

    private static func runColmapSparse(
        workDir: URL,
        cameraModel: String,
        sharedIntrinsics: Bool,
        multiLensGrouping: Bool,
        refinePP: Bool,
        poseRetry: Bool,
        matcher: String,
        minRegFrac: Double,
        sfmImagesDir: URL?,
        pairsFile: URL? = nil,
        retryPairsFile: URL? = nil,
        limitSIFTFeatures: Bool = false,
        rigManifestURL: URL? = nil,
        roughPosesJSON: URL? = nil,
        cancelToken: NativePipelineCancelToken,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void,
        onProgress: ((String, Int, Int) -> Void)? = nil,
        onSparseSnapshot: ((URL, URL?, Bool) -> Void)? = nil
    ) throws -> (reg: Int, tag: String) {
        guard let sfmBin = findBundledBinary("instantgs-sfm-metal") else {
            throw NativePipelineError.message("instantgs-sfm-metal not found")
        }
        guard colmapSparseModels.contains(cameraModel) else {
            throw NativePipelineError.message("ColmapSparse does not support camera model '\(cameraModel)'")
        }
        let fm = FileManager.default
        let imgDir = workDir.appendingPathComponent("images", isDirectory: true)
        let csOut = workDir.appendingPathComponent("_cs_out", isDirectory: true)
        let nameMap = workDir.appendingPathComponent("_cs_name_map.json")
        try? fm.removeItem(at: csOut)
        try? fm.removeItem(at: nameMap)

        var args = [
            "--images", (sfmImagesDir ?? imgDir).path,
            "--out", csOut.path,
            "--name-map", nameMap.path,
            "--camera-model", cameraModel,
            "--shared-intrinsics", sharedIntrinsics ? "1" : "0",
            "--multi-lens", multiLensGrouping ? "1" : "0",
            "--refine-pp", refinePP ? "1" : "0",
            "--pose-retry", poseRetry ? "1" : "0",
            "--matcher", matcher,
            "--min-reg-frac", String(format: "%.3f", minRegFrac),
        ]
        let meta = workDir.appendingPathComponent("plinth_meta.json")
        if fm.fileExists(atPath: meta.path) { args += ["--plinth-meta", meta.path] }
        if let pf = pairsFile, fm.fileExists(atPath: pf.path) {
            args += ["--pairs-file", pf.path]
            if limitSIFTFeatures { args += ["--max-features", "4096"] }
            if let retryPairsFile { args += ["--retry-pairs-file", retryPairsFile.path] }
        }
        if let rm = rigManifestURL, fm.fileExists(atPath: rm.path) { args += ["--rig-manifest", rm.path] }
        if let rp = roughPosesJSON, fm.fileExists(atPath: rp.path) { args += ["--rough-poses", rp.path] }

        let rc = try runSubprocess(executable: sfmBin, arguments: args, cancelToken: cancelToken) { line in
            if line.hasPrefix("SFM_PROGRESS ") {
                var stg = "", comp = "", tot = ""
                for f in line.split(separator: " ") {
                    if f.hasPrefix("stage=") { stg = String(f.dropFirst(6)) }
                    else if f.hasPrefix("completed=") { comp = String(f.dropFirst(10)) }
                    else if f.hasPrefix("total=") { tot = String(f.dropFirst(6)) }
                }
                if !stg.isEmpty && !tot.isEmpty {
                    onStatus("Metal SfM \(stg) \(comp)/\(tot)…")
                    onProgress?(stg, Int(comp) ?? 0, Int(tot) ?? 0)
                }
            } else if line.hasPrefix("SFM_RETRY pairs=") {
                onStatus("Retrying camera alignment with full matching…")
            } else if line.hasPrefix("SFM_SNAPSHOT ") {
                let jsonStr = String(line.dropFirst("SFM_SNAPSHOT ".count))
                if let data = jsonStr.data(using: .utf8),
                   let obj = try? JSONSerialization.jsonObject(with: data) as? [String: String],
                   let dirStr = obj["dir"], !dirStr.isEmpty {
                    let imgsStr = obj["images"] ?? ""
                    onSparseSnapshot?(URL(fileURLWithPath: dirStr), imgsStr.isEmpty ? nil : URL(fileURLWithPath: imgsStr), false)
                }
            }
            onLog(line)
        }
        guard rc == 0 else {
            try? fm.removeItem(at: csOut)
            throw NativePipelineError.message("instantgs-sfm-metal exited with status \(rc)")
        }

        let sparseDir = workDir.appendingPathComponent("sparse", isDirectory: true)
        try? fm.removeItem(at: sparseDir)
        try fm.createDirectory(at: sparseDir, withIntermediateDirectories: true)
        try fm.moveItem(at: csOut.appendingPathComponent("sparse/0"), to: sparseDir.appendingPathComponent("0"))
        let oldImgs = workDir.appendingPathComponent("_images_pre_cs", isDirectory: true)
        try? fm.removeItem(at: oldImgs)
        try fm.moveItem(at: imgDir, to: oldImgs)
        try fm.moveItem(at: csOut.appendingPathComponent("images"), to: imgDir)
        let remappedRig = csOut.appendingPathComponent("rig_manifest.json")
        if fm.fileExists(atPath: remappedRig.path) {
            let dstRig = workDir.appendingPathComponent("rig_manifest.json")
            try? fm.removeItem(at: dstRig)
            try? fm.moveItem(at: remappedRig, to: dstRig)
        }
        if sfmImagesDir != nil {
            restoreUnmaskedImages(workDir: workDir, origImgDir: oldImgs, nameMapURL: nameMap)
        }
        try? fm.removeItem(at: oldImgs)
        try? fm.removeItem(at: csOut)
        remapPlinthAfterColmapSparse(workDir: workDir, nameMapURL: nameMap)

        let reg = countRegisteredImages(sparse0: sparseDir.appendingPathComponent("0"))
        guard reg >= 2 else { throw NativePipelineError.message("ColmapSparse registered < 2 views (\(reg))") }
        onSparseSnapshot?(sparseDir.appendingPathComponent("0"), imgDir, false)
        return (reg, "ColmapSparse-Metal")
    }

    private static func countDistinctLensGroups(workDir: URL) -> Int {
        let metaURL = workDir.appendingPathComponent("plinth_meta.json")
        guard let data = try? Data(contentsOf: metaURL),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              let byName = obj["by_name"] as? [String: [String: Any]] else {
            return 0
        }
        var keys = Set<String>()
        for (_, e) in byName {
            if let k = e["lens_group_key"] as? String, !k.isEmpty {
                keys.insert(k)
            }
        }
        return keys.count
    }

    private static func runDesktopColmap(
        colmapBin: URL,
        workDir: URL,
        nFrames: Int,
        backend: String,
        cameraModel: String,
        sharedIntrinsics: Bool,
        multiLensGrouping: Bool,
        refinePP: Bool,
        poseRetry: Bool,
        matcher: String,
        ordered: Bool,
        maskPath: URL?,
        rigManifestURL: URL? = nil,
        pairsFileURL: URL? = nil,
        cancelToken: NativePipelineCancelToken,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void,
        onProgress: ((String, Int, Int) -> Void)? = nil,
        onSparseSnapshot: ((URL, URL?, Bool) -> Void)? = nil
    ) throws -> (reg: Int, tag: String, minDistByName: [String: Double]) {
        let fm = FileManager.default
        let caps = probeColmapCapabilities(colmap: colmapBin)
        let glomap = findGlomapBinary()
        let imgDir = workDir.appendingPathComponent("images", isDirectory: true)
        let dbURL = workDir.appendingPathComponent("database.db")
        let sparseDir = workDir.appendingPathComponent("sparse", isDirectory: true)
        try? fm.removeItem(at: dbURL)
        try? fm.removeItem(at: sparseDir)
        try fm.createDirectory(at: sparseDir, withIntermediateDirectories: true)

        var useSingleCamera = sharedIntrinsics
        if sharedIntrinsics && multiLensGrouping {
            let kLenses = countDistinctLensGroups(workDir: workDir)
            if kLenses > 1 {
                useSingleCamera = false
                onLog("[native] Detected \(kLenses) distinct EXIF lenses; using per-image cameras for desktop COLMAP")
            }
        }

        onStatus("Extracting SIFT features (\(caps.isMetal ? "Metal" : "CPU"))…")
        onProgress?("extracting", 0, 1)
        var feArgs = [
            "feature_extractor",
            "--database_path", dbURL.path,
            "--image_path", imgDir.path,
            "--ImageReader.camera_model", cameraModel,
            "--ImageReader.single_camera", useSingleCamera ? "1" : "0",
        ]
        if caps.isMetal { feArgs += ["--FeatureExtraction.use_gpu", "1"] }
        if let mp = maskPath { feArgs += ["--ImageReader.mask_path", mp.path] }
        let feRC = try runSubprocess(executable: colmapBin, arguments: feArgs, cancelToken: cancelToken, onLine: onLog)
        guard feRC == 0 else { throw NativePipelineError.message("COLMAP feature_extractor failed (\(feRC))") }
        onProgress?("extracting", 1, 1)

        var minDistByName: [String: Double] = [:]
        var usedVisionPairs = false
        onProgress?("matching", 0, 1)
        if let rpf = pairsFileURL, fm.fileExists(atPath: rpf.path) {
            onStatus("Matching rig-guided pairs (\(caps.isMetal ? "Metal" : "CPU"))…")
            let miArgs = [
                "matches_importer",
                "--database_path", dbURL.path,
                "--match_list_path", rpf.path,
                "--match_type", "pairs",
            ] + (caps.isMetal ? ["--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1"] : [])
            let miRC = try runSubprocess(executable: colmapBin, arguments: miArgs, cancelToken: cancelToken, onLine: onLog)
            if miRC == 0 {
                usedVisionPairs = true
            } else {
                onLog("[native] WARNING: rig pairs matches_importer exited \(miRC); falling back to default matcher")
            }
        }
        let wantDesktopVision = !usedVisionPairs && ((matcher == "vision-pairs" && nFrames >= 3) || (matcher == "auto" && !ordered && nFrames > 32))
        if wantDesktopVision {
            let urls = NativeCoreMLRunner.discoverImages(in: imgDir).map { $0.url }
            if urls.count >= 3 && (matcher == "vision-pairs" || urls.count > 32) {
                do {
                    let topK = visionPairTopK(forImageCount: urls.count)
                    onStatus("Computing Apple Vision top-\(topK) pair retrieval…")
                    let vis = try NativeCoreMLRunner.computeVisionTopKPairs(
                        imageURLs: urls, topK: topK,
                        shouldCancel: { cancelToken.isCancelled },
                        onProgress: { _, _, msg in onStatus(msg) }
                    )
                    minDistByName = vis.minDistByName
                    if !vis.pairs.isEmpty {
                        let pairsFile = workDir.appendingPathComponent("vision_pairs.txt")
                        try writeVisionPairs(vis.pairs, to: pairsFile)
                        onLog("[native] Vision top-\(topK) retrieval generated \(vis.pairs.count) pairs (vs \(nFrames * (nFrames - 1) / 2) exhaustive)")
                        onStatus("Matching Vision-retrieved pairs (\(caps.isMetal ? "Metal" : "CPU"))…")
                        var miArgs = [
                            "matches_importer",
                            "--database_path", dbURL.path,
                            "--match_list_path", pairsFile.path,
                            "--match_type", "pairs",
                        ]
                        if caps.isMetal { miArgs += ["--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1"] }
                        let miRC = try runSubprocess(executable: colmapBin, arguments: miArgs, cancelToken: cancelToken, onLine: onLog)
                        if miRC == 0 {
                            usedVisionPairs = true
                        } else {
                            onLog("[native] WARNING: matches_importer exited \(miRC); falling back to exhaustive_matcher")
                        }
                    }
                } catch {
                    if cancelToken.isCancelled { throw error }
                    onLog("[native] WARNING: Vision pair retrieval failed (\(error.localizedDescription)); falling back to exhaustive_matcher")
                }
            }
        }
        if !usedVisionPairs {
            let useSeq = (matcher == "sequential") || (matcher == "auto" && ordered && nFrames > 120)
            let mCmd = useSeq ? "sequential_matcher" : "exhaustive_matcher"
            onStatus("Matching features (\(caps.isMetal ? "Metal" : "CPU"))…")
            var mArgs = [mCmd, "--database_path", dbURL.path]
            if caps.isMetal { mArgs += ["--FeatureMatching.use_gpu", "1", "--FeatureMatching.guided_matching", "1"] }
            let mRC = try runSubprocess(executable: colmapBin, arguments: mArgs, cancelToken: cancelToken, onLine: onLog)
            guard mRC == 0 else { throw NativePipelineError.message("COLMAP \(mCmd) failed (\(mRC))") }
        }
        onProgress?("matching", 1, 1)

        let useGlobal = (backend == "colmap-metal" && caps.hasGlobal) || (backend == "auto" && caps.hasGlobal && glomap == nil)
        let useGlomap = !useGlobal && (backend == "glomap" || (backend == "auto" && glomap != nil))
        let tag: String
        let mapRC: Int32
        onProgress?("mapping", 0, nFrames)
        if useGlobal {
            tag = caps.isMetal ? "COLMAP-Metal-Global" : "COLMAP-Global"
            onStatus("Mapping poses (\(tag))…")
            mapRC = try runSubprocess(
                executable: colmapBin,
                arguments: ["global_mapper", "--database_path", dbURL.path, "--image_path", imgDir.path, "--output_path", sparseDir.path],
                cancelToken: cancelToken, onLine: onLog
            )
        } else if useGlomap, let g = glomap {
            tag = caps.isMetal ? "GLOMAP+MetalSIFT" : "GLOMAP"
            onStatus("Mapping poses (\(tag))…")
            mapRC = try runSubprocess(
                executable: g,
                arguments: ["mapper", "--database_path", dbURL.path, "--image_path", imgDir.path, "--output_path", sparseDir.path],
                cancelToken: cancelToken, onLine: onLog
            )
        } else {
            tag = caps.isMetal ? "COLMAP-Metal" : "COLMAP"
            onStatus("Mapping poses (\(tag))…")
            let snapDir = workDir.appendingPathComponent("_sfm_snapshots", isDirectory: true)
            try? fm.removeItem(at: snapDir)
            try? fm.createDirectory(at: snapDir, withIntermediateDirectories: true)
            var lastSeenSnap = ""
            let pollQueue = DispatchQueue(label: "com.plinth.sfm.snapshot.poll")
            let timer = DispatchSource.makeTimerSource(queue: pollQueue)
            timer.schedule(deadline: .now() + .milliseconds(400), repeating: .milliseconds(400))
            timer.setEventHandler {
                guard let subs = try? fm.contentsOfDirectory(at: snapDir, includingPropertiesForKeys: [.isDirectoryKey]) else { return }
                let ready = subs.filter { u in
                    fm.fileExists(atPath: u.appendingPathComponent("cameras.bin").path) &&
                    fm.fileExists(atPath: u.appendingPathComponent("images.bin").path) &&
                    fm.fileExists(atPath: u.appendingPathComponent("points3D.bin").path)
                }.sorted { $0.lastPathComponent < $1.lastPathComponent }
                if let newest = ready.last, newest.lastPathComponent != lastSeenSnap {
                    lastSeenSnap = newest.lastPathComponent
                    let c = countRegisteredImages(sparse0: newest)
                    if c > 0 { onProgress?("mapping", c, nFrames) }
                    onSparseSnapshot?(newest, imgDir, false)
                }
            }
            timer.resume()
            defer {
                timer.cancel()
                try? fm.removeItem(at: snapDir)
            }
            mapRC = try runSubprocess(
                executable: colmapBin,
                arguments: [
                    "mapper",
                    "--database_path", dbURL.path,
                    "--image_path", imgDir.path,
                    "--output_path", sparseDir.path,
                    "--Mapper.snapshot_path", snapDir.path,
                    "--Mapper.snapshot_images_freq", "4",
                ],
                cancelToken: cancelToken, onLine: onLog
            )
        }
        guard mapRC == 0 else { throw NativePipelineError.message("\(tag) failed (\(mapRC))") }
        let reg = selectLargestSparseComponent(sparseDir: sparseDir)
        guard reg >= 2 else { throw NativePipelineError.message("\(tag) registered < 2 views (\(reg))") }
        onProgress?("mapping", reg, nFrames)
        let sparse0 = sparseDir.appendingPathComponent("0")
        onSparseSnapshot?(sparse0, imgDir, false)

        if refinePP || poseRetry || rigManifestURL != nil {
            if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
            onStatus(rigManifestURL != nil ? "Refining rigid rig poses & coupled BA…" : "Refining (cx, cy) & outlier poses…")
            onProgress?("refining", 0, 1)
            if let rr = try? IGSStudioEngine.refineColmapSparse(
                atPath: workDir.path,
                refinePrincipalPoint: refinePP,
                poseRetry: poseRetry,
                rigManifestPath: rigManifestURL?.path,
                shouldCancel: { cancelToken.isCancelled }
            ) {
                onLog(String(format: "[native] SfM refine: retried=%@ recovered=%@ rig_completed=%@ pruned=%@ reproj=%.3f->%.3f max_pp=%.2fpx",
                             "\(rr["retried_cameras"] ?? 0)", "\(rr["recovered_cameras"] ?? 0)",
                             "\(rr["rig_completed_views"] ?? 0)", "\(rr["pruned_observations"] ?? 0)",
                             (rr["mean_reproj_before"] as? Double) ?? 0.0,
                             (rr["mean_reproj_after"] as? Double) ?? 0.0,
                             (rr["max_pp_shift_px"] as? Double) ?? 0.0))
                if (rr["modified"] as? Bool) == true && !cancelToken.isCancelled {
                    onSparseSnapshot?(sparse0, imgDir, false)
                }
            }
            if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
            onProgress?("refining", 1, 1)
        }
        return (reg, usedVisionPairs ? (tag + "+VisionPairs") : tag, minDistByName)
    }

    static func runNativePreparation(
        src: URL,
        outDir: URL,
        probeKind: String,
        isVideo: Bool,
        preprocess: PreprocessOptions,
        explicitMasksDir: String,
        invertMasks: Bool,
        cancelToken: NativePipelineCancelToken,
        onStatus: @escaping (String) -> Void,
        onLog: @escaping (String) -> Void,
        onProgress: ((String, Int, Int) -> Void)? = nil,
        onSparseSnapshot: ((URL, URL?, Bool) -> Void)? = nil
    ) throws -> NativePrepResult {
        let fm = FileManager.default
        try fm.createDirectory(at: outDir, withIntermediateDirectories: true)

        func runPostPoseMasksIfNeeded(for datasetURL: URL) throws -> URL? {
            guard preprocess.autoMaskMode != .off else { return nil }
            let trimmed = explicitMasksDir.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && trimmed != "none" {
                return URL(fileURLWithPath: trimmed)
            }
            do {
                return try NativeCoreMLRunner.generateCaptureMasks(
                    dataset: datasetURL, output: outDir, options: preprocess,
                    shouldCancel: { cancelToken.isCancelled }, onStatus: onStatus)
            } catch {
                if cancelToken.isCancelled || preprocess.autoMaskMode == .on { throw error }
                onLog("[native] Auto-mask skipped: \(error.localizedDescription)")
                return nil
            }
        }

        func finish(_ workDir: URL, kind initialKind: String, images nImgs: Int, registered regViews: Int,
                    depths initialDepths: URL?, mode initialMode: String?, gravity hasGravity: Bool,
                    masks initialMasks: URL? = nil, sharpnessByName: [String: Double] = [:],
                    minFeatureDistByName: [String: Double] = [:]) throws -> NativePrepResult {
            if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
            var kind = initialKind
            var depthsDir = initialDepths
            var depthMode = initialMode
            var finalMasksDir = initialMasks
            // 6. Optional CoreML DA3 monocular depth when no sensor depth is present
            if depthsDir == nil && preprocess.monoDepthMode != .off {
                if let da3Dir = try NativeCoreMLRunner.generateDA3Depths(
                    datasetURL: workDir, outDir: outDir, coremlPath: preprocess.coremlPath,
                    shouldCancel: { cancelToken.isCancelled },
                    onProgress: { _, _, msg in onStatus(msg) }
                ) {
                    depthsDir = da3Dir
                    depthMode = "pearson_disp"
                    kind += "+DA3Depth"
                }
            }

            // 7. Post-pose masking (if autoMask != .off and not already masked by turntable)
            if finalMasksDir == nil {
                finalMasksDir = try runPostPoseMasksIfNeeded(for: workDir)
            }

            // Persist _prepared_dataset.json for consistency with CLI runs
            let prepObj: [String: Any] = [
                "dataset_dir": workDir.path,
                "depths_dir": depthsDir?.path as Any,
                "depth_mode": depthMode as Any,
                "masks_dir": finalMasksDir?.path as Any,
                "capture_kind": kind,
                "image_count": nImgs,
                "registered_views": regViews,
                "recommend_opt_poses": false,
                "has_gravity": hasGravity,
            ]
            if let pd = try? JSONSerialization.data(withJSONObject: prepObj, options: [.sortedKeys]) {
                try? pd.write(to: outDir.appendingPathComponent("_prepared_dataset.json"), options: .atomic)
            }

            return NativePrepResult(
                datasetDir: workDir, depthsDir: depthsDir, depthMode: depthMode, masksDir: finalMasksDir,
                captureKind: kind, imageCount: nImgs, registeredViews: regViews,
                hasGravity: hasGravity, recommendOptPoses: false,
                needsPythonNeuralFallback: false, fallbackReason: nil,
                sharpnessByName: sharpnessByName,
                minFeatureDistByName: minFeatureDistByName
            )
        }

        // Check for a supplied solve before staging, capping or projecting wide
        // images. Calibrated fisheyes use the loader's native undistortion.
        let supplied = isVideo || probeKind == "PlinthQuickScan" ? nil : IGSStudioEngine.existingReconstruction(atPath: src.path)
        if preprocess.canReuseReconstruction, let supplied,
           let path = supplied["dataset"] as? String, let tag = supplied["kind"] as? String,
           let count = supplied["views"] as? Int {
            let dataset = URL(fileURLWithPath: path)
            let base = dataset.pathExtension.lowercased() == "json" ? dataset.deletingLastPathComponent() : dataset
            let depth = try CameraReuse.suppliedDepths(dataset: dataset, base: base, cancel: cancelToken)
            let masks = base.appendingPathComponent("masks")
            let useMasks = preprocess.autoMaskMode != .off && explicitMasksDir.isEmpty && fm.fileExists(atPath: masks.path)
            let lens = (supplied["fisheye"] as? Bool == true) ? "fisheye " : ""
            let message = "Reusing \(count) \(lens)cameras from \(tag)"
            onStatus(message)
            onLog("[native] \(message) at \(path)")
            if let sparse = supplied["sparse"] as? String {
                onSparseSnapshot?(URL(fileURLWithPath: sparse), base.appendingPathComponent("images"), true)
            }
            return try finish(dataset, kind: "Existing+" + tag, images: count, registered: count,
                              depths: depth?.directory, mode: depth?.mode,
                              gravity: fm.fileExists(atPath: base.appendingPathComponent("gravity.json").path),
                              masks: useMasks ? masks : nil)
        }

        // 1. ARQuickScan.json known-pose BA refinement
        if probeKind == "PlinthQuickScan" && preprocess.refineQuickScanPoses {
            let refined = outDir.appendingPathComponent("refined_quickscan", isDirectory: true)
            if src.standardizedFileURL.resolvingSymlinksInPath() == refined.standardizedFileURL.resolvingSymlinksInPath() {
                onLog("[native] Input is already refined at \(refined.path); reusing.")
                let mDir = try runPostPoseMasksIfNeeded(for: refined)
                let p = IGSStudioEngine.probeInput(atPath: refined.path)
                return NativePrepResult(
                    datasetDir: refined, depthsDir: nil, depthMode: "metric", masksDir: mDir,
                    captureKind: "PlinthQuickScan+Refined+Depth", imageCount: p.viewCount, registeredViews: p.viewCount,
                    hasGravity: true, recommendOptPoses: false, needsPythonNeuralFallback: false, fallbackReason: nil
                )
            }
            guard let sfmBin = findBundledBinary("instantgs-sfm-metal") else {
                throw NativePipelineError.message("instantgs-sfm-metal not found for ARQuickScan refinement")
            }
            let staging = outDir.appendingPathComponent(".refined_quickscan_stage_\(ProcessInfo.processInfo.processIdentifier)", isDirectory: true)
            try? fm.removeItem(at: staging)
            let rc = try runSubprocess(
                executable: sfmBin,
                arguments: ["--refine-arquickscan", src.path, "--out", staging.path],
                cancelToken: cancelToken,
                onLine: { line in
                    if line.hasPrefix("SFM_PROGRESS ") { onStatus(line) }
                    onLog(line)
                }
            )
            guard rc == 0 else {
                try? fm.removeItem(at: staging)
                throw NativePipelineError.message("ARQuickScan refinement failed (\(rc))")
            }
            try? fm.removeItem(at: refined)
            try fm.moveItem(at: staging, to: refined)
            let mDir = try runPostPoseMasksIfNeeded(for: refined)
            let p = IGSStudioEngine.probeInput(atPath: refined.path)
            return NativePrepResult(
                datasetDir: refined, depthsDir: nil, depthMode: "metric", masksDir: mDir,
                captureKind: "PlinthQuickScan+Refined+Depth", imageCount: p.viewCount, registeredViews: p.viewCount,
                hasGravity: true, recommendOptPoses: false, needsPythonNeuralFallback: false, fallbackReason: nil
            )
        }

        // 2. Stage video frames or unposed photos (+ projection check & Plinth HEIC depth/gravity extraction)
        let sfmMetal = findBundledBinary("instantgs-sfm-metal")
        let colmapBin = findColmapBinary()
        var effectiveLensKind = "flat"
        var circleCx: Float = 0.5, circleCy: Float = 0.5, circleR: Float = 0.0
        var focal35: Double = 0.0
        switch preprocess.lensMode {
        case .normal:
            effectiveLensKind = "flat"
        case .fisheye:
            effectiveLensKind = "fisheye"
        case .equirectangular:
            effectiveLensKind = "equirectangular"
        case .auto:
            if supplied?["fisheye"] as? Bool == true {
                effectiveLensKind = "fisheye"
            } else {
                let info = IGSStudioEngine.probeProjection(atPath: src.path, allowHeuristic: true)
                let pk = (info["kind"] as? String) ?? "flat"
                if pk == "unsupported" {
                    let reason = (info["rejectReason"] as? String) ?? "Unsupported projection/stereo media format."
                    throw NativePipelineError.message(reason)
                }
                effectiveLensKind = pk
                if (info["isCircular"] as? Bool) == true {
                    circleCx = Float((info["circleCx"] as? NSNumber)?.doubleValue ?? 0.5)
                    circleCy = Float((info["circleCy"] as? NSNumber)?.doubleValue ?? 0.5)
                    circleR = Float((info["circleRadius"] as? NSNumber)?.doubleValue ?? 0.0)
                }
                focal35 = (info["focal35"] as? NSNumber)?.doubleValue ?? 0.0
            }
        }
        let isWideRig = (effectiveLensKind == "equirectangular" || effectiveLensKind == "fisheye")
        let isEquirect = (effectiveLensKind == "equirectangular")
        if isWideRig {
            onLog("[native] Wide-lens mode: \(effectiveLensKind) (mode=\(preprocess.lensMode.rawValue))")
        }

        var inputKey: String?
        if !isVideo && !isWideRig && preprocess.canReuseReconstruction {
            inputKey = try? CameraReuse.inputKey(src, options: preprocess, cancel: cancelToken)
            let work = outDir.appendingPathComponent("sfm_work", isDirectory: true)
            if let inputKey, !pathsOverlap(work, src),
               fm.fileExists(atPath: work.appendingPathComponent(sfmWorkMarker).path),
               let cached = CameraReuse.load(work, input: inputKey, cancel: cancelToken) {
                let message = "Reusing \(cached.registeredViews) previously estimated cameras"
                onStatus(message)
                onLog("[native] \(message) at \(work.path)")
                onSparseSnapshot?(work.appendingPathComponent("sparse/0"), work.appendingPathComponent("images"), true)
                let solver = cached.solver == "Gossamer" ? PoseBackend.alignmentName : cached.solver
                return try finish(work, kind: "Cached+" + solver, images: cached.imageCount,
                                  registered: cached.registeredViews,
                                  depths: cached.depthMode == nil ? nil : work.appendingPathComponent("depths"),
                                  mode: cached.depthMode, gravity: cached.hasGravity)
            }
        }
        if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }

        let workDir: URL
        var nImgs: Int
        let ordered: Bool
        var sharpnessByName: [String: Double] = [:]
        var minFeatureDistByName: [String: Double] = [:]
        let viewsPerFrame = isEquirect ? 6 : (isWideRig ? 5 : 1)
        let willUseColmapSparseLimit: Bool
        switch preprocess.poseBackend {
        case .colmapMetal, .glomap, .colmap:
            willUseColmapSparseLimit = false
        case .colmapSparse, .vggtmuHybrid, .gossamer, .da3, .vggt:
            willUseColmapSparseLimit = true
        case .auto:
            willUseColmapSparseLimit = (colmapBin == nil)
        }
        let maxSourceFramesForBackend = isWideRig
            ? (willUseColmapSparseLimit ? max(2, 256 / viewsPerFrame) : (isEquirect ? 80 : 120))
            : preprocess.maxFrames

        var weightCheck: GossamerWeightCheck?
        defer { weightCheck?.cancelAndWait() }
        if isVideo {
            let capFrames = isWideRig ? min(preprocess.maxFrames, maxSourceFramesForBackend) : preprocess.maxFrames
            if isWideRig && capFrames < preprocess.maxFrames {
                onLog("[native] Capping \(effectiveLensKind) video frames to \(capFrames) (<= \(capFrames * viewsPerFrame) views for selected backend)")
            }
            let res = try extractSharpVideoFrames(
                videoURL: src, outDir: outDir, fps: preprocess.videoFPS,
                maxFrames: capFrames, isEquirectangular: isEquirect, trim: preprocess.videoTrim, cancelToken: cancelToken,
                onStatus: onStatus, onLog: onLog
            )
            workDir = res.workDir; nImgs = res.frameCount; ordered = true
        } else {
            let effectivePhotoMax: Int
            if isWideRig && willUseColmapSparseLimit {
                effectivePhotoMax = preprocess.photoMaxFrames > 0
                    ? min(preprocess.photoMaxFrames, maxSourceFramesForBackend)
                    : maxSourceFramesForBackend
                if effectivePhotoMax < preprocess.photoMaxFrames || preprocess.photoMaxFrames == 0 {
                    onLog("[native] Capping \(effectiveLensKind) source photos to \(effectivePhotoMax) (<= \(effectivePhotoMax * viewsPerFrame) views for ColmapSparse)")
                }
            } else {
                effectivePhotoMax = preprocess.photoMaxFrames
            }
            let res = try prepareUnposedImages(
                srcDir: src, outDir: outDir, maxFrames: effectivePhotoMax,
                blurFilter: preprocess.sfmBlurFilter, cancelToken: cancelToken,
                onStaging: { count in
                    guard preprocess.shouldTryGossamer(imageCount: count, ordered: false, isWideRig: isWideRig),
                          PlinthCameraMemory.current.canVerifyDuringStaging,
                          findBundledBinary("instantgs-gossamer") != nil,
                          let model = NativeCoreMLRunner.installedModelURL(for: .gossamer) else { return }
                    weightCheck = GossamerWeightCheck(model: model, cancelToken: cancelToken)
                },
                onStatus: onStatus, onLog: onLog
            )
            workDir = res.workDir; nImgs = res.imageCount; ordered = false
            sharpnessByName = res.sharpnessByName
        }

        // 2b. Wide-lens GPU decomposition (360° -> 6 cube faces, fisheye -> up to 5 tangent views + masks)
        var rigManifestURL: URL? = nil
        var rigPairsURL: URL? = nil
        var rigMasksDir: URL? = nil
        if isWideRig {
            let rawStage = workDir.appendingPathComponent("_wide_raw_images", isDirectory: true)
            let imgDir = workDir.appendingPathComponent("images", isDirectory: true)
            let masksOut = workDir.appendingPathComponent("masks", isDirectory: true)
            try? fm.removeItem(at: rawStage)
            try fm.moveItem(at: imgDir, to: rawStage)
            try fm.createDirectory(at: imgDir, withIntermediateDirectories: true)
            onStatus(isEquirect ? "Slicing 360° frames into cube faces on GPU…" : "Projecting fisheye frames into tangent views on GPU…")
            let wRes = try IGSStudioEngine.prepareWideLensDataset(
                fromImagesDir: rawStage.path,
                outImagesDir: imgDir.path,
                outMasksDir: masksOut.path,
                workDir: workDir.path,
                kind: effectiveLensKind,
                maxFaceEdge: isEquirect ? 1280 : 1440,
                ordered: ordered,
                circleCx: circleCx,
                circleCy: circleCy,
                circleRadius: circleR,
                focal35: focal35
            )
            try? fm.removeItem(at: rawStage)
            if let rm = wRes["rig_manifest_path"] as? String, !rm.isEmpty {
                rigManifestURL = URL(fileURLWithPath: rm)
            }
            if let rp = wRes["pairs_file_path"] as? String, !rp.isEmpty {
                rigPairsURL = URL(fileURLWithPath: rp)
            }
            if let mc = (wRes["output_masks"] as? NSNumber)?.intValue, mc > 0 {
                rigMasksDir = masksOut
            }
            if let ov = (wRes["output_views"] as? NSNumber)?.intValue, ov > 0 {
                nImgs = ov
            }
            onLog("[native] \(wRes["message"] as? String ?? "Wide-lens decomposition complete")")
        }

        // 3. Turntable mode: mask BEFORE posing (CoreML BiRefNet or built-in Apple Vision)
        var prePoseMasks: URL? = rigMasksDir
        if preprocess.turntableMode && !isWideRig {
            let trimmed = explicitMasksDir.trimmingCharacters(in: .whitespacesAndNewlines)
            if !trimmed.isEmpty && trimmed != "none" && fm.fileExists(atPath: trimmed) {
                prePoseMasks = URL(fileURLWithPath: trimmed)
                onLog("[native] Turntable mode: reusing explicit masks from \(trimmed)")
            } else {
                prePoseMasks = try NativeCoreMLRunner.generateCaptureMasks(
                    dataset: workDir, output: outDir, options: preprocess,
                    shouldCancel: { cancelToken.isCancelled }, onStatus: onStatus)
            }
        }

        // 4. Pose estimation (ColmapSparse-Metal / desktop colmap-metal / GLOMAP / COLMAP)
        let camModel = isWideRig ? "PINHOLE" : preprocess.sfmCameraModel.rawValue
        let effectiveSharedIntrinsics = isWideRig ? true : preprocess.sfmSharedIntrinsics
        let minRequired = max(2, Int(ceil(Double(nImgs) * preprocess.minRegFrac)))
        var finalMasksDir: URL? = prePoseMasks
        var regViews = 0
        var usedTag = ""
        let ttSuffix = preprocess.turntableMode ? "+Turntable" : ""

        let maskedImgDir = workDir.appendingPathComponent("_images_masked_sfm", isDirectory: true)
        let colmapMaskDir = workDir.appendingPathComponent("_colmap_masks", isDirectory: true)
        defer {
            try? fm.removeItem(at: maskedImgDir)
            try? fm.removeItem(at: colmapMaskDir)
        }

        let candidates: [String]
        switch preprocess.poseBackend {
        case .colmapSparse:
            candidates = ["colmap-sparse"]
        case .vggtmuHybrid:
            candidates = ["vggtmu-hybrid"]
        case .colmapMetal, .glomap, .colmap:
            candidates = ["desktop"]
        case .auto, .gossamer:
            let csOK = (sfmMetal != nil) && colmapSparseModels.contains(camModel) && (2...256).contains(nImgs)
            let preferDesktop = (preprocess.turntableMode && colmapBin != nil) || (!ordered && nImgs > 128 && colmapBin != nil)
            var c: [String] = []
            if preferDesktop {
                if colmapBin != nil { c.append("desktop") }
                if csOK { c.append("colmap-sparse") }
            } else {
                if csOK { c.append("colmap-sparse") }
                if colmapBin != nil { c.append("desktop") }
            }
            if preprocess.shouldTryGossamer(imageCount: nImgs, ordered: ordered, isWideRig: isWideRig) {
                if findBundledBinary("instantgs-gossamer") != nil,
                   NativeCoreMLRunner.installedModelURL(for: .gossamer) != nil {
                    c.insert("gossamer", at: 0)
                } else {
                    onLog("[native] \(PoseBackend.alignmentName) helper or weights unavailable. Using COLMAP.")
                }
            } else if preprocess.poseBackend == .gossamer {
                onLog("[native] \(PoseBackend.alignmentName) needs 3–256 ordinary stills. Using COLMAP for this capture.")
            }
            candidates = c
        case .da3, .vggt:
            candidates = []
        }

        var lastErr: Error?
        var bestPartial = 0
        var bestPartialTag = ""
        var bestPartialMasks: URL?
        let partialBak = workDir.appendingPathComponent("_sparse_partial_bak", isDirectory: true)
        defer { try? fm.removeItem(at: partialBak) }

        for cand in candidates {
            if cancelToken.isCancelled { throw NativePipelineError.message("Cancelled") }
            do {
                if cand == "gossamer" {
                    guard let executable = findBundledBinary("instantgs-gossamer"),
                          let model = NativeCoreMLRunner.installedModelURL(for: .gossamer) else {
                        throw NativePipelineError.message("\(PoseBackend.alignmentName) is unavailable")
                    }
                    onLog("[native] Starting \(PoseBackend.alignmentName) for \(nImgs) staged photos")
                    let maskDir = NativeCoreMLRunner.captureMaskDirectory(in: outDir)
                    let maskPath = explicitMasksDir.trimmingCharacters(in: .whitespacesAndNewlines)
                    let overlap = preprocess.maskBackend == .appleVision && preprocess.autoMaskMode != .off
                        && (maskPath.isEmpty || maskPath == "none") && prePoseMasks == nil
                        && ProcessInfo.processInfo.physicalMemory >= 16 << 30 && !fm.fileExists(atPath: maskDir.path)
                    guard !preprocess.turntableMode || prePoseMasks != nil else {
                        throw NativePipelineError.message("Turntable alignment requires foreground masks")
                    }
                    let report = try runGossamer(workDir: workDir, imageCount: nImgs, minimum: minRequired,
                                                  executable: executable, model: model, weightCheck: weightCheck, cancelToken: cancelToken,
                                                  onStatus: onStatus, onLog: onLog, onProgress: onProgress,
                                                  vision: overlap ? (preprocess, maskDir) : nil,
                                                  foregroundMasks: prePoseMasks, invertMasks: invertMasks)
                    regViews = report.registered
                    usedTag = PoseBackend.alignmentName
                    onSparseSnapshot?(workDir.appendingPathComponent("sparse/0"), workDir.appendingPathComponent("images"), false)
                    break
                } else if cand == "vggtmu-hybrid" {
                    let sfmDir: URL? = try prePoseMasks.map {
                        try createMaskedSfmImages(imgDir: workDir.appendingPathComponent("images"), maskDir: $0, outDir: maskedImgDir, invert: invertMasks)
                    }
                    let srcImgDir = sfmDir ?? workDir.appendingPathComponent("images")
                    let imgURLs = NativeCoreMLRunner.discoverImages(in: srcImgDir).map { $0.url }
                    let roughJSON = workDir.appendingPathComponent("_vggtmu_rough_poses.json")
                    let pairsFile = workDir.appendingPathComponent("_vggtmu_pairs.txt")
                    let kfStageDir = workDir.appendingPathComponent("_vggtmu_kf_stage", isDirectory: true)
                    let kfPairsFile = workDir.appendingPathComponent("_vggtmu_kf_pairs.txt")
                    defer {
                        try? fm.removeItem(at: roughJSON)
                        try? fm.removeItem(at: pairsFile)
                        try? fm.removeItem(at: kfStageDir)
                        try? fm.removeItem(at: kfPairsFile)
                    }
                    guard imgURLs.count <= 256 else {
                        throw NativePipelineError.message("VGGT-μ Hybrid supports up to 256 photos (got \(imgURLs.count)).")
                    }
                    let isPartial = imgURLs.count > VGGTMuRunner.maxViews
                    var targetURLs = imgURLs
                    var visionPairs: [(String, String)] = []
                    if isPartial {
                        let topK = visionPairTopK(forImageCount: imgURLs.count)
                        onStatus("Selecting \(VGGTMuRunner.maxViews) keyframes & Vision top-\(topK) pairs…")
                        let vis = try NativeCoreMLRunner.computeVisionTopKPairs(
                            imageURLs: imgURLs, topK: topK,
                            maxKeyframes: VGGTMuRunner.maxViews,
                            shouldCancel: { cancelToken.isCancelled },
                            onProgress: { _, _, msg in onStatus(msg) }
                        )
                        if !vis.minDistByName.isEmpty { minFeatureDistByName = vis.minDistByName }
                        visionPairs = vis.pairs
                        targetURLs = vis.keyframeIndices.map { imgURLs[$0] }
                        onLog("[native] VGGT-μ partial mode: \(targetURLs.count) FPS keyframes out of \(imgURLs.count) photos (\(visionPairs.count) Vision pairs)")
                    }

                    var rawPairs: [(String, String)] = []
                    if VGGTMuRunner.isCoreMLAvailable {
                        onLog("[native] Running zero-Python VGGT-μ CoreML rough cameras (\(targetURLs.count) \(isPartial ? "keyframes" : "photos"))…")
                        let rough = try VGGTMuRunner.predictRoughCameras(
                            imageURLs: targetURLs,
                            topK: min(20, max(2, targetURLs.count - 1)),
                            shouldCancel: { cancelToken.isCancelled },
                            onStatus: onStatus
                        )
                        try VGGTMuRunner.writeRoughPosesJSON(rough, to: roughJSON)
                        rawPairs = rough.pairs.map { (rough.cameras[$0.0].name, rough.cameras[$0.1].name) }
                        onLog("[native] VGGT-μ CoreML finished in \(String(format: "%.2f", rough.elapsedSeconds))s (\(rawPairs.count) proximity pairs)")
                    } else if let py = findNeuralPosePython(), let script = findScript("neural_pose.py") {
                        let pyImgDir: URL
                        if isPartial {
                            try? fm.removeItem(at: kfStageDir)
                            try fm.createDirectory(at: kfStageDir, withIntermediateDirectories: true)
                            for kf in targetURLs {
                                let dst = kfStageDir.appendingPathComponent(kf.lastPathComponent)
                                try? fm.createSymbolicLink(at: dst, withDestinationURL: kf)
                                if !fm.fileExists(atPath: dst.path) { try fm.copyItem(at: kf, to: dst) }
                            }
                            pyImgDir = kfStageDir
                        } else {
                            pyImgDir = srcImgDir
                        }
                        onStatus("Running VGGT-μ rough cameras (Python MPS)…")
                        onLog("[native] VGGT-μ CoreML bundle not found; using Python MPS fallback (\(targetURLs.count) images)")
                        let pyRC = try runSubprocess(
                            executable: URL(fileURLWithPath: py),
                            arguments: [script.path, workDir.path, "-o", roughJSON.path, "--backend", "vggtmu",
                                        "--images-dir", pyImgDir.path,
                                        "--top-k", String(min(20, max(2, targetURLs.count - 1))),
                                        "--pairs-out", kfPairsFile.path],
                            cancelToken: cancelToken,
                            onLine: onLog
                        )
                        guard pyRC == 0, fm.fileExists(atPath: roughJSON.path) else {
                            throw NativePipelineError.message("VGGT-μ Python MPS exited with status \(pyRC)")
                        }
                        if let pfText = try? String(contentsOf: kfPairsFile, encoding: .utf8) {
                            for line in pfText.split(separator: "\n") {
                                let cols = line.split(whereSeparator: { $0.isWhitespace })
                                if cols.count >= 2 && !cols[0].hasPrefix("#") {
                                    rawPairs.append((String(cols[0]), String(cols[1])))
                                }
                            }
                        }
                    } else {
                        throw NativePipelineError.message("VGGT-μ requires the CoreML bundle in Models/VGGTMu (see Models & Add-ons) or the optional Python vggtmu environment.")
                    }

                    // Merge keyframe proximity pairs with Vision retrieval pairs (deduped, capped at 8192).
                    var indexByName: [String: Int] = [:]
                    for (idx, u) in imgURLs.enumerated() {
                        indexByName[u.lastPathComponent] = idx
                    }
                    var seenPairs = Set<Int64>()
                    var combinedPairs: [String] = []
                    combinedPairs.reserveCapacity(min(8192, rawPairs.count + visionPairs.count))
                    func appendPair(_ a: String, _ b: String) {
                        guard combinedPairs.count < 8192,
                              let ia = indexByName[a], let ib = indexByName[b], ia != ib else { return }
                        let lo = min(ia, ib), hi = max(ia, ib)
                        let key = (Int64(lo) << 32) | Int64(hi)
                        if seenPairs.insert(key).inserted {
                            combinedPairs.append("\(imgURLs[lo].lastPathComponent) \(imgURLs[hi].lastPathComponent)")
                        }
                    }
                    if let rp = rigPairsURL, let rpText = try? String(contentsOf: rp, encoding: .utf8) {
                        for line in rpText.split(separator: "\n") {
                            let cols = line.split(whereSeparator: { $0.isWhitespace })
                            if cols.count >= 2 && !cols[0].hasPrefix("#") {
                                appendPair(String(cols[0]), String(cols[1]))
                            }
                        }
                    }
                    for p in rawPairs { appendPair(p.0, p.1) }
                    for p in visionPairs { appendPair(p.0, p.1) }
                    let effectivePairsFile: URL?
                    if !combinedPairs.isEmpty {
                        try (combinedPairs.joined(separator: "\n") + "\n").write(to: pairsFile, atomically: true, encoding: .utf8)
                        effectivePairsFile = pairsFile
                    } else {
                        effectivePairsFile = nil
                    }
                    onLog("[native] VGGT-μ combined pairs: \(combinedPairs.count) (proximity=\(rawPairs.count), vision=\(visionPairs.count))")

                    let res = try runColmapSparse(
                        workDir: workDir, cameraModel: camModel,
                        sharedIntrinsics: effectiveSharedIntrinsics,
                        multiLensGrouping: isWideRig ? false : preprocess.sfmMultiLensGrouping,
                        refinePP: isWideRig ? false : preprocess.sfmRefinePrincipalPoint,
                        poseRetry: preprocess.sfmPoseRetry,
                        matcher: preprocess.sfmMatcher.rawValue,
                        minRegFrac: preprocess.minRegFrac,
                        sfmImagesDir: sfmDir,
                        pairsFile: effectivePairsFile,
                        rigManifestURL: rigManifestURL,
                        roughPosesJSON: roughJSON,
                        cancelToken: cancelToken, onStatus: onStatus, onLog: onLog,
                        onProgress: onProgress, onSparseSnapshot: onSparseSnapshot
                    )
                    let remapped = prePoseMasks.map { remapMasksAfterColmapSparse(workDir: workDir, srcMaskDir: $0) }
                    regViews = res.reg
                    usedTag = isPartial ? "VGGTmu(\(targetURLs.count))+ColmapSparse" : "VGGTmu+ColmapSparse"
                    finalMasksDir = remapped
                    break
                } else if cand == "colmap-sparse" {
                    let sfmDir: URL? = try prePoseMasks.map {
                        try createMaskedSfmImages(imgDir: workDir.appendingPathComponent("images"), maskDir: $0, outDir: maskedImgDir, invert: invertMasks)
                    }
                    var visionPairsURL: URL? = nil
                    var retryPairsURL: URL? = nil
                    let canLimit = preprocess.canLimitVisionMatching(
                        imageCount: nImgs, ordered: ordered, isWideRig: isWideRig
                    )
                    let limitFeatures = canLimit && preprocess.limitSIFTFeatures
                    let wantVisionPairs = (preprocess.sfmMatcher == .visionPairs) ||
                        (preprocess.sfmMatcher == .auto && !ordered && nImgs > 32)
                    if wantVisionPairs && nImgs >= 3 {
                        let urls = NativeCoreMLRunner.discoverImages(in: sfmDir ?? workDir.appendingPathComponent("images")).map { $0.url }
                        if urls.count >= 3 {
                            do {
                                let fullK = visionPairTopK(forImageCount: urls.count)
                                let topK = canLimit && preprocess.limitVisionPairs ? min(12, fullK) : fullK
                                let allowRetry = preprocess.sfmPoseRetry && (topK < fullK || limitFeatures)
                                onStatus("Computing Apple Vision top-\(topK) pair retrieval…")
                                let vis = try NativeCoreMLRunner.computeVisionTopKPairs(
                                    imageURLs: urls, topK: topK,
                                    retryTopK: allowRetry ? fullK : 0,
                                    shouldCancel: { cancelToken.isCancelled },
                                    onProgress: { _, _, msg in onStatus(msg) }
                                )
                                if !vis.minDistByName.isEmpty { minFeatureDistByName = vis.minDistByName }
                                if !vis.pairs.isEmpty {
                                    let pf = workDir.appendingPathComponent("_vision_pairs.txt")
                                    try writeVisionPairs(vis.pairs, to: pf)
                                    visionPairsURL = pf
                                    onLog("[native] Vision top-\(topK) generated \(vis.pairs.count) pairs for Metal SfM (SIFT limit \(limitFeatures ? 4096 : 8192))")
                                    if allowRetry {
                                        // The full schedule already uses 12 neighbors for smaller sets.
                                        retryPairsURL = pf
                                        if !vis.retryPairs.isEmpty {
                                            let retry = workDir.appendingPathComponent("_vision_retry_pairs.txt")
                                            try writeVisionPairs(vis.retryPairs, to: retry)
                                            retryPairsURL = retry
                                        }
                                    }
                                }
                            } catch {
                                if cancelToken.isCancelled { throw error }
                                onLog("[native] WARNING: Could not prepare all Vision pairs (\(error.localizedDescription)). Using available pairs.")
                            }
                        }
                    }
                    defer {
                        if let pf = visionPairsURL { try? fm.removeItem(at: pf) }
                        if let retry = retryPairsURL, retry != visionPairsURL { try? fm.removeItem(at: retry) }
                    }
                    let res = try runColmapSparse(
                        workDir: workDir, cameraModel: camModel,
                        sharedIntrinsics: effectiveSharedIntrinsics,
                        multiLensGrouping: isWideRig ? false : preprocess.sfmMultiLensGrouping,
                        refinePP: isWideRig ? false : preprocess.sfmRefinePrincipalPoint,
                        poseRetry: preprocess.sfmPoseRetry,
                        matcher: preprocess.sfmMatcher.rawValue,
                        minRegFrac: preprocess.minRegFrac,
                        sfmImagesDir: sfmDir,
                        pairsFile: rigPairsURL ?? visionPairsURL,
                        retryPairsFile: retryPairsURL,
                        limitSIFTFeatures: limitFeatures && visionPairsURL != nil,
                        rigManifestURL: rigManifestURL,
                        cancelToken: cancelToken, onStatus: onStatus, onLog: onLog,
                        onProgress: onProgress, onSparseSnapshot: onSparseSnapshot
                    )
                    let remapped = prePoseMasks.map { remapMasksAfterColmapSparse(workDir: workDir, srcMaskDir: $0) }
                    if res.reg >= minRequired || preprocess.poseBackend == .colmapSparse {
                        regViews = res.reg
                        usedTag = (visionPairsURL != nil) ? "ColmapSparse-Metal+VisionPairs" : res.tag
                        finalMasksDir = remapped
                        break
                    }
                    if res.reg > bestPartial {
                        bestPartial = res.reg; bestPartialTag = res.tag; bestPartialMasks = remapped
                    }
                    lastErr = NativePipelineError.message("\(res.tag) registered \(res.reg)/\(nImgs) views (< \(minRequired))")
                } else {
                    guard let cm = colmapBin else {
                        throw NativePipelineError.message("COLMAP / colmap-metal binary not found")
                    }
                    let mPath: URL? = try prePoseMasks.map {
                        try stageColmapMasks(imgDir: workDir.appendingPathComponent("images"), maskDir: $0, outDir: colmapMaskDir, invert: invertMasks)
                    }
                    let res = try runDesktopColmap(
                        colmapBin: cm, workDir: workDir, nFrames: nImgs,
                        backend: preprocess.poseBackend.rawValue,
                        cameraModel: camModel,
                        sharedIntrinsics: effectiveSharedIntrinsics,
                        multiLensGrouping: isWideRig ? false : preprocess.sfmMultiLensGrouping,
                        refinePP: isWideRig ? false : preprocess.sfmRefinePrincipalPoint,
                        poseRetry: preprocess.sfmPoseRetry,
                        matcher: preprocess.sfmMatcher.rawValue,
                        ordered: ordered, maskPath: mPath,
                        rigManifestURL: rigManifestURL,
                        pairsFileURL: rigPairsURL,
                        cancelToken: cancelToken, onStatus: onStatus, onLog: onLog,
                        onProgress: onProgress, onSparseSnapshot: onSparseSnapshot
                    )
                    if !res.minDistByName.isEmpty { minFeatureDistByName = res.minDistByName }
                    if res.reg >= minRequired || preprocess.poseBackend != .auto {
                        regViews = res.reg; usedTag = res.tag; finalMasksDir = prePoseMasks; break
                    }
                    if res.reg > bestPartial {
                        bestPartial = res.reg; bestPartialTag = res.tag; bestPartialMasks = prePoseMasks
                    }
                    lastErr = NativePipelineError.message("\(res.tag) registered \(res.reg)/\(nImgs) views (< \(minRequired))")
                }
            } catch {
                if cancelToken.isCancelled { throw error }
                if cand == "gossamer" && candidates.count > 1 {
                    onStatus("Retrying camera estimation with COLMAP…")
                    onLog("[native] \(PoseBackend.alignmentName) rejected. Falling back to COLMAP with all \(nImgs) photos.")
                }
                lastErr = error
                let label = cand == "gossamer" ? PoseBackend.alignmentName : cand
                onLog("[native] SfM candidate '\(label)' failed: \(error.localizedDescription)")
            }
        }

        if regViews == 0 {
            if preprocess.poseBackend == .auto && nImgs <= 64 {
                onLog("[native] SfM did not reach \(minRequired)/\(nImgs) views; requesting neural pose fallback if Python is installed.")
                return NativePrepResult(
                    datasetDir: workDir, depthsDir: nil, depthMode: nil, masksDir: prePoseMasks,
                    captureKind: "", imageCount: nImgs, registeredViews: bestPartial,
                    hasGravity: false, recommendOptPoses: true,
                    needsPythonNeuralFallback: true, fallbackReason: lastErr?.localizedDescription
                )
            }
            if bestPartial >= 2 {
                regViews = bestPartial; usedTag = bestPartialTag; finalMasksDir = bestPartialMasks
                onLog("[native] WARNING: Keeping partial SfM \(usedTag) (\(regViews)/\(nImgs) views)")
            } else {
                throw lastErr ?? NativePipelineError.message("No pose backend succeeded for \(nImgs) images.")
            }
        }

        // 5. Native C++ Plinth gravity leveling & metric LiDAR scale alignment
        var kind = (isVideo ? "Video+" : "UnposedImages+") + usedTag + ttSuffix
        var depthsDir: URL?
        var depthMode: String?
        var hasGravity = false
        let plinthMeta = workDir.appendingPathComponent("plinth_meta.json")
        if fm.fileExists(atPath: plinthMeta.path) {
            onStatus("Aligning Plinth gravity & LiDAR scale…")
            if let aligned = try? IGSStudioEngine.alignColmap(atPath: workDir.path, plinthMetaPath: plinthMeta.path) {
                let hasDep = (aligned["has_depths"] as? Bool) ?? false
                let dm = (aligned["depth_mode"] as? String) ?? ""
                hasGravity = (aligned["has_gravity"] as? Bool) ?? false
                if hasDep {
                    depthsDir = workDir.appendingPathComponent("depths", isDirectory: true)
                    depthMode = dm.isEmpty ? "pearson" : dm
                    kind += (dm == "metric") ? "+Depth" : ((dm == "pearson_disp") ? "+RelDisparity" : "+UnalignedDepth")
                }
                if hasGravity { kind += "+Gravity" }
                if let sc = aligned["scale"] as? Double, (aligned["metric_aligned"] as? Bool) == true {
                    onLog(String(format: "[native] Plinth metric scale aligned (scale=%.4f)", sc))
                }
                onSparseSnapshot?(workDir.appendingPathComponent("sparse/0"), workDir.appendingPathComponent("images"), true)
            }
        }

        if let inputKey, let outputKey = try? CameraReuse.outputKey(workDir, cancel: cancelToken) {
            let saved = CameraReuse(input: inputKey, output: outputKey, imageCount: nImgs, registeredViews: regViews,
                                    depthMode: depthMode, hasGravity: hasGravity, solver: usedTag)
            try? JSONEncoder().encode(saved).write(to: workDir.appendingPathComponent(CameraReuse.filename), options: .atomic)
        }
        return try finish(workDir, kind: kind, images: nImgs, registered: regViews, depths: depthsDir,
                          mode: depthMode, gravity: hasGravity, masks: finalMasksDir,
                          sharpnessByName: sharpnessByName, minFeatureDistByName: minFeatureDistByName)
    }
}
