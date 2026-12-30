import AVFoundation

/// The preview and extraction use the same timeline. Audio can start earlier
/// or end later, and presentation order can differ from decode order.
struct VideoTimeline {
    let asset: AVURLAsset
    let track: AVAssetTrack
    let range: CMTimeRange
    let nominalRate: Double
    private let edit: CMTimeMapping?
    var canSeek: Bool { edit != nil }

    init(url: URL) async throws {
        let asset = AVURLAsset(url: url, options: [AVURLAssetPreferPreciseDurationAndTimingKey: true])
        guard let track = try await asset.loadTracks(withMediaType: .video).first else {
            throw NativePipelineError.message("No video track")
        }
        // A sample cursor reports media time, whereas the reader and image
        // generator use movie time. An edit often hides a B-frame offset
        // or delays the video until after the audio begins.
        let segments = (try? await track.load(.segments)) ?? []
        let edits = segments.filter { !$0.isEmpty }.map(\.timeMapping)
        let range: CMTimeRange
        if let first = edits.first, let last = edits.last {
            range = CMTimeRange(start: first.target.start, end: last.target.end)
        } else {
            range = try await track.load(.timeRange)
        }
        guard range.start.isNumeric, range.duration.isNumeric, range.end.isNumeric, range.duration > .zero else {
            throw NativePipelineError.message("Invalid video duration")
        }
        self.asset = asset
        self.track = track
        self.range = range
        nominalRate = Double((try? await track.load(.nominalFrameRate)) ?? 0)
        let hasCursor = (try? await track.load(.canProvideSampleCursors)) ?? false
        // Multi-edit tracks can replay or omit samples. Leave them to the
        // reader for full-video extraction instead of seeking past an edit.
        edit = hasCursor && edits.count == 1 ? edits.first : nil
    }

    func cursor(at time: CMTime) -> AVSampleCursor? {
        guard let edit, time.isNumeric else { return nil }
        let media = CMTimeMapTimeFromRangeToRange(time, fromRange: edit.target, toRange: edit.source)
        guard media.isNumeric else { return nil }
        return track.makeSampleCursor(presentationTimeStamp: media)
    }

    func presentationTime(of cursor: AVSampleCursor) -> CMTime {
        guard let edit else { return .invalid }
        return CMTimeMapTimeFromRangeToRange(cursor.presentationTimeStamp, fromRange: edit.source, toRange: edit.target)
    }

    /// The frame at a time, optionally nudged one sample. Use the next PTS
    /// as the exclusive end, including for variable frame rates and B-frames.
    func frame(at time: CMTime, step: Int64 = 0) -> CMTimeRange? {
        guard time.isNumeric, let cursor = cursor(at: min(range.end, max(range.start, time))) else { return nil }
        if presentationTime(of: cursor) >= range.end { cursor.stepInPresentationOrder(byCount: -1) }
        if step != 0 { cursor.stepInPresentationOrder(byCount: step) }
        let start = max(range.start, presentationTime(of: cursor))
        var end = range.end
        if cursor.stepInPresentationOrder(byCount: 1) == 1 {
            end = min(end, presentationTime(of: cursor))
        }
        guard start.isNumeric, end.isNumeric, start < end else { return nil }
        return CMTimeRange(start: start, end: end)
    }

    func lastFrame(in clip: CMTimeRange) -> CMTimeRange? {
        frame(at: clip.end, step: clip.end == range.end ? 0 : -1)
    }

    func checkedRange(_ trim: CMTimeRange?) throws -> CMTimeRange {
        guard let trim else { return range }
        guard trim.start.isNumeric, trim.end.isNumeric, trim.start >= range.start, trim.end <= range.end,
              let first = frame(at: trim.start), let last = lastFrame(in: trim),
              first.start == trim.start, last.end == trim.end, first.start < last.start else {
            throw NativePipelineError.message("Select at least two complete frames of \(asset.url.lastPathComponent) or reset the trim.")
        }
        return trim
    }
}

/// A continuous QuickTime timecode track. When absent, show elapsed media
/// time instead of inventing a constant frame rate for variable-rate video.
struct VideoTimecode {
    let startFrame: Int64
    let origin: CMTime
    let frameDuration: CMTime
    let fps: Int
    let dropFrame: Bool

    static func read(from asset: AVAsset) async throws -> Self? {
        guard let track = try await asset.loadTracks(withMediaType: .timecode).first else { return nil }
        let reader = try AVAssetReader(asset: asset)
        let output = AVAssetReaderTrackOutput(track: track, outputSettings: nil)
        guard reader.canAdd(output) else { return nil }
        let provider = reader.outputProvider(for: output)
        try reader.start()
        defer { reader.cancelReading() }
        // AVFoundation may send empty edit-boundary markers first.
        while let sample = try await provider.next() {
            try Task.checkCancellation()
            if sample.withUnsafeSampleBuffer({ CMSampleBufferGetNumSamples($0) > 0 }) {
                return sample.withUnsafeSampleBuffer { parse($0) }
            }
        }
        return nil
    }

    private static func parse(_ buffer: CMSampleBuffer) -> Self? {
        guard let format = CMSampleBufferGetFormatDescription(buffer),
              let data = CMSampleBufferGetDataBuffer(buffer), let bytes = try? data.dataBytes() else { return nil }
        let size: Int
        switch CMFormatDescriptionGetMediaSubType(format) {
        case kCMTimeCodeFormatType_TimeCode32: size = 4
        case kCMTimeCodeFormatType_TimeCode64: size = 8
        default: return nil
        }
        guard bytes.count >= size else { return nil }
        let frames = bytes.prefix(size).reduce(UInt64(0)) { $0 << 8 | UInt64($1) }
        let fps = Int(CMTimeCodeFormatDescriptionGetFrameQuanta(format))
        let duration = CMTimeCodeFormatDescriptionGetFrameDuration(format)
        let drop = CMTimeCodeFormatDescriptionGetTimeCodeFlags(format) & kCMTimeCodeFlag_DropFrame != 0
        let origin = CMSampleBufferGetPresentationTimeStamp(buffer)
        guard (1...999).contains(fps), origin.isNumeric, duration.isNumeric, duration > .zero,
              !drop || fps == 30 || fps == 60, frames <= UInt64(size == 4 ? Int64(Int32.max) : Int64.max) else { return nil }
        return Self(startFrame: Int64(frames), origin: origin, frameDuration: duration, fps: fps, dropFrame: drop)
    }

    func label(at time: CMTime) -> String {
        // Every tenth minute keeps the frame numbers otherwise skipped at
        // the start of each drop-frame minute. Wrap to the next day.
        let skip = dropFrame ? fps / 15 : 0
        let tenMinutes = fps * 600 - 9 * skip
        let day = tenMinutes * 144
        let delta = ((time - origin).seconds / frameDuration.seconds).rounded()
        guard delta.isFinite else { return Self.elapsed(time) }
        let offset = Int(delta.truncatingRemainder(dividingBy: Double(day)))
        var frame = (Int(startFrame % Int64(day)) + offset + day) % day
        let minutes = 9 * (frame / tenMinutes) + max(0, frame % tenMinutes - skip) / (60 * fps - skip)
        frame += minutes * skip
        let seconds = frame / fps
        return String(format: "%02d:%02d:%02d%@%0*d", seconds / 3600, seconds / 60 % 60, seconds % 60,
                      dropFrame ? ";" : ":", fps > 100 ? 3 : 2, frame % fps)
    }

    static func elapsed(_ time: CMTime) -> String {
        guard let ms = Int(exactly: (time.seconds * 1000).rounded()) else { return "—" }
        return String(format: "%02d:%02d:%02d.%03d", ms / 3600000, ms / 60000 % 60, ms / 1000 % 60, ms % 1000)
    }
}
