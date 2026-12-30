import AVFoundation
import SwiftUI

struct VideoTrimView: View {
    let videoURL: URL
    @Binding var trim: CMTimeRange?
    @State private var timeline: VideoTimeline?
    @State private var timecode: VideoTimecode?
    @State private var current = CMTimeRange.zero
    @State private var preview: CGImage?
    @State private var message: String?
    @FocusState private var focused: Bool
    @GestureState private var dragging: Part?
    private enum Part { case start, end, playhead }

    var body: some View {
        VStack(spacing: 0) {
            PlinthDesign.viewportBackground
                .overlay {
                    if let message {
                        Text(message)
                            .font(PlinthDesign.bodyFont(12))
                            .foregroundStyle(.white)
                            .multilineTextAlignment(.center)
                            .padding()
                    } else if let preview {
                        Image(decorative: preview, scale: 1)
                            .resizable()
                            .scaledToFit()
                    } else {
                        ProgressView().controlSize(.small).tint(.white)
                    }
                }
                .clipped()
            if let timeline, timeline.canSeek, current.duration > .zero {
                controls(timeline)
            } else if trim != nil {
                Button("Reset Trim") { trim = nil }
                    .buttonStyle(PlinthToolbarButtonStyle())
                    .padding(8)
            }
        }
        .task(id: videoURL) {
            do {
                let video = try await VideoTimeline(url: videoURL)
                try Task.checkCancellation()
                guard let first = video.frame(at: trim?.start ?? video.range.start) else {
                    message = "Frame-by-frame trimming is unavailable for this video."
                    return
                }
                current = first
                timeline = video
                timecode = try? await VideoTimecode.read(from: video.asset)
            } catch {
                if !Task.isCancelled { message = "Can’t open \(videoURL.lastPathComponent). \(error.localizedDescription)" }
            }
        }
        .task(id: current) {
            guard let timeline else { return }
            await showFrame(timeline, at: current.start)
        }
    }

    private func showFrame(_ video: VideoTimeline, at time: CMTime) async {
        do {
            // Coalesce pointer events instead of queueing a decode per pixel.
            try await Task.sleep(for: .milliseconds(45))
            let generator = AVAssetImageGenerator(asset: video.asset)
            generator.appliesPreferredTrackTransform = true
            generator.maximumSize = CGSize(width: 1600, height: 1600)
            generator.requestedTimeToleranceBefore = .zero
            generator.requestedTimeToleranceAfter = .zero
            let frame = try await withTaskCancellationHandler {
                try await generator.image(at: time)
            } onCancel: {
                generator.cancelAllCGImageGeneration()
            }
            try Task.checkCancellation()
            preview = frame.image
            message = nil
        } catch {
            if !Task.isCancelled {
                message = "Can’t read the frame at \(label(time, video)). Try another part of the video."
            }
        }
    }

    private func label(_ time: CMTime, _ video: VideoTimeline) -> String {
        timecode?.label(at: time) ?? VideoTimecode.elapsed(time - video.range.start)
    }

    private func controls(_ video: VideoTimeline) -> some View {
        let clip = trim ?? video.range
        let last = video.lastFrame(in: clip)?.start ?? clip.end
        return VStack(spacing: 5) {
            HStack(spacing: 8) {
                Text("In  \(label(clip.start, video))")
                Spacer()
                Text(trim == nil ? "Full video" : "Selection")
                    .foregroundStyle(PlinthDesign.secondaryText)
                Text(VideoTimecode.elapsed(clip.duration))
                Spacer()
                Text("Out  \(label(last, video))")
            }
            .font(PlinthDesign.monoFont(11))
            scrubber(video, clip: clip)
            HStack(spacing: 6) {
                Button("Previous Frame", systemImage: "backward.frame.fill") { step(-1, video) }
                    .labelStyle(.iconOnly)
                    .help("Previous frame (←)")
                    .disabled(current.start <= video.range.start)
                Text(label(current.start, video))
                    .font(PlinthDesign.monoFont(12))
                    .help(timecode == nil ? "Elapsed video time" : "Recorded timecode")
                Button("Next Frame", systemImage: "forward.frame.fill") { step(1, video) }
                    .labelStyle(.iconOnly)
                    .help("Next frame (→)")
                    .disabled(current.end >= video.range.end)
                Spacer()
                Button("Set In") { mark(.start, video) }
                    .disabled(current.end >= clip.end)
                    .help("Start at this frame (I)")
                Button("Set Out") { mark(.end, video) }
                    .disabled(current.start <= clip.start)
                    .help("Include this frame as the last frame (O)")
                Button("Reset Trim") { trim = nil }
                    .disabled(trim == nil)
            }
            .buttonStyle(PlinthToolbarButtonStyle())
        }
        .padding(.horizontal, 16)
        .padding(.vertical, 10)
        .background(PlinthDesign.background)
    }

    private func scrubber(_ video: VideoTimeline, clip: CMTimeRange) -> some View {
        GeometryReader { geo in
            let width = max(1, geo.size.width - 12)
            let x = { (time: CMTime) in 6 + width * (time - video.range.start).seconds / video.range.duration.seconds }
            let left = x(clip.start), right = x(clip.end)
            ZStack(alignment: .leading) {
                Capsule().fill(PlinthDesign.separator).frame(height: 5)
                Capsule().fill(PlinthDesign.purple).frame(width: max(1, right - left), height: 5).offset(x: left)
                ForEach([left, right], id: \.self) { edge in
                    RoundedRectangle(cornerRadius: 3)
                        .fill(PlinthDesign.purple)
                        .frame(width: 10, height: 18)
                        .overlay(Capsule().fill(.white).frame(width: 2, height: 10))
                        .offset(x: edge - 5)
                }
                Circle().fill(PlinthDesign.text)
                    .frame(width: 11, height: 11)
                    .overlay(Circle().strokeBorder(PlinthDesign.background, lineWidth: 1.5))
                    .offset(x: x(current.start) - 5.5)
            }
            .frame(height: geo.size.height)
            .contentShape(Rectangle())
            .gesture(DragGesture(minimumDistance: 0)
                .updating($dragging) { value, part, _ in
                    if part == nil {
                        let a = abs(value.startLocation.x - left), b = abs(value.startLocation.x - right)
                        part = min(a, b) > 7 ? .playhead : (a <= b ? .start : .end)
                    }
                }
                .onChanged { value in
                    focused = true
                    let fraction = min(1, max(0, (value.location.x - 6) / width))
                    let time = video.range.start + CMTime(seconds: video.range.duration.seconds * fraction,
                                                          preferredTimescale: 600_000)
                    if let frame = video.frame(at: time) {
                        current = frame
                        if let dragging, abs(value.translation.width) > 1 { mark(dragging, video) }
                    }
                })
        }
        .frame(height: 22)
        .help("Drag to preview. Drag the purple handles or press I and O to choose the first and last frames.")
        .focusable()
        .focused($focused)
        .onKeyPress(.leftArrow) { step(-1, video); return .handled }
        .onKeyPress(.rightArrow) { step(1, video); return .handled }
        .onKeyPress("i") { mark(.start, video); return .handled }
        .onKeyPress("o") { mark(.end, video); return .handled }
        .accessibilityLabel("Video playhead")
        .accessibilityValue(label(current.start, video))
        .accessibilityAdjustableAction { direction in step(direction == .increment ? 1 : -1, video) }
    }

    private func step(_ count: Int64, _ video: VideoTimeline) {
        if let frame = video.frame(at: current.start, step: count) { current = frame }
    }

    private func mark(_ part: Part, _ video: VideoTimeline) {
        let clip = trim ?? video.range
        let next: CMTimeRange
        switch part {
        case .start where current.end < clip.end: next = CMTimeRange(start: current.start, end: clip.end)
        case .end where current.start > clip.start: next = CMTimeRange(start: clip.start, end: current.end)
        default: return
        }
        trim = next == video.range ? nil : next
    }
}
