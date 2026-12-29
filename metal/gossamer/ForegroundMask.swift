import CoreGraphics
import Foundation
import ImageIO

/// Foreground is defined in upright photo coordinates. Only the current batch
/// needs decoded masks, including when SIFT runs on a cached photo snapshot.
struct PlinthForegroundMask: Sendable {
    struct Source: Sendable {
        let url: URL
        let invert: Bool
    }

    struct Failure: LocalizedError {
        let message: String
        var errorDescription: String? { message }
    }

    /// Accept both img_00001.png and COLMAP's img_00001.jpg.png. A missing
    /// mask must never silently turn a turntable photo into a background match.
    static func sources(for photos: [URL], directory: URL, invert: Bool) throws -> [Source] {
        let fm = FileManager.default
        guard let files = fm.enumerator(at: directory, includingPropertiesForKeys: nil,
                                        options: [.skipsHiddenFiles, .skipsPackageDescendants]) else {
            throw Failure(message: "Cannot read foreground masks")
        }
        let formats: Set<String> = ["png", "jpg", "jpeg", "tif", "tiff", "heic", "heif", "webp", "bmp"]
        var byStem: [String: [URL]] = [:]
        for case let file as URL in files where formats.contains(file.pathExtension.lowercased()) {
            byStem[file.deletingPathExtension().lastPathComponent.lowercased(), default: []].append(file)
        }
        var used = Set<URL>()
        return try photos.map { photo in
            let matches = byStem[photo.lastPathComponent.lowercased()]
                ?? byStem[photo.deletingPathExtension().lastPathComponent.lowercased()] ?? []
            guard matches.count == 1, used.insert(matches[0]).inserted else {
                throw Failure(message: "Missing or ambiguous foreground mask for \(photo.lastPathComponent)")
            }
            return Source(url: matches[0], invert: invert)
        }
    }

    private let width, height: Int
    private let gray: [UInt8]
    private let invert: Bool

    init(_ source: Source) throws {
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: 4096
        ]
        let unreadable = Failure(message: "Unreadable foreground mask \(source.url.lastPathComponent)")
        guard let input = CGImageSourceCreateWithURL(source.url as CFURL, nil),
              let image = CGImageSourceCreateThumbnailAtIndex(input, 0, options as CFDictionary) else { throw unreadable }
        var bytes = [UInt8](repeating: 0, count: image.width * image.height)
        try bytes.withUnsafeMutableBytes { raw in
            guard let context = CGContext(data: raw.baseAddress, width: image.width, height: image.height,
                                          bitsPerComponent: 8, bytesPerRow: image.width,
                                          space: CGColorSpaceCreateDeviceGray(), bitmapInfo: 0) else { throw unreadable }
            context.interpolationQuality = .none
            context.draw(image, in: CGRect(x: 0, y: 0, width: image.width, height: image.height))
        }
        guard bytes.contains(where: { ($0 > 127) != source.invert }) else {
            throw Failure(message: "Empty foreground mask \(source.url.lastPathComponent)")
        }
        (width, height, gray, invert) = (image.width, image.height, bytes, source.invert)
    }

    func contains(_ uv: SIMD2<Float>) -> Bool {
        guard uv.x >= 0, uv.y >= 0, uv.x < 1, uv.y < 1 else { return false }
        let x = min(width - 1, Int(uv.x * Float(width)))
        let y = min(height - 1, Int(uv.y * Float(height)))
        return (gray[y * width + x] > 127) != invert
    }

    /// A rotating object can turn much farther than the network guessed.
    /// Only reconsider a lost initial pose with a strict majority of distinct
    /// foreground features and the solver's strongest placement tier.
    static func supportsPlacement(features: [Int], inliers: [Int], accurate: (Int) -> Bool) -> Bool {
        guard inliers.count >= 200 else { return false }
        let agreeing = Set(inliers.compactMap { accurate($0) ? features[$0] : nil })
        return agreeing.count >= 200 && agreeing.count * 2 > Set(features).count
    }

    /// Match the crop and pixel centers used by the Metal resampler. Only the
    /// network's small RGBA input changes. SIFT uses real image gradients.
    func maskNetworkInput(_ rgba: UnsafeMutablePointer<SIMD4<UInt8>>, width: Int, height: Int,
                          origin: SIMD2<Float>, size: SIMD2<Float>, photoSize: SIMD2<Float>) {
        let scale = size / SIMD2(Float(width), Float(height))
        for y in 0..<height {
            for x in 0..<width {
                let uv = (origin + (SIMD2(Float(x), Float(y)) + 0.5) * scale) / photoSize
                if !contains(uv) { rgba[y * width + x] = [128, 128, 128, 255] }
            }
        }
    }
}
