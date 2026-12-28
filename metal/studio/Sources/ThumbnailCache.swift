import Foundation
import ImageIO

/// Shared by the grid and photo card. File checks and decoding run on the thumbnail queue.
enum ThumbnailCache {
    private static let images: NSCache<NSString, CGImage> = {
        let cache = NSCache<NSString, CGImage>()
        cache.totalCostLimit = min(200 << 20, Int(ProcessInfo.processInfo.physicalMemory / 64))
        return cache
    }()

    static func image(path: String, maxPixel: Int, revision: UInt64 = 0) -> CGImage? {
        let url = URL(fileURLWithPath: path)
        // Avoid evicting an entire grid for a few full-size inspector previews.
        var key: NSString?
        if maxPixel <= 640,
           let attrs = try? FileManager.default.attributesOfItem(atPath: url.resolvingSymlinksInPath().path),
           let changed = attrs[.modificationDate] as? Date,
           let fileID = attrs[.systemFileNumber] as? NSNumber,
           let size = attrs[.size] as? NSNumber {
            let id = "\(maxPixel) \(revision) \(fileID) \(size) \(changed.timeIntervalSinceReferenceDate.bitPattern) \(path)" as NSString
            if let cached = images.object(forKey: id) { return cached }
            key = id
        }

        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let image = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else { return nil }
        if let key { images.setObject(image, forKey: key, cost: image.bytesPerRow * image.height) }
        return image
    }
}
