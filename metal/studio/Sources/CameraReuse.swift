import CryptoKit
import Foundation

// Only Studio-owned solves are cached. A supplied reconstruction stays in its
// original folder and is checked against the selected photos on each import.
struct CameraReuse: Codable {
    static let filename = ".camera-reconstruction.json"

    let input: String
    let output: String
    let imageCount: Int
    let registeredViews: Int
    let depthMode: String?
    let hasGravity: Bool
    let solver: String

    private struct Entry {
        let name: String
        let url: URL
    }

    private static func digest(_ files: [Entry], settings: [String],
                               cancel: NativePipelineCancelToken) throws -> String {
        var hash = SHA256()
        func append(_ value: String) {
            hash.update(data: Data(value.utf8))
            hash.update(data: Data([0]))
        }
        for item in settings { append(item) }
        for file in files.sorted(by: { $0.name < $1.name }) {
            if cancel.isCancelled { throw NativePipelineError.message("Cancelled") }
            append("/" + file.name)
            // Bound memory even for large source images and point clouds.
            let handle = try FileHandle(forReadingFrom: file.url)
            defer { try? handle.close() }
            var content = SHA256()
            while let chunk = try handle.read(upToCount: 1 << 20), !chunk.isEmpty {
                if cancel.isCancelled { throw NativePipelineError.message("Cancelled") }
                content.update(data: chunk)
            }
            hash.update(data: Data(content.finalize()))
        }
        return Data(hash.finalize()).base64EncodedString()
    }

    // Build relative names explicitly. macOS can return /private/var URLs
    // when the selected directory starts with /var.
    private static func files(in root: URL, prefix: String = "") throws -> [Entry] {
        let fm = FileManager.default
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .isDirectoryKey, .isSymbolicLinkKey]
        var result: [Entry] = []
        for url in try fm.contentsOfDirectory(at: root, includingPropertiesForKeys: Array(keys), options: .skipsHiddenFiles) {
            let name = prefix + url.lastPathComponent
            let metadata = try url.resourceValues(forKeys: keys)
            if metadata.isSymbolicLink == true { throw CocoaError(.fileReadUnsupportedScheme) }
            if metadata.isDirectory == true {
                result += try files(in: url, prefix: name + "/")
            } else if metadata.isRegularFile == true {
                result.append(Entry(name: name, url: url))
            }
        }
        return result
    }

    static func inputKey(_ source: URL, options p: PreprocessOptions,
                         cancel: NativePipelineCancelToken) throws -> String {
        let images = source.appendingPathComponent("images", isDirectory: true)
        let base = FileManager.default.fileExists(atPath: images.path) ? images : source
        let inputs = try files(in: base).filter {
            NativeCoreMLRunner.imageExts.contains($0.url.pathExtension.lowercased()) ||
                NativeCoreMLRunner.isPlinthSidecar($0.url.lastPathComponent)
        }
        let settings = ["studio-sfm-v1", p.sfmCameraModel.rawValue, String(p.sfmSharedIntrinsics),
                        String(p.sfmMultiLensGrouping), String(p.sfmRefinePrincipalPoint),
                        String(p.sfmPoseRetry), String(p.limitVisionPairs), String(p.limitSIFTFeatures),
                        String(p.minRegFrac)]
        return try digest(inputs, settings: settings, cancel: cancel)
    }

    static func outputKey(_ work: URL, cancel: NativePipelineCancelToken) throws -> String {
        let outputs = try files(in: work).filter {
            let path = $0.name
            return path.hasPrefix("images/") || path.hasPrefix("sparse/") || path.hasPrefix("depths/") ||
                path.hasPrefix("images_2/") || path.hasPrefix("images_4/") || path.hasPrefix("images_8/") ||
                path == "gravity.json" || path == "plinth_meta.json" || path == "rig_manifest.json"
        }
        return try digest(outputs, settings: [], cancel: cancel)
    }

    static func load(_ work: URL, input: String, cancel: NativePipelineCancelToken) -> Self? {
        guard let data = try? Data(contentsOf: work.appendingPathComponent(filename)),
              let saved = try? JSONDecoder().decode(Self.self, from: data),
              saved.input == input, saved.registeredViews >= 2,
              (try? outputKey(work, cancel: cancel)) == saved.output else { return nil }
        return saved
    }
}
