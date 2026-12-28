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

    // Supplied cameras are already posed. Running alignment again would rewrite the
    // source cameras, point cloud and, for mixed captures, some of the depth files.
    static func suppliedDepths(dataset: URL, base: URL, cancel: NativePipelineCancelToken) throws
        -> (directory: URL, mode: String)? {
        let fm = FileManager.default
        let extensions: Set<String> = ["npy", "pfm", "png", "tif", "tiff", "jpg", "jpeg", "heic", "heif"]
        func containsDepth(_ dir: URL) -> Bool {
            guard let files = fm.enumerator(at: dir, includingPropertiesForKeys: [.isRegularFileKey],
                                            options: .skipsHiddenFiles) else { return false }
            for case let file as URL in files where extensions.contains(file.pathExtension.lowercased()) {
                if (try? file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile) == true { return true }
            }
            return false
        }
        // Staging creates depths/ even for photos without a sensor map.
        guard let dir = ["depths", "depth"].map({ base.appendingPathComponent($0) }).first(where: containsDepth)
        else { return nil }
        func json(_ file: URL) -> [String: Any]? {
            guard let data = try? Data(contentsOf: file) else { return nil }
            return try? JSONSerialization.jsonObject(with: data) as? [String: Any]
        }
        let modes = ["metric", "pearson", "pearson_disp", "inv"]

        // The saved result knows whether sensor depths could be aligned to the scene scale.
        // Only accept a preparation manifest referring to these exact cameras and rasters.
        for folder in [base, base.deletingLastPathComponent()] {
            guard let prep = json(folder.appendingPathComponent("_prepared_dataset.json")),
                  let mode = prep["depth_mode"] as? String, modes.contains(mode),
                  let source = prep["dataset_dir"] as? String, let maps = prep["depths_dir"] as? String,
                  URL(fileURLWithPath: source).resolvingSymlinksInPath().path == dataset.resolvingSymlinksInPath().path,
                  URL(fileURLWithPath: maps).resolvingSymlinksInPath().path == dir.resolvingSymlinksInPath().path else { continue }
            return (dir, mode)
        }
        if let mode = validatedRecord(base, input: nil, cancel: cancel)?.depthMode, modes.contains(mode) {
            return (dir, mode)
        }
        if cancel.isCancelled { throw NativePipelineError.message("Cancelled") }
        if fm.fileExists(atPath: dir.appendingPathComponent(".da3_cache_manifest.json").path) {
            return (dir, "pearson_disp")
        }
        if let meta = json(base.appendingPathComponent("plinth_meta.json")) {
            // Match plinth_align.mm's majority rule. A tie favors depth.
            let frames = (meta["by_stem"] ?? meta["by_name"]) as? [String: [String: Any]] ?? [:]
            let values = frames.values.filter { $0["has_depth"] as? Bool == true }
            let disparities = values.filter { $0["is_disparity"] as? Bool == true }.count
            if disparities * 2 > values.count { return (dir, "pearson_disp") }
            let metric = meta["has_metric_depth"] as? Bool ?? values.contains { $0["is_metric_depth"] as? Bool == true }
            if metric { return (dir, "metric") }
        }
        if dataset.pathExtension.lowercased() == "json", let transforms = json(dataset) {
            if let mode = transforms["depth_mode"] as? String, modes.contains(mode) { return (dir, mode) }
            if ["depth_unit_scale_factor", "depth_scale"].contains(where: { (transforms[$0] as? Double ?? 0) > 0 }) {
                return (dir, "metric")
            }
        }
        // Without an absolute scale, compare depth values up to scale and offset.
        return (dir, "pearson")
    }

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
        validatedRecord(work, input: input, cancel: cancel)
    }

    // Supplied cameras have no original input key, but the saved outputs must still match.
    private static func validatedRecord(_ work: URL, input: String?, cancel: NativePipelineCancelToken) -> Self? {
        guard let data = try? Data(contentsOf: work.appendingPathComponent(filename)),
              let saved = try? JSONDecoder().decode(Self.self, from: data),
              input == nil || saved.input == input, saved.registeredViews >= 2,
              (try? outputKey(work, cancel: cancel)) == saved.output else { return nil }
        return saved
    }
}
