import Foundation

// Keep the calibration, filenames and tracks of the source solve byte-for-byte.
enum CameraExport {
    private static func regularFile(_ url: URL) -> Bool {
        let keys: Set<URLResourceKey> = [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey]
        guard let values = try? url.resourceValues(forKeys: keys) else { return false }
        return values.isRegularFile == true && values.isSymbolicLink != true && (values.fileSize ?? 0) > 0
    }

    private static func modelFiles(in directories: [URL]) -> [URL]? {
        // Match the loader's first camera/pose pair. An incomplete model
        // must never fall through to a different solve in a sibling folder.
        for directory in directories {
            for ext in ["bin", "txt"] {
                func file(_ name: String) -> URL { directory.appendingPathComponent("\(name).\(ext)") }
                let pair = ["cameras", "images"].map(file)
                guard pair.allSatisfy(regularFile) else { continue }
                let points = file("points3D")
                guard regularFile(points) else { return nil }
                return pair + [points] + ["rigs", "frames"].map(file).filter(regularFile)
            }
        }
        return nil
    }

    static func source(for dataset: URL) -> URL? {
        let fm = FileManager.default
        let root = dataset.lastPathComponent == "images" && !fm.fileExists(atPath: dataset.appendingPathComponent("images").path)
            ? dataset.deletingLastPathComponent() : dataset
        guard !fm.fileExists(atPath: root.appendingPathComponent("ARQuickScan.json").path) else { return nil }
        var candidates = ["sparse/0", "sparse"]
        if !fm.fileExists(atPath: root.appendingPathComponent("transforms_train.json").path) {
            candidates += ["colmap/sparse/0", "colmap/sparse"]
        }
        let directories = candidates.map { root.appendingPathComponent($0, isDirectory: true) }
        return modelFiles(in: directories)?.first?.deletingLastPathComponent()
    }

    static func save(source: URL, to folder: URL) throws {
        let fm = FileManager.default
        guard !fm.fileExists(atPath: folder.path) else {
            throw CocoaError(.fileWriteFileExists, userInfo: [NSFilePathErrorKey: folder.path])
        }
        guard let files = modelFiles(in: [source]) else {
            throw CocoaError(.fileReadCorruptFile, userInfo: [NSFilePathErrorKey: source.path])
        }

        // Publish only the completed model and never merge into an existing folder.
        let stage = folder.deletingLastPathComponent().appendingPathComponent(".cameras-\(UUID().uuidString)")
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: stage) }
        let model = stage.appendingPathComponent("sparse/0")
        try fm.createDirectory(at: model, withIntermediateDirectories: true)
        for file in files {
            try fm.copyItem(at: file, to: model.appendingPathComponent(file.lastPathComponent))
        }
        let sparse = source.lastPathComponent == "0" ? source.deletingLastPathComponent() : source
        let base = sparse.deletingLastPathComponent()
        var locations = [base, sparse, source]
        if base.lastPathComponent == "colmap" { locations.insert(base.deletingLastPathComponent(), at: 0) }
        for location in locations {
            let manifest = location.appendingPathComponent("rig_manifest.json")
            if regularFile(manifest) {
                try fm.copyItem(at: manifest, to: stage.appendingPathComponent(manifest.lastPathComponent))
                break
            }
        }
        try fm.moveItem(at: stage, to: folder)
    }
}
