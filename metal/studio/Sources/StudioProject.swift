import Foundation
import UniformTypeIdentifiers

extension UTType {
    static let plinthProject = UTType(exportedAs: "it.plinth.splat.project", conformingTo: .package)
}

/// A package contains either a native checkpoint or a standalone edited PLY.
/// Photos stay outside the package. Only live checkpoints retain an optimizer.
struct StudioProject: Codable {
    static let fileExtension = "plinthsplat"
    private static let manifest = "project.json"

    struct Training: Codable {
        let dataset: String
        let mode: CaptureMode
        let settings: TrainingParams
        let growthLimit: UInt32

        init(dataset: URL, mode: CaptureMode, settings: TrainingParams) {
            self.dataset = dataset.path
            self.mode = mode
            self.growthLimit = settings.maxGaussians
            var saved = settings
            // Preserve effective preset strategies when a resume path is set.
            saved.strategyOverride = settings.strategies
            saved.outputDir = ""
            saved.resumePath = ""
            self.settings = saved
        }
    }

    let version: Int
    let iteration: Int
    let training: Training?

    init(iteration: Int, training: Training?) {
        self.version = 1
        self.iteration = iteration
        self.training = training
    }

    private static func invalid(_ reason: String) -> Error {
        NSError(domain: "PlinthProject", code: 1, userInfo: [NSLocalizedDescriptionKey: reason])
    }

    func checkpoint(in folder: URL) -> URL {
        folder.appendingPathComponent("point_cloud/iteration_\(iteration)")
    }

    func scene(in folder: URL) -> URL {
        let standalone = folder.appendingPathComponent("scene_edited.ply")
        return FileManager.default.fileExists(atPath: standalone.path) ? standalone : folder
    }

    static func read(from folder: URL) throws -> Self {
        let manifest = folder.appendingPathComponent(Self.manifest)
        guard let size = try manifest.resourceValues(forKeys: [.fileSizeKey]).fileSize, size < 1_048_576 else {
            throw invalid("Invalid Plinth project metadata.")
        }
        let project = try JSONDecoder().decode(Self.self, from: Data(contentsOf: manifest))
        guard project.version == 1, (0...Int(UInt32.max)).contains(project.iteration) else {
            throw invalid("This project requires a different version of Plinth Splat.")
        }
        if project.scene(in: folder) == folder {
            let model = project.checkpoint(in: folder).appendingPathComponent("point_cloud.ply")
            for file in [model, folder.appendingPathComponent("config.json"), folder.appendingPathComponent("cameras.json")] {
                guard FileManager.default.isReadableFile(atPath: file.path) else {
                    throw invalid("The project is missing \(file.lastPathComponent).")
                }
            }
        } else if project.training != nil {
            throw invalid("The training checkpoint is missing from this project.")
        }
        return project
    }

    /// Build and check the entire package on the destination volume before replacing a previous save.
    func write(to url: URL, modelWriter: (URL) throws -> Void) throws {
        let fm = FileManager.default
        let parent = url.deletingLastPathComponent()
        let stage = parent.appendingPathComponent(".plinth-save-\(UUID().uuidString)", isDirectory: true)
        try fm.createDirectory(at: stage, withIntermediateDirectories: false)
        defer { try? fm.removeItem(at: stage) }
        try modelWriter(stage)
        try JSONEncoder().encode(self).write(to: stage.appendingPathComponent(Self.manifest), options: .atomic)
        _ = try Self.read(from: stage)
        if training != nil && !fm.isReadableFile(atPath: checkpoint(in: stage).appendingPathComponent("optimizer.bin").path) {
            throw Self.invalid("The training state could not be saved.")
        }
        if fm.fileExists(atPath: url.path) {
            guard url.pathExtension.lowercased() == Self.fileExtension, let old = try? Self.read(from: url),
                  training != nil || old.training == nil else {
                throw Self.invalid("Choose a new project name to keep the existing files and training state.")
            }
            _ = try fm.replaceItemAt(url, withItemAt: stage)
        } else {
            try fm.moveItem(at: stage, to: url)
        }
    }

    func resumeSettings(in folder: URL, dataset: URL, output: String) throws -> TrainingParams {
        guard let training,
              FileManager.default.isReadableFile(atPath: checkpoint(in: folder).appendingPathComponent("optimizer.bin").path) else {
            throw Self.invalid("This project has no saved optimizer. It can still be viewed, edited and exported.")
        }
        var p = training.settings
        guard (1...1_000_000).contains(p.iterations), iteration <= p.iterations,
              [0, 500_000].contains(training.growthLimit),
              [-2, -1, 1, 2, 4, 8].contains(p.resolution), (0...4).contains(p.maxSHDegree),
              (0...3).contains(p.depthMode), (0...2).contains(p.qualityPreset),
              (0...64).contains(p.batchSize), (0...100_000_000).contains(p.mcmcCap),
              (0...1_000_000).contains(p.lowVramMB), (0...1_000_000).contains(p.poseFromIter),
              (0...1_000_000).contains(p.evalEvery),
              [p.lambdaNormal, p.lambdaDistort, p.lambdaDepth, p.poseLR, p.poseReg, p.gravityReg,
               p.depthScale, p.lambdaOpacityReg, p.mcmcGradWeight].allSatisfy({ Float($0).isFinite }) else {
            throw Self.invalid("The saved training settings are out of range.")
        }
        // Never reuse an output or resume location from imported metadata.
        p.outputDir = output
        p.resumePath = checkpoint(in: folder).appendingPathComponent("point_cloud.ply").path
        p.projectResume = .init(iteration: iteration, growthLimit: training.growthLimit)
        if p.iterations <= iteration { p.iterations = iteration + 3_000 }
        func rebased(_ path: String) -> String {
            guard path.hasPrefix(training.dataset + "/") else { return path }
            return dataset.appendingPathComponent(String(path.dropFirst(training.dataset.count + 1))).path
        }
        p.masksDir = rebased(p.masksDir)
        p.depthsDir = rebased(p.depthsDir)
        return p
    }
}
