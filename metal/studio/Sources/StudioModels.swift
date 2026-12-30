import CoreMedia
import Foundation
import SwiftUI

enum PipelineStage: String, CaseIterable, Identifiable {
    case ingest
    case configure
    case train
    case edit
    case export

    var id: String { rawValue }

    var stepNumber: Int {
        switch self {
        case .ingest: return 1
        case .configure: return 2
        case .train: return 3
        case .edit: return 4
        case .export: return 5
        }
    }

    var title: String {
        switch self {
        case .ingest: return "Ingest"
        case .configure: return "Configure"
        case .train: return "Live Train"
        case .edit: return "Inspect & Edit"
        case .export: return "Export"
        }
    }

    var subtitle: String {
        switch self {
        case .ingest: return "Photos, video, COLMAP, Polycam or scene"
        case .configure: return "Presets, SfM, depth, 2DGS & MCMC"
        case .train: return "Real-time Metal 4.1 training"
        case .edit: return "Crop, level, decimate & inspect"
        case .export: return "SOG, SPZ, USDZ, GLB & PLY"
        }
    }

    var symbol: String {
        switch self {
        case .ingest: return "square.and.arrow.down.on.square"
        case .configure: return "slider.horizontal.3"
        case .train: return "bolt.fill"
        case .edit: return "cube.transparent"
        case .export: return "square.and.arrow.up.on.square"
        }
    }
}

enum ReadySidebarTab: String, CaseIterable, Identifiable {
    case summary = "Summary"
    case edit = "Edit"
    case export = "Export"

    var id: String { rawValue }
}

enum MaskPreviewMode: String, CaseIterable, Identifiable {
    case photo = "Photo"
    case cutout = "Cutout"
    case mask = "Mask"

    var id: String { rawValue }
}

struct ModelDownloadState {
    var isDownloading: Bool = false
    var progress: Double = 0.0
    var status: String = ""
}

enum CaptureMode: String, CaseIterable, Identifiable, Codable {
    case object
    case environment

    var id: String { rawValue }

    var title: String {
        switch self {
        case .object: return "Object"
        case .environment: return "Environment"
        }
    }

    var description: String {
        switch self {
        case .object: return "Uses foreground masks to isolate the subject."
        case .environment: return "Trains the full unmasked scene."
        }
    }
}

enum ImagePreparationPreset: String, CaseIterable {
    case fast = "Fast"
    case balanced = "Balanced"
    case maximumQuality = "Maximum Quality"

    static let defaultPreset: Self = .fast

    var reduceMatching: Bool { self != .maximumQuality }
    var maskBackend: MaskBackend { self == .fast ? .appleVision : .birefnet }
    var monoDepthMode: MonoDepthMode { self == .fast ? .off : .auto }
}

enum TrainingPreset: String, CaseIterable, Identifiable, Codable {
    case quick
    case standard
    case highQuality

    var id: String { rawValue }

    var title: String {
        switch self {
        case .quick: return "Quick"
        case .standard: return "Standard"
        case .highQuality: return "High Quality"
        }
    }

    var defaultIterations: Int {
        switch self {
        case .quick: return 3_000
        case .standard: return 15_000
        case .highQuality: return 30_000
        }
    }

    var defaultResolution: Int {
        switch self {
        case .quick: return TrainingParams.previewResolution
        case .standard: return -1
        case .highQuality: return 1
        }
    }

    var defaultQualityPreset: Int {
        switch self {
        case .quick: return 0 // Auto
        case .standard, .highQuality: return 2 // Quality
        }
    }

    var badge: String {
        switch self {
        case .quick: return "3K · Preview"
        case .standard: return "15K · Auto res"
        case .highQuality: return "30K · Full res"
        }
    }

    var summary: String {
        switch self {
        case .quick: return "3,000 iterations at up to half size, with a 1,600 px long edge and a 500K splat growth limit."
        case .standard: return "15,000 iterations at balanced resolution with Mip-Splatting, 11×11 SSIM, and BilaGrid."
        case .highQuality: return "30,000 iterations at full native resolution for maximum detail."
        }
    }

    var symbol: String {
        switch self {
        case .quick: return "hare.fill"
        case .standard: return "sparkles"
        case .highQuality: return "dial.high.fill"
        }
    }
}

enum MonoDepthMode: String, CaseIterable, Identifiable {
    case auto = "auto"
    case on = "on"
    case off = "off"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "Auto (DA3 if no LiDAR)"
        case .on: return "Always On (DA3)"
        case .off: return "Off"
        }
    }
}

enum AutoMaskMode: String, CaseIterable, Identifiable {
    case off = "off"
    case on = "on"
    case auto = "auto"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .off: return "Off"
        case .on: return "Always On"
        case .auto: return "Auto (if installed & no masks)"
        }
    }
}

enum MaskBackend: String, CaseIterable, Identifiable {
    case birefnet = "birefnet"
    case appleVision = "vision"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .birefnet: return "BiRefNet"
        case .appleVision: return "Apple Vision"
        }
    }

    var detailTitle: String {
        switch self {
        case .birefnet: return "BiRefNet"
        case .appleVision: return "Apple Vision (Default)"
        }
    }
}

enum BiRefNetPreset: String, CaseIterable, Identifiable {
    case general = "ZhengPeng7/BiRefNet"
    case lite = "ZhengPeng7/BiRefNet_lite"
    case highRes = "ZhengPeng7/BiRefNet_HR"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .general: return "BiRefNet (General, 1024)"
        case .lite: return "BiRefNet Lite (Fast, 1024)"
        case .highRes: return "BiRefNet HR (Fine Edges, 2048)"
        }
    }

    var recommendedRes: Int {
        switch self {
        case .general, .lite: return 1024
        case .highRes: return 2048
        }
    }
}

enum PoseBackend: String, CaseIterable, Identifiable {
    // Keep the stored backend ID compatible with existing preferences and helpers.
    static let alignmentName = "Metal Alignment"

    case auto = "auto"
    case colmapSparse = "colmap-sparse"
    case gossamer = "gossamer"
    case vggtmuHybrid = "vggtmu-hybrid"
    case colmapMetal = "colmap-metal"
    case glomap = "glomap"
    case colmap = "colmap"
    case da3 = "da3"
    case vggt = "vggt"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "Auto (\(Self.alignmentName) / COLMAP)"
        case .gossamer: return "\(Self.alignmentName) (COLMAP fallback)"
        case .colmapSparse: return "Built-in Metal SfM (ColmapSparse)"
        case .vggtmuHybrid: return "VGGT-μ Rough → Exact (SIFT + BA)"
        case .colmapMetal: return "COLMAP-Metal (Global SfM)"
        case .glomap: return "GLOMAP Global SfM"
        case .colmap: return "COLMAP Incremental SfM"
        case .da3: return "DA3-Pose (Apple Silicon MPS)"
        case .vggt: return "VGGT-1B (Apple Silicon MPS)"
        }
    }
}

enum SfMCameraModel: String, CaseIterable, Identifiable {
    case opencv = "OPENCV"
    case opencvFisheye = "OPENCV_FISHEYE"
    case simpleRadial = "SIMPLE_RADIAL"
    case radial = "RADIAL"
    case pinhole = "PINHOLE"

    var id: String { rawValue }
    var title: String { rawValue }
}

enum SfMMatcher: String, CaseIterable, Identifiable {
    case auto = "auto"
    case visionPairs = "vision-pairs"
    case exhaustive = "exhaustive"
    case sequential = "sequential"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "Auto"
        case .visionPairs: return "Vision Pairs (unordered, zero-Python)"
        case .exhaustive: return "Exhaustive (unordered photos)"
        case .sequential: return "Sequential (video / walk-around)"
        }
    }
}

enum LensMode: String, CaseIterable, Identifiable {
    case auto = "auto"
    case normal = "normal"
    case fisheye = "fisheye"
    case equirectangular = "equirectangular"

    var id: String { rawValue }
    var title: String {
        switch self {
        case .auto: return "Auto"
        case .normal: return "Normal"
        case .fisheye: return "Fisheye"
        case .equirectangular: return "360° Equirect"
        }
    }
}

struct PreprocessOptions {
    var videoFPS: Double = 2.0
    // Per input, in the video track's presentation timeline. Nil uses the full track.
    var videoTrim: CMTimeRange?
    var maxFrames: Int = 150
    var lensMode: LensMode = .auto
    var photoMaxFrames: Int = 0
    var poseBackend: PoseBackend = .auto
    var reuseReconstruction = true
    var sfmCameraModel: SfMCameraModel = .opencv
    var sfmSharedIntrinsics: Bool = true
    var sfmMultiLensGrouping: Bool = true
    var sfmRefinePrincipalPoint: Bool = true
    var sfmPoseRetry: Bool = true
    var sfmMatcher: SfMMatcher = .auto
    var limitVisionPairs = ImagePreparationPreset.defaultPreset.reduceMatching
    var limitSIFTFeatures = ImagePreparationPreset.defaultPreset.reduceMatching
    var sfmBlurFilter: Bool = false
    var neuralModel: String = ""
    var neuralMaxPoints: Int = 120_000
    var neuralConfPercentile: Double = 25.0
    var monoDepthMode = ImagePreparationPreset.defaultPreset.monoDepthMode
    var depthModel: String = "depth-anything/DA3MONO-LARGE"
    var coremlPath: String = ""
    var autoMaskMode: AutoMaskMode = .on
    var maskBackend = ImagePreparationPreset.defaultPreset.maskBackend
    var maskPreset: BiRefNetPreset = .general
    var maskModel: String = "ZhengPeng7/BiRefNet"
    var maskRes: Int = 1024
    var maskThreshold: Double = 0.5
    var maskDilatePx: Int = 0
    var maskErodePx: Int = 0
    var maskCoremlPath: String = ""
    var turntableMode: Bool = false
    var minRegFrac: Double = 0.5
    var refineQuickScanPoses: Bool = false

    // Derive the selection from the actual options so advanced edits and saved
    // settings cannot leave a stale preset selected. Other tuning is independent.
    var imagePreparationPreset: ImagePreparationPreset? {
        guard poseBackend == .auto, sfmMatcher == .auto else { return nil }
        return ImagePreparationPreset.allCases.first {
            limitVisionPairs == $0.reduceMatching && limitSIFTFeatures == $0.reduceMatching &&
            maskBackend == $0.maskBackend && monoDepthMode == $0.monoDepthMode
        }
    }

    mutating func apply(_ preset: ImagePreparationPreset) {
        poseBackend = .auto
        sfmMatcher = .auto
        limitVisionPairs = preset.reduceMatching
        limitSIFTFeatures = preset.reduceMatching
        maskBackend = preset.maskBackend
        monoDepthMode = preset.monoDepthMode
    }

    // Keep the explanation in Studio in sync with the checks used by preparation.
    var cameraReuseBlocker: String? {
        if turntableMode { return "Turn off Turntable capture" }
        if poseBackend != .auto { return "Set Backend to Auto" }
        if sfmMatcher != .auto { return "Set Matcher to Auto" }
        if sfmCameraModel != .opencv { return "Set Camera Model to OPENCV" }
        if lensMode != .auto { return "Set Lens Projection to Auto" }
        if sfmBlurFilter { return "Turn off Drop Blurry Outlier Photos" }
        if photoMaxFrames != 0 { return "Set Photo Limit to All" }
        return nil
    }

    var canReuseReconstruction: Bool {
        reuseReconstruction && cameraReuseBlocker == nil
    }

    // Turntable stills supply foreground masks before solving. Videos and
    // wide-lens rigs still need their own frame ordering and projection rules.
    func shouldTryGossamer(imageCount: Int, ordered: Bool, isWideRig: Bool) -> Bool {
        guard !ordered, !isWideRig, (3...256).contains(imageCount) else { return false }
        if poseBackend == .gossamer { return true }
        return poseBackend == .auto && imageCount >= GossamerCameraReport.minimumAutomaticPhotos &&
            imagePreparationPreset == .fast &&
            sfmCameraModel == .opencv && sfmSharedIntrinsics && sfmMultiLensGrouping &&
            sfmRefinePrincipalPoint && sfmPoseRetry
    }

    // The reduced schedule was measured only for ordinary, unordered stills.
    // Check the staged view count and resolved lens, not just the input probe.
    func canLimitVisionMatching(imageCount: Int, ordered: Bool, isWideRig: Bool) -> Bool {
        !ordered && !isWideRig && !turntableMode && (33...256).contains(imageCount) &&
            (poseBackend == .auto || poseBackend == .colmapSparse) &&
            (sfmMatcher == .auto || sfmMatcher == .visionPairs)
    }
}

struct TrainingStrategies: Codable, Equatable {
    var shuffleViews = false
    var optimizerPruning = false
    var multiviewError = false

    static let allEnabled = TrainingStrategies(shuffleViews: true, optimizerPruning: true, multiviewError: true)
}

struct TrainingParams: Codable {
    static let previewResolution = -2
    var preset: TrainingPreset = .standard
    var iterations: Int = 15_000
    var resolution: Int = -1   // -2=preview, -1=auto, 1, 2, 4, 8
    var maxSHDegree: Int = 3
    var evalSplit: Bool = false
    var progressive: Bool = true
    var whiteBackground: Bool = false
    var lowVramMB: Int = 0
    var useMipSplatting: Bool = true
    var useBilaGrid: Bool = true
    var usePPISP: Bool = false
    var useAppearance: Bool = false
    var use2DGS: Bool = false
    var lambdaNormal: Double = 0.0
    var lambdaDistort: Double = 0.0
    var useMCMC: Bool = false
    var strategyOverride: TrainingStrategies?
    var mcmcCap: Int = 150_000
    var mcmcGradWeight: Double = 1.0
    var useDepthSupervision: Bool = false
    var depthsDir: String = ""
    var depthMode: Int = 3  // 0=inv, 1=metric, 2=pearson, 3=pearson_disp
    var lambdaDepth: Double = 0.1
    var masksDir: String = ""
    var undistort: Bool = true
    var alphaMasks: Bool = false
    var invertMasks: Bool = false
    var optPoses: Bool = false
    var optPP: Bool = false
    var emaFinal: Bool = true
    var colorMatch: Bool = false
    var exifExposure: Bool = true
    var transparentBackground: Bool = true
    var visualHullCull: Bool = true
    var poseLR: Double = 1.0e-4
    var poseFromIter: Int = 100
    var poseReg: Double = 1.0e-4
    var gravityReg: Double = 0.0
    var depthScale: Double = 0.0
    var lambdaOpacityReg: Double = 0.0
    var batchSize: Int = 0
    var qualityPreset: Int = 2       // 0=Auto, 1=Fast, 2=Quality
    var useSSIM11x11: Bool = true
    var annealCompactBox: Bool = true
    var nativePrincipalPoint: Bool = false
    var evalEvery: Int = 0
    var resumePath: String = "" {
        didSet {
            if resumePath != oldValue { projectResume = nil }
        }
    }
    struct ProjectResume: Codable {
        let iteration: Int
        let growthLimit: UInt32
    }
    var projectResume: ProjectResume?
    var minimumIterations: Int {
        guard let projectResume else { return 500 }
        return (projectResume.iteration / 500 + 1) * 500
    }
    var saveResume: Bool = false
    var outputDir: String = ""

    private var usesPresetProfile: Bool {
        resolution == preset.defaultResolution && qualityPreset == preset.defaultQualityPreset &&
            !useMCMC && resumePath.isEmpty
    }

    // Auto at 3K uses the quality schedule. Limit growth without truncating input points.
    var maxGaussians: UInt32 {
        if let projectResume { return projectResume.growthLimit }
        return preset == .quick && usesPresetProfile && iterations <= preset.defaultIterations ? 500_000 : 0
    }

    var strategies: TrainingStrategies {
        get {
            if let strategyOverride { return strategyOverride }
            // Apply the measured defaults only to fresh, preset-length 3D schedules.
            guard usesPresetProfile, iterations == preset.defaultIterations, progressive,
                  batchSize == 0, !use2DGS else { return TrainingStrategies() }
            return .allEnabled
        }
        set { strategyOverride = newValue }
    }

    mutating func apply(_ preset: TrainingPreset) {
        self.preset = preset
        strategyOverride = nil
        iterations = max(minimumIterations, preset.defaultIterations)
        resolution = preset.defaultResolution
        qualityPreset = preset.defaultQualityPreset
        switch preset {
        case .quick:
            progressive = true
            useMipSplatting = true
            useSSIM11x11 = true
            annealCompactBox = true
            useBilaGrid = false
            emaFinal = false
            optPP = false
            use2DGS = false
            useMCMC = false
            lambdaNormal = 0.0
            lambdaDistort = 0.0
            lambdaOpacityReg = 0.0
        case .standard:
            progressive = true
            useMipSplatting = true
            useSSIM11x11 = true
            annealCompactBox = true
            useBilaGrid = true
            emaFinal = true
            exifExposure = true
            optPP = false
            use2DGS = false
            useMCMC = false
            lambdaNormal = 0.0
            lambdaDistort = 0.0
            lambdaOpacityReg = 0.0
        case .highQuality:
            progressive = true
            useMipSplatting = true
            useSSIM11x11 = true
            annealCompactBox = true
            useBilaGrid = true
            emaFinal = true
            exifExposure = true
            optPP = true
            use2DGS = false
            useMCMC = false
            lambdaNormal = 0.0
            lambdaDistort = 0.0
            lambdaOpacityReg = 0.0
        }
    }
}

struct MetricSample: Identifiable {
    let id: Int
    let iteration: Int
    let loss: Double
    let psnr: Double
    let gaussians: Int
    let elapsed: Double
}

struct EvalCurveSample: Identifiable {
    let id: Int
    let iteration: Int
    let testPSNR: Double
    let testSSIM: Double
}

struct ExportJobSelection {
    var outputDir: String = ""
    var baseName: String = "scene"
    var exportSOG: Bool = true
    var sogPaletteSize: Int = 0
    var exportSPZ: Bool = true
    var spzFractionalBits: Int = 12
    var exportSplat: Bool = false
    var exportPLY: Bool = true
    var decimateTarget: Int = 0

    var exportUSDZ: Bool = true
    var exportGLB: Bool = true
    var exportOBJ: Bool = false
    var meshResolution: Int = 192
    var meshMaxViews: Int = 48
    var meshTargetFaces: Int = 40_000
    var meshBakeTexture: Bool = true
    var meshPhotoProject: Bool = true
    var meshPhotoViews: Int = 32
    var meshAtlasRes: Int = 2048

    var exportMP4: Bool = false
    var mp4Resolution: Int = 720
    var mp4Seconds: Int = 4

    // Include files that can be replaced or invalidated even if a different
    // iteration was last saved here, or resume saving has been turned off.
    static func checkpointTargets(in folder: URL, iteration: UInt32) -> [URL] {
        let step = folder.appendingPathComponent("point_cloud/iteration_\(iteration)", isDirectory: true)
        return ["config.json", "cameras.json", "input.ply"].map { folder.appendingPathComponent($0) }
            + ["point_cloud.ply", "optimizer.bin"].map { step.appendingPathComponent($0) }
    }
}

struct BatchQueueItem: Identifiable {
    enum Status: String {
        case pending, running, done, failed, cancelled
    }
    let id = UUID()
    let url: URL
    let name: String
    var outputDir: String
    var captureMode: CaptureMode = .object
    var turntable: Bool = false
    var status: Status = .pending
    var detail: String = "Queued"
    var elapsedSec: Double = 0
}

enum CropPreviewMode: Equatable {
    case none
    case box
    case sphere
}

struct RecentItem: Codable, Identifiable, Equatable {
    var id: String { path }
    let path: String
    let name: String
    let kind: String
    let lastOpened: Date
}

struct ExportOverwritePrompt {
    let existingNames: [String]
    let folderName: String
    let selection: ExportJobSelection
}

struct MaskingSignature: Equatable {
    var videoTrim: CMTimeRange?
    var maskBackend: MaskBackend
    var maskModel: String
    var maskRes: Int
    var maskThreshold: Double
    var maskDilatePx: Int
    var maskErodePx: Int
    var maskCoremlPath: String
    var invertMasks: Bool
    var videoFPS: Double
    var maxFrames: Int
    var photoMaxFrames: Int
    var lensMode: LensMode
    var sfmBlurFilter: Bool
    var turntableMode: Bool

    init(preprocess p: PreprocessOptions, invertMasks: Bool) {
        self.videoTrim = p.videoTrim
        self.maskBackend = p.maskBackend
        self.maskModel = p.maskModel
        self.maskRes = p.maskRes
        self.maskThreshold = p.maskThreshold
        self.maskDilatePx = p.maskDilatePx
        self.maskErodePx = p.maskErodePx
        self.maskCoremlPath = p.maskCoremlPath
        self.invertMasks = invertMasks
        self.videoFPS = p.videoFPS
        self.maxFrames = p.maxFrames
        self.photoMaxFrames = p.photoMaxFrames
        self.lensMode = p.lensMode
        self.sfmBlurFilter = p.sfmBlurFilter
        self.turntableMode = p.turntableMode
    }
}

struct AlignmentSignature: Equatable {
    var videoTrim: CMTimeRange?
    var videoFPS: Double
    var maxFrames: Int
    var lensMode: LensMode
    var photoMaxFrames: Int
    var poseBackend: PoseBackend
    var reuseReconstruction: Bool
    var sfmCameraModel: SfMCameraModel
    var sfmSharedIntrinsics: Bool
    var sfmMultiLensGrouping: Bool
    var sfmRefinePrincipalPoint: Bool
    var sfmPoseRetry: Bool
    var sfmMatcher: SfMMatcher
    var limitVisionPairs: Bool
    var limitSIFTFeatures: Bool
    var sfmBlurFilter: Bool
    var neuralModel: String
    var neuralMaxPoints: Int
    var neuralConfPercentile: Double
    var monoDepthMode: MonoDepthMode
    var depthModel: String
    var coremlPath: String
    var turntableMode: Bool
    var autoMaskMode: AutoMaskMode
    var maskBackend: MaskBackend
    var maskModel: String
    var maskRes: Int
    var maskThreshold: Double
    var maskDilatePx: Int
    var maskErodePx: Int
    var maskCoremlPath: String
    var invertMasks: Bool
    var customMasksDir: String
    var refineQuickScanPoses: Bool
    var minRegFrac: Double

    init(preprocess p: PreprocessOptions, invertMasks: Bool, customMasksDir: String = "") {
        self.videoTrim = p.videoTrim
        self.videoFPS = p.videoFPS
        self.maxFrames = p.maxFrames
        self.lensMode = p.lensMode
        self.photoMaxFrames = p.photoMaxFrames
        self.poseBackend = p.poseBackend
        self.reuseReconstruction = p.reuseReconstruction
        self.sfmCameraModel = p.sfmCameraModel
        self.sfmSharedIntrinsics = p.sfmSharedIntrinsics
        self.sfmMultiLensGrouping = p.sfmMultiLensGrouping
        self.sfmRefinePrincipalPoint = p.sfmRefinePrincipalPoint
        self.sfmPoseRetry = p.sfmPoseRetry
        self.sfmMatcher = p.sfmMatcher
        self.limitVisionPairs = p.limitVisionPairs
        self.limitSIFTFeatures = p.limitSIFTFeatures
        self.sfmBlurFilter = p.sfmBlurFilter
        self.neuralModel = p.neuralModel
        self.neuralMaxPoints = p.neuralMaxPoints
        self.neuralConfPercentile = p.neuralConfPercentile
        self.monoDepthMode = p.monoDepthMode
        self.depthModel = p.depthModel
        self.coremlPath = p.coremlPath
        self.turntableMode = p.turntableMode
        self.autoMaskMode = p.turntableMode ? p.autoMaskMode : .off
        self.maskBackend = p.turntableMode ? p.maskBackend : .birefnet
        self.maskModel = p.turntableMode ? p.maskModel : ""
        self.maskRes = p.turntableMode ? p.maskRes : 0
        self.maskThreshold = p.turntableMode ? p.maskThreshold : 0
        self.maskDilatePx = p.turntableMode ? p.maskDilatePx : 0
        self.maskErodePx = p.turntableMode ? p.maskErodePx : 0
        self.maskCoremlPath = p.turntableMode ? p.maskCoremlPath : ""
        self.invertMasks = p.turntableMode ? invertMasks : false
        self.customMasksDir = p.turntableMode ? customMasksDir : ""
        self.refineQuickScanPoses = p.refineQuickScanPoses
        self.minRegFrac = p.minRegFrac
    }
}

struct SavedStudioPreferences: Codable {
    // Capture & preset
    var captureMode: String
    var preset: String
    var iterations: Int
    var resolution: Int
    var usesPresetResolution: Bool?
    var maxSHDegree: Int
    var evalSplit: Bool
    var progressive: Bool
    var whiteBackground: Bool
    var lowVramMB: Int
    var useMipSplatting: Bool
    var useBilaGrid: Bool
    var usePPISP: Bool
    var useAppearance: Bool
    var use2DGS: Bool
    var lambdaNormal: Double
    var lambdaDistort: Double
    var useMCMC: Bool
    var strategyOverride: TrainingStrategies?
    var mcmcCap: Int
    var mcmcGradWeight: Double
    var depthMode: Int
    var lambdaDepth: Double
    var undistort: Bool
    var alphaMasks: Bool
    var invertMasks: Bool
    var optPoses: Bool
    var optPP: Bool
    var emaFinal: Bool
    var colorMatch: Bool
    var exifExposure: Bool
    var transparentBackground: Bool?
    var visualHullCull: Bool
    var poseLR: Double
    var poseFromIter: Int
    var poseReg: Double
    var depthScale: Double
    var lambdaOpacityReg: Double
    var batchSize: Int
    var qualityPreset: Int
    var useSSIM11x11: Bool
    var annealCompactBox: Bool
    var nativePrincipalPoint: Bool
    var evalEvery: Int
    var saveResume: Bool

    // Preprocess
    var videoFPS: Double
    var maxFrames: Int
    var lensMode: String
    var photoMaxFrames: Int
    var poseBackend: String
    var reuseReconstruction: Bool?
    var sfmCameraModel: String
    var sfmSharedIntrinsics: Bool
    var sfmMultiLensGrouping: Bool
    var sfmRefinePrincipalPoint: Bool
    var sfmPoseRetry: Bool
    var sfmMatcher: String
    // Absent in preferences saved before image preparation presets.
    var limitVisionPairs: Bool?
    var limitSIFTFeatures: Bool?
    var sfmBlurFilter: Bool
    var neuralModel: String
    var neuralMaxPoints: Int
    var neuralConfPercentile: Double
    var monoDepthMode: String
    var depthModel: String
    var coremlPath: String
    var autoMaskMode: String
    var maskBackend: String
    var maskPreset: String
    var maskModel: String
    var maskRes: Int
    var maskThreshold: Double
    var maskDilatePx: Int
    var maskErodePx: Int
    var maskCoremlPath: String
    var turntableMode: Bool
    var minRegFrac: Double
    var refineQuickScanPoses: Bool

    // Export format / quality flags (never outputDir or baseName)
    var exportSOG: Bool
    var sogPaletteSize: Int
    var exportSPZ: Bool
    var spzFractionalBits: Int
    var exportSplat: Bool
    var exportPLY: Bool
    var decimateTarget: Int
    var exportUSDZ: Bool
    var exportGLB: Bool
    var exportOBJ: Bool
    var meshResolution: Int
    var meshMaxViews: Int
    var meshTargetFaces: Int
    var meshBakeTexture: Bool
    var meshPhotoProject: Bool
    var meshPhotoViews: Int
    var meshAtlasRes: Int
    var exportMP4: Bool
    var mp4Resolution: Int
    var mp4Seconds: Int

    // Viewport / UI prefs
    var showCameras: Bool
    var compactFP16: Bool
    var fovDegrees: Double
    var maskPreviewMode: String
    var showChartsStrip: Bool
    var showLogDrawer: Bool

    // Batch defaults
    var batchCaptureMode: String
    var batchPreset: String
    var batchTurntable: Bool
    var batchExportSOG: Bool
    var batchExportUSDZ: Bool
    var batchExportMP4: Bool
}

/// Something the user asked for that replaces or closes the current work.
enum DiscardAction {
    case cancelWork
    case changeSettings
    case startOver
    case retrain
    case open([URL])
    case handoffToEdit(targetTab: ReadySidebarTab, autosave: Bool)
}

/// What would be lost if the current work were closed right now.
struct DiscardRisk {
    let title: String
    let message: String
    let confirmLabel: String
    let keepLabel: String
}

struct DiscardPrompt {
    let action: DiscardAction
    let risk: DiscardRisk
}

struct ExportArtifact: Identifiable {
    let id = UUID()
    let format: String
    let url: URL
    let sizeBytes: UInt64
    let elapsedSec: Double
    let summary: String
    let timestamp: Date
}

struct LogEntry: Identifiable {
    enum Level {
        case info
        case success
        case warning
        case error
    }
    let id = UUID()
    let timestamp: Date
    let level: Level
    let message: String
}

struct LocalDatasetItem: Identifiable {
    let id = UUID()
    let name: String
    let url: URL
    let kind: String
    let detail: String
}

enum PhotoDiagnosticStatus: Int {
    case waiting = 0
    case used = 1
    case doubtful = 2
    case leftOut = 3
    case heldOut = 4

    var symbol: String? {
        switch self {
        case .waiting: return nil
        case .used: return "checkmark.circle.fill"
        case .doubtful: return "exclamationmark.triangle.fill"
        case .leftOut: return "xmark.circle.fill"
        case .heldOut: return "eye.slash.circle.fill"
        }
    }

    var color: Color {
        switch self {
        case .waiting: return PlinthDesign.secondaryText
        case .used: return PlinthDesign.success
        case .doubtful: return PlinthDesign.warning
        case .leftOut: return PlinthDesign.coral
        case .heldOut: return PlinthDesign.accentText
        }
    }
}

struct PhotoDiagnosticItem: Identifiable {
    let id: String
    let imagePath: String
    let fileName: String
    let status: PhotoDiagnosticStatus
    let reason: String
    let supportPoints: Int
    let exposureGain: Float
    let cameraIndex: Int

    var statusTitle: String {
        switch status {
        case .waiting: return "Pending"
        case .used: return "Used"
        case .heldOut: return "Held out for testing"
        case .doubtful:
            return reason == "exposure" ? "Used, exposed differently" : "Used, loosely placed"
        case .leftOut:
            switch reason {
            case "no_detail": return "Left out: too little detail"
            case "no_overlap": return "Left out: no overlap"
            default: return "Left out: could not register"
            }
        }
    }

    var advice: String? {
        switch status {
        case .waiting, .used:
            return nil
        case .heldOut:
            return "This photo has a camera pose. Studio measures the splat against it without using it for training."
        case .doubtful:
            if reason == "exposure" {
                return "More than 2× brighter or darker than the median frame. Enable EXIF Exposure Compensation or lock exposure when capturing."
            }
            return "Fewer than 40 shared 3D points hold this camera in place. Add overlapping photos nearby."
        case .leftOut:
            switch reason {
            case "no_detail":
                return "Low sharpness or plain texture (blurry, dark, or bare wall). Hold steady or include textured background."
            case "no_overlap":
                return "Apple Vision found low similarity to neighboring frames. Take smaller steps between shots."
            default:
                return "Did not align consistently with the main reconstruction. Try Turntable Mode or add bridging shots."
            }
        }
    }

    var needsAttention: Bool {
        status == .doubtful || status == .leftOut
    }

    // A rescaled training image may come from images_2 instead of images.
    // Only fall back to a filename when it identifies a single live view.
    static func trainingDiagnostics(_ views: [IGSPhotoDiagnostic], previous: [PhotoDiagnosticItem]) -> [PhotoDiagnosticItem] {
        func item(_ view: IGSPhotoDiagnostic, preview: PhotoDiagnosticItem? = nil) -> PhotoDiagnosticItem {
            let path = preview?.imagePath ?? view.imagePath
            let weakPose = view.status == PhotoDiagnosticStatus.used.rawValue && preview?.reason == "few_points"
            return PhotoDiagnosticItem(
                id: path, imagePath: path, fileName: view.fileName,
                status: weakPose ? .doubtful : (PhotoDiagnosticStatus(rawValue: view.status) ?? .waiting),
                reason: weakPose ? "few_points" : view.reason,
                supportPoints: max(preview?.supportPoints ?? 0, view.supportPoints),
                exposureGain: view.exposureGain, cameraIndex: view.cameraIndex
            )
        }
        if previous.isEmpty { return views.map { item($0) } }
        let paths = Dictionary(grouping: views.indices, by: { views[$0].imagePath })
        let names = Dictionary(grouping: views.indices, by: { views[$0].fileName })
        var matched = Set<Int>()
        var result: [PhotoDiagnosticItem] = []
        for preview in previous {
            let candidates = paths[preview.imagePath] ?? names[preview.fileName]
            if let candidates, candidates.count == 1, let i = candidates.first, matched.insert(i).inserted {
                result.append(item(views[i], preview: preview))
            } else if preview.status == .leftOut {
                result.append(preview)
            }
        }
        for i in views.indices where !matched.contains(i) { result.append(item(views[i])) }
        return result
    }
}

extension Color {
    static let igsAccent = PlinthDesign.purple
    static let igsAccentBlue = PlinthDesign.accentText
    static let igsSurface = PlinthDesign.background
    static let igsCard = PlinthDesign.card
    static let igsCardBorder = PlinthDesign.cardBorder
}

func formatBytes(_ bytes: UInt64) -> String {
    let formatter = ByteCountFormatter()
    formatter.allowedUnits = [.useKB, .useMB, .useGB]
    formatter.countStyle = .file
    return formatter.string(fromByteCount: Int64(bytes))
}

func psnrQualityLabel(_ psnr: Double) -> String {
    if psnr >= 30.0 { return "Excellent" }
    if psnr >= 26.0 { return "Good" }
    if psnr >= 22.0 { return "Fair" }
    return "Low"
}

func formatPSNRWithQuality(_ psnr: Double, decimals: Int = 1) -> String {
    String(format: "%.\(decimals)f dB · %@", psnr, psnrQualityLabel(psnr))
}

func formatCount(_ n: Int) -> String {
    if n >= 1_000_000 { return String(format: "%.2fM", Double(n) / 1_000_000.0) }
    if n >= 1_000 { return String(format: "%.1fk", Double(n) / 1_000.0) }
    return "\(n)"
}
