import AppKit
import Combine
import Foundation
import Metal
import SwiftUI
import UniformTypeIdentifiers
import UserNotifications

// All IGSStudioEngine methods synchronize through std::recursive_mutex.
extension IGSStudioEngine: @unchecked Sendable {}
extension IGSTrainConfig: @unchecked Sendable {}
extension IGSTrainingSnapshot: @unchecked Sendable {}
extension IGSEvalResult: @unchecked Sendable {}
extension IGSSceneBounds: @unchecked Sendable {}
extension IGSMeshExportConfig: @unchecked Sendable {}
extension IGSExportResult: @unchecked Sendable {}

private extension IGSTrainConfig {
    func applyStrategies(_ strategies: TrainingStrategies) {
        shuffleViews = strategies.shuffleViews
        optimizerPruneFraction = strategies.optimizerPruning ? 0.02 : 0
        multiviewError = strategies.multiviewError
    }
}

private final class SessionEpochBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: UInt64 = 0

    func set(_ newValue: UInt64) -> UInt64 {
        lock.lock()
        value = newValue
        let v = value
        lock.unlock()
        return v
    }

    func get() -> UInt64 {
        lock.lock()
        let v = value
        lock.unlock()
        return v
    }
}

@MainActor
final class StudioViewModel: ObservableObject {
    let engine: IGSStudioEngine
    let workerQueue = DispatchQueue(label: "com.instantgs.studio.worker", qos: .userInitiated)
    let batchQueue = DispatchQueue(label: "com.instantgs.studio.batch", qos: .utility)

    // Navigation & layout
    @Published var stage: PipelineStage = .ingest
    @Published var readyTab: ReadySidebarTab = .summary
    @Published var showSceneInspector = true
    @Published var showLiveExportSheet: Bool = false
    @Published var showLogDrawer: Bool = false
    @Published var showChartsStrip: Bool = false
    @Published var statusMessage: String = "Ready"
    @Published var lastError: String?
    @Published var toastMessage: String?
    @Published var toastIsError: Bool = false
    private var toastTask: Task<Void, Never>?
    @Published var isEditingTextField: Bool = false
    private var notificationObservers: [NSObjectProtocol] = []
    private var prefsCancellable: AnyCancellable?
    private var isLoadingPreferences: Bool = false
    @Published var recentItems: [RecentItem] = []

    // Input & preprocessing
    @Published var selectedURL: URL?
    @Published var probe: IGSProbeResult?
    private var originalInputURL: URL?
    private var originalProbe: IGSProbeResult?
    private var preparedDatasetURL: URL?
    private var preparedAlignmentSignature: AlignmentSignature?
    @Published var selectedPhotoIndex: Int? = nil
    @Published var maskPreviewMode: MaskPreviewMode = .cutout
    @Published var trainPhotoPaths: [String] = []
    @Published var localSamples: [LocalDatasetItem] = []
    @Published var preprocess = PreprocessOptions() {
        didSet {
            if oldValue.maskBackend != preprocess.maskBackend {
                clearStaleGeneratedMasksIfNeeded()
            }
            // Change Settings retains the previous run's paths. Fast must not
            // train against old DA3 output, even when preparation returns no depth.
            if oldValue.monoDepthMode != .off, preprocess.monoDepthMode == .off,
               !preprocessedDepthsDir.isEmpty,
               URL(fileURLWithPath: preprocessedDepthsDir).lastPathComponent == "_da3_depths" {
                if params.depthsDir == preprocessedDepthsDir {
                    params.depthsDir = ""
                    params.useDepthSupervision = false
                    // The prepared run no longer has all its training inputs if
                    // the user switches back before starting another run.
                    preparedAlignmentSignature = nil
                }
                preprocessedDepthsDir = ""
            }
        }
    }
    @Published var isPreprocessing: Bool = false {
        didSet { updateWorkSleepAssertion() }
    }
    @Published var preprocessingProgress: Double? = nil
    @Published var isMaskingPreview: Bool = false
    @Published var preprocessedDepthsDir: String = ""
    @Published var preprocessedMasksDir: String = ""
    private var generatedMasksSignature: MaskingSignature?
    @Published var masksRevision: UInt64 = 0
    @Published var lastMaskBackendLabel: String = ""
    @Published var installedModels: [CoreMLModelKind: URL] = [:]
    @Published var installedModelSizes: [CoreMLModelKind: UInt64] = [:]
    @Published var modelDownloads: [CoreMLModelKind: ModelDownloadState] = [:]
    @Published var showModelsSheet: Bool = false
    @Published var modelsSheetHighlight: CoreMLModelKind? = nil
    @Published var modelsSheetBanner: String? = nil
    @Published var localTools: [String: Bool] = [:]
    private var modelDownloadTasks: [CoreMLModelKind: NativeCoreMLRunner.ModelDownloadHandle] = [:]
    private var modelDownloadEpochs: [CoreMLModelKind: UInt64] = [:]
    private var modelRefreshEpoch: UInt64 = 0

    var hasBiRefNetCoreML: Bool { installedModels[.biRefNet] != nil }
    var hasDA3CoreML: Bool { installedModels[.da3Depth] != nil }
    var hasVGGTMuCoreML: Bool { installedModels[.vggtmu] != nil }
    var isDownloadingBiRefNet: Bool { downloadState(for: .biRefNet).isDownloading }
    var biRefNetDownloadProgress: Double { downloadState(for: .biRefNet).progress }
    var biRefNetDownloadStatus: String { downloadState(for: .biRefNet).status }

    var hasNeuralPoseVenv: Bool {
        let fm = FileManager.default
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        let appParent = Bundle.main.bundleURL.deletingLastPathComponent()
        let cands = [
            NativeCoreMLRunner.defaultNeuralPoseVenvURL.appendingPathComponent("bin/python").path,
            cwd.appendingPathComponent("build/venv/bin/python").path,
            appParent.appendingPathComponent("venv/bin/python").path,
        ]
        return cands.contains(where: { fm.isExecutableFile(atPath: $0) })
    }

    func downloadState(for kind: CoreMLModelKind) -> ModelDownloadState {
        modelDownloads[kind] ?? ModelDownloadState()
    }

    func isDownloading(_ kind: CoreMLModelKind) -> Bool {
        downloadState(for: kind).isDownloading
    }
    private var preprocessTask: Process?
    private var preprocessCancelled: Bool = false
    private var nativeCancelToken: NativePipelineCancelToken?
    private var inputEpoch: UInt64 = 0

    // Batch queue (Wave 23)
    @Published var showBatchQueue: Bool = false
    @Published var batchItems: [BatchQueueItem] = []
    @Published var isRunningBatch: Bool = false
    @Published var batchCaptureMode: CaptureMode = .object
    @Published var batchPreset: TrainingPreset = .standard
    @Published var batchTurntable: Bool = false
    @Published var batchExportSOG: Bool = true
    @Published var batchExportUSDZ: Bool = true
    @Published var batchExportMP4: Bool = true
    private var batchCancelToken: NativePipelineCancelToken?
    private var batchSleepActivity: NSObjectProtocol?
    private var workSleepActivity: NSObjectProtocol?

    var batchProgressSummary: String {
        let total = batchItems.count
        guard total > 0 else { return "Batch running" }
        let completed = batchItems.filter { $0.status == .done || $0.status == .failed || $0.status == .cancelled }.count
        let runningIdx = batchItems.firstIndex(where: { $0.status == .running })
        let current = runningIdx.map { $0 + 1 } ?? min(completed + 1, total)
        return "Batch: \(current)/\(total) running"
    }

    // Training config & telemetry
    @Published var captureMode: CaptureMode = .object
    @Published var params = TrainingParams()

    var objectMasksEnabled: Bool {
        params.alphaMasks || params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines) != "none"
    }

    var trainsTransparentBackground: Bool {
        captureMode == .object && objectMasksEnabled && params.transparentBackground
    }

    var activeModeSummary: String {
        let modeLabel: String
        switch captureMode {
        case .object:
            if preprocess.turntableMode {
                modeLabel = "Object (Turntable)"
            } else if trainsTransparentBackground {
                modeLabel = "Object (Transparent)"
            } else {
                modeLabel = objectMasksEnabled ? "Object (Masked)" : "Object"
            }
        case .environment:
            modeLabel = "Environment"
        }
        let iterLabel = params.iterations % 1000 == 0
            ? "\(params.iterations / 1000)K"
            : "\(params.iterations)"
        return "\(modeLabel) · \(params.preset.title) \(iterLabel)"
    }

    func applyCaptureMode(_ mode: CaptureMode) {
        captureMode = mode
        switch mode {
        case .object:
            preprocess.autoMaskMode = .on
            params.visualHullCull = true
            if params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines) == "none" {
                params.masksDir = preprocessedMasksDir
            }
        case .environment:
            preprocess.autoMaskMode = .off
            preprocess.turntableMode = false
            params.visualHullCull = false
            params.alphaMasks = false
            params.masksDir = "none"
        }
    }
    @Published var snapshot = IGSTrainingSnapshot()
    @Published var evalResult: IGSEvalResult?
    @Published var metricsHistory: [MetricSample] = []
    @Published var evalCurveHistory: [EvalCurveSample] = []
    private var lastRecordedEvalIter: UInt32 = 0
    @Published var isLoadingScene: Bool = false {
        didSet { if !isLoadingScene { sceneLoadProgress = nil } }
    }
    @Published var sceneLoadProgress: Double?
    @Published var isRunningTraining: Bool = false {
        didSet { updateWorkSleepAssertion() }
    }
    @Published var isEvaluating: Bool = false
    @Published var hasFinishedTraining: Bool = false
    private var sampleCounter: Int = 0
    private var lastChartSampleTime: TimeInterval = 0
    private var trainingEpoch: UInt64 = 0
    private var trainingSessionEpoch: UInt64 = 0
    private var trainingBatchInFlight: Bool = false
    private let sessionEpochBox = SessionEpochBox()
    private var trainingCancelToken: NativePipelineCancelToken?

    @discardableResult
    private func bumpSessionEpoch() -> UInt64 {
        if isEvaluating { isEvaluating = false }
        trainingSessionEpoch &+= 1
        return sessionEpochBox.set(trainingSessionEpoch)
    }

    nonisolated private func currentLatestSessionEpoch() -> UInt64 {
        sessionEpochBox.get()
    }

    // Viewport state
    @Published var renderMode: Int = 0      // 0 = RGB, 1 = Depth
    @Published var splatScale: Float = 1.0
    @Published var splitGT: Bool = false
    @Published var splitPosition: Double = 0.5
    @Published var turntable: Bool = false
    @Published var showCameras: Bool = true
    @Published var compactFP16: Bool = true
    @Published var fovDegrees: Double = 55.0
    @Published var frameMs: Double = 0.0
    @Published var viewportRevision: UInt64 = 0
    @Published var isSparsePreviewOnly: Bool = false
    @Published var sfmStage: String = ""
    @Published var sfmProgress: Double? = nil
    @Published var liveSfmCameras: Int = 0
    @Published var liveSfmPoints: Int = 0
    @Published var photoDiagnostics: [PhotoDiagnosticItem] = []
    private var previewDiagnostics: [PhotoDiagnosticItem] = []
    @Published var showNeedsAttentionOnly: Bool = false

    // Edit state
    @Published var bounds = IGSSceneBounds()
    @Published var cropMinX: Float = -1
    @Published var cropMinY: Float = -1
    @Published var cropMinZ: Float = -1
    @Published var cropMaxX: Float = 1
    @Published var cropMaxY: Float = 1
    @Published var cropMaxZ: Float = 1
    @Published var keepInsideBox: Bool = true
    @Published var sphereRadius: Float = 1.0
    @Published var keepInsideSphere: Bool = true
    @Published var activeCropPreview: CropPreviewMode = .none
    @Published var decimateEditTarget: Int = 100_000
    @Published var isProcessingEdit: Bool = false

    var isCropOverlayVisible: Bool {
        activeCropPreview != .none && snapshot.isEditing && readyTab == .edit
    }

    // Export state
    @Published var exportSelection = ExportJobSelection()
    @Published var exportOverwritePrompt: ExportOverwritePrompt?
    @Published var isExporting: Bool = false {
        didSet { updateWorkSleepAssertion() }
    }
    @Published var exportStatusText: String = ""
    @Published var artifacts: [ExportArtifact] = []
    @Published var exportHadFailures: Bool = false
    private var exportCancelToken: NativePipelineCancelToken?

    // Unsaved work
    nonisolated static let maxAutosavesToKeep = 3
    @Published var discardPrompt: DiscardPrompt?
    @Published var hasUnsavedSplat: Bool = false
    @Published var isAutosaving: Bool = false
    @Published private(set) var saveStatus: String?
    var isWritingProject: Bool { saveStatus != nil }
    @Published private(set) var cameraSource: URL?
    @Published private(set) var openedProject: StudioProject?
    private var currentTraining: StudioProject.Training?
    @Published var autosavedURL: URL?
    var quitConfirmed: Bool = false
    var hasModalSheet: Bool { showLiveExportSheet || showBatchQueue || showModelsSheet }
    private var splatRevision: UInt64 = 0
    private var trainingOutputDir: String = ""
    private var autosaveWaiters: [() -> Void] = []
    private var pendingDiscardAction: DiscardAction?

    // Logs
    @Published var logs: [LogEntry] = []

    // Quick Look
    let quickLook = QuickLookController()

    init() {
        do {
            let eng = try IGSStudioEngine(metallibPath: nil)
            self.engine = eng
            self.compactFP16 = eng.compactFP16
            let rawTools = IGSStudioEngine.detectLocalTools()
            var tools: [String: Bool] = [:]
            for (k, v) in rawTools { tools[k] = v.boolValue }
            self.localTools = tools
            self.refreshModelAvailability()
            self.loadRecents()
            self.loadPreferences()
            self.setupObservers()
            self.log(.info, "Initialized Metal 4.1 engine on \(eng.deviceName)")
            self.discoverLocalDatasets()
        } catch {
            fatalError("Failed to initialize Metal 4.1 studio engine: \(error.localizedDescription)")
        }
    }

    deinit {
        for tok in notificationObservers {
            NotificationCenter.default.removeObserver(tok)
        }
        if let a = batchSleepActivity { ProcessInfo.processInfo.endActivity(a) }
        if let a = workSleepActivity { ProcessInfo.processInfo.endActivity(a) }
    }

    private func setupObservers() {
        let nc = NotificationCenter.default
        notificationObservers.append(
            nc.addObserver(forName: NSText.didBeginEditingNotification, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor [weak self] in self?.isEditingTextField = true }
            }
        )
        notificationObservers.append(
            nc.addObserver(forName: NSText.didEndEditingNotification, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor [weak self] in self?.isEditingTextField = false }
            }
        )
        notificationObservers.append(
            nc.addObserver(forName: NSWindow.didResignKeyNotification, object: nil, queue: .main) { [weak self] _ in
                Task { @MainActor [weak self] in self?.isEditingTextField = false }
            }
        )
        prefsCancellable = objectWillChange
            .debounce(for: .milliseconds(300), scheduler: DispatchQueue.main)
            .sink { [weak self] _ in
                guard let self, !self.isLoadingPreferences else { return }
                self.savePreferences()
            }
    }

    func showToast(_ message: String, isError: Bool = false, duration: Double = 3.0) {
        toastTask?.cancel()
        withAnimation(.easeInOut(duration: 0.18)) {
            toastMessage = message
            toastIsError = isError
        }
        toastTask = Task { @MainActor [weak self] in
            let ns = UInt64(max(0.5, duration) * 1_000_000_000)
            try? await Task.sleep(nanoseconds: ns)
            guard !Task.isCancelled, let self else { return }
            withAnimation(.easeInOut(duration: 0.22)) {
                self.toastMessage = nil
            }
        }
    }

    private func updateWorkSleepAssertion() {
        let busy = isRunningTraining || isPreprocessing || isExporting
        if busy && workSleepActivity == nil {
            workSleepActivity = ProcessInfo.processInfo.beginActivity(
                options: [.idleSystemSleepDisabled, .automaticTerminationDisabled],
                reason: "Plinth Splat is processing a capture"
            )
        } else if !busy, let act = workSleepActivity {
            ProcessInfo.processInfo.endActivity(act)
            workSleepActivity = nil
        }
    }

    nonisolated static func safeBaseName(for url: URL) -> String {
        var isDir: ObjCBool = false
        if FileManager.default.fileExists(atPath: url.path, isDirectory: &isDir), isDir.boolValue {
            return url.lastPathComponent
        }
        let ext = url.pathExtension
        if !ext.isEmpty && ext.unicodeScalars.contains(where: { CharacterSet.letters.contains($0) }) {
            return url.deletingPathExtension().lastPathComponent
        }
        return url.lastPathComponent
    }

    private func currentMaskingSignature() -> MaskingSignature {
        MaskingSignature(preprocess: preprocess, invertMasks: params.invertMasks)
    }

    private func clearGeneratedMasks() {
        let currentMasks = params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
        if !preprocessedMasksDir.isEmpty && currentMasks == preprocessedMasksDir {
            params.masksDir = ""
        }
        preprocessedMasksDir = ""
        generatedMasksSignature = nil
        lastMaskBackendLabel = ""
        masksRevision &+= 1
    }

    private func clearStaleGeneratedMasksIfNeeded() {
        guard !preprocessedMasksDir.isEmpty,
              let sig = generatedMasksSignature,
              sig != currentMaskingSignature() else {
            return
        }
        clearGeneratedMasks()
    }

    private func effectiveCustomMasksDirForAlignment() -> String {
        guard preprocess.turntableMode else { return "" }
        let trimmed = params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
        if !preprocessedMasksDir.isEmpty && trimmed == preprocessedMasksDir {
            return ""
        }
        return trimmed
    }

    private func currentAlignmentSignature() -> AlignmentSignature {
        AlignmentSignature(
            preprocess: preprocess,
            invertMasks: params.invertMasks,
            customMasksDir: effectiveCustomMasksDirForAlignment()
        )
    }

    var hasReusableAlignment: Bool {
        if originalProbe?.isUnposedImages == true && !preprocess.reuseReconstruction { return false }
        guard let dir = preparedDatasetURL,
              let sig = preparedAlignmentSignature,
              sig == currentAlignmentSignature(),
              FileManager.default.fileExists(atPath: dir.path) else {
            return false
        }
        return true
    }

    // MARK: - Recents & Remembered Settings

    private static let recentsKey = "plinth.recentItems"
    private static let prefsKey = "plinth.studioPreferences.v1"

    private func loadRecents() {
        guard let data = UserDefaults.standard.data(forKey: Self.recentsKey),
              let decoded = try? JSONDecoder().decode([RecentItem].self, from: data) else {
            recentItems = []
            return
        }
        let fm = FileManager.default
        let filtered = decoded.filter { fm.fileExists(atPath: $0.path) }
        recentItems = filtered
        if filtered.count != decoded.count {
            persistRecents()
        }
    }

    private func persistRecents() {
        if let data = try? JSONEncoder().encode(recentItems) {
            UserDefaults.standard.set(data, forKey: Self.recentsKey)
        }
    }

    private func recordRecent(url: URL, kind: String) {
        let std = url.standardizedFileURL.resolvingSymlinksInPath()
        let tmp = FileManager.default.temporaryDirectory.standardizedFileURL.resolvingSymlinksInPath().path
        if std.path.hasPrefix(tmp) { return }
        let name = url.lastPathComponent
        var list = recentItems.filter { $0.path != url.path }
        list.insert(RecentItem(path: url.path, name: name, kind: kind, lastOpened: Date()), at: 0)
        if list.count > 12 {
            list.removeLast(list.count - 12)
        }
        recentItems = list
        persistRecents()
        NSDocumentController.shared.noteNewRecentDocumentURL(url)
    }

    func clearRecents() {
        recentItems = []
        UserDefaults.standard.removeObject(forKey: Self.recentsKey)
        NSDocumentController.shared.clearRecentDocuments(nil)
    }

    private func loadPreferences() {
        guard let data = UserDefaults.standard.data(forKey: Self.prefsKey),
              let p = try? JSONDecoder().decode(SavedStudioPreferences.self, from: data) else {
            return
        }
        isLoadingPreferences = true
        defer { isLoadingPreferences = false }

        if let m = CaptureMode(rawValue: p.captureMode) { captureMode = m }
        if let pr = TrainingPreset(rawValue: p.preset) { params.preset = pr }
        params.iterations = max(500, min(30_000, p.iterations))
        // Only migrate the old Quick 3K default. A later manual choice of
        // Half must survive a relaunch, as must custom schedules and sizes.
        let legacyQuick = params.preset == .quick && p.iterations == 3_000 &&
            p.qualityPreset == 0 && p.resolution == 2 && !p.useMCMC
        params.resolution = (p.usesPresetResolution ?? legacyQuick) ? params.preset.defaultResolution : p.resolution
        params.maxSHDegree = max(0, min(4, p.maxSHDegree))
        params.evalSplit = p.evalSplit
        params.progressive = p.progressive
        params.whiteBackground = p.whiteBackground
        params.lowVramMB = max(0, p.lowVramMB)
        params.useMipSplatting = p.useMipSplatting
        params.useBilaGrid = p.useBilaGrid
        params.usePPISP = p.usePPISP
        params.useAppearance = p.useAppearance
        params.use2DGS = p.use2DGS
        params.lambdaNormal = p.lambdaNormal
        params.lambdaDistort = p.lambdaDistort
        params.useMCMC = p.useMCMC
        params.strategyOverride = p.strategyOverride
        params.mcmcCap = max(1000, p.mcmcCap)
        params.mcmcGradWeight = p.mcmcGradWeight
        params.depthMode = p.depthMode
        params.lambdaDepth = p.lambdaDepth
        params.undistort = p.undistort
        params.alphaMasks = p.alphaMasks
        params.invertMasks = p.invertMasks
        params.optPoses = p.optPoses
        params.optPP = p.optPP
        params.emaFinal = p.emaFinal
        params.colorMatch = p.colorMatch
        params.exifExposure = p.exifExposure
        params.transparentBackground = p.transparentBackground ?? true
        params.visualHullCull = p.visualHullCull
        params.poseLR = p.poseLR
        params.poseFromIter = p.poseFromIter
        params.poseReg = p.poseReg
        params.depthScale = p.depthScale
        params.lambdaOpacityReg = p.lambdaOpacityReg
        params.batchSize = p.batchSize
        params.qualityPreset = p.qualityPreset
        params.useSSIM11x11 = p.useSSIM11x11
        params.annealCompactBox = p.annealCompactBox
        params.nativePrincipalPoint = p.nativePrincipalPoint
        params.evalEvery = p.evalEvery
        params.saveResume = p.saveResume

        preprocess.videoFPS = p.videoFPS
        preprocess.maxFrames = p.maxFrames
        if let lm = LensMode(rawValue: p.lensMode) { preprocess.lensMode = lm }
        preprocess.photoMaxFrames = p.photoMaxFrames
        if let pb = PoseBackend(rawValue: p.poseBackend) { preprocess.poseBackend = pb }
        preprocess.reuseReconstruction = p.reuseReconstruction ?? true
        if let cm = SfMCameraModel(rawValue: p.sfmCameraModel) { preprocess.sfmCameraModel = cm }
        preprocess.sfmSharedIntrinsics = p.sfmSharedIntrinsics
        preprocess.sfmMultiLensGrouping = p.sfmMultiLensGrouping
        preprocess.sfmRefinePrincipalPoint = p.sfmRefinePrincipalPoint
        preprocess.sfmPoseRetry = p.sfmPoseRetry
        if let sm = SfMMatcher(rawValue: p.sfmMatcher) { preprocess.sfmMatcher = sm }
        if let limit = p.limitVisionPairs { preprocess.limitVisionPairs = limit }
        if let limit = p.limitSIFTFeatures { preprocess.limitSIFTFeatures = limit }
        preprocess.sfmBlurFilter = p.sfmBlurFilter
        preprocess.neuralModel = p.neuralModel
        preprocess.neuralMaxPoints = p.neuralMaxPoints
        preprocess.neuralConfPercentile = p.neuralConfPercentile
        if let dm = MonoDepthMode(rawValue: p.monoDepthMode) { preprocess.monoDepthMode = dm }
        preprocess.depthModel = p.depthModel
        preprocess.coremlPath = p.coremlPath
        if let am = AutoMaskMode(rawValue: p.autoMaskMode) { preprocess.autoMaskMode = am }
        if let mb = MaskBackend(rawValue: p.maskBackend) { preprocess.maskBackend = mb }
        if let mp = BiRefNetPreset(rawValue: p.maskPreset) { preprocess.maskPreset = mp }
        preprocess.maskModel = p.maskModel
        preprocess.maskRes = p.maskRes
        preprocess.maskThreshold = p.maskThreshold
        preprocess.maskDilatePx = p.maskDilatePx
        preprocess.maskErodePx = p.maskErodePx
        preprocess.maskCoremlPath = p.maskCoremlPath
        preprocess.turntableMode = p.turntableMode
        preprocess.minRegFrac = p.minRegFrac
        preprocess.refineQuickScanPoses = p.refineQuickScanPoses

        exportSelection.exportSOG = p.exportSOG
        exportSelection.sogPaletteSize = p.sogPaletteSize
        exportSelection.exportSPZ = p.exportSPZ
        exportSelection.spzFractionalBits = p.spzFractionalBits
        exportSelection.exportSplat = p.exportSplat
        exportSelection.exportPLY = p.exportPLY
        exportSelection.decimateTarget = p.decimateTarget
        exportSelection.exportUSDZ = p.exportUSDZ
        exportSelection.exportGLB = p.exportGLB
        exportSelection.exportOBJ = p.exportOBJ
        exportSelection.meshResolution = p.meshResolution
        exportSelection.meshMaxViews = p.meshMaxViews
        exportSelection.meshTargetFaces = p.meshTargetFaces
        exportSelection.meshBakeTexture = p.meshBakeTexture
        exportSelection.meshPhotoProject = p.meshPhotoProject
        exportSelection.meshPhotoViews = p.meshPhotoViews
        exportSelection.meshAtlasRes = p.meshAtlasRes
        exportSelection.exportMP4 = p.exportMP4
        exportSelection.mp4Resolution = p.mp4Resolution
        exportSelection.mp4Seconds = p.mp4Seconds

        showCameras = p.showCameras
        compactFP16 = p.compactFP16
        engine.setCompactFP16(p.compactFP16)
        fovDegrees = max(25, min(95, p.fovDegrees))
        engine.setCameraFovY(Float(fovDegrees))
        if let mm = MaskPreviewMode(rawValue: p.maskPreviewMode) { maskPreviewMode = mm }
        showChartsStrip = p.showChartsStrip
        showLogDrawer = p.showLogDrawer

        if let bm = CaptureMode(rawValue: p.batchCaptureMode) { batchCaptureMode = bm }
        if let bp = TrainingPreset(rawValue: p.batchPreset) { batchPreset = bp }
        batchTurntable = p.batchTurntable
        batchExportSOG = p.batchExportSOG
        batchExportUSDZ = p.batchExportUSDZ
        batchExportMP4 = p.batchExportMP4
    }

    private func savePreferences() {
        let p = SavedStudioPreferences(
            captureMode: captureMode.rawValue,
            preset: params.preset.rawValue,
            iterations: params.iterations,
            resolution: params.resolution,
            usesPresetResolution: params.resolution == params.preset.defaultResolution,
            maxSHDegree: params.maxSHDegree,
            evalSplit: params.evalSplit,
            progressive: params.progressive,
            whiteBackground: params.whiteBackground,
            lowVramMB: params.lowVramMB,
            useMipSplatting: params.useMipSplatting,
            useBilaGrid: params.useBilaGrid,
            usePPISP: params.usePPISP,
            useAppearance: params.useAppearance,
            use2DGS: params.use2DGS,
            lambdaNormal: params.lambdaNormal,
            lambdaDistort: params.lambdaDistort,
            useMCMC: params.useMCMC,
            strategyOverride: params.strategyOverride,
            mcmcCap: params.mcmcCap,
            mcmcGradWeight: params.mcmcGradWeight,
            depthMode: params.depthMode,
            lambdaDepth: params.lambdaDepth,
            undistort: params.undistort,
            alphaMasks: params.alphaMasks,
            invertMasks: params.invertMasks,
            optPoses: params.optPoses,
            optPP: params.optPP,
            emaFinal: params.emaFinal,
            colorMatch: params.colorMatch,
            exifExposure: params.exifExposure,
            transparentBackground: params.transparentBackground,
            visualHullCull: params.visualHullCull,
            poseLR: params.poseLR,
            poseFromIter: params.poseFromIter,
            poseReg: params.poseReg,
            depthScale: params.depthScale,
            lambdaOpacityReg: params.lambdaOpacityReg,
            batchSize: params.batchSize,
            qualityPreset: params.qualityPreset,
            useSSIM11x11: params.useSSIM11x11,
            annealCompactBox: params.annealCompactBox,
            nativePrincipalPoint: params.nativePrincipalPoint,
            evalEvery: params.evalEvery,
            saveResume: params.saveResume,
            videoFPS: preprocess.videoFPS,
            maxFrames: preprocess.maxFrames,
            lensMode: preprocess.lensMode.rawValue,
            photoMaxFrames: preprocess.photoMaxFrames,
            poseBackend: preprocess.poseBackend.rawValue,
            reuseReconstruction: preprocess.reuseReconstruction,
            sfmCameraModel: preprocess.sfmCameraModel.rawValue,
            sfmSharedIntrinsics: preprocess.sfmSharedIntrinsics,
            sfmMultiLensGrouping: preprocess.sfmMultiLensGrouping,
            sfmRefinePrincipalPoint: preprocess.sfmRefinePrincipalPoint,
            sfmPoseRetry: preprocess.sfmPoseRetry,
            sfmMatcher: preprocess.sfmMatcher.rawValue,
            limitVisionPairs: preprocess.limitVisionPairs,
            limitSIFTFeatures: preprocess.limitSIFTFeatures,
            sfmBlurFilter: preprocess.sfmBlurFilter,
            neuralModel: preprocess.neuralModel,
            neuralMaxPoints: preprocess.neuralMaxPoints,
            neuralConfPercentile: preprocess.neuralConfPercentile,
            monoDepthMode: preprocess.monoDepthMode.rawValue,
            depthModel: preprocess.depthModel,
            coremlPath: preprocess.coremlPath,
            autoMaskMode: preprocess.autoMaskMode.rawValue,
            maskBackend: preprocess.maskBackend.rawValue,
            maskPreset: preprocess.maskPreset.rawValue,
            maskModel: preprocess.maskModel,
            maskRes: preprocess.maskRes,
            maskThreshold: preprocess.maskThreshold,
            maskDilatePx: preprocess.maskDilatePx,
            maskErodePx: preprocess.maskErodePx,
            maskCoremlPath: preprocess.maskCoremlPath,
            turntableMode: preprocess.turntableMode,
            minRegFrac: preprocess.minRegFrac,
            refineQuickScanPoses: preprocess.refineQuickScanPoses,
            exportSOG: exportSelection.exportSOG,
            sogPaletteSize: exportSelection.sogPaletteSize,
            exportSPZ: exportSelection.exportSPZ,
            spzFractionalBits: exportSelection.spzFractionalBits,
            exportSplat: exportSelection.exportSplat,
            exportPLY: exportSelection.exportPLY,
            decimateTarget: exportSelection.decimateTarget,
            exportUSDZ: exportSelection.exportUSDZ,
            exportGLB: exportSelection.exportGLB,
            exportOBJ: exportSelection.exportOBJ,
            meshResolution: exportSelection.meshResolution,
            meshMaxViews: exportSelection.meshMaxViews,
            meshTargetFaces: exportSelection.meshTargetFaces,
            meshBakeTexture: exportSelection.meshBakeTexture,
            meshPhotoProject: exportSelection.meshPhotoProject,
            meshPhotoViews: exportSelection.meshPhotoViews,
            meshAtlasRes: exportSelection.meshAtlasRes,
            exportMP4: exportSelection.exportMP4,
            mp4Resolution: exportSelection.mp4Resolution,
            mp4Seconds: exportSelection.mp4Seconds,
            showCameras: showCameras,
            compactFP16: compactFP16,
            fovDegrees: fovDegrees,
            maskPreviewMode: maskPreviewMode.rawValue,
            showChartsStrip: showChartsStrip,
            showLogDrawer: showLogDrawer,
            batchCaptureMode: batchCaptureMode.rawValue,
            batchPreset: batchPreset.rawValue,
            batchTurntable: batchTurntable,
            batchExportSOG: batchExportSOG,
            batchExportUSDZ: batchExportUSDZ,
            batchExportMP4: batchExportMP4
        )
        if let data = try? JSONEncoder().encode(p) {
            UserDefaults.standard.set(data, forKey: Self.prefsKey)
        }
    }

    func resetPreferencesToDefaults() {
        let keepOutput = params.outputDir
        let keepExportOutput = exportSelection.outputDir
        let keepBase = exportSelection.baseName
        let keepDepths = params.depthsDir
        let keepMasks = params.masksDir
        isLoadingPreferences = true
        captureMode = .object
        params = TrainingParams()
        params.outputDir = keepOutput
        params.depthsDir = keepDepths
        params.masksDir = keepMasks
        preprocess = PreprocessOptions()
        exportSelection = ExportJobSelection()
        exportSelection.outputDir = keepExportOutput
        exportSelection.baseName = keepBase
        showCameras = true
        fovDegrees = 55.0
        engine.setCameraFovY(55.0)
        compactFP16 = true
        engine.setCompactFP16(true)
        maskPreviewMode = .cutout
        batchCaptureMode = .object
        batchPreset = .standard
        batchTurntable = false
        batchExportSOG = true
        batchExportUSDZ = true
        batchExportMP4 = true
        isLoadingPreferences = false
        UserDefaults.standard.removeObject(forKey: Self.prefsKey)
        showToast("Settings reset to defaults")
        log(.info, "Reset studio settings to defaults")
    }

    var hasScene: Bool { engine.hasScene }

    var displayPhotoPaths: [String] {
        !trainPhotoPaths.isEmpty ? trainPhotoPaths : (probe?.previewImagePaths ?? [])
    }

    var isWorkingPhase: Bool {
        isLoadingScene || isPreprocessing || (snapshot.isLiveTraining && !snapshot.isFinished)
    }

    var isReadyPhase: Bool {
        hasScene && !isLoadingScene && (hasFinishedTraining || snapshot.isFinished || snapshot.isEditing)
    }

    var canHideSceneInspector: Bool { isReadyPhase && !isWorkingPhase }

    var selectedCameraIndexForOverlay: Int {
        guard let idx = selectedPhotoIndex else { return -1 }
        if !photoDiagnostics.isEmpty {
            return photoDiagnostics.indices.contains(idx) ? photoDiagnostics[idx].cameraIndex : -1
        }
        return idx
    }

    var canComparePhoto: Bool {
        snapshot.splitGTAvailable && (selectedPhotoIndex == nil || selectedCameraIndexForOverlay >= 0)
    }

    func photoPath(at index: Int) -> String? {
        if !photoDiagnostics.isEmpty {
            return photoDiagnostics.indices.contains(index) ? photoDiagnostics[index].imagePath : nil
        }
        let paths = displayPhotoPaths
        return paths.indices.contains(index) ? paths[index] : nil
    }

    func selectPhoto(_ index: Int?) {
        selectedPhotoIndex = index
        guard index != nil, hasScene, !isLoadingScene else {
            bumpViewport()
            return
        }
        let camIdx = selectedCameraIndexForOverlay
        if camIdx >= 0 && camIdx < Int(snapshot.cameraCount) {
            engine.jump(toCameraIndex: camIdx)
            snapshot = engine.currentSnapshot()
        }
        bumpViewport()
    }

    func pickCameraAt(px: Float, py: Float, width: UInt32, height: UInt32, radius: Float) {
        guard hasScene, !isLoadingScene, snapshot.cameraCount > 0 else { return }
        let camIdx = engine.pickCamera(atScreenX: px, y: py, width: width, height: height, radiusPx: radius)
        guard camIdx >= 0 else { return }
        if let diagIdx = photoDiagnostics.firstIndex(where: { $0.cameraIndex == camIdx }) {
            selectPhoto(diagIdx)
        } else {
            selectPhoto(camIdx)
        }
    }

    func refreshDiagnostics(
        forDatasetDir datasetDir: URL,
        inputPaths: [String]? = nil,
        sharpnessByName: [String: Double]? = nil,
        minDistByName: [String: Double]? = nil
    ) {
        let dsPath = datasetDir.path
        let expectedEpoch = inputEpoch
        let shDict = sharpnessByName?.mapValues { NSNumber(value: $0) }
        let mdDict = minDistByName?.mapValues { NSNumber(value: $0) }
        workerQueue.async { [weak self] in
            let raw = IGSStudioEngine.inspectColmapDiagnostics(
                atPath: dsPath,
                inputImagePaths: inputPaths,
                sharpnessByName: shDict,
                minFeatureDistByName: mdDict
            )
            let items = raw.map { d in
                PhotoDiagnosticItem(
                    id: d.imagePath,
                    imagePath: d.imagePath,
                    fileName: d.fileName,
                    status: PhotoDiagnosticStatus(rawValue: d.status) ?? .waiting,
                    reason: d.reason,
                    supportPoints: d.supportPoints,
                    exposureGain: d.exposureGain,
                    cameraIndex: d.cameraIndex
                )
            }
            Task { @MainActor [weak self] in
                guard let self, expectedEpoch == self.inputEpoch else { return }
                self.previewDiagnostics = items
                self.photoDiagnostics = items
            }
        }
    }

    private func loadSparsePreview(forColmapURL url: URL) {
        let epoch = bumpSessionEpoch()
        let eng = engine
        workerQueue.async { [weak self] in
            guard let self, epoch == self.currentLatestSessionEpoch() else { return }
            var ok = false
            do {
                try eng.loadSparsePreview(atColmapDir: url.path)
                ok = true
            } catch {
                ok = false
            }
            guard ok, epoch == self.currentLatestSessionEpoch() else { return }
            let snap = eng.currentSnapshot()
            Task { @MainActor [weak self] in
                guard let self, epoch == self.trainingSessionEpoch else { return }
                self.snapshot = snap
                self.isSparsePreviewOnly = true
                self.bumpViewport()
            }
        }
    }

    func stepPhoto(_ delta: Int) {
        let count = !photoDiagnostics.isEmpty ? photoDiagnostics.count : max(displayPhotoPaths.count, Int(snapshot.cameraCount))
        guard count > 0 else { return }
        let camera = hasScene ? Int(snapshot.currentCameraIndex) : 0
        let cur = selectedPhotoIndex ?? photoDiagnostics.firstIndex(where: { $0.cameraIndex == camera }) ?? camera
        let next = ((cur + delta) % count + count) % count
        selectPhoto(next)
    }

    func resetCameraOverview() {
        selectedPhotoIndex = nil
        turntable = false
        if hasScene && !isLoadingScene {
            engine.resetCamera()
            snapshot = engine.currentSnapshot()
            bumpViewport()
        }
    }

    // MARK: - Unsaved work

    /// Runs `action` right away when nothing would be lost; otherwise asks first.
    func requestDiscard(_ action: DiscardAction) {
        guard !isProcessingEdit else { return }
        if isAutosaving {
            pendingDiscardAction = action
            return
        }
        if let risk = discardRisk {
            discardPrompt = DiscardPrompt(action: action, risk: risk)
            return
        }
        performDiscard(action)
    }

    func performDiscard(_ action: DiscardAction) {
        discardPrompt = nil
        pendingDiscardAction = nil
        if case .handoffToEdit(let targetTab, let autosave) = action {
            handoffToEdit(targetTab: targetTab, autosave: autosave)
            return
        }
        setSplatSaved()
        exportCancelToken?.cancel()
        switch action {
        case .cancelWork:
            if probe?.isTrainedScene == true { startOver() }
            else { cancelWork(preserveDiagnostics: false) }
        case .changeSettings: changeSettings()
        case .startOver: startOver()
        case .retrain: startTraining()
        case .open(let urls):
            if isWorkingPhase || isExporting { cancelWork(preserveDiagnostics: false) }
            openInputs(urls: urls)
        case .handoffToEdit:
            break
        }
    }

    var discardRisk: DiscardRisk? {
        if isPreprocessing {
            if nativeCancelToken?.isCancelled == true || preprocessCancelled { return nil }
            return DiscardRisk(
                title: "Stop preparing photos?",
                message: "The progress made so far will be lost.",
                confirmLabel: "Stop",
                keepLabel: "Keep Going"
            )
        }
        if snapshot.isLiveTraining && !snapshot.isFinished {
            return DiscardRisk(
                title: "Stop training?",
                message: "Training is at \(Int(snapshot.iteration).formatted()) of \(Int(snapshot.maxIterations).formatted()) iterations. Stopping now discards this splat.",
                confirmLabel: "Stop Training",
                keepLabel: "Keep Training"
            )
        }
        if isLoadingScene && probe?.isTrainedScene != true {
            return DiscardRisk(title: "Stop loading the dataset?",
                               message: "The current training run will be canceled.",
                               confirmLabel: "Stop", keepLabel: "Keep Going")
        }
        if isExporting && exportCancelToken?.isCancelled != true {
            return DiscardRisk(
                title: "Stop the export?",
                message: "Formats that haven’t finished won’t be saved." + (hasUnsavedSplat ? " Your latest changes may be lost." : ""),
                confirmLabel: "Stop Export",
                keepLabel: "Keep Exporting"
            )
        }
        if hasUnsavedSplat && !isAutosaving {
            return DiscardRisk(
                title: "Discard this splat?",
                message: "Its latest version hasn’t been saved or exported, and will be lost.",
                confirmLabel: "Discard",
                keepLabel: "Keep Splat"
            )
        }
        return nil
    }

    /// Quitting also ends the batch queue, which otherwise runs independently of the open scene.
    var quitRisk: DiscardRisk? {
        if isRunningBatch {
            let openScene = discardRisk == nil ? "" : " Unsaved work in the open scene will also be lost."
            return DiscardRisk(
                title: "Stop the batch queue?",
                message: "The queue is still running. The current capture won’t be finished." + openScene,
                confirmLabel: "Stop Queue",
                keepLabel: "Keep Running"
            )
        }
        return discardRisk
    }

    /// The user agreed to quit: end queued work so a pending autosave isn't stuck behind it.
    func confirmQuit() {
        quitConfirmed = true
        exportCancelToken?.cancel()
        cancelBatchQueue()
    }

    func afterAutosave(_ work: @escaping () -> Void) {
        if isAutosaving { autosaveWaiters.append(work) } else { work() }
    }

    private func markSplatChanged() {
        // A later export can clear the dirty flag, but cannot restore an optimizer for edited geometry.
        openedProject = nil
        splatRevision &+= 1
        hasUnsavedSplat = true
    }

    private func setSplatSaved() {
        splatRevision &+= 1
        hasUnsavedSplat = false
    }

    /// Writes a finished splat to its own dated folder, keeping only the newest few autosaves.
    private func autosaveFinishedSplat() {
        let baseOutDir: String
        if !trainingOutputDir.isEmpty {
            baseOutDir = trainingOutputDir
        } else if !params.outputDir.isEmpty {
            baseOutDir = params.outputDir
        } else {
            baseOutDir = probe?.recommendedOutputDir ?? (NSHomeDirectory() + "/Desktop/PlinthSplat_Autosave")
        }
        let autosaveRoot = URL(fileURLWithPath: baseOutDir, isDirectory: true)
            .appendingPathComponent("autosave", isDirectory: true)
        let stamp = DateFormatter()
        stamp.locale = Locale(identifier: "en_US_POSIX")
        stamp.dateFormat = "yyyy-MM-dd HH.mm.ss"
        let baseName = stamp.string(from: Date())
        let fm = FileManager.default
        var dir = autosaveRoot.appendingPathComponent(baseName, isDirectory: true)
        var suffix = 2
        while fm.fileExists(atPath: dir.path) {
            dir = autosaveRoot.appendingPathComponent("\(baseName)-\(suffix)", isDirectory: true)
            suffix += 1
        }
        markSplatChanged()
        isAutosaving = true
        let revision = splatRevision
        let eng = engine
        workerQueue.async { [weak self] in
            var saved: IGSExportResult?
            var errMsg: String?
            var prunedCount = 0
            do {
                saved = try eng.exportPLYCheckpoint(toDir: dir.path)
                prunedCount = Self.pruneOldAutosaves(in: autosaveRoot, keeping: Self.maxAutosavesToKeep, preserving: dir)
            } catch {
                errMsg = error.localizedDescription
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isAutosaving = false
                if let saved {
                    if revision == self.splatRevision {
                        self.hasUnsavedSplat = false
                        self.autosavedURL = dir
                    }
                    self.log(.success, "Autosaved finished splat (\(formatBytes(saved.fileSizeBytes))) to \(dir.path)")
                    if prunedCount > 0 {
                        self.log(.info, "Pruned \(prunedCount) older autosave\(prunedCount == 1 ? "" : "s") in \(autosaveRoot.path)")
                    }
                } else {
                    let msg = "This splat couldn’t be autosaved: \(errMsg ?? "unknown error"). Export it to another folder before closing it."
                    self.lastError = msg
                    self.log(.error, msg)
                }
                self.drainSaveWaiters()
            }
        }
    }

    nonisolated static func pruneOldAutosaves(in autosaveRoot: URL, keeping keepCount: Int, preserving currentDir: URL) -> Int {
        let fm = FileManager.default
        guard let entries = try? fm.contentsOfDirectory(
            at: autosaveRoot,
            includingPropertiesForKeys: [.isDirectoryKey],
            options: [.skipsHiddenFiles]
        ) else { return 0 }
        let regex = try? NSRegularExpression(pattern: #"^(\d{4}-\d{2}-\d{2} \d{2}\.\d{2}\.\d{2})(?:-(\d+))?$"#)
        guard let regex else { return 0 }
        var matched: [(url: URL, base: String, suffix: Int)] = []
        for entry in entries {
            let isDir = (try? entry.resourceValues(forKeys: [.isDirectoryKey]).isDirectory) ?? false
            guard isDir else { continue }
            let name = entry.lastPathComponent
            let range = NSRange(name.startIndex..<name.endIndex, in: name)
            guard let m = regex.firstMatch(in: name, options: [], range: range),
                  let baseRange = Range(m.range(at: 1), in: name) else { continue }
            let base = String(name[baseRange])
            let suffix: Int
            if m.range(at: 2).location != NSNotFound,
               let sRange = Range(m.range(at: 2), in: name),
               let parsed = Int(name[sRange]) {
                suffix = parsed
            } else {
                suffix = 1
            }
            matched.append((entry, base, suffix))
        }
        matched.sort { a, b in
            if a.base != b.base { return a.base > b.base }
            return a.suffix > b.suffix
        }
        let preservePath = currentDir.standardizedFileURL.resolvingSymlinksInPath().path
        let keep = max(1, keepCount)
        var removed = 0
        for (idx, item) in matched.enumerated() where idx >= keep {
            let itemPath = item.url.standardizedFileURL.resolvingSymlinksInPath().path
            if itemPath == preservePath { continue }
            if (try? fm.removeItem(at: item.url)) != nil {
                removed += 1
            }
        }
        return removed
    }

    func cancelWork(preserveDiagnostics: Bool = false) {
        selectedPhotoIndex = nil
        if isPreprocessing {
            cancelPreprocess()
        }
        isLoadingScene = false
        isRunningTraining = false
        isEvaluating = false
        updateWorkSleepAssertion()
        showLiveExportSheet = false
        activeCropPreview = .none
        trainingEpoch &+= 1
        let reloadColmapURL: URL? = preserveDiagnostics ? (preparedDatasetURL ?? ((originalProbe?.kind == "COLMAP") ? originalInputURL : nil)) : nil
        closeSceneOnWorker(thenReloadSparse: reloadColmapURL)
        if preserveDiagnostics {
            photoDiagnostics = previewDiagnostics
        } else {
            trainPhotoPaths = []
            photoDiagnostics = []
            previewDiagnostics = []
            showNeedsAttentionOnly = false
        }
        isSparsePreviewOnly = false
        sfmStage = ""
        sfmProgress = nil
        liveSfmCameras = 0
        liveSfmPoints = 0
        splitGT = false
        hasFinishedTraining = false
        snapshot = IGSTrainingSnapshot()
        stage = .configure
        statusMessage = isPreprocessing ? "Stopping…" : "Ready"
        exportStatusText = ""
        exportHadFailures = false
        artifacts = []
        autosavedURL = nil
        bumpViewport()
    }

    /// Closing waits for the engine, which can be busy for seconds finishing an export, so keep it off the main thread.
    private func closeSceneOnWorker(thenReloadSparse reloadURL: URL? = nil) {
        trainingCancelToken?.cancel()
        trainingCancelToken = nil
        let closeEpoch = bumpSessionEpoch()
        let eng = engine
        workerQueue.async { [weak self] in
            guard let self, closeEpoch == self.currentLatestSessionEpoch() else { return }
            eng.closeScene()
            if let reloadURL, FileManager.default.fileExists(atPath: reloadURL.path) {
                var ok = false
                do {
                    try eng.loadSparsePreview(atColmapDir: reloadURL.path)
                    ok = true
                } catch {
                    ok = false
                }
                if ok && closeEpoch == self.currentLatestSessionEpoch() {
                    let snap = eng.currentSnapshot()
                    Task { @MainActor [weak self] in
                        guard let self, closeEpoch == self.trainingSessionEpoch else { return }
                        self.snapshot = snap
                        self.isSparsePreviewOnly = true
                        self.bumpViewport()
                    }
                    return
                }
            }
            Task { @MainActor [weak self] in self?.bumpViewport() }
        }
    }

    func changeSettings() {
        cancelWork(preserveDiagnostics: true)
        if let origURL = originalInputURL {
            selectedURL = origURL
            probe = originalProbe
        }
        trainPhotoPaths = photoDiagnostics.map(\.imagePath)
    }

    func startOver() {
        cancelWork(preserveDiagnostics: false)
        openedProject = nil
        currentTraining = nil
        cameraSource = nil
        preprocess.videoTrim = nil
        inputEpoch &+= 1
        selectedURL = nil
        probe = nil
        originalInputURL = nil
        originalProbe = nil
        preparedDatasetURL = nil
        preparedAlignmentSignature = nil
        preprocessedDepthsDir = ""
        preprocessedMasksDir = ""
        generatedMasksSignature = nil
        lastMaskBackendLabel = ""
        evalResult = nil
        metricsHistory = []
        evalCurveHistory = []
        lastRecordedEvalIter = 0
        artifacts = []
        params.resumePath = ""
        lastError = nil
        stage = .ingest
        statusMessage = "Ready"
    }

    func bumpViewport() {
        viewportRevision &+= 1
    }

    func log(_ level: LogEntry.Level, _ msg: String) {
        let entry = LogEntry(timestamp: Date(), level: level, message: msg)
        logs.append(entry)
        if logs.count > 400 {
            logs.removeFirst(logs.count - 400)
        }
    }

    // MARK: - Local Dataset Discovery

    func discoverLocalDatasets() {
        let fm = FileManager.default
        var roots: [URL] = []
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        roots.append(cwd.appendingPathComponent("build/datasets"))
        let appParent = Bundle.main.bundleURL.deletingLastPathComponent()
        roots.append(appParent.appendingPathComponent("datasets"))
        roots.append(appParent.deletingLastPathComponent().appendingPathComponent("build/datasets"))

        var found: [LocalDatasetItem] = []
        var seen = Set<String>()
        for root in roots {
            guard let items = try? fm.contentsOfDirectory(
                at: root,
                includingPropertiesForKeys: [.isDirectoryKey],
                options: [.skipsHiddenFiles]
            ) else { continue }
            for u in items.sorted(by: { $0.lastPathComponent < $1.lastPathComponent }) {
                let key = u.resolvingSymlinksInPath().path
                if seen.contains(key) { continue }
                let pr = IGSStudioEngine.probeInput(atPath: u.path)
                if pr.kind != "Unknown" {
                    seen.insert(key)
                    found.append(LocalDatasetItem(name: u.lastPathComponent, url: u, kind: pr.kind, detail: pr.detailSummary))
                }
            }
        }
        localSamples = found
    }

    // MARK: - Ingest & Open

    func openPanelForInput() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.message = "Select photos, a capture folder, a video, a Plinth project or a trained scene."
        panel.allowedContentTypes = [
            .folder, .image, .json, .movie, .mpeg4Movie, .quickTimeMovie, .plinthProject,
            UTType(filenameExtension: "heic") ?? .image,
            UTType(filenameExtension: "sog") ?? .data,
            UTType(filenameExtension: "spz") ?? .data,
            UTType(filenameExtension: "splat") ?? .data,
            UTType(filenameExtension: "ply") ?? .data,
        ]
        if panel.runModal() == .OK, !panel.urls.isEmpty {
            ingestMultiple(urls: panel.urls)
        }
    }

    func ingestMultiple(urls: [URL]) {
        guard !urls.isEmpty else { return }
        let imageExts: Set<String> = ["jpg", "jpeg", "png", "heic", "heif", "webp", "tif", "tiff", "exr"]
        let videoExts: Set<String> = ["mov", "mp4", "m4v", "mkv", "avi"]

        if urls.count == 1 {
            let u = urls[0]
            let pr = IGSStudioEngine.probeInput(atPath: u.path)
            if pr.kind == "PlinthProject" {
                do { _ = try StudioProject.read(from: u) }
                catch { lastError = error.localizedDescription; return }
            }
            if pr.kind == "Unknown" {
                let msg: String
                if imageExts.contains(u.pathExtension.lowercased()) {
                    msg = "Need at least 2 photos to make a splat. Select multiple photos or a folder."
                } else {
                    msg = "Can’t open '\(u.lastPathComponent)': \(pr.detailSummary). Drop a photo folder, video, or .sog / .spz / .splat / .ply scene."
                }
                lastError = msg
                log(.warning, msg)
                return
            }
            requestDiscard(.open([u]))
            return
        }

        let imgURLs = urls.filter { imageExts.contains($0.pathExtension.lowercased()) }
        let imageStems = Set(imgURLs.map { $0.deletingPathExtension().lastPathComponent.lowercased() })
        let nonCompanion = urls.filter { u in
            !(videoExts.contains(u.pathExtension.lowercased()) &&
              u.pathExtension.lowercased() == "mov" &&
              imageStems.contains(u.deletingPathExtension().lastPathComponent.lowercased()))
        }
        let nonImageNonCompanion = nonCompanion.filter { !imageExts.contains($0.pathExtension.lowercased()) }

        // Pure multi-photo selection -> stage as one unposed capture.
        if imgURLs.count >= 2 && nonImageNonCompanion.isEmpty {
            requestDiscard(.open(urls))
            return
        }

        // Mixed or multi-capture drop (e.g. multiple videos or folders).
        var validCaptures: [URL] = []
        var validScenes: [URL] = []
        var skipped: [String] = []
        for u in nonCompanion {
            let ext = u.pathExtension.lowercased()
            if imageExts.contains(ext) {
                continue
            }
            let pr = IGSStudioEngine.probeInput(atPath: u.path)
            if pr.kind == "Unknown" {
                skipped.append(u.lastPathComponent)
            } else if pr.isTrainedScene {
                validScenes.append(u)
            } else {
                validCaptures.append(u)
            }
        }
        if !skipped.isEmpty {
            log(.warning, "Skipped unsupported file(s): \(skipped.joined(separator: ", "))")
        }

        if validCaptures.count >= 2 {
            addBatchItems(urls: validCaptures, captureMode: batchCaptureMode, turntable: batchTurntable)
            showBatchQueue = true
            let skipNote = skipped.isEmpty ? "" : " (skipped \(skipped.count) unsupported)"
            showToast("Added \(validCaptures.count) captures to Batch Queue\(skipNote)")
            log(.info, "Enqueued \(validCaptures.count) dropped captures into Batch Queue\(skipNote)")
            return
        }
        if validCaptures.count == 1 {
            requestDiscard(.open([validCaptures[0]]))
            return
        }
        if imgURLs.count >= 2 {
            requestDiscard(.open(imgURLs))
            return
        }
        if let firstScene = validScenes.first {
            requestDiscard(.open([firstScene]))
            return
        }
        let msg = skipped.isEmpty
            ? "None of the dropped items are supported captures or scenes."
            : "Unsupported file(s): \(skipped.joined(separator: ", ")). Drop photos, a capture folder, video, or .sog / .spz / .splat / .ply scene."
        lastError = msg
        log(.warning, msg)
    }

    private func openInputs(urls: [URL]) {
        guard !urls.isEmpty else { return }
        if urls.count == 1 {
            ingest(url: urls[0])
            return
        }
        let imageExts: Set<String> = ["jpg", "jpeg", "png", "heic", "heif", "webp", "tif", "tiff", "exr"]
        let imgURLs = urls.filter { imageExts.contains($0.pathExtension.lowercased()) }
        // Ignore Live Photo companion .mov files when paired images are dropped.
        let imageStems = Set(imgURLs.map { $0.deletingPathExtension().lastPathComponent.lowercased() })
        let droppedMovies = urls.filter { $0.pathExtension.lowercased() == "mov" && imageStems.contains($0.deletingPathExtension().lastPathComponent.lowercased()) }
        if !droppedMovies.isEmpty {
            log(.info, "Ignored \(droppedMovies.count) Live Photo companion .mov file(s)")
        }
        guard imgURLs.count >= 2 else {
            ingest(url: urls[0])
            return
        }
        let fm = FileManager.default
        let stamp = Int(Date().timeIntervalSince1970)
        let stageDir = fm.temporaryDirectory.appendingPathComponent("InstantGS_Photos_\(stamp)", isDirectory: true)
        do {
            try fm.createDirectory(at: stageDir, withIntermediateDirectories: true)
            var usedStems = Set<String>()
            for (idx, u) in imgURLs.enumerated() {
                let ext = u.pathExtension
                let stem = u.deletingPathExtension().lastPathComponent
                var candStem = stem
                if usedStems.contains(candStem.lowercased()) {
                    candStem = "\(stem)_\(idx)"
                    var dup = 1
                    while usedStems.contains(candStem.lowercased()) {
                        candStem = "\(stem)_\(idx)_\(dup)"
                        dup += 1
                    }
                }
                usedStems.insert(candStem.lowercased())
                let name = ext.isEmpty ? candStem : "\(candStem).\(ext)"
                let dst = stageDir.appendingPathComponent(name)
                try fm.createSymbolicLink(at: dst, withDestinationURL: u.standardizedFileURL)
            }
            log(.info, "Staged \(imgURLs.count) selected photos -> \(stageDir.path)")
            ingest(url: stageDir)
        } catch {
            lastError = "Failed to stage selected images: \(error.localizedDescription)"
            log(.error, lastError!)
        }
    }

    func chooseOutputFolder(forExport: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = false
        panel.canChooseDirectories = true
        panel.canCreateDirectories = true
        panel.allowsMultipleSelection = false
        panel.message = "Choose output directory"
        if panel.runModal() == .OK, let url = panel.url {
            if forExport {
                exportSelection.outputDir = url.path
            } else {
                params.outputDir = url.path
                exportSelection.outputDir = url.path
            }
        }
    }

    func chooseResumeCheckpoint() {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.message = "Choose a checkpoint folder or point_cloud.ply to resume"
        panel.allowedContentTypes = [
            .folder,
            UTType(filenameExtension: "ply") ?? .data,
        ]
        if panel.runModal() == .OK, let url = panel.url {
            params.resumePath = url.path
        }
    }

    func effectiveMasksDirForPreview(probe pr: IGSProbeResult) -> String {
        let explicit = params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
        if explicit == "none" { return "" }
        if !preprocessedMasksDir.isEmpty { return preprocessedMasksDir }
        if !explicit.isEmpty { return explicit }
        if pr.hasMasks {
            let base = URL(fileURLWithPath: pr.path)
            let dir = base.hasDirectoryPath ? base : base.deletingLastPathComponent()
            let sibling = dir.appendingPathComponent("masks").path
            if FileManager.default.fileExists(atPath: sibling) { return sibling }
        }
        return ""
    }

    func ingest(url: URL) {
        let pr = IGSStudioEngine.probeInput(atPath: url.path)
        if pr.kind == "Unknown" {
            let msg = "Can’t open '\(url.lastPathComponent)': \(pr.detailSummary)."
            lastError = msg
            log(.warning, msg)
            return
        }
        do {
            openedProject = pr.kind == "PlinthProject" ? try StudioProject.read(from: url) : nil
        } catch {
            lastError = error.localizedDescription
            return
        }
        currentTraining = nil
        cameraSource = pr.isTrainedScene ? nil : CameraExport.source(for: url)
        preprocess.videoTrim = nil
        showSceneInspector = true
        selectedPhotoIndex = nil
        activeCropPreview = .none
        inputEpoch &+= 1
        lastError = nil
        selectedURL = url
        originalInputURL = url
        originalProbe = pr
        preparedDatasetURL = nil
        preparedAlignmentSignature = nil
        autosavedURL = nil
        exportStatusText = ""
        exportHadFailures = false
        artifacts = []
        probe = pr
        params.outputDir = pr.recommendedOutputDir
        exportSelection.outputDir = pr.recommendedOutputDir
        exportSelection.baseName = Self.safeBaseName(for: url)
        preprocessedDepthsDir = ""
        preprocessedMasksDir = ""
        generatedMasksSignature = nil
        lastMaskBackendLabel = ""
        trainPhotoPaths = []
        photoDiagnostics = []
        previewDiagnostics = []
        showNeedsAttentionOnly = false
        isSparsePreviewOnly = false
        sfmStage = ""
        sfmProgress = nil
        liveSfmCameras = 0
        liveSfmPoints = 0
        hasFinishedTraining = false
        evalResult = nil
        metricsHistory = []
        evalCurveHistory = []
        lastRecordedEvalIter = 0
        params.depthsDir = ""
        params.masksDir = ""
        params.resumePath = ""
        applyCaptureMode(captureMode)
        recordRecent(url: url, kind: pr.kind)

        if pr.hasSensorDepth {
            params.useDepthSupervision = true
            params.depthMode = pr.hasMetricDepth ? 1 : 3
            params.lambdaDepth = 0.1
        } else {
            params.useDepthSupervision = false
            params.depthMode = 3
        }
        params.gravityReg = pr.hasGravity ? 0.02 : 0.0
        log(.info, "Loaded input '\(url.lastPathComponent)' — \(pr.kind): \(pr.detailSummary)")
        statusMessage = "\(pr.kind) · \(pr.detailSummary)"

        if pr.isTrainedScene {
            loadTrainedScene(url: openedProject?.scene(in: url) ?? url)
        } else if pr.kind == "COLMAP" {
            splitGT = false
            stage = .configure
            loadSparsePreview(forColmapURL: url)
            refreshDiagnostics(forDatasetDir: url)
        } else {
            if hasScene {
                isRunningTraining = false
                trainingEpoch &+= 1
                closeSceneOnWorker()
                snapshot = IGSTrainingSnapshot()
            }
            splitGT = false
            stage = .configure
        }
    }

    func loadTrainedScene(url: URL) {
        isLoadingScene = true
        isRunningTraining = false
        trainingEpoch &+= 1
        let loadEpoch = bumpSessionEpoch()
        lastError = nil
        statusMessage = "Opening \(url.lastPathComponent)..."
        let eng = engine
        workerQueue.async { [weak self] in
            guard let self else { return }
            if loadEpoch != self.currentLatestSessionEpoch() { return }
            var loadErr: String?
            do {
                try eng.loadTrainedScene(atPath: url.path)
            } catch {
                loadErr = error.localizedDescription
            }
            if loadEpoch != self.currentLatestSessionEpoch() { return }
            let snap = eng.currentSnapshot()
            let b = eng.sceneBounds()
            Task { @MainActor [weak self] in
                guard let self, loadEpoch == self.trainingSessionEpoch else { return }
                self.isLoadingScene = false
                if loadErr == nil {
                    self.snapshot = snap
                    self.compactFP16 = snap.compactFP16
                    self.applyBounds(b)
                    self.hasFinishedTraining = true
                    self.splitGT = false
                    self.trainPhotoPaths = []
                    self.selectedPhotoIndex = nil
                    self.evalResult = nil
                    self.metricsHistory = []
                    self.readyTab = .summary
                    self.stage = .edit
                    self.statusMessage = "Opened \(url.lastPathComponent) (\(formatCount(Int(snap.gaussianCount))) splats)"
                    self.log(.success, self.statusMessage)
                    self.bumpViewport()
                } else {
                    // The engine keeps the preceding scene on a failed load. Discard its
                    // snapshot and the new input together to avoid mixing their metadata.
                    self.startOver()
                    let msg = loadErr ?? "Failed to open scene"
                    self.lastError = msg
                    self.statusMessage = "Open failed"
                    self.log(.error, msg)
                }
            }
        }
    }

    // MARK: - Preprocessing (Video / Depth Anything V3 via capture_to_splat.py)

    nonisolated private static func pythonHasBiRefNet(pythonPath: String, requiredExts: Set<String>) -> Bool {
        let heifExts = requiredExts.intersection(["heic", "heif"]).sorted()
        let script: String
        if heifExts.isEmpty {
            script = "import torch, transformers"
        } else {
            let extList = heifExts.map { "'.\($0)'" }.joined(separator: ", ")
            script = "import torch, transformers; from PIL import Image; exts = {k.lower() for k in Image.registered_extensions()}; assert all(e in exts for e in [\(extList)])"
        }
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: pythonPath)
        proc.arguments = ["-c", script]
        proc.standardOutput = Pipe()
        proc.standardError = Pipe()
        do {
            try proc.run()
            proc.waitUntilExit()
            return proc.terminationStatus == 0
        } catch {
            return false
        }
    }

    private func findPythonBinary() -> String? {
        let fm = FileManager.default
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        let cands = [
            NativeCoreMLRunner.defaultNeuralPoseVenvURL.appendingPathComponent("bin/python").path,
            cwd.appendingPathComponent("build/venv/bin/python").path,
            Bundle.main.bundleURL.deletingLastPathComponent().appendingPathComponent("venv/bin/python").path,
            "/opt/homebrew/bin/python3",
            "/usr/bin/python3",
        ]
        return cands.first(where: { fm.isExecutableFile(atPath: $0) })
    }

    private func findCaptureScript() -> String? {
        if let bundled = Bundle.main.url(forResource: "capture_to_splat", withExtension: "py")?.path,
           FileManager.default.isReadableFile(atPath: bundled) {
            return bundled
        }
        let repo = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("metal/scripts/capture_to_splat.py").path
        if FileManager.default.isReadableFile(atPath: repo) {
            return repo
        }
        return nil
    }

    private func findAutoMaskScript() -> String? {
        if let bundled = Bundle.main.url(forResource: "auto_mask", withExtension: "py")?.path,
           FileManager.default.isReadableFile(atPath: bundled) {
            return bundled
        }
        let repo = URL(fileURLWithPath: FileManager.default.currentDirectoryPath)
            .appendingPathComponent("metal/scripts/auto_mask.py").path
        if FileManager.default.isReadableFile(atPath: repo) {
            return repo
        }
        return nil
    }

    private func findTrainBinary() -> String? {
        let fm = FileManager.default
        let appParent = Bundle.main.bundleURL.deletingLastPathComponent()
        let execParent = Bundle.main.executableURL?.deletingLastPathComponent()
        let cwd = URL(fileURLWithPath: fm.currentDirectoryPath)
        var cands: [String] = [
            appParent.appendingPathComponent("instantgs-train").path,
            cwd.appendingPathComponent("build/instantgs-train").path,
            "/opt/homebrew/bin/instantgs-train",
            "/usr/local/bin/instantgs-train",
        ]
        if let ep = execParent {
            cands.insert(ep.appendingPathComponent("instantgs-train").path, at: 0)
        }
        if let found = cands.first(where: { fm.isExecutableFile(atPath: $0) }) {
            return found
        }
        if let pathEnv = ProcessInfo.processInfo.environment["PATH"] {
            for dir in pathEnv.split(separator: ":") {
                let p = String(dir) + "/instantgs-train"
                if fm.isExecutableFile(atPath: p) { return p }
            }
        }
        return nil
    }

    nonisolated private func launchInProcessGroup(executable: String, arguments: [String]) -> Process {
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: executable)
        // Use a tiny Python trampoline so the pipeline and all child subprocesses (ffmpeg/COLMAP/train)
        // share a dedicated session/process group that cancelPreprocess() can terminate atomically.
        let trampoline = """
        import os, signal, subprocess, sys
        os.setsid()
        child = subprocess.Popen(sys.argv[1:])
        def _fwd(signum, frame):
            try:
                os.killpg(os.getpgid(child.pid), signal.SIGTERM)
            except OSError:
                pass
        signal.signal(signal.SIGTERM, _fwd)
        signal.signal(signal.SIGINT, _fwd)
        rc = child.wait()
        sys.exit(rc)
        """
        proc.arguments = ["-c", trampoline, executable] + arguments
        return proc
    }

    func openModelsSheet(highlight: CoreMLModelKind? = nil, banner: String? = nil) {
        modelsSheetHighlight = highlight
        modelsSheetBanner = banner
        refreshModelAvailability()
        showModelsSheet = true
    }

    func copyCommand(_ text: String, label: String) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(text, forType: .string)
        statusMessage = "Copied \(label) command"
        showToast("Copied \(label) command")
        log(.info, "Copied command for \(label): \(text)")
    }

    func refreshModelAvailability() {
        modelRefreshEpoch &+= 1
        let refreshEpoch = modelRefreshEpoch
        let explicitPaths: [CoreMLModelKind: String] = [
            .biRefNet: preprocess.maskCoremlPath,
            .da3Depth: preprocess.coremlPath,
        ]
        let rawTools = IGSStudioEngine.detectLocalTools()
        var tools: [String: Bool] = [:]
        for (k, v) in rawTools { tools[k] = v.boolValue }
        localTools = tools

        workerQueue.async { [weak self] in
            var urls: [CoreMLModelKind: URL] = [:]
            var sizes: [CoreMLModelKind: UInt64] = [:]
            for kind in CoreMLModelKind.allCases {
                let explicit = explicitPaths[kind] ?? ""
                if let u = NativeCoreMLRunner.installedModelURL(for: kind, explicit: explicit) {
                    urls[kind] = u
                    sizes[kind] = NativeCoreMLRunner.installedModelSizeBytes(for: kind, at: u)
                }
            }
            Task { @MainActor [weak self] in
                guard let self, refreshEpoch == self.modelRefreshEpoch else { return }
                self.installedModels = urls
                self.installedModelSizes = sizes
            }
        }
    }

    func refreshBiRefNetAvailability() {
        refreshModelAvailability()
    }

    func acceptLicenseAndDownload(_ kind: CoreMLModelKind) {
        UserDefaults.standard.set(Date().timeIntervalSince1970, forKey: "plinth.licenseAccepted.\(kind.rawValue)")
        log(.info, "Accepted license terms for \(kind.displayName)")
        downloadModel(kind)
    }

    func downloadModel(_ kind: CoreMLModelKind) {
        guard !isDownloading(kind) else { return }
        let nextEpoch = (modelDownloadEpochs[kind] ?? 0) &+ 1
        modelDownloadEpochs[kind] = nextEpoch
        lastError = nil
        let sourceLabel = kind.primarySourceLabel
        modelDownloads[kind] = ModelDownloadState(
            isDownloading: true,
            progress: 0.0,
            status: "Connecting to \(sourceLabel)…"
        )
        log(.info, "Downloading \(kind.displayName) (\(kind.archiveSizeMB) MB) from \(sourceLabel)…")
        modelDownloadTasks[kind] = NativeCoreMLRunner.downloadModel(
            kind,
            onProgress: { [weak self] frac, status in
                Task { @MainActor [weak self] in
                    guard let self,
                          nextEpoch == self.modelDownloadEpochs[kind],
                          self.isDownloading(kind) else { return }
                    self.modelDownloads[kind] = ModelDownloadState(
                        isDownloading: true,
                        progress: frac,
                        status: status
                    )
                }
            },
            completion: { [weak self] result in
                Task { @MainActor [weak self] in
                    guard let self, nextEpoch == self.modelDownloadEpochs[kind] else { return }
                    self.modelDownloadTasks[kind] = nil
                    switch result {
                    case .success(let url):
                        self.modelDownloads[kind] = ModelDownloadState(
                            isDownloading: false,
                            progress: 1.0,
                            status: "\(kind.displayName) ready"
                        )
                        self.refreshModelAvailability()
                        self.statusMessage = "\(kind.displayName) installed"
                        self.showToast("\(kind.displayName) installed")
                        self.log(.success, "Installed \(kind.displayName) at \(url.path)")
                    case .failure(let error):
                        let nsErr = error as NSError
                        self.modelDownloads[kind] = ModelDownloadState()
                        if nsErr.domain == NSURLErrorDomain && nsErr.code == NSURLErrorCancelled {
                            self.log(.info, "\(kind.displayName) download cancelled")
                        } else {
                            self.lastError = error.localizedDescription
                            self.log(.error, "\(kind.displayName) download failed: \(error.localizedDescription)")
                        }
                    }
                }
            }
        )
    }

    func cancelModelDownload(_ kind: CoreMLModelKind) {
        guard isDownloading(kind) || modelDownloadTasks[kind] != nil else { return }
        modelDownloadEpochs[kind] = (modelDownloadEpochs[kind] ?? 0) &+ 1
        modelDownloadTasks[kind]?.cancel()
        modelDownloadTasks[kind] = nil
        modelDownloads[kind] = ModelDownloadState()
        log(.info, "\(kind.displayName) download cancelled")
    }

    func removeModel(_ kind: CoreMLModelKind) {
        guard !isPreprocessing, !isDownloading(kind), !isRunningTraining, !isLoadingScene, !isRunningBatch else { return }
        guard let url = installedModels[kind], NativeCoreMLRunner.isRemovableModel(kind, url: url) else { return }
        do {
            try NativeCoreMLRunner.removeInstalledModel(kind, resolvedURL: url)
            if kind == .biRefNet {
                let exp = preprocess.maskCoremlPath.trimmingCharacters(in: .whitespacesAndNewlines)
                if !exp.isEmpty && URL(fileURLWithPath: exp).standardizedFileURL.resolvingSymlinksInPath().path == url.standardizedFileURL.resolvingSymlinksInPath().path {
                    preprocess.maskCoremlPath = ""
                }
            } else if kind == .da3Depth {
                let exp = preprocess.coremlPath.trimmingCharacters(in: .whitespacesAndNewlines)
                if !exp.isEmpty && URL(fileURLWithPath: exp).standardizedFileURL.resolvingSymlinksInPath().path == url.standardizedFileURL.resolvingSymlinksInPath().path {
                    preprocess.coremlPath = ""
                }
            }
            modelDownloads[kind] = ModelDownloadState()
            refreshModelAvailability()
            statusMessage = "Removed \(kind.displayName)"
            showToast("Removed \(kind.displayName)")
            log(.info, "Removed \(kind.displayName) from \(url.path)")
        } catch {
            lastError = "Failed removing \(kind.displayName): \(error.localizedDescription)"
            log(.error, lastError!)
        }
    }

    func downloadBiRefNetCoreML() {
        downloadModel(.biRefNet)
    }

    func cancelBiRefNetDownload() {
        cancelModelDownload(.biRefNet)
    }

    func pickCoreMLModel(forMask: Bool) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = false
        panel.message = forMask
            ? "Select a BiRefNet CoreML .mlpackage or .mlmodelc bundle"
            : "Select a Depth Anything V3 CoreML .mlpackage or .mlmodelc bundle"
        if panel.runModal() == .OK, let url = panel.url {
            if forMask {
                preprocess.maskCoremlPath = url.path
            } else {
                preprocess.coremlPath = url.path
            }
            refreshModelAvailability()
        }
    }

    func runDA3MonoDepthOnly() {
        guard let src = selectedURL else { return }
        let outDir = params.outputDir.isEmpty ? (probe?.recommendedOutputDir ?? src.path + "_instantgs") : params.outputDir
        // capture_to_splat.generate_monocular_depths expects the dataset directory when a direct transforms JSON is opened.
        let datasetURL = (src.pathExtension.lowercased() == "json") ? src.deletingLastPathComponent() : src
        let hasCoreML = NativeCoreMLRunner.findCoreMLModel(
            explicit: preprocess.coremlPath,
            envKey: "PLINTH_DA3_COREML",
            defaultNames: ["DA3MONO.mlpackage", "DA3MONO.mlmodelc", "DA3.mlpackage", "DA3.mlmodelc", "da3.mlpackage", "da3.mlmodelc"]
        ) != nil
        if hasCoreML {
            let token = NativePipelineCancelToken()
            nativeCancelToken = token
            preprocessCancelled = false
            lastError = nil
            isPreprocessing = true
            statusMessage = "Running CoreML DA3 depth estimation…"
            log(.info, "Starting native CoreML DA3 depth on \(src.lastPathComponent)…")
            let opts = preprocess
            workerQueue.async { [weak self] in
                do {
                    let depURL = try NativeCoreMLRunner.generateDA3Depths(
                        datasetURL: datasetURL,
                        outDir: URL(fileURLWithPath: outDir),
                        coremlPath: opts.coremlPath,
                        shouldCancel: { token.isCancelled },
                        onProgress: { _, _, msg in
                            Task { @MainActor [weak self] in self?.statusMessage = msg }
                        }
                    )
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.finishNativePreparation(token)
                        if let u = depURL {
                            self.preprocessedDepthsDir = u.path
                            self.params.depthsDir = u.path
                            self.params.useDepthSupervision = true
                            self.params.depthMode = 3
                            self.statusMessage = "CoreML DA3 disparity ready"
                            self.log(.success, "CoreML DA3 disparity maps saved to \(u.path)")
                        }
                    }
                } catch {
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.finishNativePreparation(token)
                        self.lastError = token.isCancelled ? nil : error.localizedDescription
                        self.statusMessage = token.isCancelled ? "CoreML DA3 cancelled" : "CoreML DA3 failed"
                        if !token.isCancelled {
                            self.log(.error, error.localizedDescription)
                        }
                    }
                }
            }
            return
        }

        guard let py = findPythonBinary(), let script = findCaptureScript() else {
            log(.info, "Depth Anything 3 CoreML model is not installed; opening Models & Add-ons.")
            openModelsSheet(
                highlight: .da3Depth,
                banner: "Download Depth Anything 3 CoreML (46 MB) to generate depth maps natively without Python."
            )
            return
        }
        preprocessCancelled = false
        isPreprocessing = true
        statusMessage = "Generating Depth Anything V3 disparity maps..."
        log(.info, "Starting DA3 mono depth on \(src.lastPathComponent)...")

        let opts = preprocess
        workerQueue.async { [weak self] in
            let code = """
            import sys
            from pathlib import Path
            sys.path.insert(0, str(Path(\(self?.pyQuote(script) ?? "''")).parent))
            import capture_to_splat as c2s
            c_path = Path(\(self?.pyQuote(opts.coremlPath) ?? "''")) if \(self?.pyQuote(opts.coremlPath) ?? "''") else None
            out = c2s.generate_monocular_depths(
                Path(\(self?.pyQuote(datasetURL.path) ?? "''")),
                Path(\(self?.pyQuote(outDir) ?? "''")),
                mode='on',
                model_id=\(self?.pyQuote(opts.depthModel) ?? "'depth-anything/DA3MONO-LARGE'"),
                coreml_path=c_path,
            )
            print('DA3_OUT_DIR=' + (str(out) if out else ''))
            """
            guard let proc = self?.launchInProcessGroup(executable: py, arguments: ["-c", code]) else { return }
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe
            Task { @MainActor [weak self] in self?.preprocessTask = proc }

            var discoveredDir = ""
            pipe.fileHandleForReading.readabilityHandler = { [weak self] fh in
                let data = fh.availableData
                guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
                for line in text.split(separator: "\n") {
                    let s = String(line)
                    if s.hasPrefix("DA3_OUT_DIR=") {
                        discoveredDir = String(s.dropFirst("DA3_OUT_DIR=".count))
                    }
                    Task { @MainActor [weak self] in self?.log(.info, s) }
                }
            }
            do {
                try proc.run()
                proc.waitUntilExit()
                pipe.fileHandleForReading.readabilityHandler = nil
                let rc = proc.terminationStatus
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    let wasCancelled = self.preprocessCancelled
                    if self.preprocessTask === proc {
                        self.isPreprocessing = false
                        self.preprocessTask = nil
                        self.preprocessCancelled = false
                        if self.statusMessage == "Stopping…" { self.statusMessage = "Ready" }
                    }
                    if wasCancelled {
                        self.lastError = nil
                        self.statusMessage = "DA3 cancelled"
                    } else if rc == 0 && !discoveredDir.isEmpty {
                        self.preprocessedDepthsDir = discoveredDir
                        self.params.depthsDir = discoveredDir
                        self.params.useDepthSupervision = true
                        self.params.depthMode = 3 // pearson_disp
                        self.statusMessage = "DA3 disparity ready"
                        self.log(.success, "DA3 disparity maps saved to \(discoveredDir)")
                    } else {
                        self.lastError = "DA3 exited with status \(rc). See Log Drawer for install hints."
                        self.statusMessage = "DA3 failed"
                        self.log(.warning, self.lastError!)
                    }
                }
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    let wasCancelled = self.preprocessCancelled
                    if self.preprocessTask === proc {
                        self.isPreprocessing = false
                        self.preprocessTask = nil
                        self.preprocessCancelled = false
                        if self.statusMessage == "Stopping…" { self.statusMessage = "Ready" }
                    }
                    if wasCancelled {
                        self.lastError = nil
                        self.statusMessage = "DA3 cancelled"
                    } else {
                        self.lastError = error.localizedDescription
                        self.log(.error, error.localizedDescription)
                    }
                }
            }
        }
    }

    func runBiRefNetAutoMaskOnly() {
        runMaskGeneration(thenStartTraining: false)
    }

    func runMaskGeneration(thenStartTraining: Bool = false) {
        guard let src = selectedURL else { return }
        if snapshot.isLiveTraining || isRunningTraining || isLoadingScene {
            lastError = "Finish or close the active live training session before regenerating masks."
            log(.warning, lastError!)
            return
        }
        let outDir = params.outputDir.isEmpty ? (probe?.recommendedOutputDir ?? src.path + "_instantgs") : params.outputDir
        let jobEpoch = inputEpoch
        let token = NativePipelineCancelToken()
        nativeCancelToken = token
        preprocessCancelled = false
        lastError = nil
        isPreprocessing = true
        isMaskingPreview = !thenStartTraining
        preprocessingProgress = 0.0
        if thenStartTraining {
            stage = .train
        }
        let opts = preprocess
        let coremlURL: URL? = (opts.maskBackend == .birefnet)
            ? NativeCoreMLRunner.findCoreMLModel(
                explicit: opts.maskCoremlPath,
                envKey: "PLINTH_BIREFNET_COREML",
                defaultNames: ["BiRefNet.mlpackage", "BiRefNet.mlmodelc", "birefnet.mlpackage", "birefnet.mlmodelc"]
            )
            : nil
        let pyBin = findPythonBinary()
        let maskScript = findAutoMaskScript()

        if opts.maskBackend == .appleVision {
            statusMessage = "Generating Apple Vision foreground masks…"
            log(.info, "Starting native Apple Vision masking on \(src.lastPathComponent)…")
        } else if coremlURL != nil {
            statusMessage = "Generating CoreML BiRefNet masks…"
            log(.info, "Starting native CoreML BiRefNet masking on \(src.lastPathComponent)…")
        } else {
            statusMessage = "Checking BiRefNet environment…"
            log(.info, "Starting BiRefNet masking on \(src.lastPathComponent)…")
        }

        workerQueue.async { [weak self] in
            do {
                let maskURL: URL
                let backendLabel: String
                if opts.maskBackend == .appleVision {
                    maskURL = try NativeCoreMLRunner.generateMasks(
                        datasetURL: src,
                        outDir: URL(fileURLWithPath: outDir),
                        backend: .appleVision,
                        coremlPath: "",
                        resolution: opts.maskRes,
                        threshold: opts.maskThreshold,
                        dilatePx: opts.maskDilatePx,
                        erodePx: opts.maskErodePx,
                        soft: false,
                        shouldCancel: { token.isCancelled },
                        onProgress: { done, total, msg in
                            let frac = total > 0 ? min(1.0, max(0.0, Double(done) / Double(total))) : nil
                            Task { @MainActor [weak self] in
                                self?.preprocessingProgress = frac
                                self?.statusMessage = msg
                            }
                        }
                    )
                    backendLabel = "Apple Vision"
                } else if coremlURL != nil {
                    maskURL = try NativeCoreMLRunner.generateMasks(
                        datasetURL: src,
                        outDir: URL(fileURLWithPath: outDir),
                        backend: .birefnet,
                        coremlPath: opts.maskCoremlPath,
                        resolution: opts.maskRes,
                        threshold: opts.maskThreshold,
                        dilatePx: opts.maskDilatePx,
                        erodePx: opts.maskErodePx,
                        soft: false,
                        shouldCancel: { token.isCancelled },
                        onProgress: { done, total, msg in
                            let frac = total > 0 ? min(1.0, max(0.0, Double(done) / Double(total))) : nil
                            Task { @MainActor [weak self] in
                                self?.preprocessingProgress = frac
                                self?.statusMessage = msg
                            }
                        }
                    )
                    backendLabel = "BiRefNet CoreML"
                } else if let py = pyBin, let script = maskScript,
                          Self.pythonHasBiRefNet(
                              pythonPath: py,
                              requiredExts: Set(NativeCoreMLRunner.discoverDatasetImages(at: src).map { $0.url.pathExtension.lowercased() })
                          ) {
                    Task { @MainActor [weak self] in
                        self?.statusMessage = "Generating BiRefNet masks (PyTorch MPS)…"
                    }
                    let args = [
                        script, src.path, "-o", outDir,
                        "--backend", "birefnet",
                        "--model", opts.maskModel,
                        "--res", "\(opts.maskRes)",
                        "--threshold", String(format: "%.3f", opts.maskThreshold),
                        "--dilate", "\(opts.maskDilatePx)",
                        "--erode", "\(opts.maskErodePx)",
                        "--mode", "on",
                    ]
                    var outMaskPath = ""
                    let rc = try NativeCapturePipeline.runSubprocess(
                        executable: URL(fileURLWithPath: py),
                        arguments: args,
                        cancelToken: token,
                        onLine: { [weak self] line in
                            if line.hasPrefix("BIREFNET_OUT_DIR=") {
                                outMaskPath = String(line.dropFirst("BIREFNET_OUT_DIR=".count))
                            }
                            Task { @MainActor [weak self] in
                                self?.log(.info, line)
                            }
                        }
                    )
                    if token.isCancelled {
                        throw NativeCoreMLError.message("Mask generation cancelled")
                    }
                    guard rc == 0, !outMaskPath.isEmpty else {
                        throw NativeCoreMLError.message("BiRefNet masking failed (exit code \(rc))")
                    }
                    maskURL = URL(fileURLWithPath: outMaskPath)
                    backendLabel = "BiRefNet"
                } else {
                    Task { @MainActor [weak self] in
                        self?.log(.info, "Using built-in Apple Vision foreground masking (download BiRefNet CoreML in Configure for finer edges).")
                        self?.statusMessage = "Generating Apple Vision foreground masks…"
                    }
                    maskURL = try NativeCoreMLRunner.generateMasks(
                        datasetURL: src,
                        outDir: URL(fileURLWithPath: outDir),
                        backend: .appleVision,
                        coremlPath: "",
                        resolution: opts.maskRes,
                        threshold: opts.maskThreshold,
                        dilatePx: opts.maskDilatePx,
                        erodePx: opts.maskErodePx,
                        soft: false,
                        shouldCancel: { token.isCancelled },
                        onProgress: { done, total, msg in
                            let frac = total > 0 ? min(1.0, max(0.0, Double(done) / Double(total))) : nil
                            Task { @MainActor [weak self] in
                                self?.preprocessingProgress = frac
                                self?.statusMessage = msg
                            }
                        }
                    )
                    backendLabel = "Apple Vision"
                }
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if self.nativeCancelToken === token {
                        self.isPreprocessing = false
                        self.isMaskingPreview = false
                        self.preprocessingProgress = nil
                        self.nativeCancelToken = nil
                        if self.statusMessage == "Stopping…" { self.statusMessage = "Ready" }
                    }
                    guard jobEpoch == self.inputEpoch else {
                        self.log(.warning, "Discarded stale mask result for previous input")
                        return
                    }
                    self.preprocessedMasksDir = maskURL.path
                    self.generatedMasksSignature = MaskingSignature(preprocess: opts, invertMasks: self.params.invertMasks)
                    self.masksRevision &+= 1
                    self.lastMaskBackendLabel = backendLabel
                    if self.captureMode == .object {
                        self.params.masksDir = maskURL.path
                        self.maskPreviewMode = .cutout
                        if !thenStartTraining && !self.hasScene && self.selectedPhotoIndex == nil && !self.displayPhotoPaths.isEmpty {
                            self.selectedPhotoIndex = 0
                        }
                        self.statusMessage = "\(backendLabel) masks ready"
                        self.log(.success, "\(backendLabel) masks saved to \(maskURL.path)")
                        if thenStartTraining && !token.isCancelled {
                            self.startLiveTraining(at: src)
                        }
                    } else {
                        self.statusMessage = "\(backendLabel) masks generated (inactive in Environment mode)"
                        self.log(.info, "Kept Environment mode unmasked after \(backendLabel) mask generation finished")
                        if thenStartTraining {
                            self.stage = .configure
                        }
                    }
                }
            } catch {
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    if self.nativeCancelToken === token {
                        self.isPreprocessing = false
                        self.isMaskingPreview = false
                        self.preprocessingProgress = nil
                        self.nativeCancelToken = nil
                        if self.statusMessage == "Stopping…" { self.statusMessage = "Ready" }
                    }
                    guard jobEpoch == self.inputEpoch else { return }
                    if thenStartTraining {
                        self.stage = .configure
                    }
                    self.lastError = token.isCancelled ? nil : error.localizedDescription
                    self.statusMessage = token.isCancelled ? "Mask generation cancelled" : "Mask generation failed"
                    if !token.isCancelled {
                        self.log(.warning, error.localizedDescription)
                    }
                }
            }
        }
    }

    private static func studioPathsOverlap(_ a: URL, _ b: URL) -> Bool {
        let ca = a.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let cb = b.resolvingSymlinksInPath().standardizedFileURL.pathComponents
        let n = min(ca.count, cb.count)
        return n > 0 && Array(ca.prefix(n)) == Array(cb.prefix(n))
    }

    func runPosePreparationAndTrain() {
        guard let src = selectedURL else { return }
        let outDir = params.outputDir.isEmpty ? (probe?.recommendedOutputDir ?? src.path + "_instantgs") : params.outputDir
        let isVideo = probe?.isVideo == true
        let stagingWorkURL = URL(fileURLWithPath: outDir)
            .appendingPathComponent(isVideo ? "video_work" : "sfm_work", isDirectory: true)
        let srcImagesURL = src.appendingPathComponent("images", isDirectory: true)
        if Self.studioPathsOverlap(stagingWorkURL, src) || Self.studioPathsOverlap(stagingWorkURL, srcImagesURL) {
            lastError = "Output staging directory \(stagingWorkURL.path) overlaps input \(src.path). Choose an output directory outside the source photos."
            log(.error, lastError!)
            stage = .configure
            return
        }
        preparedDatasetURL = nil
        preparedAlignmentSignature = nil
        if isVideo || probe?.isUnposedImages == true {
            // A re-solve can change filenames, registration and lens mapping.
            // Let the mask generator check its manifest against the new inputs.
            clearGeneratedMasks()
            if !preprocessedDepthsDir.isEmpty && params.depthsDir == preprocessedDepthsDir {
                params.depthsDir = ""
                params.useDepthSupervision = false
                preprocessedDepthsDir = ""
            }
        } else {
            clearStaleGeneratedMasksIfNeeded()
        }
        params.resumePath = ""
        let probeKind = probe?.kind ?? ""
        let opts = preprocess
        let explicitMasks = params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
        let invMasks = params.invertMasks

        // Native Zero-Python path for auto, ColmapSparse, colmap-metal, GLOMAP, COLMAP, video, HEIC, & QuickScan
        if opts.poseBackend != .da3 && opts.poseBackend != .vggt {
            let token = NativePipelineCancelToken()
            nativeCancelToken = token
            let prepEpoch = bumpSessionEpoch()
            let alignSigSnapshot = currentAlignmentSignature()
            let eng = engine
            lastError = nil
            isPreprocessing = true
            updateWorkSleepAssertion()
            sfmStage = ""
            sfmProgress = nil
            liveSfmCameras = 0
            liveSfmPoints = 0
            stage = .train
            statusMessage = opts.turntableMode
                ? "Turntable mode: masking background & estimating poses…"
                : (isVideo
                    ? "Extracting frames & estimating camera poses…"
                    : "Estimating camera poses natively…")
            log(.info, "Starting native preparation with \(opts.poseBackend.title)…")

            workerQueue.async { [weak self] in
                guard let self else { return }
                do {
                    let prep = try NativeCapturePipeline.runNativePreparation(
                        src: src,
                        outDir: URL(fileURLWithPath: outDir),
                        probeKind: probeKind,
                        isVideo: isVideo,
                        preprocess: opts,
                        explicitMasksDir: explicitMasks,
                        invertMasks: invMasks,
                        cancelToken: token,
                        onStatus: { [weak self] msg in
                            Task { @MainActor [weak self] in
                                guard let self, prepEpoch == self.trainingSessionEpoch else { return }
                                self.statusMessage = msg
                            }
                        },
                        onLog: { [weak self] line in
                            Task { @MainActor [weak self] in self?.log(.info, line) }
                        },
                        onProgress: { [weak self] stg, completed, total in
                            let frac: Double? = total > 0 ? min(1.0, max(0.0, Double(completed) / Double(total))) : nil
                            Task { @MainActor [weak self] in
                                guard let self, prepEpoch == self.trainingSessionEpoch else { return }
                                self.sfmStage = stg
                                self.sfmProgress = frac
                            }
                        },
                        onSparseSnapshot: { [weak self] snapURL, imgURL, forceReset in
                            guard let self else { return }
                            guard prepEpoch == self.currentLatestSessionEpoch() else { return }
                            let shouldReset = forceReset || !eng.isSparsePreviewOnly
                            var ok = false
                            do {
                                try eng.updateSparsePreview(
                                    atSparseDir: snapURL.path,
                                    imagesDir: imgURL?.path,
                                    resetCamera: shouldReset
                                )
                                ok = true
                            } catch {
                                ok = false
                            }
                            guard ok, prepEpoch == self.currentLatestSessionEpoch() else { return }
                            let snap = eng.currentSnapshot()
                            let pts = eng.sparsePointCount
                            Task { @MainActor [weak self] in
                                guard let self, self.isPreprocessing, prepEpoch == self.trainingSessionEpoch else { return }
                                self.snapshot = snap
                                self.isSparsePreviewOnly = true
                                self.liveSfmCameras = Int(snap.cameraCount)
                                self.liveSfmPoints = Int(pts)
                                self.bumpViewport()
                            }
                        }
                    )
                    // This probe reads EXIF and validates the whole reconstruction.
                    // Keep the I/O on the preparation worker, including for cached solves.
                    let preparedProbe = token.isCancelled || prep.needsPythonNeuralFallback
                        ? nil : IGSStudioEngine.probeInput(atPath: prep.datasetDir.path)
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.finishNativePreparation(token)
                        guard prepEpoch == self.trainingSessionEpoch else { return }
                        if token.isCancelled {
                            self.stage = .configure
                            self.statusMessage = "Pose estimation cancelled"
                            return
                        }
                        if prep.needsPythonNeuralFallback {
                            if self.findPythonBinary() != nil && self.findCaptureScript() != nil {
                                self.log(.warning, "Native SfM under-registered (\(prep.fallbackReason ?? "few views")); trying Python neural pose fallback…")
                                self.runPythonPosePreparationFallback(src: src, outDir: outDir, isVideo: isVideo)
                            } else {
                                self.stage = .configure
                                self.statusMessage = "Pose estimation needs more overlap or neural fallback"
                                self.log(.warning, "Metal SfM failed to register enough views (\(prep.fallbackReason ?? "no matches")).")
                                self.openModelsSheet(
                                    highlight: nil,
                                    banner: "Metal SfM under-registered (\(prep.fallbackReason ?? "few matches")). Enable Turntable Capture for rotating objects, or install the optional Python neural pose fallback below."
                                )
                            }
                            return
                        }
                        self.preparedDatasetURL = prep.datasetDir
                        self.preparedAlignmentSignature = alignSigSnapshot
                        self.selectedURL = prep.datasetDir
                        self.probe = preparedProbe
                        if let depURL = prep.depthsDir {
                            self.preprocessedDepthsDir = depURL.path
                            self.params.depthsDir = depURL.path
                            self.params.useDepthSupervision = true
                            switch prep.depthMode ?? "pearson_disp" {
                            case "inv": self.params.depthMode = 0
                            case "metric": self.params.depthMode = 1
                            case "pearson": self.params.depthMode = 2
                            default: self.params.depthMode = 3
                            }
                        }
                        if let mURL = prep.masksDir {
                            if explicitMasks.isEmpty || mURL.path != explicitMasks {
                                self.preprocessedMasksDir = mURL.path
                                self.generatedMasksSignature = MaskingSignature(preprocess: opts, invertMasks: invMasks)
                            }
                            self.masksRevision &+= 1
                            self.params.masksDir = mURL.path
                        }
                        if prep.recommendOptPoses { self.params.optPoses = true }
                        if prep.hasGravity { self.params.gravityReg = max(self.params.gravityReg, 0.02) }
                        self.refreshDiagnostics(
                            forDatasetDir: prep.datasetDir,
                            sharpnessByName: prep.sharpnessByName.isEmpty ? nil : prep.sharpnessByName,
                            minDistByName: prep.minFeatureDistByName.isEmpty ? nil : prep.minFeatureDistByName
                        )
                        self.log(.success, "Native prep complete (\(prep.captureKind), \(prep.registeredViews) views) -> Live Metal 4.1 training")
                        self.startLiveTraining(at: prep.datasetDir)
                    }
                } catch {
                    Task { @MainActor [weak self] in
                        guard let self else { return }
                        self.finishNativePreparation(token)
                        guard prepEpoch == self.trainingSessionEpoch else { return }
                        self.lastError = token.isCancelled ? nil : error.localizedDescription
                        self.stage = .configure
                        self.statusMessage = token.isCancelled ? "Pose estimation cancelled" : "Pose estimation failed"
                        if !token.isCancelled {
                            self.log(.error, error.localizedDescription)
                        }
                    }
                }
            }
            return
        }

        runPythonPosePreparationFallback(src: src, outDir: outDir, isVideo: isVideo)
    }

    private func runPythonPosePreparationFallback(src: URL, outDir: String, isVideo: Bool) {
        guard !isVideo || preprocess.videoTrim == nil else {
            stage = .configure
            lastError = "Video trimming requires native alignment. Choose Auto under Pose Estimation or reset the trim to use the whole video."
            return
        }
        guard let py = findPythonBinary(), let script = findCaptureScript() else {
            log(.error, "Could not locate Python or capture_to_splat.py for neural pose backend.")
            stage = .configure
            openModelsSheet(
                highlight: nil,
                banner: "Neural pose estimation (DA3-Pose / VGGT-1B) needs the optional Python environment — or enable Turntable Capture for rotating objects."
            )
            return
        }
        preparedDatasetURL = nil
        preparedAlignmentSignature = nil
        if isVideo {
            clearGeneratedMasks()
        } else {
            clearStaleGeneratedMasksIfNeeded()
        }
        lastError = nil
        preprocessCancelled = false
        let prepEpoch = bumpSessionEpoch()
        let alignSigSnapshot = currentAlignmentSignature()
        let maskSigSnapshot = currentMaskingSignature()
        isPreprocessing = true
        updateWorkSleepAssertion()
        stage = .train
        statusMessage = preprocess.turntableMode
            ? "Turntable mode: masking background & estimating poses..."
            : (isVideo
                ? "Extracting frames & estimating camera poses..."
                : "Estimating camera poses for \(probe?.viewCount ?? 0) unposed photos...")

        var args = [
            script, src.path, "-o", outDir,
            "--prepare-only",
            "--pose-backend", preprocess.poseBackend.rawValue,
            "--min-reg-frac", String(format: "%.2f", preprocess.minRegFrac),
            "--camera-model", preprocess.sfmCameraModel.rawValue,
            "--matcher", (preprocess.sfmMatcher == .visionPairs ? "auto" : preprocess.sfmMatcher.rawValue),
            "--video-fps", "\(preprocess.videoFPS)",
            "--max-frames", "\(preprocess.maxFrames)",
            "--photo-max-frames", "\(preprocess.photoMaxFrames)",
            "--neural-max-points", "\(preprocess.neuralMaxPoints)",
            "--neural-conf-percentile", "\(preprocess.neuralConfPercentile)",
            "--mono-depth", preprocess.monoDepthMode.rawValue,
            "--depth-model", preprocess.depthModel,
        ]
        if preprocess.turntableMode { args.append("--turntable") }
        if params.invertMasks { args.append("--invert-masks") }
        if !preprocess.sfmSharedIntrinsics { args.append("--per-image-intrinsics") }
        if preprocess.sfmBlurFilter { args.append("--blur-filter") }
        if !preprocess.neuralModel.isEmpty { args += ["--neural-model", preprocess.neuralModel] }
        if !preprocess.coremlPath.isEmpty { args += ["--depth-coreml", preprocess.coremlPath] }
        args += [
            "--auto-mask", preprocess.autoMaskMode.rawValue,
            "--mask-backend", preprocess.maskBackend.rawValue,
            "--mask-model", preprocess.maskModel,
            "--mask-res", "\(preprocess.maskRes)",
            "--mask-threshold", String(format: "%.3f", preprocess.maskThreshold),
            "--mask-dilate", "\(preprocess.maskDilatePx)",
            "--mask-erode", "\(preprocess.maskErodePx)",
        ]
        if !preprocess.maskCoremlPath.isEmpty { args += ["--mask-coreml", preprocess.maskCoremlPath] }
        if probe?.kind == "PlinthQuickScan" && preprocess.refineQuickScanPoses {
            args.append("--refine-arquickscan")
        }
        let trimmedMasksDir = params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
        if !trimmedMasksDir.isEmpty {
            args += ["--masks", trimmedMasksDir]
        }

        log(.info, "Launching pose estimation (\(preprocess.poseBackend.title)) via capture_to_splat.py --prepare-only...")
        workerQueue.async { [weak self] in
            guard let proc = self?.launchInProcessGroup(executable: py, arguments: args) else { return }
            let pipe = Pipe()
            proc.standardOutput = pipe
            proc.standardError = pipe
            Task { @MainActor [weak self] in self?.preprocessTask = proc }
            var preparedJsonPath = ""
            pipe.fileHandleForReading.readabilityHandler = { [weak self] fh in
                let data = fh.availableData
                guard !data.isEmpty, let text = String(data: data, encoding: .utf8) else { return }
                for line in text.split(separator: "\n") {
                    let s = String(line)
                    if s.hasPrefix("PREPARED_JSON=") {
                        preparedJsonPath = String(s.dropFirst("PREPARED_JSON=".count))
                    } else if s.hasPrefix("SFM_PROGRESS ") {
                        let fields = s.split(separator: " ")
                        var stg = ""
                        var comp = ""
                        var tot = ""
                        for f in fields {
                            if f.hasPrefix("stage=") { stg = String(f.dropFirst(6)) }
                            else if f.hasPrefix("completed=") { comp = String(f.dropFirst(10)) }
                            else if f.hasPrefix("total=") { tot = String(f.dropFirst(6)) }
                        }
                        if !stg.isEmpty && !tot.isEmpty {
                            let label = "Metal SfM \(stg) \(comp)/\(tot)…"
                            Task { @MainActor [weak self] in
                                guard let self, prepEpoch == self.trainingSessionEpoch else { return }
                                self.statusMessage = label
                            }
                        }
                    }
                    Task { @MainActor [weak self] in self?.log(.info, s) }
                }
            }
            do {
                try proc.run()
                proc.waitUntilExit()
                pipe.fileHandleForReading.readabilityHandler = nil
                let rc = proc.terminationStatus
                let prepared: ([String: Any], URL, IGSProbeResult)? = {
                    guard rc == 0 else { return nil }
                    let jsonURL = preparedJsonPath.isEmpty
                        ? URL(fileURLWithPath: outDir).appendingPathComponent("_prepared_dataset.json")
                        : URL(fileURLWithPath: preparedJsonPath)
                    guard let data = try? Data(contentsOf: jsonURL),
                          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                          let path = obj["dataset_dir"] as? String else { return nil }
                    return (obj, URL(fileURLWithPath: path), IGSStudioEngine.probeInput(atPath: path))
                }()
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    let wasCancelled = self.preprocessCancelled
                    if self.preprocessTask === proc {
                        self.isPreprocessing = false
                        self.updateWorkSleepAssertion()
                        self.preprocessTask = nil
                        self.preprocessCancelled = false
                        if self.statusMessage == "Stopping…" { self.statusMessage = "Ready" }
                    }
                    guard prepEpoch == self.trainingSessionEpoch else { return }
                    if wasCancelled {
                        self.stage = .configure
                        self.statusMessage = "Pose estimation cancelled"
                        self.lastError = nil
                    } else if rc == 0 {
                        guard let (obj, dsURL, newProbe) = prepared else {
                            self.lastError = "Pose preparation finished but _prepared_dataset.json was missing."
                            self.stage = .configure
                            self.log(.error, self.lastError!)
                            return
                        }
                        self.preparedDatasetURL = dsURL
                        self.preparedAlignmentSignature = alignSigSnapshot
                        self.selectedURL = dsURL
                        self.probe = newProbe
                        if let depPath = obj["depths_dir"] as? String, !depPath.isEmpty {
                            self.preprocessedDepthsDir = depPath
                            self.params.depthsDir = depPath
                            self.params.useDepthSupervision = true
                            let dm = (obj["depth_mode"] as? String) ?? "pearson_disp"
                            switch dm {
                            case "inv": self.params.depthMode = 0
                            case "metric": self.params.depthMode = 1
                            case "pearson": self.params.depthMode = 2
                            default: self.params.depthMode = 3
                            }
                        }
                        if let maskPath = obj["masks_dir"] as? String, !maskPath.isEmpty {
                            if (trimmedMasksDir.isEmpty || maskPath != trimmedMasksDir) &&
                                (maskPath.hasSuffix("_birefnet_masks") || maskPath.hasSuffix("/masks")) {
                                self.preprocessedMasksDir = maskPath
                                self.generatedMasksSignature = maskSigSnapshot
                            }
                            self.masksRevision &+= 1
                            self.params.masksDir = maskPath
                        }
                        if let recOpt = obj["recommend_opt_poses"] as? Bool, recOpt {
                            self.params.optPoses = true
                        }
                        if let hasGrav = obj["has_gravity"] as? Bool, hasGrav {
                            self.params.gravityReg = max(self.params.gravityReg, 0.02)
                        }
                        let kindStr = (obj["capture_kind"] as? String) ?? newProbe.kind
                        let reg = (obj["registered_views"] as? Int) ?? newProbe.viewCount
                        self.log(.success, "Pose estimation complete (\(kindStr), \(reg) views) -> handing off to Live Metal 4.1 training")
                        self.startLiveTraining(at: dsURL)
                    } else {
                        self.lastError = "Pose estimation exited with status \(rc). See Log Drawer for details."
                        self.stage = .configure
                        self.statusMessage = "Pose estimation failed"
                        self.log(.error, self.lastError!)
                    }
                }
            } catch {
                pipe.fileHandleForReading.readabilityHandler = nil
                Task { @MainActor [weak self] in
                    guard let self else { return }
                    let wasCancelled = self.preprocessCancelled
                    if self.preprocessTask === proc {
                        self.isPreprocessing = false
                        self.preprocessTask = nil
                        self.preprocessCancelled = false
                        if self.statusMessage == "Stopping…" { self.statusMessage = "Ready" }
                    }
                    guard prepEpoch == self.trainingSessionEpoch else { return }
                    self.stage = .configure
                    if wasCancelled {
                        self.lastError = nil
                        self.statusMessage = "Pose estimation cancelled"
                    } else {
                        self.lastError = error.localizedDescription
                        self.log(.error, error.localizedDescription)
                    }
                }
            }
        }
    }

    /// Cancelling moves on to a new session before the pipeline has wound down, so the job that owns
    /// `token` has to clear the working state even when its result is stale.
    private func finishNativePreparation(_ token: NativePipelineCancelToken) {
        guard nativeCancelToken === token else { return }
        nativeCancelToken = nil
        isPreprocessing = false
        updateWorkSleepAssertion()
        if statusMessage == "Stopping…" { statusMessage = "Ready" }
    }

    func cancelPreprocess() {
        if let token = nativeCancelToken {
            statusMessage = "Stopping native pipeline…"
            log(.warning, "Cancelling native preprocessing pipeline…")
            token.cancel()
            return
        }
        guard let proc = preprocessTask else { return }
        preprocessCancelled = true
        statusMessage = "Stopping pipeline subprocesses..."
        log(.warning, "Cancelling pipeline process group (PID \(proc.processIdentifier))...")
        let pid = proc.processIdentifier
        if pid > 0 {
            kill(-pid, SIGTERM)
        }
        proc.terminate()
        // Keep isPreprocessing = true until the worker queue observes waitUntilExit() complete,
        // preventing another job from overwriting the same output directory while children exit.
        DispatchQueue.global(qos: .userInitiated).async { [weak self] in
            let deadline = Date().addingTimeInterval(3.0)
            while proc.isRunning && Date() < deadline {
                usleep(50_000)
            }
            if proc.isRunning && pid > 0 {
                kill(-pid, SIGKILL)
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.statusMessage = "Preprocessing cancelled"
                self.log(.warning, "Preprocessing process group stopped")
            }
        }
    }

    nonisolated private func pyQuote(_ s: String) -> String {
        let escaped = s
            .replacingOccurrences(of: "\\", with: "\\\\")
            .replacingOccurrences(of: "'", with: "\\'")
        return "'\(escaped)'"
    }

    // MARK: - Live Training

    func startTraining() {
        guard let src = selectedURL else {
            lastError = "Select a capture dataset first."
            return
        }
        if probe?.kind == "Unknown" {
            lastError = probe?.detailSummary ?? "Unsupported capture format."
            log(.error, lastError!)
            return
        }
        clearStaleGeneratedMasksIfNeeded()
        // Change Settings keeps the last alignment in memory. Re-enter native
        // preparation for automatic stills to verify the on-disk files again.
        let verifyCameras = probe?.isUnposedImages == true && preprocess.canReuseReconstruction &&
            (probe?.reconstructionKind.isEmpty == false ||
             (probe?.projectionKind == "flat" && preparedDatasetURL?.lastPathComponent == "sfm_work"))
        if !verifyCameras, hasReusableAlignment, let aligned = preparedDatasetURL {
            if captureMode == .object,
               let pr = Optional(IGSStudioEngine.probeInput(atPath: aligned.path)),
               !pr.hasMasks,
               !params.alphaMasks,
               effectiveMasksDirForPreview(probe: pr).isEmpty,
               params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines) != "none" {
                selectedURL = aligned
                probe = pr
                runMaskGeneration(thenStartTraining: true)
                return
            }
            log(.info, "Reusing existing photo alignment at \(aligned.path)")
            startLiveTraining(at: aligned)
            return
        }
        if probe?.isVideo == true || probe?.isUnposedImages == true ||
            (probe?.kind == "PlinthQuickScan" && params.projectResume == nil && preprocess.refineQuickScanPoses) {
            runPosePreparationAndTrain()
            return
        }
        if captureMode == .object,
           let pr = probe,
           !pr.hasMasks,
           !params.alphaMasks,
           effectiveMasksDirForPreview(probe: pr).isEmpty,
           params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines) != "none" {
            runMaskGeneration(thenStartTraining: true)
            return
        }
        startLiveTraining(at: src)
    }

    private func startLiveTraining(at src: URL) {
        let training = StudioProject.Training(dataset: src, mode: captureMode, settings: params)
        discardPrompt = nil
        lastError = nil
        isLoadingScene = true
        isRunningTraining = false
        trainingEpoch &+= 1
        let startEpoch = bumpSessionEpoch()
        hasFinishedTraining = false
        evalResult = nil
        metricsHistory = []
        evalCurveHistory = []
        lastRecordedEvalIter = 0
        sampleCounter = 0
        lastChartSampleTime = 0
        stage = .train
        statusMessage = "Loading dataset on Metal 4.1..."

        // A handoff can invalidate UI callbacks but leave the live session usable if it fails.
        let previousToken = trainingCancelToken
        let token = NativePipelineCancelToken()
        trainingCancelToken = token
        let cfg = IGSTrainConfig()
        cfg.shouldCancel = { token.isCancelled }
        cfg.loadProgress = { [weak self] loaded, total in
            Task { @MainActor [weak self] in
                guard let self, self.isLoadingScene, startEpoch == self.trainingSessionEpoch else { return }
                self.sceneLoadProgress = Double(loaded) / Double(total)
                self.statusMessage = loaded == total ? "Initializing training…" : "Loading photos on Metal · \(loaded) of \(total)"
            }
        }
        cfg.sourcePath = src.path
        cfg.outputDir = params.outputDir.isEmpty ? (probe?.recommendedOutputDir ?? src.path + "_instantgs") : params.outputDir
        trainingOutputDir = cfg.outputDir
        autosavedURL = nil
        cfg.iterations = UInt32(max(100, params.iterations))
        cfg.resolution = Int32(params.resolution)
        cfg.maxGaussians = params.maxGaussians
        if cfg.maxGaussians > 0 {
            log(.info, "Quick preview · up to 1,600 px on the longer edge · splat growth stops at \(cfg.maxGaussians.formatted())")
        }
        cfg.maxSHDegree = UInt32(min(4, max(0, params.maxSHDegree)))
        cfg.evalSplit = params.evalSplit
        cfg.progressive = params.progressive
        cfg.whiteBackground = params.whiteBackground
        cfg.lowVramMB = UInt64(max(0, params.lowVramMB))
        cfg.useMipSplatting = params.useMipSplatting
        cfg.use2DGS = params.use2DGS
        cfg.lambdaNormal = params.use2DGS ? Float(params.lambdaNormal) : 0.0
        cfg.lambdaDistort = params.use2DGS ? Float(params.lambdaDistort) : 0.0
        cfg.useBilaGrid = params.useBilaGrid
        cfg.usePPISP = params.usePPISP
        cfg.useAppearance = params.useAppearance
        cfg.useMCMC = params.useMCMC
        cfg.applyStrategies(params.strategies)
        cfg.mcmcCap = UInt32(max(1000, params.mcmcCap))
        cfg.mcmcGradWeight = Float(params.mcmcGradWeight)
        cfg.depthsDir = params.useDepthSupervision ? params.depthsDir : "none"
        cfg.depthMode = UInt32(params.depthMode)
        cfg.lambdaDepth = params.useDepthSupervision ? Float(params.lambdaDepth) : 0.0
        cfg.masksDir = params.masksDir
        cfg.undistort = params.undistort
        cfg.alphaMasks = params.alphaMasks
        cfg.invertMasks = params.invertMasks
        cfg.optPoses = params.optPoses
        cfg.optPP = params.optPP
        cfg.emaFinal = params.emaFinal
        cfg.colorMatch = params.colorMatch
        cfg.exifExposure = params.exifExposure
        cfg.transparentBackground = trainsTransparentBackground
        cfg.visualHullCull = params.visualHullCull
        cfg.poseLR = Float(params.poseLR)
        cfg.poseFromIter = UInt32(max(0, params.poseFromIter))
        cfg.poseReg = Float(max(0.0, params.poseReg))
        cfg.gravityReg = Float(max(0.0, params.gravityReg))
        cfg.depthScale = Float(max(0.0, params.depthScale))
        cfg.lambdaOpacityReg = Float(max(0.0, params.lambdaOpacityReg))
        cfg.batchSize = UInt32(max(0, params.batchSize))
        cfg.qualityPreset = UInt32(min(2, max(0, params.qualityPreset)))
        cfg.useSSIM11x11 = params.useSSIM11x11
        cfg.annealCompactBox = params.annealCompactBox
        cfg.bgNoise = -1.0
        cfg.nativePrincipalPoint = params.nativePrincipalPoint
        cfg.evalEvery = UInt32(max(0, params.evalEvery))
        cfg.resumePath = params.resumePath.trimmingCharacters(in: .whitespacesAndNewlines)
        cfg.saveResume = params.saveResume

        let eng = engine
        workerQueue.async { [weak self] in
            guard let self else { return }
            if startEpoch != self.currentLatestSessionEpoch() { return }
            var startErr: String?
            do {
                try eng.startTraining(with: cfg)
            } catch {
                startErr = error.localizedDescription
            }
            if startEpoch != self.currentLatestSessionEpoch() { return }
            let snap = eng.currentSnapshot()
            let liveRaw = eng.currentViewDiagnostics()
            let photoPaths = eng.trainViewImagePaths()
            Task { @MainActor [weak self] in
                guard let self, startEpoch == self.trainingSessionEpoch else { return }
                self.isLoadingScene = false
                if startErr == nil {
                    self.currentTraining = training
                    self.cameraSource = CameraExport.source(for: src)
                    self.isSparsePreviewOnly = false
                    self.sfmStage = ""
                    self.sfmProgress = nil
                    self.liveSfmCameras = 0
                    self.liveSfmPoints = 0
                    self.snapshot = snap
                    self.compactFP16 = snap.compactFP16
                    self.trainPhotoPaths = photoPaths
                    self.selectedPhotoIndex = nil
                    self.readyTab = .summary
                    self.exportSelection.outputDir = cfg.outputDir
                    self.isRunningTraining = true
                    self.updateWorkSleepAssertion()
                    self.photoDiagnostics = PhotoDiagnosticItem.trainingDiagnostics(
                        liveRaw, previous: self.previewDiagnostics
                    )
                    if !self.photoDiagnostics.contains(where: \.needsAttention) { self.showNeedsAttentionOnly = false }
                    self.log(.success, "Live training started (\(cfg.iterations) iters, \(snap.cameraCount) cameras, \(formatCount(Int(snap.gaussianCount))) initial pts)")
                    self.statusMessage = "Training live..."
                    self.bumpViewport()
                    self.scheduleTrainingBatch()
                } else {
                    self.trainingCancelToken = previousToken
                    let msg = startErr ?? "Failed to start training"
                    self.lastError = msg
                    self.stage = .configure
                    self.statusMessage = "Training failed to start"
                    self.log(.error, msg)
                }
            }
        }
    }

    func togglePauseTraining() {
        guard canPauseSplat else { return }
        isRunningTraining.toggle()
        updateWorkSleepAssertion()
        if !isRunningTraining {
            trainingEpoch &+= 1
            statusMessage = "Paused at iter \(snapshot.iteration)"
        } else {
            statusMessage = "Training live..."
            scheduleTrainingBatch()
        }
    }

    private func scheduleTrainingBatch() {
        guard isRunningTraining && !trainingBatchInFlight && !isLoadingScene && !isEvaluating && !isProcessingEdit else { return }
        trainingBatchInFlight = true
        let epoch = trainingEpoch
        let sessionEpoch = trainingSessionEpoch
        let eng = engine
        workerQueue.async { [weak self] in
            var stepErr: String?
            var snap: IGSTrainingSnapshot?
            do {
                snap = try eng.stepTrainingChecked(4)
            } catch {
                stepErr = error.localizedDescription
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.trainingBatchInFlight = false
                if let stepErr {
                    if epoch == self.trainingEpoch {
                        self.isRunningTraining = false
                        self.updateWorkSleepAssertion()
                        self.trainingEpoch &+= 1
                        self.lastError = "Training step failed: \(stepErr)"
                        self.statusMessage = "Training halted (error)"
                        self.log(.error, self.lastError!)
                    } else if self.isRunningTraining && !self.isLoadingScene && !self.isEvaluating && !self.isProcessingEdit {
                        self.scheduleTrainingBatch()
                    }
                    return
                }
                if sessionEpoch != self.trainingSessionEpoch {
                    if self.isRunningTraining && !self.isLoadingScene && !self.isEvaluating && !self.isProcessingEdit {
                        self.scheduleTrainingBatch()
                    }
                    return
                }
                guard let snap else { return }
                // A manual evaluation describes the iteration it ran on.
                if self.evalResult != nil && snap.iteration != self.snapshot.iteration { self.evalResult = nil }
                self.snapshot = snap
                if snap.lastEvalIter > self.lastRecordedEvalIter {
                    self.lastRecordedEvalIter = snap.lastEvalIter
                    self.evalCurveHistory.append(EvalCurveSample(
                        id: Int(snap.lastEvalIter),
                        iteration: Int(snap.lastEvalIter),
                        testPSNR: Double(snap.lastEvalPSNR),
                        testSSIM: Double(snap.lastEvalSSIM)
                    ))
                    self.log(.info, String(format: "[EVAL iter=%u] test_PSNR=%.2f dB · test_SSIM=%.4f",
                                           snap.lastEvalIter, snap.lastEvalPSNR, snap.lastEvalSSIM))
                }
                let now = CACurrentMediaTime()
                if now - self.lastChartSampleTime >= 0.06 || snap.isFinished {
                    self.lastChartSampleTime = now
                    self.sampleCounter += 1
                    self.metricsHistory.append(MetricSample(
                        id: self.sampleCounter,
                        iteration: Int(snap.iteration),
                        loss: Double(snap.loss),
                        psnr: Double(snap.psnr),
                        gaussians: Int(snap.gaussianCount),
                        elapsed: snap.elapsedSec
                    ))
                    if self.metricsHistory.count > 300 {
                        self.metricsHistory.removeFirst(self.metricsHistory.count - 300)
                    }
                    self.bumpViewport()
                }
                if snap.isFinished {
                    self.isRunningTraining = false
                    self.updateWorkSleepAssertion()
                    self.trainingEpoch &+= 1
                    self.hasFinishedTraining = true
                    self.statusMessage = String(format: "Finished %u iters in %.2fs (%.1f it/s)",
                                                snap.iteration, snap.elapsedSec, snap.itersPerSec)
                    self.log(.success, self.statusMessage)
                    // Any open "Stop training?" question no longer applies.
                    self.discardPrompt = nil
                    self.autosaveFinishedSplat()
                } else if self.isRunningTraining && !self.isLoadingScene && !self.isEvaluating && !self.isProcessingEdit {
                    self.scheduleTrainingBatch()
                }
            }
        }
    }

    func runEvaluation() {
        guard snapshot.isLiveTraining else { return }
        let wasRunning = isRunningTraining
        let evalSession = trainingSessionEpoch
        isRunningTraining = false
        trainingEpoch &+= 1
        isEvaluating = true
        statusMessage = "Evaluating Train/Test PSNR & SSIM..."
        let eng = engine
        workerQueue.async { [weak self] in
            var res: IGSEvalResult?
            var errMsg: String?
            do {
                res = try eng.evaluateSession()
            } catch {
                errMsg = error.localizedDescription
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                guard evalSession == self.trainingSessionEpoch else { return }
                self.isEvaluating = false
                if let res {
                    self.evalResult = res
                    self.statusMessage = String(format: "Test PSNR %.2f dB · SSIM %.4f", res.testPSNR, res.testSSIM)
                    self.log(.success, String(format: "Eval (%.2fs): Train %.2f dB / %.4f (%ld views) · Test %.2f dB / %.4f (%ld views)",
                                              res.elapsedSec, res.trainPSNR, res.trainSSIM, res.trainViews,
                                              res.testPSNR, res.testSSIM, res.testViews))
                } else {
                    self.lastError = errMsg ?? "Evaluation failed"
                    self.log(.error, self.lastError!)
                }
                if wasRunning && !self.snapshot.isFinished {
                    self.isRunningTraining = true
                    self.scheduleTrainingBatch()
                }
            }
        }
    }

    // MARK: - Live -> Edit Handoff & Edit Tools

    func requestFinishTrainingEarly() {
        requestHandoffToEdit(targetTab: .summary, autosave: true)
    }

    func requestHandoffToEdit(targetTab: ReadySidebarTab = .edit, autosave: Bool = false) {
        if snapshot.isLiveTraining && !snapshot.isFinished {
            let iter = Int(snapshot.iteration).formatted()
            let maxIter = Int(snapshot.maxIterations).formatted()
            let isSummary = (targetTab == .summary)
            let risk = DiscardRisk(
                title: isSummary ? "Finish training now?" : "Finish training early?",
                message: "Training is at \(iter) of \(maxIter) iterations. Finishing now stops training for good and keeps the current splat so you can view, edit, or export it.",
                confirmLabel: isSummary ? "Finish & Keep Splat" : "Finish & Edit",
                keepLabel: "Keep Training"
            )
            discardPrompt = DiscardPrompt(
                action: .handoffToEdit(targetTab: targetTab, autosave: autosave),
                risk: risk
            )
            return
        }
        handoffToEdit(targetTab: targetTab, autosave: autosave)
    }

    func handoffToEdit(targetTab: ReadySidebarTab = .edit, autosave: Bool = false) {
        guard snapshot.isLiveTraining else {
            readyTab = targetTab
            stage = .edit
            return
        }
        let wasFinished = snapshot.isFinished
        isRunningTraining = false
        updateWorkSleepAssertion()
        trainingEpoch &+= 1
        bumpSessionEpoch()
        isProcessingEdit = true
        statusMessage = autosave ? "Finishing training & keeping splat..." : "Handing off to Edit Scene..."
        let eng = engine
        workerQueue.async { [weak self] in
            var errMsg: String?
            do {
                try eng.handoffLiveToEdit()
            } catch {
                errMsg = error.localizedDescription
            }
            let snap = eng.currentSnapshot()
            let b = eng.sceneBounds()
            let photoPaths = eng.trainViewImagePaths()
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isProcessingEdit = false
                if errMsg == nil {
                    if !wasFinished { self.markSplatChanged() }
                    self.snapshot = snap
                    self.compactFP16 = snap.compactFP16
                    self.splitGT = false
                    self.trainPhotoPaths = photoPaths
                    self.applyBounds(b)
                    self.hasFinishedTraining = true
                    self.readyTab = targetTab
                    self.stage = (targetTab == .edit ? .edit : .train)
                    self.statusMessage = "Kept \(formatCount(Int(snap.aliveCount))) splats"
                    self.log(.success, wasFinished
                        ? "Handed off finished session to Edit Scene (3D Mip & 2DGS baked)"
                        : "Finished training early at \(Int(snap.aliveCount).formatted()) splats (ready to edit & export)")
                    if autosave && !wasFinished {
                        self.autosaveFinishedSplat()
                    }
                    self.bumpViewport()
                } else {
                    self.lastError = errMsg ?? "Handoff failed"
                    self.log(.error, self.lastError!)
                }
            }
        }
    }

    private func applyBounds(_ b: IGSSceneBounds, resetCropControls: Bool = true) {
        bounds = b
        if resetCropControls {
            cropMinX = b.minX; cropMinY = b.minY; cropMinZ = b.minZ
            cropMaxX = b.maxX; cropMaxY = b.maxY; cropMaxZ = b.maxZ
            sphereRadius = max(0.1, b.extent * 0.45)
            decimateEditTarget = max(1000, min(b.aliveCount, b.aliveCount / 2))
        }
        syncCropPreview()
    }

    func resetCropBox() {
        cropMinX = bounds.minX; cropMinY = bounds.minY; cropMinZ = bounds.minZ
        cropMaxX = bounds.maxX; cropMaxY = bounds.maxY; cropMaxZ = bounds.maxZ
        syncCropPreview()
    }

    func syncCropPreview() {
        let cx = 0.5 * (bounds.minX + bounds.maxX)
        let cy = 0.5 * (bounds.minY + bounds.maxY)
        let cz = 0.5 * (bounds.minZ + bounds.maxZ)
        let mode: Int
        let keep: Bool
        if snapshot.isEditing && readyTab == .edit {
            switch activeCropPreview {
            case .none:
                mode = 0; keep = true
            case .box:
                mode = 1; keep = keepInsideBox
            case .sphere:
                mode = 2; keep = keepInsideSphere
            }
        } else {
            mode = 0; keep = true
        }
        engine.setCropPreviewMode(
            mode,
            minX: cropMinX, minY: cropMinY, minZ: cropMinZ,
            maxX: cropMaxX, maxY: cropMaxY, maxZ: cropMaxZ,
            centerX: cx, centerY: cy, centerZ: cz,
            radius: sphereRadius,
            keepInside: keep
        )
        bumpViewport()
    }

    func toggleFP16() {
        guard !isLoadingScene, !snapshot.isLiveTraining else { return }
        let next = !compactFP16
        compactFP16 = next
        engine.setCompactFP16(next)
        snapshot = engine.currentSnapshot()
        showToast(next ? "Compact memory mode (FP16)" : "Full precision mode (FP32)")
        bumpViewport()
    }

    func applyBoxCrop() {
        guard snapshot.isEditing else { return }
        engine.cropBoxMinX(cropMinX, minY: cropMinY, minZ: cropMinZ,
                           maxX: cropMaxX, maxY: cropMaxY, maxZ: cropMaxZ,
                           keepInside: keepInsideBox)
        refreshAfterEdit("Box crop applied", resetCropControls: false)
    }

    func applySphereCrop() {
        guard snapshot.isEditing else { return }
        let cx = 0.5 * (bounds.minX + bounds.maxX)
        let cy = 0.5 * (bounds.minY + bounds.maxY)
        let cz = 0.5 * (bounds.minZ + bounds.maxZ)
        engine.cropSphereCenterX(cx, cy: cy, cz: cz, radius: sphereRadius, keepInside: keepInsideSphere)
        refreshAfterEdit("Sphere crop applied", resetCropControls: false)
    }

    func autoLevel() {
        guard snapshot.isEditing else { return }
        engine.autoLevelPCA()
        refreshAfterEdit("Auto-level applied")
    }

    func recenter() {
        guard snapshot.isEditing else { return }
        engine.recenterScene()
        refreshAfterEdit("Scene recentered")
    }

    func scaleScene(_ factor: Float) {
        guard snapshot.isEditing else { return }
        engine.scaleScene(by: factor)
        refreshAfterEdit(String(format: "Scaled %.2gx", factor))
    }

    func rotateScene(axis: Int, degrees: Float) {
        guard snapshot.isEditing else { return }
        engine.rotateSceneAxis(axis, degrees: degrees)
        let label = axis == 0 ? "Tilted" : (axis == 1 ? "Turned" : "Rolled")
        refreshAfterEdit("\(label) \(Int(degrees))°")
    }

    func decimateInPlace() {
        guard snapshot.isEditing else { return }
        isProcessingEdit = true
        let target = UInt32(max(100, decimateEditTarget))
        let eng = engine
        statusMessage = "GPU Morton decimating to \(formatCount(Int(target)))..."
        workerQueue.async { [weak self] in
            var errMsg: String?
            do {
                try eng.decimate(toCount: target)
            } catch {
                errMsg = error.localizedDescription
            }
            let snap = eng.currentSnapshot()
            let b = eng.sceneBounds()
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isProcessingEdit = false
                if errMsg == nil {
                    self.markSplatChanged()
                    self.snapshot = snap
                    self.applyBounds(b)
                    self.statusMessage = "Decimated to \(formatCount(Int(snap.aliveCount))) splats"
                    self.showToast(self.statusMessage)
                    self.log(.success, self.statusMessage)
                    self.bumpViewport()
                } else {
                    self.lastError = errMsg ?? "Decimation failed"
                    self.log(.error, self.lastError!)
                }
            }
        }
    }

    func undo() {
        guard snapshot.canUndo else { return }
        engine.undoEdit()
        refreshAfterEdit("Undo", resetCropControls: false)
    }

    func redo() {
        guard snapshot.canRedo else { return }
        engine.redoEdit()
        refreshAfterEdit("Redo", resetCropControls: false)
    }

    private func refreshAfterEdit(_ msg: String, resetCropControls: Bool = true) {
        markSplatChanged()
        snapshot = engine.currentSnapshot()
        applyBounds(engine.sceneBounds(), resetCropControls: resetCropControls)
        statusMessage = "\(msg) · \(formatCount(Int(snapshot.aliveCount))) alive"
        showToast(statusMessage)
        bumpViewport()
    }

    func saveSnapshotPNG() {
        guard hasScene && !isSparsePreviewOnly else { return }
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.png]
        panel.nameFieldStringValue = "\(exportSelection.baseName)_render.png"
        guard panel.runModal() == .OK, let url = panel.url else { return }
        let mode = renderMode
        let sc = splatScale
        let eng = engine
        workerQueue.async { [weak self] in
            var errMsg: String?
            do {
                try eng.saveViewportPNG(toPath: url.path, width: 1920, height: 1080,
                                        renderMode: mode, splatScale: sc)
            } catch {
                errMsg = error.localizedDescription
            }
            Task { @MainActor [weak self] in
                if errMsg == nil {
                    self?.log(.success, "Saved 1080p PNG snapshot to \(url.lastPathComponent)")
                    self?.statusMessage = "Saved \(url.lastPathComponent)"
                    self?.showToast("Saved \(url.lastPathComponent)")
                } else {
                    self?.lastError = errMsg ?? "PNG save failed"
                    self?.log(.error, self?.lastError ?? "PNG save failed")
                }
            }
        }
    }

    // MARK: - Exports

    private func resolvedExportTargets(sel: ExportJobSelection, base: String, baseDir: URL) -> [(label: String, path: String)] {
        var targets: [(String, String)] = []
        if sel.exportSOG { targets.append(("SOG v3", baseDir.appendingPathComponent("\(base).sog").path)) }
        if sel.exportSPZ { targets.append((IGSStudioEngine.spzExportLabel, baseDir.appendingPathComponent("\(base).spz").path)) }
        if sel.exportSplat { targets.append(("SPLAT", baseDir.appendingPathComponent("\(base).splat").path)) }
        if sel.exportPLY {
            if snapshot.isLiveTraining {
                for file in ExportJobSelection.checkpointTargets(in: baseDir, iteration: snapshot.iteration) {
                    targets.append(("PLY Checkpoint", file.path))
                }
            } else {
                targets.append(("PLY", baseDir.appendingPathComponent("\(base).ply").path))
            }
        }
        if sel.exportUSDZ { targets.append(("USDZ Mesh", baseDir.appendingPathComponent("\(base).usdz").path)) }
        if sel.exportGLB { targets.append(("GLB Mesh", baseDir.appendingPathComponent("\(base).glb").path)) }
        if sel.exportOBJ { targets.append(("OBJ Mesh", baseDir.appendingPathComponent("\(base).obj").path)) }
        if sel.exportMP4 { targets.append(("Turntable MP4", baseDir.appendingPathComponent("\(base)_turntable.mp4").path)) }
        return targets
    }

    func requestSelectedExports() {
        guard hasScene else {
            lastError = "No scene loaded to export."
            return
        }
        let sel = exportSelection
        let baseDir = URL(fileURLWithPath: sel.outputDir.isEmpty
            ? (probe?.recommendedOutputDir ?? NSHomeDirectory() + "/Desktop/PlinthSplat_Export")
            : sel.outputDir)
        let base = sel.baseName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "scene" : sel.baseName.trimmingCharacters(in: .whitespacesAndNewlines)
        let targets = resolvedExportTargets(sel: sel, base: base, baseDir: baseDir)
        guard !targets.isEmpty else {
            exportStatusText = "No formats selected"
            showToast("Select at least one export format", isError: true)
            return
        }
        let fm = FileManager.default
        let existing = targets.filter { fm.fileExists(atPath: $0.path) }.map { URL(fileURLWithPath: $0.path).lastPathComponent }
        if existing.isEmpty {
            runSelectedExports()
        } else {
            exportOverwritePrompt = ExportOverwritePrompt(
                existingNames: existing,
                folderName: baseDir.lastPathComponent,
                selection: sel
            )
        }
    }

    func confirmExportOverwrite() {
        guard let prompt = exportOverwritePrompt else { return }
        exportOverwritePrompt = nil
        runSelectedExports(selectionOverride: prompt.selection)
    }

    func confirmExportKeepBoth() {
        guard let prompt = exportOverwritePrompt else { return }
        exportOverwritePrompt = nil
        let sel = prompt.selection
        let baseDir = URL(fileURLWithPath: sel.outputDir.isEmpty
            ? (probe?.recommendedOutputDir ?? NSHomeDirectory() + "/Desktop/PlinthSplat_Export")
            : sel.outputDir)
        let origBase = sel.baseName.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "scene" : sel.baseName.trimmingCharacters(in: .whitespacesAndNewlines)
        let fm = FileManager.default
        var suffix = 2
        var uniqueBase = "\(origBase)_\(suffix)"
        while true {
            let targets = resolvedExportTargets(sel: sel, base: uniqueBase, baseDir: baseDir)
            let ckptDir = baseDir.appendingPathComponent("\(uniqueBase)_checkpoint", isDirectory: true)
            let collides = targets.contains { t in
                if snapshot.isLiveTraining && t.label == "PLY Checkpoint" {
                    return fm.fileExists(atPath: ckptDir.path)
                }
                return fm.fileExists(atPath: t.path)
            }
            if !collides { break }
            suffix += 1
            uniqueBase = "\(origBase)_\(suffix)"
        }
        let ckptOverride = snapshot.isLiveTraining ? baseDir.appendingPathComponent("\(uniqueBase)_checkpoint", isDirectory: true).path : nil
        runSelectedExports(selectionOverride: sel, baseNameOverride: uniqueBase, checkpointDirOverride: ckptOverride)
    }

    func runSelectedExports(
        selectionOverride: ExportJobSelection? = nil,
        baseNameOverride: String? = nil,
        checkpointDirOverride: String? = nil
    ) {
        guard hasScene else {
            lastError = "No scene loaded to export."
            return
        }
        let sel = selectionOverride ?? exportSelection
        let baseDir = URL(fileURLWithPath: sel.outputDir.isEmpty
            ? (probe?.recommendedOutputDir ?? NSHomeDirectory() + "/Desktop/PlinthSplat_Export")
            : sel.outputDir)
        let rawBase = baseNameOverride ?? sel.baseName
        let base = rawBase.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ? "scene" : rawBase.trimmingCharacters(in: .whitespacesAndNewlines)
        let isLive = snapshot.isLiveTraining

        isExporting = true
        updateWorkSleepAssertion()
        exportHadFailures = false
        lastError = nil
        exportStatusText = "Preparing export jobs..."
        let eng = engine
        let revision = splatRevision
        let cancelToken = NativePipelineCancelToken()
        exportCancelToken = cancelToken

        workerQueue.async { [weak self] in
            var jobs: [(String, () throws -> IGSExportResult)] = []
            let dec = UInt32(max(0, sel.decimateTarget))
            // These formats share one immutable revision and decimation target.
            // Keep the snapshot within this batch, including any preparation error.
            var prepared: Result<IGSExportSnapshot, Error>?
            func splats() throws -> IGSExportSnapshot {
                if let prepared { return try prepared.get() }
                let result = Result { try eng.prepareExport(decimateCount: dec) }
                prepared = result
                return try result.get()
            }

            if sel.exportSOG {
                let p = baseDir.appendingPathComponent("\(base).sog").path
                jobs.append(("SOG v3", {
                    try eng.exportSOG(toPath: p, paletteSize: UInt32(max(0, sel.sogPaletteSize)), snapshot: splats())
                }))
            }
            if sel.exportSPZ {
                let p = baseDir.appendingPathComponent("\(base).spz").path
                jobs.append((IGSStudioEngine.spzExportLabel, {
                    try eng.exportSPZ(toPath: p, fractionalBits: UInt8(sel.spzFractionalBits), snapshot: splats())
                }))
            }
            if sel.exportSplat {
                let p = baseDir.appendingPathComponent("\(base).splat").path
                jobs.append(("SPLAT", {
                    try eng.exportSplat(toPath: p, snapshot: splats())
                }))
            }
            let sharedJobCount = jobs.count
            if sel.exportPLY {
                let p = isLive
                    ? (checkpointDirOverride ?? baseDir.path)
                    : baseDir.appendingPathComponent("\(base).ply").path
                jobs.append((isLive ? "PLY Checkpoint" : "PLY", {
                    try eng.exportPLYCheckpoint(toDir: p)
                }))
            }

            let mcfg = IGSMeshExportConfig()
            mcfg.resolution = UInt32(max(64, sel.meshResolution))
            mcfg.maxViews = UInt32(max(8, sel.meshMaxViews))
            mcfg.targetFaces = UInt32(max(0, sel.meshTargetFaces))
            mcfg.bakeTexture = sel.meshBakeTexture
            mcfg.photoProject = sel.meshPhotoProject
            mcfg.photoViews = UInt32(max(4, sel.meshPhotoViews))
            mcfg.atlasRes = UInt32(max(512, sel.meshAtlasRes))

            for (label, ext, enabled) in [
                ("USDZ Mesh", "usdz", sel.exportUSDZ),
                ("GLB Mesh", "glb", sel.exportGLB),
                ("OBJ Mesh", "obj", sel.exportOBJ),
            ] where enabled {
                let p = baseDir.appendingPathComponent("\(base).\(ext)").path
                jobs.append((label, {
                    try eng.exportMesh(toPath: p, config: mcfg)
                }))
            }

            if sel.exportMP4 {
                let p = baseDir.appendingPathComponent("\(base)_turntable.mp4").path
                let h: UInt32 = sel.mp4Resolution >= 1080 ? 1080 : 720
                let w: UInt32 = sel.mp4Resolution >= 1080 ? 1920 : 1280
                let fps: UInt32 = 30
                let frames: UInt32 = UInt32(max(2, sel.mp4Seconds)) * fps
                jobs.append(("Turntable MP4", {
                    try eng.exportTurntableMP4(toPath: p, width: w, height: h, frames: frames, fps: fps)
                }))
            }

            // Formats that keep the whole splat; meshes, videos and decimated copies don't count as saved.
            let fullSplatLabels: Set<String> = dec == 0
                ? ["SOG v3", IGSStudioEngine.spzExportLabel, "SPLAT", "PLY Checkpoint", "PLY"]
                : ["PLY Checkpoint", "PLY"]
            var attempted = 0
            var savedFullSplat = false
            var failures: [(label: String, reason: String)] = []
            for (label, work) in jobs {
                if cancelToken.isCancelled { break }
                let jobNum = attempted + 1
                let totalJobs = jobs.count
                Task { @MainActor [weak self] in
                    guard let self, !cancelToken.isCancelled, self.exportCancelToken === cancelToken else { return }
                    self.exportStatusText = "Exporting \(label) (\(jobNum)/\(totalJobs))..."
                }
                do {
                    // Attribute snapshot preparation to the first format that needs it.
                    let start = ProcessInfo.processInfo.systemUptime
                    let r = try work()
                    let elapsed = ProcessInfo.processInfo.systemUptime - start
                    if fullSplatLabels.contains(label) { savedFullSplat = true }
                    let art = ExportArtifact(
                        format: label,
                        url: URL(fileURLWithPath: r.outputPath),
                        sizeBytes: r.fileSizeBytes,
                        elapsedSec: elapsed,
                        summary: r.summary,
                        timestamp: Date()
                    )
                    Task { @MainActor [weak self] in
                        guard let self, !cancelToken.isCancelled, self.exportCancelToken === cancelToken else { return }
                        self.artifacts.insert(art, at: 0)
                        self.log(.success, String(format: "Exported %@: %@ (%.2fs) — %@",
                                                  label, formatBytes(r.fileSizeBytes), elapsed, r.summary))
                    }
                } catch {
                    let reason = error.localizedDescription
                    failures.append((label, reason))
                    Task { @MainActor [weak self] in
                        self?.log(.error, "\(label) failed: \(reason)")
                    }
                }
                attempted += 1
                if attempted == sharedJobCount { prepared = nil }
            }

            Task { @MainActor [weak self] in
                guard let self, self.exportCancelToken === cancelToken else { return }
                self.isExporting = false
                self.updateWorkSleepAssertion()
                self.exportCancelToken = nil
                // Stopped because the scene was closed or replaced; its results no longer apply here.
                if cancelToken.isCancelled {
                    self.exportStatusText = ""
                    self.artifacts = []
                    return
                }
                self.exportHadFailures = !failures.isEmpty
                self.exportStatusText = Self.exportSummary(attempted: attempted, failed: failures.map(\.label))
                self.statusMessage = self.exportStatusText
                self.showToast(self.exportStatusText, isError: !failures.isEmpty, duration: 3.5)
                if !failures.isEmpty {
                    self.lastError = failures.map { "\($0.label): \($0.reason)" }.joined(separator: "\n\n")
                }
                if savedFullSplat && revision == self.splatRevision { self.hasUnsavedSplat = false }
                if failures.isEmpty && self.discardRisk == nil { self.discardPrompt = nil }
            }
        }
    }

    static func exportSummary(attempted: Int, failed: [String]) -> String {
        if attempted == 0 { return "No formats selected" }
        if failed.isEmpty { return "Completed \(attempted) export job\(attempted == 1 ? "" : "s")" }
        if failed.count == attempted { return attempted == 1 ? "Export failed" : "All \(attempted) exports failed" }
        return "Exported \(attempted - failed.count) of \(attempted). Failed: \(failed.joined(separator: ", "))"
    }

    func revealInFinder(_ url: URL) {
        NSWorkspace.shared.activateFileViewerSelecting([url])
    }

    func copyPath(_ url: URL) {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString(url.path, forType: .string)
        statusMessage = "Copied path"
        showToast("Copied path")
    }

    func previewArtifact(_ url: URL) {
        quickLook.preview(url: url)
    }

    // MARK: - Batch Queue (Wave 23)

    func pickBatchCaptures(captureMode: CaptureMode = .object, turntable: Bool = false) {
        let panel = NSOpenPanel()
        panel.canChooseFiles = true
        panel.canChooseDirectories = true
        panel.allowsMultipleSelection = true
        panel.message = "Select multiple Plinth capture folders, videos, or datasets"
        if panel.runModal() == .OK {
            addBatchItems(urls: panel.urls, captureMode: captureMode, turntable: turntable)
        }
    }

    func addBatchItems(urls: [URL], captureMode: CaptureMode = .object, turntable: Bool = false) {
        var used = Set(batchItems.map { $0.outputDir.lowercased() })
        for u in urls {
            var isDir: ObjCBool = false
            let dirExists = FileManager.default.fileExists(atPath: u.path, isDirectory: &isDir) && isDir.boolValue
            let base = dirExists
                ? u.path + "_plinth_splat"
                : u.deletingLastPathComponent().appendingPathComponent(Self.safeBaseName(for: u) + "_plinth_splat").path
            var candidate = base
            if used.contains(candidate.lowercased()) {
                let withExt = u.path + "_plinth_splat"
                candidate = withExt
            }
            var suffix = 2
            let stem = candidate
            while used.contains(candidate.lowercased()) {
                candidate = "\(stem)_\(suffix)"
                suffix += 1
            }
            used.insert(candidate.lowercased())
            batchItems.append(BatchQueueItem(
                url: u,
                name: u.lastPathComponent,
                outputDir: candidate,
                captureMode: captureMode,
                turntable: (captureMode == .object) && turntable
            ))
        }
    }

    func removeBatchItem(id: UUID) {
        batchItems.removeAll { $0.id == id }
    }

    func cancelBatchQueue() {
        batchCancelToken?.cancel()
    }

    private func postBatchNotification(succeeded: Int, failed: Int, cancelled: Int) {
        let summary: String
        if failed == 0 && cancelled == 0 {
            summary = "Finished \(succeeded) capture\(succeeded == 1 ? "" : "s")."
        } else {
            var parts: [String] = []
            if succeeded > 0 { parts.append("\(succeeded) done") }
            if failed > 0 { parts.append("\(failed) failed") }
            if cancelled > 0 { parts.append("\(cancelled) cancelled") }
            summary = parts.joined(separator: ", ") + "."
        }
        showToast("Batch Queue: \(summary)", isError: failed > 0, duration: 5.0)
        log(failed > 0 ? .warning : .success, "Batch Queue finished — \(summary)")
        NSApp.requestUserAttention(.informationalRequest)

        guard Bundle.main.bundleURL.pathExtension == "app" else { return }
        let content = UNMutableNotificationContent()
        content.title = "Plinth Splat Batch Complete"
        content.body = summary
        content.sound = .default
        let req = UNNotificationRequest(
            identifier: "plinth.batch.\(UUID().uuidString)",
            content: content,
            trigger: nil
        )
        UNUserNotificationCenter.current().add(req, withCompletionHandler: nil)
    }

    func runBatchQueue() {
        let preset = batchPreset
        let exportSOG = batchExportSOG
        let exportUSDZ = batchExportUSDZ
        let exportMP4 = batchExportMP4
        // Finished captures stay finished; failed and cancelled ones are tried again.
        let runnable = batchItems.indices.filter { batchItems[$0].status != .done }
        guard !isRunningBatch, !runnable.isEmpty else { return }
        for idx in runnable {
            batchItems[idx].status = .pending
            batchItems[idx].detail = "Queued"
            batchItems[idx].elapsedSec = 0
        }
        let token = NativePipelineCancelToken()
        batchCancelToken = token
        isRunningBatch = true
        if batchSleepActivity == nil {
            batchSleepActivity = ProcessInfo.processInfo.beginActivity(
                options: [.idleSystemSleepDisabled, .automaticTerminationDisabled],
                reason: "Plinth Splat is running a batch queue"
            )
        }
        if Bundle.main.bundleURL.pathExtension == "app" {
            UNUserNotificationCenter.current().requestAuthorization(options: [.alert, .sound]) { _, _ in }
        }
        let itemsSnapshot = batchItems
        let basePreprocess = { () -> PreprocessOptions in
            var options = preprocess
            options.videoTrim = nil  // A trim belongs to just the open movie.
            return options
        }()

        batchQueue.async { [weak self] in
            var succeeded = 0
            var failed = 0
            var cancelledCount = 0
            for idx in runnable {
                if token.isCancelled {
                    cancelledCount += 1
                    Task { @MainActor [weak self] in
                        guard let self, idx < self.batchItems.count else { return }
                        self.batchItems[idx].status = .cancelled
                        self.batchItems[idx].detail = "Cancelled"
                    }
                    continue
                }
                let item = itemsSnapshot[idx]
                let t0 = Date()
                Task { @MainActor [weak self] in
                    guard let self, idx < self.batchItems.count else { return }
                    self.batchItems[idx].status = .running
                    self.batchItems[idx].detail = "Preparing capture…"
                }
                do {
                    let outURL = URL(fileURLWithPath: item.outputDir, isDirectory: true)
                    try FileManager.default.createDirectory(at: outURL, withIntermediateDirectories: true)
                    let probe = IGSStudioEngine.probeInput(atPath: item.url.path)
                    var datasetURL = item.url
                    var depthsDir = ""
                    var masksDir = ""
                    var depthMode: UInt32 = 3
                    var hasGravity = probe.hasGravity
                    if probe.isVideo || probe.isUnposedImages {
                        var pp = basePreprocess
                        pp.autoMaskMode = (item.captureMode == .object) ? .on : .off
                        pp.turntableMode = (item.captureMode == .object) && item.turntable
                        let prep = try NativeCapturePipeline.runNativePreparation(
                            src: item.url,
                            outDir: outURL,
                            probeKind: probe.kind,
                            isVideo: probe.isVideo,
                            preprocess: pp,
                            explicitMasksDir: (item.captureMode == .environment) ? "none" : "",
                            invertMasks: false,
                            cancelToken: token,
                            onStatus: { msg in
                                Task { @MainActor [weak self] in
                                    guard let self, idx < self.batchItems.count else { return }
                                    self.batchItems[idx].detail = msg
                                }
                            },
                            onLog: { _ in }
                        )
                        if prep.needsPythonNeuralFallback {
                            throw NativePipelineError.message("SfM under-registered (\(prep.fallbackReason ?? "few views"))")
                        }
                        datasetURL = prep.datasetDir
                        depthsDir = prep.depthsDir?.path ?? ""
                        masksDir = (item.captureMode == .object) ? (prep.masksDir?.path ?? "") : "none"
                        hasGravity = prep.hasGravity
                        switch prep.depthMode ?? "pearson_disp" {
                        case "inv": depthMode = 0
                        case "metric": depthMode = 1
                        case "pearson": depthMode = 2
                        default: depthMode = 3
                        }
                    } else if item.captureMode == .object && !probe.hasMasks {
                        let backend: MaskBackend
                        if basePreprocess.maskBackend == .birefnet,
                           NativeCoreMLRunner.findCoreMLModel(
                               explicit: basePreprocess.maskCoremlPath,
                               envKey: "PLINTH_BIREFNET_COREML",
                               defaultNames: ["BiRefNet.mlpackage", "BiRefNet.mlmodelc", "birefnet.mlpackage", "birefnet.mlmodelc"]
                           ) != nil {
                            backend = .birefnet
                        } else {
                            backend = .appleVision
                        }
                        let mURL = try NativeCoreMLRunner.generateMasks(
                            datasetURL: item.url,
                            outDir: outURL,
                            backend: backend,
                            coremlPath: backend == .birefnet ? basePreprocess.maskCoremlPath : "",
                            resolution: basePreprocess.maskRes,
                            threshold: basePreprocess.maskThreshold,
                            dilatePx: basePreprocess.maskDilatePx,
                            erodePx: basePreprocess.maskErodePx,
                            soft: false,
                            shouldCancel: { token.isCancelled },
                            onProgress: { _, _, msg in
                                Task { @MainActor [weak self] in
                                    guard let self, idx < self.batchItems.count else { return }
                                    self.batchItems[idx].detail = msg
                                }
                            }
                        )
                        masksDir = mURL.path
                    } else if item.captureMode == .environment {
                        masksDir = "none"
                    }

                    if token.isCancelled { throw NativePipelineError.message("Cancelled") }
                    var tp = TrainingParams()
                    tp.apply(preset)
                    tp.exifExposure = true
                    tp.visualHullCull = (item.captureMode == .object)
                    if hasGravity { tp.gravityReg = 0.02 }

                    let metallibURL = Bundle.main.executableURL?.deletingLastPathComponent().appendingPathComponent("instantgs_metal.metallib")
                    let batchEngine = try IGSStudioEngine(metallibPath: metallibURL?.path)
                    let cfg = IGSTrainConfig()
                    cfg.shouldCancel = { token.isCancelled }
                    cfg.sourcePath = datasetURL.path
                    cfg.outputDir = outURL.appendingPathComponent("model").path
                    cfg.iterations = UInt32(tp.iterations)
                    cfg.resolution = Int32(tp.resolution)
                    cfg.maxGaussians = tp.maxGaussians
                    cfg.evalSplit = tp.evalSplit
                    cfg.progressive = tp.progressive
                    cfg.useMipSplatting = tp.useMipSplatting
                    cfg.useBilaGrid = tp.useBilaGrid
                    cfg.use2DGS = tp.use2DGS
                    cfg.lambdaOpacityReg = Float(tp.lambdaOpacityReg)
                    cfg.lambdaNormal = Float(tp.lambdaNormal)
                    cfg.lambdaDistort = Float(tp.lambdaDistort)
                    cfg.useMCMC = tp.useMCMC
                    cfg.applyStrategies(tp.strategies)
                    cfg.mcmcCap = UInt32(tp.mcmcCap)
                    cfg.mcmcGradWeight = Float(tp.mcmcGradWeight)
                    cfg.depthsDir = depthsDir
                    cfg.depthMode = depthMode
                    cfg.lambdaDepth = Float(depthsDir.isEmpty ? 0.0 : tp.lambdaDepth)
                    cfg.masksDir = masksDir
                    cfg.useSSIM11x11 = tp.useSSIM11x11
                    cfg.annealCompactBox = tp.annealCompactBox
                    cfg.qualityPreset = UInt32(tp.qualityPreset)
                    cfg.emaFinal = tp.emaFinal
                    cfg.optPP = tp.optPP
                    cfg.exifExposure = tp.exifExposure
                    cfg.transparentBackground = item.captureMode == .object && tp.transparentBackground
                    cfg.visualHullCull = tp.visualHullCull
                    cfg.gravityReg = Float(tp.gravityReg)

                    try batchEngine.startTraining(with: cfg)
                    let total = UInt32(tp.iterations)
                    var cur: UInt32 = 0
                    while cur < total && !token.isCancelled {
                        let snap = try batchEngine.stepTrainingChecked(25)
                        let stepIter = snap.iteration
                        let stepPSNR = snap.psnr
                        cur = stepIter
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Training \(stepIter)/\(total) (\(String(format: "%.1f", stepPSNR)) dB)…"
                        }
                    }
                    if token.isCancelled { throw NativePipelineError.message("Cancelled") }

                    let base = Self.safeBaseName(for: item.url)
                    if exportSOG {
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Exporting SOG v3…"
                        }
                        _ = try batchEngine.exportSOG(toPath: outURL.appendingPathComponent("\(base).sog").path, paletteSize: 0, decimateCount: 0)
                    }
                    if exportUSDZ {
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Exporting USDZ mesh…"
                        }
                        let mcfg = IGSMeshExportConfig()
                        mcfg.resolution = 192; mcfg.maxViews = 48; mcfg.targetFaces = 40_000
                        mcfg.bakeTexture = true; mcfg.photoProject = true; mcfg.photoViews = 32; mcfg.atlasRes = 2048
                        _ = try batchEngine.exportMesh(toPath: outURL.appendingPathComponent("\(base).usdz").path, config: mcfg)
                    }
                    if exportMP4 {
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Rendering 360° turntable MP4…"
                        }
                        _ = try batchEngine.exportTurntableMP4(toPath: outURL.appendingPathComponent("\(base)_turntable.mp4").path, width: 1280, height: 720, frames: 120, fps: 30)
                    }
                    if !exportSOG && !exportUSDZ && !exportMP4 {
                        Task { @MainActor [weak self] in
                            guard let self, idx < self.batchItems.count else { return }
                            self.batchItems[idx].detail = "Saving PLY checkpoint…"
                        }
                        _ = try batchEngine.exportPLYCheckpoint(toDir: outURL.path)
                    }
                    batchEngine.closeScene()
                    let dt = Date().timeIntervalSince(t0)
                    succeeded += 1
                    Task { @MainActor [weak self] in
                        guard let self, idx < self.batchItems.count else { return }
                        self.batchItems[idx].status = .done
                        self.batchItems[idx].elapsedSec = dt
                        self.batchItems[idx].detail = "Saved to \(outURL.lastPathComponent)"
                    }
                } catch {
                    let dt = Date().timeIntervalSince(t0)
                    let cancelled = token.isCancelled
                    if cancelled { cancelledCount += 1 } else { failed += 1 }
                    Task { @MainActor [weak self] in
                        guard let self, idx < self.batchItems.count else { return }
                        self.batchItems[idx].status = cancelled ? .cancelled : .failed
                        self.batchItems[idx].elapsedSec = dt
                        self.batchItems[idx].detail = cancelled ? "Cancelled" : error.localizedDescription
                    }
                }
            }
            Task { @MainActor [weak self] in
                guard let self else { return }
                self.isRunningBatch = false
                self.batchCancelToken = nil
                if let act = self.batchSleepActivity {
                    ProcessInfo.processInfo.endActivity(act)
                    self.batchSleepActivity = nil
                }
                self.postBatchNotification(succeeded: succeeded, failed: failed, cancelled: cancelledCount)
            }
        }
    }
}

// MARK: - Projects and reusable source cameras

extension StudioViewModel {
    var canSaveStudioProject: Bool {
        guard hasScene, !isSparsePreviewOnly, !isLoadingScene, !isPreprocessing, !isEvaluating,
              !isExporting, !isAutosaving, !isProcessingEdit, !isRunningTraining else { return false }
        if snapshot.isLiveTraining { return snapshot.iteration > 0 && currentTraining != nil && !trainingBatchInFlight }
        // An unchanged reopened checkpoint already has its optimizer on disk.
        return isReadyPhase && openedProject?.training == nil
    }

    var canContinueStudioProject: Bool {
        openedProject?.training != nil && isReadyPhase && !hasUnsavedSplat && !isProcessingEdit &&
            !isAutosaving && !isExporting
    }

    private func drainSaveWaiters() {
        let waiters = autosaveWaiters
        autosaveWaiters = []
        waiters.forEach { $0() }
        if !quitConfirmed, let pending = pendingDiscardAction {
            pendingDiscardAction = nil
            requestDiscard(pending)
        }
    }

    func saveStudioProject() {
        guard canSaveStudioProject else { return }
        let training = snapshot.isLiveTraining ? currentTraining : nil
        let panel = NSSavePanel()
        panel.allowedContentTypes = [.plinthProject]
        panel.nameFieldStringValue = (inputName as NSString).deletingPathExtension + ".plinthsplat"
        panel.message = training == nil
            ? "Save the current scene and any cameras for editing and export. This copy won’t include training history."
            : "Save the splat, cameras, training settings and optimizer. Keep the prepared dataset to continue training later."
        guard panel.runModal() == .OK, let url = panel.url, canSaveStudioProject else { return }
        let project = StudioProject(iteration: training == nil ? 0 : Int(snapshot.iteration), training: training)
        let eng = engine
        let revision = splatRevision
        // Use the autosave queue so quitting or replacing the scene waits for publication.
        isAutosaving = true
        saveStatus = "Saving project…"
        workerQueue.async {
            let result = Result {
                try project.write(to: url) { stage in try eng.writeProjectModel(to: stage.path) }
            }
            Task { @MainActor in
                self.saveStatus = nil
                self.isAutosaving = false
                switch result {
                case .success:
                    if revision == self.splatRevision { self.setSplatSaved() }
                    self.recordRecent(url: url, kind: "PlinthProject")
                    self.showToast("Saved \(url.lastPathComponent)")
                    self.log(.success, "Saved project at \(url.path)")
                case .failure(let error):
                    self.lastError = error.localizedDescription
                }
                self.drainSaveWaiters()
            }
        }
    }

    func continueStudioProject() {
        guard canContinueStudioProject, let project = openedProject,
              let training = project.training, let url = selectedURL else { return }
        let panel = NSOpenPanel()
        panel.canChooseDirectories = true
        panel.canChooseFiles = true
        panel.allowedContentTypes = [.folder, .json]
        panel.prompt = "Use Dataset"
        panel.message = "Select the prepared dataset used at iteration \(project.iteration.formatted()).\n\(training.dataset)"
        let previous = URL(fileURLWithPath: training.dataset)
        panel.directoryURL = previous.hasDirectoryPath ? previous : previous.deletingLastPathComponent()
        guard panel.runModal() == .OK, let source = panel.url else { return }
        let input = IGSStudioEngine.probeInput(atPath: source.path)
        guard !input.isTrainedScene, !input.isUnposedImages, !input.isVideo, input.kind != "Unknown" else {
            lastError = "Choose the original prepared dataset with its camera poses."
            return
        }
        do {
            let settings = try project.resumeSettings(in: url, dataset: source, output: input.recommendedOutputDir)
            ingest(url: source)
            applyCaptureMode(training.mode)
            params = settings
            showToast("Resuming from iteration \(project.iteration.formatted()). Review settings before starting.")
        } catch {
            lastError = error.localizedDescription
        }
    }

    var canSaveCameras: Bool {
        cameraSource != nil && !isAutosaving && !isPreprocessing && !isLoadingScene &&
            !isRunningTraining && !trainingBatchInFlight && !isProcessingEdit
    }

    func saveCameras() {
        guard let source = cameraSource, canSaveCameras else { return }
        let panel = NSSavePanel()
        panel.nameFieldStringValue = inputName + " Cameras"
        panel.message = "Save the source COLMAP reconstruction in a new folder. Keep the matching photos separately."
        panel.prompt = "Save Cameras"
        guard panel.runModal() == .OK, let url = panel.url, canSaveCameras else { return }
        isAutosaving = true
        saveStatus = "Saving cameras…"
        workerQueue.async {
            let result = Result { try CameraExport.save(source: source, to: url) }
            Task { @MainActor in
                self.saveStatus = nil
                self.isAutosaving = false
                defer { self.drainSaveWaiters() }
                switch result {
                case .success:
                    self.showToast("Saved COLMAP cameras in \(url.lastPathComponent)")
                case .failure(let error):
                    self.lastError = error.localizedDescription
                }
            }
        }
    }
}
