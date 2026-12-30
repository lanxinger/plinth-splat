import SwiftUI

struct ImagePreparationPicker: View {
    @Binding var options: PreprocessOptions

    var body: some View {
        PlinthSegmentedPicker(
            selection: Binding<ImagePreparationPreset?>(
                get: { options.imagePreparationPreset },
                set: { if let preset = $0 { options.apply(preset) } }
            ),
            items: ImagePreparationPreset.allCases.map(Optional.some),
            label: { $0?.rawValue ?? "" },
            fitLabels: true
        )
        .accessibilityLabel("Image Preparation")
    }
}

struct ConfigureInspectorView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var showAdvanced = false
    @State private var showCalibrationSection = false
    @State private var showPoseSection = false
    @State private var showDepthMaskSection = false
    @State private var showTrainingSection = false
    @State private var showExpertSection = false
    @State private var licensePromptKind: CoreMLModelKind? = nil

    private var usesSuppliedCameras: Bool {
        vm.preprocess.canReuseReconstruction && vm.probe?.reconstructionKind.isEmpty == false
    }

    var body: some View {
        let pr = vm.probe
        let isUnposedOrVideo = (pr?.isVideo == true || pr?.isUnposedImages == true)
        let supportsTurntable = isUnposedOrVideo || pr?.kind == "PlinthQuickScan"
        let hasMasks = pr.map {
            let explicit = vm.params.masksDir.trimmingCharacters(in: .whitespacesAndNewlines)
            if explicit == "none" { return false }
            return $0.hasMasks || !vm.effectiveMasksDirForPreview(probe: $0).isEmpty
        } ?? !vm.preprocessedMasksDir.isEmpty

        VStack(alignment: .leading, spacing: 14) {
            // Header
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    PlinthLogoView(size: 22, style: .badge)
                    Text(headerTitle)
                        .font(PlinthDesign.titleFont(18))
                        .foregroundStyle(PlinthDesign.text)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                if let pr {
                    Text(pr.detailSummary)
                        .font(PlinthDesign.bodyFont(11.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                }
            }

            // Scrollable settings
            ScrollView {
                VStack(alignment: .leading, spacing: 16) {
                    // Capture Type (Object vs Environment, with Turntable option under Object)
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Capture Type")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        PlinthSegmentedPicker(
                            selection: Binding(
                                get: { vm.captureMode },
                                set: { vm.applyCaptureMode($0) }
                            ),
                            items: Array(CaptureMode.allCases),
                            label: { $0.title }
                        )
                        .disabled(vm.isPreprocessing)
                        gossamerNote(vm.captureMode.description)

                        if vm.captureMode == .object {
                            VStack(alignment: .leading, spacing: 6) {
                                Toggle("Turntable capture", isOn: $vm.preprocess.turntableMode)
                                    .font(PlinthDesign.bodyMediumFont(12))
                                    .disabled(!supportsTurntable || vm.isPreprocessing)
                                if !supportsTurntable {
                                    gossamerNote("Already posed — foreground masks applied during training.")
                                } else if usesSuppliedCameras {
                                    gossamerNote("Uses the supplied camera poses. Turntable capture estimates new poses from foreground masks.")
                                } else if vm.preprocess.turntableMode {
                                    gossamerNote("Aligns the foreground using masks. Fast tries Metal Alignment first.")
                                } else {
                                    gossamerNote("Uses full background to align photos, then masks during training.")
                                }

                                Toggle("Train transparent background", isOn: $vm.params.transparentBackground)
                                    .font(PlinthDesign.bodyMediumFont(12))
                                    .disabled(!vm.objectMasksEnabled || vm.isPreprocessing)
                                gossamerNote(vm.objectMasksEnabled
                                    ? "Uses masks to train opacity. Turn off to ignore pixels outside the subject."
                                    : "Enable masks in Masking & Depth to train opacity.")
                            }
                            .padding(.top, 2)
                        }
                    }

                    if isUnposedOrVideo || vm.captureMode == .object {
                        VStack(alignment: .leading, spacing: 6) {
                            if isUnposedOrVideo {
                                HStack {
                                    Text("Image Preparation")
                                        .font(PlinthDesign.titleFont(13))
                                        .foregroundStyle(PlinthDesign.text)
                                    if vm.preprocess.imagePreparationPreset == nil {
                                        PlinthBadge(text: "Custom")
                                    }
                                }
                                ImagePreparationPicker(options: $vm.preprocess)
                                    .disabled(vm.isPreprocessing)
                                gossamerNote(preparationDescription)
                                if let pr, pr.isUnposedImages, !pr.reconstructionPath.isEmpty {
                                    suppliedCameras(pr)
                                }
                            }
                            if vm.captureMode == .object {
                                maskPreviewControls(hasMasks: hasMasks)
                            }
                        }
                    }

                    VStack(alignment: .leading, spacing: 6) {
                        Text("Training Quality")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        PlinthSegmentedPicker(
                            selection: Binding(
                                get: { vm.params.preset },
                                set: { vm.params.apply($0) }
                            ),
                            items: Array(TrainingPreset.allCases),
                            label: { $0.title }
                        )
                        gossamerNote(dynamicQualityDescription)
                    }

                    // Video Frames (only when input is video)
                    if pr?.isVideo == true {
                        VStack(alignment: .leading, spacing: 6) {
                            HStack {
                                Text("Video Frames")
                                    .font(PlinthDesign.titleFont(13))
                                    .foregroundStyle(PlinthDesign.text)
                                Spacer()
                                Text("\(vm.preprocess.maxFrames)")
                                    .font(PlinthDesign.monoFont(11.5))
                                    .foregroundStyle(PlinthDesign.secondaryText)
                            }
                            Slider(
                                value: Binding(
                                    get: { Double(min(400, max(20, vm.preprocess.maxFrames))) },
                                    set: { vm.preprocess.maxFrames = Int($0) }
                                ),
                                in: 20...400,
                                step: 10
                            )
                            gossamerNote("Motion-spaced sharp frames extracted from video.")
                        }
                    }

                    if let pr, isUnposedOrVideo && showsTopLevelLensProjection {
                        VStack(alignment: .leading, spacing: 6) {
                            Text("Lens Projection")
                                .font(PlinthDesign.titleFont(13))
                                .foregroundStyle(PlinthDesign.text)
                            PlinthSegmentedPicker(
                                selection: $vm.preprocess.lensMode,
                                items: Array(LensMode.allCases),
                                label: { $0.title }
                            )
                            .disabled(vm.isPreprocessing)
                            if !pr.projectionNote.isEmpty {
                                gossamerNote(pr.projectionNote)
                            }
                        }
                    }

                    if vm.hasReusableAlignment {
                        HStack(spacing: 6) {
                            Image(systemName: "checkmark.circle.fill")
                                .foregroundStyle(PlinthDesign.success)
                            Text("Reusing existing photo alignment unless alignment settings change.")
                                .font(PlinthDesign.bodyFont(11))
                                .foregroundStyle(PlinthDesign.secondaryText)
                        }
                    }

                    if let pr, pr.viewCount > 0 && pr.viewCount < 50 {
                        gossamerNote("With fewer than 50 photos, parts of the scene may be missing or blurry.")
                    }

                    Divider()

                    // Single collapsed Advanced Settings group preserving all power-user controls
                    DisclosureGroup("Advanced Settings", isExpanded: $showAdvanced) {
                        VStack(alignment: .leading, spacing: 12) {
                            Button {
                                vm.openModelsSheet()
                            } label: {
                                Label("Manage Models & Add-ons…", systemImage: "square.and.arrow.down")
                            }
                            .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))

                            DisclosureGroup("Resolution & Calibration", isExpanded: $showCalibrationSection) {
                                calibrationControls
                                    .padding(.top, 6)
                            }
                            .font(PlinthDesign.bodyMediumFont(11.5))
                            .foregroundStyle(PlinthDesign.text)

                            if isUnposedOrVideo || pr?.kind == "PlinthQuickScan" {
                                DisclosureGroup("Pose Estimation (SfM / Neural)", isExpanded: $showPoseSection) {
                                    poseEstimationControls
                                        .padding(.top, 6)
                                }
                                .font(PlinthDesign.bodyMediumFont(11.5))
                                .foregroundStyle(PlinthDesign.text)
                            }

                            if pr != nil && pr?.isTrainedScene == false {
                                DisclosureGroup("Masking & Depth", isExpanded: $showDepthMaskSection) {
                                    maskingAndDepthControls
                                        .padding(.top, 6)
                                }
                                .font(PlinthDesign.bodyMediumFont(11.5))
                                .foregroundStyle(PlinthDesign.text)
                            }

                            DisclosureGroup("Training & Geometry", isExpanded: $showTrainingSection) {
                                trainingControls
                                    .padding(.top, 6)
                            }
                            .font(PlinthDesign.bodyMediumFont(11.5))
                            .foregroundStyle(PlinthDesign.text)

                            DisclosureGroup("Expert Tuning", isExpanded: $showExpertSection) {
                                expertControls
                                    .padding(.top, 6)
                            }
                            .font(PlinthDesign.bodyMediumFont(11.5))
                            .foregroundStyle(PlinthDesign.text)

                            Divider()

                            Button("Reset Settings to Defaults") {
                                vm.resetPreferencesToDefaults()
                            }
                            .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                        }
                        .padding(.top, 8)
                    }
                    .font(PlinthDesign.bodyMediumFont(11.5))
                    .foregroundStyle(PlinthDesign.text)
                }
                .frame(maxWidth: .infinity, alignment: .leading)
                .padding(.trailing, 2)
            }
            .scrollBounceBehavior(.basedOnSize)

            // Pinned bottom actions
            VStack(spacing: 8) {
                if let err = vm.lastError {
                    Text(err)
                        .font(PlinthDesign.bodyFont(11))
                        .foregroundStyle(PlinthDesign.coral)
                        .lineLimit(2)
                        .frame(maxWidth: .infinity, alignment: .leading)
                }

                Button(primaryButtonTitle) {
                    vm.startTraining()
                }
                .buttonStyle(PlinthPrimaryButtonStyle(fullWidth: true))
                .keyboardShortcut(.defaultAction)
                .disabled(vm.selectedURL == nil || vm.probe == nil || vm.probe?.kind == "Unknown" || vm.isLoadingScene || vm.isPreprocessing)

                if vm.isPreprocessing {
                    Button("Cancel", role: .destructive) {
                        vm.cancelPreprocess()
                    }
                    .buttonStyle(PlinthDestructiveButtonStyle(compact: true, fullWidth: true))
                }

                Button {
                    vm.openPanelForInput()
                } label: {
                    Text("Change Input")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthTextButtonStyle())
                .disabled(vm.isPreprocessing)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
        .sheet(item: $licensePromptKind) { kind in
            ModelLicenseSheet(
                kind: kind,
                onCopyLocalExport: kind == .vggtmu ? {
                    vm.copyCommand(VGGTMuRunner.localExportCommand, label: kind.displayName)
                } : nil,
                onAccept: {
                    licensePromptKind = nil
                    vm.acceptLicenseAndDownload(kind)
                },
                onCancel: {
                    licensePromptKind = nil
                }
            )
        }
    }

    private var headerTitle: String {
        guard let pr = vm.probe else { return "Configure" }
        if pr.viewCount > 0 && !pr.isVideo {
            return "\(pr.viewCount.formatted()) \(pr.viewCount == 1 ? "photo" : "photos")"
        }
        return URL(fileURLWithPath: pr.path).lastPathComponent
    }

    private var imageSizeNote: String {
        switch vm.params.resolution {
        case TrainingParams.previewResolution: return "Up to half size, with the longer edge capped at 1,600 px."
        case 4: return "Quarter resolution on each axis."
        case 2: return "Balanced speed and detail at half resolution."
        case 1: return "Full native resolution for sharpest results."
        default: return "Caps image width at 1,600 px automatically."
        }
    }

    private func maskPreviewControls(hasMasks: Bool) -> some View {
        VStack(alignment: .leading, spacing: 6) {
            Button {
                vm.runBiRefNetAutoMaskOnly()
            } label: {
                Text(vm.isPreprocessing
                    ? "Generating Masks…"
                    : (hasMasks ? "Regenerate Masks" : "Preview Masks"))
            }
            .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
            .disabled(vm.isPreprocessing || vm.probe?.isVideo == true || vm.snapshot.isLiveTraining || vm.isRunningTraining || vm.isLoadingScene)

            if hasMasks {
                let readyText = vm.lastMaskBackendLabel.isEmpty
                    ? "Masks ready"
                    : "Masks ready (\(vm.lastMaskBackendLabel))"
                Label(readyText, systemImage: "checkmark.circle.fill")
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(PlinthDesign.success)
            }

            if (vm.preprocess.maskBackend == .birefnet && !vm.hasBiRefNetCoreML) || vm.isDownloadingBiRefNet {
                modelDownloadControl(for: .biRefNet)
            }
        }
    }

    private func suppliedCameras(_ probe: IGSProbeResult) -> some View {
        let valid = !probe.reconstructionKind.isEmpty
        let transforms = probe.reconstructionPath.hasSuffix(".json")
        let source = URL(fileURLWithPath: probe.reconstructionPath, isDirectory: !transforms)
        let blocker = vm.preprocess.cameraReuseBlocker
        return VStack(alignment: .leading, spacing: 4) {
            HStack {
                if !valid {
                    Label("Can’t reuse camera files", systemImage: "exclamationmark.triangle.fill")
                        .foregroundStyle(PlinthDesign.warning)
                } else if blocker != nil {
                    Label("\(probe.reconstructionKind) cameras unused", systemImage: "camera.viewfinder")
                } else {
                    Toggle("Reuse \(probe.reconstructionKind) cameras", isOn: $vm.preprocess.reuseReconstruction)
                        .disabled(vm.isPreprocessing)
                }
                Spacer()
                Button {
                    vm.revealInFinder(source)
                } label: {
                    Label("Show cameras in Finder", systemImage: "folder")
                        .labelStyle(.iconOnly)
                }
                .buttonStyle(.plain)
                .help("Show in Finder · \(probe.reconstructionPath)")
            }
            .font(PlinthDesign.bodyMediumFont(12))
            if !valid {
                gossamerNote(transforms
                    ? "Check that the transforms file has a valid pose for every photo."
                    : "Check the COLMAP point cloud, camera data, photo names and dimensions.")
            } else if let blocker {
                gossamerNote("\(blocker) to reuse cameras for \(probe.reconstructionViews.formatted()) photos.")
            } else {
                gossamerNote(vm.preprocess.reuseReconstruction
                    ? "Camera poses match \(probe.reconstructionViews.formatted()) photos."
                    : "Studio will estimate camera poses again.")
            }
        }
    }

    private var preparationDescription: String {
        let p = vm.preprocess
        guard let preset = p.imagePreparationPreset else {
            return "Using the individual options in Advanced Settings."
        }
        var details = [String]()
        if let probe = vm.probe, !usesSuppliedCameras {
            let wide = p.lensMode == .fisheye || p.lensMode == .equirectangular ||
                (p.lensMode == .auto && ["fisheye", "equirectangular"].contains(probe.projectionKind))
            let count = p.photoMaxFrames > 0 ? min(p.photoMaxFrames, probe.viewCount) : probe.viewCount
            let prefersDesktop = count > 128 && (vm.localTools["colmap_metal"] == true || vm.localTools["colmap"] == true)
            if !prefersDesktop && p.canLimitVisionMatching(imageCount: count, ordered: probe.isVideo, isWideRig: wide) {
                details.append(preset.reduceMatching ? "Faster matching" : "Full matching")
            } else {
                details.append("Auto alignment")
            }
        }
        if vm.captureMode == .object && vm.objectMasksEnabled && p.autoMaskMode != .off {
            if vm.params.alphaMasks || (!vm.params.masksDir.isEmpty && vm.params.masksDir != vm.preprocessedMasksDir) {
                details.append("Supplied masks")
            } else {
                details.append(p.maskBackend == .birefnet && vm.hasBiRefNetCoreML ? "BiRefNet masks" : "Apple Vision masks")
            }
        }
        if vm.probe?.hasSensorDepth == true {
            details.append("Sensor depth")
        } else if p.monoDepthMode == .off {
            details.append("DA3 off")
        } else {
            details.append(vm.hasDA3CoreML ? "DA3 if needed" : "DA3 unavailable")
        }
        return details.joined(separator: " · ")
    }

    private var dynamicQualityDescription: String {
        let iterStr = vm.params.iterations.formatted()
        let resLabel: String = {
            switch vm.params.resolution {
            case TrainingParams.previewResolution: return "preview size"
            case 4: return "quarter res"
            case 2: return "half res"
            case 1: return "full res"
            default: return "auto res"
            }
        }()
        let isCustomized = vm.params.iterations != vm.params.preset.defaultIterations ||
            vm.params.resolution != vm.params.preset.defaultResolution
        let needsAlign = (vm.probe?.isVideo == true || vm.probe?.isUnposedImages == true) && !vm.hasReusableAlignment && !usesSuppliedCameras
        let est = estimatedTimeRange(needsAlign: needsAlign)
        let prefix = isCustomized ? "Custom" : vm.params.preset.title
        let limit = vm.params.maxGaussians > 0 ? " · \(vm.params.maxGaussians.formatted()) splat growth limit" : ""
        return "\(prefix) · \(iterStr) iterations at \(resLabel)\(limit) · \(est)."
    }

    private func estimatedTimeRange(needsAlign: Bool) -> String {
        let baseTrainMin: Double
        if vm.params.iterations <= 4_000 {
            baseTrainMin = vm.params.resolution == 1 ? 1.5 : 0.75
        } else if vm.params.iterations <= 16_000 {
            baseTrainMin = vm.params.resolution == 1 ? 5.0 : 2.5
        } else {
            baseTrainMin = vm.params.resolution == 1 ? 10.0 : 5.0
        }
        let alignExtra = needsAlign ? 1.5 : 0.0
        let lo = max(1, Int((baseTrainMin * 0.7 + alignExtra * 0.6).rounded()))
        let hi = max(lo + 1, Int((baseTrainMin * 1.6 + alignExtra * 1.8).rounded(.up)))
        return "about \(lo)–\(hi) min"
    }

    private var primaryButtonTitle: String {
        if vm.hasReusableAlignment { return "Make Splat" }
        if vm.probe?.isVideo == true { return "Extract & Make Splat" }
        if let probe = vm.probe, probe.isUnposedImages {
            if usesSuppliedCameras { return "Make Splat" }
            return "Pose & Make Splat"
        }
        return "Make Splat"
    }

    private var showsTopLevelLensProjection: Bool {
        guard let pr = vm.probe else { return false }
        return pr.projectionKind == "equirectangular" || pr.projectionKind == "fisheye" || pr.projectionKind == "unsupported"
    }

    @ViewBuilder
    private var calibrationControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            gossamerChoice(
                "Image Size",
                $vm.params.resolution,
                [TrainingParams.previewResolution, 4, 2, 1, -1],
                imageSizeNote
            ) { r in
                switch r {
                case TrainingParams.previewResolution: return "Preview"
                case 4: return "Quarter"
                case 2: return "Half"
                case 1: return "Full"
                default: return "Auto"
                }
            }

            if (vm.probe?.isVideo == true || vm.probe?.isUnposedImages == true) && !showsTopLevelLensProjection {
                VStack(alignment: .leading, spacing: 4) {
                    Text("Lens Projection")
                        .font(PlinthDesign.bodyMediumFont(11))
                        .foregroundStyle(PlinthDesign.secondaryText)
                    PlinthSegmentedPicker(
                        selection: $vm.preprocess.lensMode,
                        items: Array(LensMode.allCases),
                        label: { $0.title }
                    )
                    .disabled(vm.isPreprocessing)
                }
            }

            Toggle("Match Color", isOn: $vm.params.colorMatch)
                .font(PlinthDesign.bodyFont(11))
            gossamerNote("Evens out exposure and white balance between photos.")

            Toggle("Refine Principal Point", isOn: $vm.params.optPP)
                .font(PlinthDesign.bodyFont(11))
            gossamerNote("Refines per-camera optical center (cx, cy) within ±1%.")

            Toggle("EXIF Exposure Compensation", isOn: $vm.params.exifExposure)
                .font(PlinthDesign.bodyFont(11))
            gossamerNote("Normalizes exposure drift across iOS photos using EV100 EXIF tags.")

            Divider()

            Text("Output Directory")
                .font(PlinthDesign.bodyMediumFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            TextField("Output path", text: $vm.params.outputDir)
                .plinthTextFieldStyle(compact: true)
            Button("Choose Folder…") {
                vm.chooseOutputFolder(forExport: false)
            }
            .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
        }
    }

    @ViewBuilder
    private var poseEstimationControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            if vm.probe?.kind == "PlinthQuickScan" && vm.localTools["colmap_sparse"] == true {
                Toggle("Refine ARKit Poses", isOn: $vm.preprocess.refineQuickScanPoses)
                    .font(.caption.weight(.medium))
                gossamerNote("Runs Metal SIFT bundle adjustment on ARKit poses before training.")
                Divider()
            }

            if vm.probe?.isVideo == true {
                HStack {
                    Text("Sample FPS")
                        .font(PlinthDesign.bodyFont(11))
                    Spacer()
                    Text(String(format: "%.1f", vm.preprocess.videoFPS))
                        .font(PlinthDesign.monoFont(11))
                }
                Slider(value: $vm.preprocess.videoFPS, in: 0.5...6.0, step: 0.5)
                Divider()
            }

            Picker("Backend", selection: $vm.preprocess.poseBackend) {
                ForEach(PoseBackend.allCases) { b in
                    Text(b.title).tag(b)
                }
            }
            .font(.caption)

            if vm.preprocess.poseBackend == .auto {
                if let probe = vm.probe, probe.isUnposedImages,
                   probe.reconstructionKind.isEmpty || vm.preprocess.cameraReuseBlocker != nil {
                    Toggle("Reuse existing cameras", isOn: $vm.preprocess.reuseReconstruction)
                        .disabled(vm.isPreprocessing)
                    if let blocker = vm.preprocess.cameraReuseBlocker {
                        gossamerNote("Reuse this session’s alignment if available. \(blocker) to reuse camera files.")
                    } else {
                        gossamerNote("Use a matching reconstruction or a previous solve from this output folder. Turn off to estimate the cameras again.")
                    }
                }
                gossamerNote("Fast tries \(PoseBackend.alignmentName) on 16–256 stills when its weights are installed. Turntable captures use foreground masks. Video and wide-lens rigs keep their dedicated workflows.")
            }

            if vm.preprocess.poseBackend == .gossamer ||
                (vm.preprocess.poseBackend == .auto && vm.preprocess.imagePreparationPreset == .fast && vm.probe?.isUnposedImages == true) {
                modelDownloadControl(for: .gossamer)
                gossamerNote("COLMAP retries automatically if alignment fails or the geometry is weak. Coverage requires all photos below 16, all but one for 16–19, and at least 95% for larger sets. A higher minimum always applies.")
            }

            if vm.preprocess.poseBackend == .vggtmuHybrid {
                modelDownloadControl(for: .vggtmu)
            }

            if vm.probe != nil && vm.probe!.viewCount > 0 && vm.probe!.viewCount <= 16 {
                gossamerNote("Sparse capture (≤ 16 photos): consider VGGT-μ Hybrid, DA3-Pose, or VGGT-1B for glossy or low-texture objects.")
            }

            if vm.preprocess.poseBackend == .auto || vm.preprocess.poseBackend == .colmapSparse ||
                vm.preprocess.poseBackend == .vggtmuHybrid ||
                vm.preprocess.poseBackend == .colmapMetal || vm.preprocess.poseBackend == .glomap ||
                vm.preprocess.poseBackend == .colmap {
                Picker("Camera Model", selection: $vm.preprocess.sfmCameraModel) {
                    ForEach(SfMCameraModel.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .font(.caption)

                Picker("Matcher", selection: $vm.preprocess.sfmMatcher) {
                    ForEach(SfMMatcher.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .font(.caption)

                if vm.probe?.isUnposedImages == true,
                   vm.preprocess.poseBackend == .auto || vm.preprocess.poseBackend == .colmapSparse,
                   vm.preprocess.sfmMatcher == .auto || vm.preprocess.sfmMatcher == .visionPairs {
                    Toggle("Limit Vision to 12 neighbors", isOn: $vm.preprocess.limitVisionPairs)
                        .font(.caption)
                    Toggle("Limit SIFT to 4,096 features", isOn: $vm.preprocess.limitSIFTFeatures)
                        .font(.caption)
                    gossamerNote("These limits apply to built-in COLMAP on 33–256 standard photos. Turntable and wide-lens captures use full matching.")
                }

                Toggle("Shared Camera Intrinsics", isOn: $vm.preprocess.sfmSharedIntrinsics)
                    .font(.caption)

                if vm.preprocess.sfmSharedIntrinsics {
                    Toggle("Multi-Lens EXIF Grouping", isOn: $vm.preprocess.sfmMultiLensGrouping)
                        .font(.caption)
                }

                Toggle("In-SfM Principal Point (cx, cy)", isOn: $vm.preprocess.sfmRefinePrincipalPoint)
                    .font(.caption)

                Toggle("Outlier Pose Retry", isOn: $vm.preprocess.sfmPoseRetry)
                    .font(.caption)
            }

            if vm.preprocess.poseBackend == .da3 || vm.preprocess.poseBackend == .vggt {
                TextField("Model override (optional)", text: $vm.preprocess.neuralModel)
                    .plinthTextFieldStyle(compact: true)
                Stepper("Init Points: \(formatCount(vm.preprocess.neuralMaxPoints))",
                        value: $vm.preprocess.neuralMaxPoints, in: 20_000...500_000, step: 20_000)
                    .font(.caption)
            }

            if vm.probe?.isUnposedImages == true {
                Toggle("Drop Blurry Outlier Photos", isOn: $vm.preprocess.sfmBlurFilter)
                    .font(.caption)
                Stepper("Photo Limit: \(vm.preprocess.photoMaxFrames == 0 ? "All" : "\(vm.preprocess.photoMaxFrames)")",
                        value: $vm.preprocess.photoMaxFrames, in: 0...400, step: 25)
                    .font(.caption)
            }

            HStack(spacing: 8) {
                toolLabel("Native", available: vm.localTools["native_pipeline"] ?? true)
                toolLabel("Metal SfM", available: vm.localTools["colmap_sparse"] == true)
                toolLabel("colmap-metal", available: vm.localTools["colmap_metal"] == true)
                toolLabel("Vision", available: vm.localTools["vision_mask"] ?? true)
            }
        }
    }

    @ViewBuilder
    private var maskingAndDepthControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            Text("Auto-Masking")
                .font(PlinthDesign.bodyMediumFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            PlinthSegmentedPicker(
                selection: $vm.preprocess.maskBackend,
                items: Array(MaskBackend.allCases),
                label: { $0.title },
                compact: true
            )
            gossamerNote(
                vm.preprocess.maskBackend == .birefnet
                    ? "High-precision BiRefNet matting (CoreML .mlpackage when set, else PyTorch MPS, or Apple Vision fallback)."
                    : "Built-in macOS Vision foreground masking on Apple Neural Engine — fast, zero downloads, zero Python."
            )
            if vm.captureMode != .object && vm.preprocess.maskBackend == .birefnet && (!vm.hasBiRefNetCoreML || vm.isDownloadingBiRefNet) {
                modelDownloadControl(for: .biRefNet)
            }
            if vm.probe?.isVideo == true || vm.probe?.isUnposedImages == true {
                Picker("Auto-Mask", selection: $vm.preprocess.autoMaskMode) {
                    ForEach(AutoMaskMode.allCases) { m in
                        Text(m.title).tag(m)
                    }
                }
                .font(PlinthDesign.bodyFont(11))
            }
            if vm.preprocess.maskBackend == .birefnet {
                Picker("Preset", selection: $vm.preprocess.maskPreset) {
                    ForEach(BiRefNetPreset.allCases) { p in
                        Text(p.title).tag(p)
                    }
                }
                .font(PlinthDesign.bodyFont(11))
                .onChange(of: vm.preprocess.maskPreset) { _, newPreset in
                    vm.preprocess.maskModel = newPreset.rawValue
                    vm.preprocess.maskRes = newPreset.recommendedRes
                }
                Text("Mask Resolution")
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(PlinthDesign.secondaryText)
                PlinthSegmentedPicker(
                    selection: $vm.preprocess.maskRes,
                    items: [512, 1024, 2048],
                    label: { "\($0)" },
                    compact: true
                )
            }
            HStack {
                Text("Threshold")
                    .font(PlinthDesign.bodyFont(11))
                Spacer()
                Text(String(format: "%.2f", vm.preprocess.maskThreshold))
                    .font(PlinthDesign.monoFont(11))
            }
            Slider(value: $vm.preprocess.maskThreshold, in: 0.05...0.95, step: 0.05)
            Stepper("Dilate: \(vm.preprocess.maskDilatePx) px", value: $vm.preprocess.maskDilatePx, in: 0...16)
                .font(PlinthDesign.bodyFont(11))
            Stepper("Erode: \(vm.preprocess.maskErodePx) px", value: $vm.preprocess.maskErodePx, in: 0...16)
                .font(PlinthDesign.bodyFont(11))
            Text("Masks Folder")
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            TextField("Blank = auto, 'none' = off", text: $vm.params.masksDir)
                .plinthTextFieldStyle(compact: true)
            Toggle("Alpha Channel Masks", isOn: $vm.params.alphaMasks)
                .font(PlinthDesign.bodyFont(11))
            Toggle("Invert Masks", isOn: $vm.params.invertMasks)
                .font(PlinthDesign.bodyFont(11))
            Toggle(vm.trainsTransparentBackground ? "Filter Initial Points" : "Visual-Hull Floater Culling",
                   isOn: $vm.params.visualHullCull)
                .font(PlinthDesign.bodyFont(11))
            gossamerNote(vm.trainsTransparentBackground
                ? "Checks starting points against masks from multiple photos once, at the start of training."
                : "Prunes background floaters outside masked silhouettes during training.")
            if vm.captureMode != .object && !vm.preprocessedMasksDir.isEmpty {
                let readyName = vm.lastMaskBackendLabel.isEmpty ? "Foreground" : vm.lastMaskBackendLabel
                Label("\(readyName) masks ready", systemImage: "checkmark.circle.fill")
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(PlinthDesign.success)
            }
            if vm.captureMode != .object && vm.probe?.isVideo == false && vm.probe?.isUnposedImages == false {
                Button {
                    vm.runBiRefNetAutoMaskOnly()
                } label: {
                    let backendName = vm.preprocess.maskBackend.title
                    let label = vm.isPreprocessing
                        ? "Running \(backendName)…"
                        : (vm.preprocessedMasksDir.isEmpty ? "Generate \(backendName) Masks" : "Regenerate \(backendName) Masks")
                    Label(label, systemImage: "sparkles")
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                .disabled(vm.isPreprocessing || vm.snapshot.isLiveTraining || vm.isRunningTraining || vm.isLoadingScene)
            }

            Divider()

            Text("Zero-LiDAR Depth (DA3)")
                .font(PlinthDesign.bodyMediumFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            Picker("Mode", selection: $vm.preprocess.monoDepthMode) {
                ForEach(MonoDepthMode.allCases) { m in
                    Text(m.title).tag(m)
                }
            }
            .font(PlinthDesign.bodyFont(11))
            if !vm.hasDA3CoreML || vm.isDownloading(.da3Depth) {
                modelDownloadControl(for: .da3Depth)
            } else {
                Label("Depth Anything 3 CoreML ready", systemImage: "cpu")
                    .font(PlinthDesign.bodyFont(10.5))
                    .foregroundStyle(PlinthDesign.secondaryText)
            }
            if !vm.preprocessedDepthsDir.isEmpty {
                Label("Depth maps ready", systemImage: "checkmark.circle.fill")
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(PlinthDesign.success)
            } else if vm.probe?.isVideo == false && vm.probe?.isUnposedImages == false {
                Button {
                    vm.runDA3MonoDepthOnly()
                } label: {
                    Label(vm.isPreprocessing ? "Running DA3…" : "Generate DA3 Depths", systemImage: "sparkles")
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                .disabled(vm.isPreprocessing || vm.snapshot.isLiveTraining || vm.isRunningTraining || vm.isLoadingScene)
            }

            Divider()

            Toggle("Depth Supervision", isOn: $vm.params.useDepthSupervision)
                .font(PlinthDesign.bodyFont(11))
            if vm.params.useDepthSupervision {
                Picker("Depth Mode", selection: $vm.params.depthMode) {
                    Text("Inverse").tag(0)
                    Text("Metric (m)").tag(1)
                    Text("Pearson").tag(2)
                    Text("Pearson Disp").tag(3)
                }
                .font(PlinthDesign.bodyFont(11))
                HStack {
                    Text("Weight (λ_depth)")
                        .font(PlinthDesign.bodyFont(11))
                    Spacer()
                    Text(String(format: "%.2f", vm.params.lambdaDepth))
                        .font(PlinthDesign.monoFont(11))
                }
                Slider(value: $vm.params.lambdaDepth, in: 0.01...1.0, step: 0.01)
                Text("Depths Folder")
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(PlinthDesign.secondaryText)
                TextField("Blank = auto", text: $vm.params.depthsDir)
                    .plinthTextFieldStyle(compact: true)
                HStack {
                    Text("Depth Scale (0 = auto)")
                        .font(PlinthDesign.bodyFont(11))
                    Spacer()
                    TextField("0", value: $vm.params.depthScale, format: .number)
                        .plinthTextFieldStyle(compact: true)
                        .frame(width: 72)
                }
            }
        }
    }

    @ViewBuilder
    private var trainingControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Text("Iterations")
                    .font(PlinthDesign.bodyFont(11))
                Spacer()
                Text("\(vm.params.iterations)")
                    .font(PlinthDesign.monoFont(11))
            }
            Slider(
                value: Binding(
                    get: { Double(vm.params.iterations) },
                    set: { vm.params.iterations = Int($0) }
                ),
                in: 500...30_000,
                step: 500
            )

            Text("Training Schedule")
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            PlinthSegmentedPicker(
                selection: $vm.params.qualityPreset,
                items: [0, 1, 2],
                label: { $0 == 0 ? "Auto" : ($0 == 1 ? "Fast" : "Quality") },
                compact: true
            )

            Text("View-Dependent Lighting (SH)")
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            PlinthSegmentedPicker(
                selection: $vm.params.maxSHDegree,
                items: [0, 1, 2, 3, 4],
                label: { "SH \($0)" },
                compact: true
            )
            .help("Choose the maximum degree for view-dependent color. SH 4 captures finer changes with viewing angle and uses 60% more memory for these coefficients than SH 3.")

            Toggle("Hold out test photos (every 8th)", isOn: $vm.params.evalSplit)
                .font(PlinthDesign.bodyFont(11))
                .help("Measure new views at the end of training. Held-out photos can still help estimate the cameras. A dataset’s own test split takes precedence.")
            Toggle("Progressive Mips", isOn: $vm.params.progressive)
                .font(PlinthDesign.bodyFont(11))
            Toggle("White Background", isOn: $vm.params.whiteBackground)
                .font(PlinthDesign.bodyFont(11))

            Divider()

            Toggle("Mip-Splatting Anti-Aliasing", isOn: $vm.params.useMipSplatting)
                .font(PlinthDesign.bodyFont(11))
            Toggle("PPISP Camera ISP (Exposure, Vignette & Tone)", isOn: Binding(
                get: { vm.params.usePPISP },
                set: { on in
                    vm.params.usePPISP = on
                    if on {
                        vm.params.useBilaGrid = false
                        vm.params.useAppearance = false
                    }
                }
            ))
            .font(PlinthDesign.bodyFont(11))
            Toggle("Bilateral Grid Exposure", isOn: Binding(
                get: { vm.params.useBilaGrid },
                set: { on in
                    vm.params.useBilaGrid = on
                    if on { vm.params.usePPISP = false }
                }
            ))
            .font(PlinthDesign.bodyFont(11))
            Toggle("Per-View Affine Appearance", isOn: Binding(
                get: { vm.params.useAppearance },
                set: { on in
                    vm.params.useAppearance = on
                    if on { vm.params.usePPISP = false }
                }
            ))
            .font(PlinthDesign.bodyFont(11))

            Toggle("Joint Camera Pose (SE3)", isOn: $vm.params.optPoses)
                .font(PlinthDesign.bodyMediumFont(11))
            if vm.params.optPoses {
                HStack {
                    Text("Pose LR")
                        .font(PlinthDesign.bodyFont(11))
                    Spacer()
                    Text(String(format: "%.1e", vm.params.poseLR))
                        .font(PlinthDesign.monoFont(11))
                }
                Slider(value: $vm.params.poseLR, in: 1e-5...1e-3, step: 1e-5)
                Stepper("Start Iter: \(vm.params.poseFromIter)",
                        value: $vm.params.poseFromIter, in: 0...1000, step: 50)
                    .font(PlinthDesign.bodyFont(11))
                HStack {
                    Text("Pose Prior Reg")
                        .font(PlinthDesign.bodyFont(11))
                    Spacer()
                    Text(String(format: "%.1e", vm.params.poseReg))
                        .font(PlinthDesign.monoFont(11))
                }
                Slider(value: $vm.params.poseReg, in: 0.0...1e-2, step: 1e-4)
                if vm.probe?.hasGravity == true {
                    HStack {
                        Text("Gravity Prior")
                            .font(PlinthDesign.bodyFont(11))
                        Spacer()
                        Text(String(format: "%.3f", vm.params.gravityReg))
                            .font(PlinthDesign.monoFont(11))
                    }
                    Slider(value: $vm.params.gravityReg, in: 0.0...0.2, step: 0.005)
                }
            }

            Divider()

            Toggle("2DGS Planar Surface Disks", isOn: $vm.params.use2DGS)
                .font(PlinthDesign.bodyMediumFont(11))
            if vm.params.use2DGS {
                HStack {
                    Text("Normal Weight (λ_n)")
                        .font(PlinthDesign.bodyFont(11))
                    Spacer()
                    Text(String(format: "%.3f", vm.params.lambdaNormal))
                        .font(PlinthDesign.monoFont(11))
                }
                Slider(value: $vm.params.lambdaNormal, in: 0.0...0.2, step: 0.005)
                HStack {
                    Text("Depth Distortion (L2)")
                        .font(PlinthDesign.bodyFont(11))
                    Spacer()
                    Text(String(format: "%.1f", vm.params.lambdaDistort))
                        .font(PlinthDesign.monoFont(11))
                }
                Slider(value: $vm.params.lambdaDistort, in: 0.0...10.0, step: 0.5)
            }

            Toggle("Gradient-Weighted 3DGS-MCMC", isOn: $vm.params.useMCMC)
                .font(PlinthDesign.bodyMediumFont(11))
            if vm.params.useMCMC {
                Stepper("Splat Cap: \(formatCount(vm.params.mcmcCap))", value: $vm.params.mcmcCap, in: 25_000...1_000_000, step: 25_000)
                    .font(PlinthDesign.bodyFont(11))
                HStack {
                    Text("Gradient Weight")
                        .font(PlinthDesign.bodyFont(11))
                    Spacer()
                    Text(String(format: "%.2f", vm.params.mcmcGradWeight))
                        .font(PlinthDesign.monoFont(11))
                }
                Slider(value: $vm.params.mcmcGradWeight, in: 0.0...2.0, step: 0.1)
            }

            Divider()

            Toggle("Lens Undistortion", isOn: $vm.params.undistort)
                .font(PlinthDesign.bodyFont(11))
        }
    }

    @ViewBuilder
    private var expertControls: some View {
        VStack(alignment: .leading, spacing: 10) {
            if !vm.params.useMCMC {
                Toggle("Shuffle Camera Passes", isOn: $vm.params.strategies.shuffleViews)
                    .font(PlinthDesign.bodyFont(11))
                    .help("Visit each training photo once per pass in random order. Start a new pass when resolution changes.")
                Toggle("Optimizer-Guided Pruning", isOn: $vm.params.strategies.optimizerPruning)
                    .font(PlinthDesign.bodyFont(11))
                    .help("Free up to 2% of splats at each early refinement using opacity gradient history. Can remove fine detail.")
                Toggle("Multi-View Error Refinement", isOn: $vm.params.strategies.multiviewError)
                    .font(PlinthDesign.bodyFont(11))
                    .help("Prioritize splitting splats where at least two training photos show high color error.")
            }
            Toggle("11×11 Gaussian D-SSIM", isOn: $vm.params.useSSIM11x11)
                .font(PlinthDesign.bodyFont(11))
            Toggle("Tail Annealing (cbm → 1.0)", isOn: $vm.params.annealCompactBox)
                .font(PlinthDesign.bodyFont(11))
            Toggle("Final-Quarter Scale/Opacity EMA", isOn: $vm.params.emaFinal)
                .font(PlinthDesign.bodyFont(11))
            Toggle("Native Principal Point (cx, cy)", isOn: $vm.params.nativePrincipalPoint)
                .font(PlinthDesign.bodyFont(11))
            Stepper("Image Cache: \(vm.params.lowVramMB == 0 ? "Auto" : "\(vm.params.lowVramMB) MB")",
                    value: $vm.params.lowVramMB, in: 0...4096, step: 256)
                .font(PlinthDesign.bodyFont(11))
                .help("Auto can store prepared photos temporarily on disk for large COLMAP scenes. Set a size to reload full-resolution photos from the originals instead.")
            HStack {
                Text("Opacity Reg (λ_op)")
                    .font(PlinthDesign.bodyFont(11))
                Spacer()
                Text(String(format: "%.4f", vm.params.lambdaOpacityReg))
                    .font(PlinthDesign.monoFont(11))
            }
            Slider(value: $vm.params.lambdaOpacityReg, in: 0.0...0.05, step: 0.0005)
            Stepper("Batch Size: \(vm.params.batchSize == 0 ? "Auto" : "\(vm.params.batchSize)")",
                    value: $vm.params.batchSize, in: 0...8, step: 1)
                .font(PlinthDesign.bodyFont(11))
            Stepper("Test Eval: \(vm.params.evalEvery == 0 ? "Final only" : "every \(vm.params.evalEvery)")",
                    value: $vm.params.evalEvery, in: 0...5000, step: 250)
                .font(PlinthDesign.bodyFont(11))
                .disabled(!vm.params.evalSplit)

            Divider()

            Text("BiRefNet Model ID")
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            TextField("Model ID", text: $vm.preprocess.maskModel)
                .plinthTextFieldStyle(compact: true)
            Text("BiRefNet CoreML Bundle")
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            HStack(spacing: 6) {
                TextField("Optional .mlpackage path", text: $vm.preprocess.maskCoremlPath)
                    .plinthTextFieldStyle(compact: true)
                    .onChange(of: vm.preprocess.maskCoremlPath) { _, _ in
                        vm.refreshBiRefNetAvailability()
                    }
                Button("Choose…") { vm.pickCoreMLModel(forMask: true) }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
            }

            Text("Depth Model ID")
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            TextField("Model ID", text: $vm.preprocess.depthModel)
                .plinthTextFieldStyle(compact: true)
            Text("Depth CoreML Bundle")
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            HStack(spacing: 6) {
                TextField("Optional .mlpackage path", text: $vm.preprocess.coremlPath)
                    .plinthTextFieldStyle(compact: true)
                    .onChange(of: vm.preprocess.coremlPath) { _, _ in
                        vm.refreshModelAvailability()
                    }
                Button("Choose…") { vm.pickCoreMLModel(forMask: false) }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
            }

            Divider()

            Toggle("Save Optimizer State for Resume", isOn: $vm.params.saveResume)
                .font(PlinthDesign.bodyFont(11))
            Text("Resume Checkpoint")
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
            HStack(spacing: 6) {
                TextField("Resume folder or .ply", text: $vm.params.resumePath)
                    .plinthTextFieldStyle(compact: true)
                Button("Browse…") {
                    vm.chooseResumeCheckpoint()
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
            }
        }
    }

    @ViewBuilder
    private func modelDownloadControl(for kind: CoreMLModelKind) -> some View {
        let dl = vm.downloadState(for: kind)
        let isInstalled = vm.installedModels[kind] != nil
        if dl.isDownloading {
            VStack(alignment: .leading, spacing: 4) {
                ProgressView(value: min(max(dl.progress, 0), 1))
                    .tint(PlinthDesign.purple)
                HStack(spacing: 6) {
                    Text(dl.status.isEmpty ? "Downloading \(kind.displayName)…" : dl.status)
                        .font(PlinthDesign.bodyFont(10.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                        .lineLimit(1)
                        .truncationMode(.tail)
                    Spacer()
                    Button("Cancel") {
                        vm.cancelModelDownload(kind)
                    }
                    .buttonStyle(PlinthToolbarButtonStyle())
                }
            }
        } else if !isInstalled {
            VStack(alignment: .leading, spacing: 3) {
                Button {
                    if kind.requiresLicenseAcceptance {
                        licensePromptKind = kind
                    } else {
                        vm.downloadModel(kind)
                    }
                } label: {
                    Label(
                        kind.requiresLicenseAcceptance
                            ? "Review Terms & Download (\(kind.archiveSizeMB) MB)"
                            : "Download \(kind.displayName) (\(kind.archiveSizeMB) MB)",
                        systemImage: kind.requiresLicenseAcceptance ? "doc.text.magnifyingglass" : "arrow.down.circle"
                    )
                    .frame(maxWidth: .infinity)
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                .disabled(vm.isPreprocessing)
                if kind == .biRefNet {
                    gossamerNote("Optional — uses Apple Vision until downloaded.")
                } else if kind == .gossamer {
                    gossamerNote("Optional camera weights for the Metal solver. Photos stay on this Mac.")
                } else if kind == .da3Depth {
                    gossamerNote("Optional — adds zero-LiDAR depth supervision on-device.")
                } else {
                    gossamerNote("MIT + Meta DINOv3 License — rough cameras on ≤ 100 keyframes (≤ 256 photos via Vision + SfM).")
                }
            }
        } else {
            if kind == .vggtmu {
                gossamerNote("VGGT-μ CoreML ready (zero-Python): rough cameras on up to 100 keyframes (up to 256 photos via Vision + incremental SfM) → joint BA.")
            } else {
                Label("\(kind.displayName) ready", systemImage: "cpu")
                    .font(PlinthDesign.bodyFont(10.5))
                    .foregroundStyle(PlinthDesign.secondaryText)
            }
        }
    }

    private func toolLabel(_ name: String, available: Bool) -> some View {
        Label(name, systemImage: available ? "checkmark.circle.fill" : "minus.circle")
            .font(PlinthDesign.bodyFont(10.5))
            .foregroundStyle(available ? PlinthDesign.success : PlinthDesign.secondaryText)
    }
}
