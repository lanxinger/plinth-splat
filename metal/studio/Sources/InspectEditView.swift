import SwiftUI

struct ReadySidebarView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let s = vm.snapshot
        let isOpenedScene = (vm.probe?.isTrainedScene == true)

        VStack(alignment: .leading, spacing: 14) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    PlinthLogoView(size: 22, style: .badge)
                    Text(isOpenedScene ? (s.sceneName.isEmpty ? "Scene Ready" : s.sceneName) : "Your splat is ready")
                        .font(PlinthDesign.titleFont(18))
                        .foregroundStyle(PlinthDesign.text)
                        .lineLimit(1)
                        .truncationMode(.middle)
                }
                let trainCount = Int(s.cameraCount)
                let testCount = Int(s.testCameraCount)
                let totalPhotos = max(trainCount + testCount, vm.probe?.viewCount ?? 0, vm.photoDiagnostics.count, vm.displayPhotoPaths.count)
                if totalPhotos > 0 && !isOpenedScene {
                    let photoLine = testCount > 0
                        ? "\(Int(s.aliveCount).formatted()) splats from \(totalPhotos.formatted()) photos (\(testCount) held out for test)"
                        : "\(Int(s.aliveCount).formatted()) splats from \(totalPhotos.formatted()) photos"
                    Text(photoLine)
                        .font(PlinthDesign.bodyFont(11.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                } else {
                    Text("\(Int(s.aliveCount).formatted()) splats")
                        .font(PlinthDesign.bodyFont(11.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                }
                if !isOpenedScene {
                    Text(vm.activeModeSummary)
                        .font(PlinthDesign.bodyFont(11))
                        .foregroundStyle(PlinthDesign.secondaryText)
                }
            }

            PlinthSegmentedPicker(
                selection: $vm.readyTab,
                items: Array(ReadySidebarTab.allCases),
                label: { $0.rawValue }
            )
            .onChange(of: vm.readyTab) { _, tab in
                if tab == .edit && vm.snapshot.isLiveTraining && !vm.isProcessingEdit {
                    vm.requestHandoffToEdit(targetTab: .edit, autosave: true)
                } else {
                    vm.syncCropPreview()
                }
            }

            switch vm.readyTab {
            case .summary:
                summaryContent
            case .edit:
                InspectEditInspectorView(vm: vm)
            case .export:
                ExportStudioInspectorView(vm: vm)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
    }

    @ViewBuilder
    private var summaryContent: some View {
        let s = vm.snapshot
        let isOpenedScene = (vm.probe?.isTrainedScene == true)

        Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 6) {
            if let e = vm.evalResult {
                detailGridRow("Photo match", formatPSNRWithQuality(Double(e.trainPSNR), decimals: 2))
                detailGridRow("Train SSIM", String(format: "%.4f", e.trainSSIM))
                if e.testViews > 0 {
                    detailGridRow("Test PSNR", formatPSNRWithQuality(Double(e.testPSNR), decimals: 2))
                    detailGridRow("Test SSIM", String(format: "%.4f", e.testSSIM))
                }
            } else if s.psnr > 0 {
                detailGridRow("Photo match", formatPSNRWithQuality(Double(s.psnr), decimals: 1))
            }
            if let lastEval = vm.evalCurveHistory.last, vm.evalResult == nil {
                detailGridRow("Test PSNR", formatPSNRWithQuality(lastEval.testPSNR, decimals: 2))
                detailGridRow("Test SSIM", String(format: "%.4f", lastEval.testSSIM))
            }
            detailGridRow("SH degree", "L\(s.shDegree)")
            if s.elapsedSec > 0 {
                detailGridRow("Time", Duration.seconds(s.elapsedSec).formatted(.units(allowed: [.minutes, .seconds], width: .abbreviated)))
            }
            detailGridRow("Memory", String(format: "%.0f MB", s.memoryMB))
        }
        .help("Photo match (PSNR): 30+ dB Excellent · 26–30 dB Good · 22–26 dB Fair · under 22 dB Low")

        if s.isLiveTraining {
            Button {
                vm.runEvaluation()
            } label: {
                HStack {
                    if vm.isEvaluating { ProgressView().controlSize(.small) }
                    Text(vm.isEvaluating ? "Evaluating…" : "Evaluate Train / Test")
                }
            }
            .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
            .disabled(vm.isEvaluating)
        }

        HStack(spacing: 8) {
            if !vm.metricsHistory.isEmpty {
                Toggle("Charts", isOn: $vm.showChartsStrip)
                    .toggleStyle(.checkbox)
            }
            Spacer()
            Toggle("Logs", isOn: $vm.showLogDrawer)
                .toggleStyle(.checkbox)
        }
        .font(PlinthDesign.bodyFont(11.5))

        if let saved = vm.autosavedURL {
            Button("Show Autosaved Splat in Finder") { vm.revealInFinder(saved) }
                .buttonStyle(PlinthTextButtonStyle())
        }

        Spacer()

        gossamerNote("Click a photo to view it. Drag to orbit, scroll to pan, pinch to zoom, or fly with WASD / QE (R to reset).")

        VStack(spacing: 8) {
            Button("Export…") {
                vm.readyTab = .export
            }
            .buttonStyle(PlinthPrimaryButtonStyle(fullWidth: true))
            .keyboardShortcut(.defaultAction)

            Button("Edit Scene") {
                if s.isLiveTraining {
                    vm.requestHandoffToEdit(targetTab: .edit, autosave: true)
                } else {
                    vm.readyTab = .edit
                }
            }
            .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
            .disabled(vm.isProcessingEdit)

            if !isOpenedScene {
                Button("Change Settings and Redo") {
                    vm.requestDiscard(.changeSettings)
                }
                .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
            }

            Button {
                vm.requestDiscard(.startOver)
            } label: {
                Text("New Splat")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(PlinthTextButtonStyle())
        }
    }
}

struct InspectEditInspectorView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var showBoxCrop = false
    @State private var showSphereCrop = false

    var body: some View {
        let isEditing = vm.snapshot.isEditing

        VStack(alignment: .leading, spacing: 12) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    if vm.snapshot.isLiveTraining {
                        if vm.isProcessingEdit {
                            HStack(spacing: 8) {
                                ProgressView()
                                    .controlSize(.small)
                                    .tint(PlinthDesign.purple)
                                Text("Preparing edit scene…")
                                    .font(PlinthDesign.bodyFont(11.5))
                                    .foregroundStyle(PlinthDesign.secondaryText)
                            }
                            .padding(.vertical, 4)
                        } else {
                            VStack(alignment: .leading, spacing: 8) {
                                gossamerNote("Finish training and hand off to enable cropping, leveling, and decimation.")
                                Button("Hand Off to Edit Scene") {
                                    vm.requestHandoffToEdit(targetTab: .edit, autosave: true)
                                }
                                .buttonStyle(PlinthPrimaryButtonStyle(fullWidth: true))
                            }
                            Divider()
                        }
                    }

                    // Viewport
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Display")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        HStack {
                            Text("Splat Scale")
                                .font(PlinthDesign.bodyFont(11))
                                .foregroundStyle(PlinthDesign.secondaryText)
                            Spacer()
                            Text(String(format: "%.2fx", vm.splatScale))
                                .font(PlinthDesign.monoFont(11))
                                .foregroundStyle(PlinthDesign.text)
                        }
                        Slider(value: $vm.splatScale, in: 0.25...2.0, step: 0.05)
                            .onChange(of: vm.splatScale) { _, _ in vm.bumpViewport() }

                        HStack {
                            Text("Field of View")
                                .font(PlinthDesign.bodyFont(11))
                                .foregroundStyle(PlinthDesign.secondaryText)
                            Spacer()
                            Text("\(Int(vm.fovDegrees))°")
                                .font(PlinthDesign.monoFont(11))
                                .foregroundStyle(PlinthDesign.text)
                        }
                        Slider(value: $vm.fovDegrees, in: 25...95, step: 1)
                            .onChange(of: vm.fovDegrees) { _, v in
                                vm.engine.setCameraFovY(Float(v))
                                vm.bumpViewport()
                            }
                    }

                    Divider()

                    // Transform & Level
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Transform")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        HStack(spacing: 8) {
                            Button("Auto-Level") { vm.autoLevel() }
                            Button("Recenter") { vm.recenter() }
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                        .disabled(!isEditing)

                        HStack(spacing: 8) {
                            Button("Scale 0.5×") { vm.scaleScene(0.5) }
                            Button("Scale 2×") { vm.scaleScene(2.0) }
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                        .disabled(!isEditing)

                        HStack(spacing: 6) {
                            Button("Tilt 90°") { vm.rotateScene(axis: 0, degrees: 90) }
                                .help("Rotate +90° around X axis")
                            Button("Turn 90°") { vm.rotateScene(axis: 1, degrees: 90) }
                                .help("Rotate +90° around Y axis")
                            Button("Roll 90°") { vm.rotateScene(axis: 2, degrees: 90) }
                                .help("Rotate +90° around Z axis")
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                        .disabled(!isEditing)
                    }

                    Divider()

                    DisclosureGroup("Box Crop", isExpanded: $showBoxCrop) {
                        VStack(alignment: .leading, spacing: 6) {
                            let pad = max(0.5, vm.bounds.extent * 0.15)
                            let minXLo = min(vm.bounds.minX - pad, vm.cropMinX)
                            let maxXHi = max(vm.bounds.maxX + pad, vm.cropMaxX)
                            let minYLo = min(vm.bounds.minY - pad, vm.cropMinY)
                            let maxYHi = max(vm.bounds.maxY + pad, vm.cropMaxY)
                            let minZLo = min(vm.bounds.minZ - pad, vm.cropMinZ)
                            let maxZHi = max(vm.bounds.maxZ + pad, vm.cropMaxZ)
                            axisSlider("X min", value: $vm.cropMinX, range: minXLo...max(minXLo + 0.01, max(vm.bounds.maxX, vm.cropMinX)))
                            axisSlider("X max", value: $vm.cropMaxX, range: min(vm.bounds.minX, vm.cropMaxX)...max(min(vm.bounds.minX, vm.cropMaxX) + 0.01, maxXHi))
                            axisSlider("Y min", value: $vm.cropMinY, range: minYLo...max(minYLo + 0.01, max(vm.bounds.maxY, vm.cropMinY)))
                            axisSlider("Y max", value: $vm.cropMaxY, range: min(vm.bounds.minY, vm.cropMaxY)...max(min(vm.bounds.minY, vm.cropMaxY) + 0.01, maxYHi))
                            axisSlider("Z min", value: $vm.cropMinZ, range: minZLo...max(minZLo + 0.01, max(vm.bounds.maxZ, vm.cropMinZ)))
                            axisSlider("Z max", value: $vm.cropMaxZ, range: min(vm.bounds.minZ, vm.cropMaxZ)...max(min(vm.bounds.minZ, vm.cropMaxZ) + 0.01, maxZHi))
                            PlinthSegmentedPicker(
                                selection: $vm.keepInsideBox,
                                items: [true, false],
                                label: { $0 ? "Keep Inside" : "Delete Inside" },
                                compact: true
                            )
                            HStack(spacing: 8) {
                                Button("Apply Box Crop") { vm.applyBoxCrop() }
                                    .disabled(!isEditing)
                                Button("Reset Box") { vm.resetCropBox() }
                                    .disabled(!isEditing)
                            }
                            .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                        }
                        .padding(.top, 6)
                    }
                    .font(PlinthDesign.bodyMediumFont(11.5))
                    .foregroundStyle(PlinthDesign.text)
                    .onChange(of: showBoxCrop) { _, expanded in
                        if expanded {
                            showSphereCrop = false
                            vm.activeCropPreview = .box
                        } else if !showSphereCrop {
                            vm.activeCropPreview = .none
                        }
                        vm.syncCropPreview()
                    }
                    .onChange(of: vm.cropMinX) { _, _ in vm.syncCropPreview() }
                    .onChange(of: vm.cropMaxX) { _, _ in vm.syncCropPreview() }
                    .onChange(of: vm.cropMinY) { _, _ in vm.syncCropPreview() }
                    .onChange(of: vm.cropMaxY) { _, _ in vm.syncCropPreview() }
                    .onChange(of: vm.cropMinZ) { _, _ in vm.syncCropPreview() }
                    .onChange(of: vm.cropMaxZ) { _, _ in vm.syncCropPreview() }
                    .onChange(of: vm.keepInsideBox) { _, _ in vm.syncCropPreview() }

                    DisclosureGroup("Sphere Crop", isExpanded: $showSphereCrop) {
                        VStack(alignment: .leading, spacing: 6) {
                            let maxR = max(0.5, max(vm.bounds.extent * 1.2, vm.sphereRadius))
                            axisSlider("Radius", value: $vm.sphereRadius, range: 0.05...maxR)
                            PlinthSegmentedPicker(
                                selection: $vm.keepInsideSphere,
                                items: [true, false],
                                label: { $0 ? "Keep Inside" : "Delete Inside" },
                                compact: true
                            )
                            Button("Apply Sphere Crop") { vm.applySphereCrop() }
                                .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                                .disabled(!isEditing)
                        }
                        .padding(.top, 6)
                    }
                    .font(PlinthDesign.bodyMediumFont(11.5))
                    .foregroundStyle(PlinthDesign.text)
                    .onChange(of: showSphereCrop) { _, expanded in
                        if expanded {
                            showBoxCrop = false
                            vm.activeCropPreview = .sphere
                        } else if !showBoxCrop {
                            vm.activeCropPreview = .none
                        }
                        vm.syncCropPreview()
                    }
                    .onChange(of: vm.sphereRadius) { _, _ in vm.syncCropPreview() }
                    .onChange(of: vm.keepInsideSphere) { _, _ in vm.syncCropPreview() }

                    Divider()

                    // GPU Morton Decimation
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Decimate")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        // Slider traps on an empty range, so keep it valid (and disabled) at 1,000 splats or
                        // fewer, including the moment a scene closes while this tab is still on screen.
                        let alive = Int(vm.snapshot.aliveCount)
                        let maxT = max(1001, alive)
                        HStack {
                            Text("Target splats")
                                .font(PlinthDesign.bodyFont(11))
                                .foregroundStyle(PlinthDesign.secondaryText)
                            Spacer()
                            Text(formatCount(vm.decimateEditTarget))
                                .font(PlinthDesign.monoFont(11))
                                .foregroundStyle(PlinthDesign.text)
                        }
                        Slider(
                            value: Binding(
                                get: { Double(min(max(1000, vm.decimateEditTarget), maxT)) },
                                set: { vm.decimateEditTarget = Int($0) }
                            ),
                            in: 1000...Double(maxT),
                            step: min(max(500, Double(maxT) / 100.0), Double(maxT - 1000))
                        )
                        .disabled(alive <= 1000)
                        Button("Decimate Scene (GPU)") { vm.decimateInPlace() }
                            .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                            .disabled(!isEditing || vm.isProcessingEdit || vm.decimateEditTarget >= vm.snapshot.aliveCount)
                    }

                    // History
                    HStack(spacing: 8) {
                        Button("Undo") { vm.undo() }
                            .disabled(!vm.snapshot.canUndo)
                        Button("Redo") { vm.redo() }
                            .disabled(!vm.snapshot.canRedo)
                    }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                }
                .padding(.trailing, 2)
            }
            .scrollBounceBehavior(.basedOnSize)

            Button("Continue to Export…") {
                vm.readyTab = .export
            }
            .buttonStyle(PlinthPrimaryButtonStyle(fullWidth: true))
        }
        .onDisappear {
            if vm.activeCropPreview != .none {
                vm.activeCropPreview = .none
                vm.syncCropPreview()
            }
        }
    }

    private func axisSlider(_ label: String, value: Binding<Float>, range: ClosedRange<Float>) -> some View {
        let lo = range.lowerBound
        let hi = max(lo + 0.01, range.upperBound)
        return HStack(spacing: 8) {
            Text(label)
                .font(PlinthDesign.bodyFont(11))
                .foregroundStyle(PlinthDesign.secondaryText)
                .frame(width: 44, alignment: .leading)
            Slider(value: value, in: lo...hi)
            Text(String(format: "%.2f", value.wrappedValue))
                .font(PlinthDesign.monoFont(11))
                .foregroundStyle(PlinthDesign.text)
                .frame(width: 46, alignment: .trailing)
        }
    }
}
