import SwiftUI

extension StudioViewModel {
    var canStartSplat: Bool {
        guard let probe, selectedURL != nil, probe.kind != "Unknown", !probe.isTrainedScene else { return false }
        return !isWorkingPhase && !isProcessingEdit && !isExporting && !isAutosaving && !isEvaluating
    }

    var canPauseSplat: Bool {
        snapshot.isLiveTraining && !snapshot.isFinished && !isEvaluating && !isLoadingScene && !isProcessingEdit && !isWritingProject
    }

    var workflowStage: PipelineStage {
        if isExporting || (isReadyPhase && readyTab == .export) { return .export }
        if isWorkingPhase { return probe?.isTrainedScene == true ? .ingest : .train }
        if isReadyPhase { return .edit }
        return probe == nil ? .ingest : .configure
    }

    var workflowProgress: Double? {
        if isPreprocessing { return sfmProgress ?? preprocessingProgress }
        if isLoadingScene { return sceneLoadProgress }
        if snapshot.isLiveTraining && !snapshot.isFinished && snapshot.maxIterations > 0 {
            return Double(snapshot.iteration) / Double(snapshot.maxIterations)
        }
        return nil
    }

    var workflowStatus: String {
        if let saveStatus { return saveStatus }
        if isAutosaving { return "Saving checkpoint…" }
        if isExporting { return exportStatusText.isEmpty ? "Exporting…" : exportStatusText }
        if isEvaluating { return "Evaluating views…" }
        if isPreprocessing || isLoadingScene { return statusMessage }
        if snapshot.isLiveTraining && !snapshot.isFinished {
            let state = isRunningTraining ? "Training" : "Paused"
            return "\(state) · \(snapshot.iteration.formatted()) / \(snapshot.maxIterations.formatted())"
        }
        if isReadyPhase { return "\(formatCount(Int(snapshot.aliveCount))) splats" }
        return activeModeSummary
    }

    var inputName: String {
        guard let url = selectedURL else { return "Plinth Splat" }
        return url.lastPathComponent == "images" ? url.deletingLastPathComponent().lastPathComponent : url.lastPathComponent
    }

    func openExport() {
        if isReadyPhase {
            showSceneInspector = true
            readyTab = .export
        } else if hasScene && !isSparsePreviewOnly {
            showLiveExportSheet = true
        }
    }
}

/// Keep transport controls available when the inspector is hidden or scrolled.
struct StudioRunToolbar: ToolbarContent {
    @ObservedObject var vm: StudioViewModel

    var body: some ToolbarContent {
        ToolbarItem(placement: .navigation) {
            HStack(spacing: 12) {
                if vm.isReadyPhase {
                    Button("New Splat", systemImage: "plus") { vm.requestDiscard(.startOver) }
                        .help("New Splat (⌘N)").disabled(vm.isProcessingEdit)
                } else if vm.snapshot.isLiveTraining && !vm.snapshot.isFinished {
                    Button(vm.isRunningTraining ? "Pause Training" : "Resume Training",
                           systemImage: vm.isRunningTraining ? "pause.fill" : "play.fill") {
                        vm.togglePauseTraining()
                    }
                    .help(vm.isRunningTraining ? "Pause Training (Space)" : "Resume Training (Space)")
                    .disabled(!vm.canPauseSplat)
                } else if !vm.isWorkingPhase {
                    Button("Make Splat", systemImage: "play.fill") { vm.startTraining() }
                        .help("Make Splat (⌘R)")
                        .disabled(!vm.canStartSplat)
                }
                if vm.isWorkingPhase {
                    Button("Cancel", systemImage: "stop.fill") { vm.requestDiscard(.cancelWork) }
                        .disabled(vm.isProcessingEdit)
                        .help("Cancel the current run")
                        .keyboardShortcut(vm.selectedPhotoIndex == nil ? .cancelAction : nil)
                }
            }
            .labelStyle(.iconOnly)
        }
        ToolbarItem(placement: .principal) {
            VStack(spacing: 3) {
                HStack(spacing: 8) {
                    Text(vm.inputName).font(.callout.weight(.semibold)).truncationMode(.middle)
                    Divider().frame(height: 12)
                    Text(vm.workflowStatus).font(.callout).monospacedDigit().foregroundStyle(.secondary)
                }
                if let progress = vm.workflowProgress {
                    ProgressView(value: min(1, max(0, progress)))
                        .controlSize(.mini)
                        .frame(height: 4)
                }
            }
            .lineLimit(1)
            .frame(width: 290, height: 30)
            .padding(.horizontal, 12)
            .help(vm.inputName + " · " + vm.workflowStatus)
        }
        ToolbarItemGroup(placement: .primaryAction) {
            Button("Save Project…", systemImage: "square.and.arrow.down") { vm.saveStudioProject() }
                .help("Save Project (⌘S)").disabled(!vm.canSaveStudioProject)
            Button("Export…", systemImage: "square.and.arrow.up") { vm.openExport() }
                .disabled(!vm.hasScene || vm.isSparsePreviewOnly || vm.isLoadingScene || vm.isPreprocessing || vm.isWritingProject)
                .help("Export (⌘E)")
        }
    }
}

struct StudioStageBar: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let steps: [PipelineStage] = vm.probe?.isTrainedScene == true
            ? [.ingest, .edit, .export] : PipelineStage.allCases
        HStack(spacing: 8) {
            ForEach(steps) { step in
                if step != .ingest {
                    Image(systemName: "chevron.right").font(.caption2).foregroundStyle(.tertiary)
                        .accessibilityHidden(true)
                }
                stageItem(step).disabled(vm.isProcessingEdit)
            }
            Spacer(minLength: 4)
            if !vm.metricsHistory.isEmpty {
                Button { vm.showChartsStrip.toggle() } label: {
                    Label("Charts", systemImage: "chart.xyaxis.line")
                        .foregroundStyle(vm.showChartsStrip ? PlinthDesign.accentText : .secondary)
                }
                .buttonStyle(.plain)
                .help("Toggle live charts")
                .padding(.trailing, 6)
            }
            Button { vm.showLogDrawer.toggle() } label: {
                Label("Logs", systemImage: "terminal").foregroundStyle(vm.showLogDrawer ? PlinthDesign.accentText : .secondary)
            }
            .buttonStyle(.plain)
            .help("Toggle console logs (⌘L)")
        }
        .font(.callout)
        .lineLimit(1)
        .padding(.horizontal, 14)
        .frame(height: 32)
        .background(.bar)
        .overlay(alignment: .bottom) { Divider() }
    }

    @ViewBuilder private func stageItem(_ step: PipelineStage) -> some View {
        let current = vm.workflowStage == step
        let done = step.stepNumber < vm.workflowStage.stepNumber
        let label = Label(step.title, systemImage: done ? "checkmark.circle.fill" : step.symbol)
            .foregroundStyle(current ? PlinthDesign.accentText : (done ? PlinthDesign.text : PlinthDesign.secondaryText))
            .fontWeight(current ? .semibold : .regular)
            .padding(.vertical, 5)
            .contentShape(Rectangle())
        if step == .ingest && !vm.isWorkingPhase {
            Button { vm.openPanelForInput() } label: { label }
                .buttonStyle(.plain).help("Choose another input (⌘O)")
        } else if step == .configure && vm.isReadyPhase {
            Button { vm.requestDiscard(.changeSettings) } label: { label }
                .buttonStyle(.plain).help("Return to the capture settings")
        } else if (step == .edit || step == .export) && vm.isReadyPhase {
            Button {
                vm.showSceneInspector = true
                vm.readyTab = step == .export ? .export : .edit
            } label: { label }
            .buttonStyle(.plain)
        } else {
            label.accessibilityElement(children: .ignore)
                .accessibilityLabel(step.title)
                .accessibilityValue(current ? "Current" : done ? "Completed" : "Upcoming")
        }
    }
}

/// Preview the input and the actual preparation choices before a run.
struct StudioInputPreview: View {
    @ObservedObject var vm: StudioViewModel
    let path: String

    private var preparation: String {
        if vm.hasReusableAlignment { return "Reuse alignment" }
        if let probe = vm.probe, !probe.isUnposedImages { return probe.kind }
        if let kind = vm.probe?.reconstructionKind, !kind.isEmpty, vm.preprocess.canReuseReconstruction {
            return "Reuse \(kind) cameras"
        }
        return vm.preprocess.turntableMode ? "Align foreground" : "Estimate poses"
    }

    var body: some View {
        VStack(spacing: 0) {
            FastThumbnailTile(path: path, masksDir: "", isSelected: false, longestSide: 1400,
                              contentMode: .fit, aspectRatio: nil)
                .id(path)
                .frame(maxWidth: .infinity, maxHeight: .infinity)
                .padding(14)
            HStack(spacing: 14) {
                Label(preparation, systemImage: "camera.viewfinder")
                Image(systemName: "arrow.right").foregroundStyle(.secondary)
                Label(vm.params.use2DGS ? "2D splat" : "3D splat", systemImage: "cube.transparent")
                Spacer()
                Text(vm.params.iterations.formatted() + " iterations").monospacedDigit()
            }
            .font(.callout)
            .lineLimit(1)
            .padding(.horizontal, 16)
            .frame(height: 34)
            .background(.bar)
        }
        .background(PlinthDesign.viewportBackground)
    }
}
