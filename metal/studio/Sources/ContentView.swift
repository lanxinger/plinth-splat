import SwiftUI
import UniformTypeIdentifiers

struct ContentView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var globalDropTargeted = false

    var body: some View {
        Group {
            if vm.probe == nil {
                EmptyScreen(vm: vm)
            } else {
                VStack(spacing: 0) {
                    StudioStageBar(vm: vm)
                    MainScreen(vm: vm)
                }
                .toolbar { StudioRunToolbar(vm: vm) }
                .toolbar(removing: .title)
            }
        }
        .disabled(vm.isWritingProject)
        .frame(minWidth: 860, minHeight: 580)
        .overlay {
            if globalDropTargeted && !vm.isWorkingPhase {
                RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius + 4, style: .continuous)
                    .strokeBorder(PlinthDesign.purple, lineWidth: 3)
                    .background(
                        RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius + 4, style: .continuous)
                            .fill(PlinthDesign.purple.opacity(0.08))
                    )
                    .padding(6)
                    .allowsHitTesting(false)
            }
        }
        .onDrop(of: [.fileURL], isTargeted: $globalDropTargeted) { providers in
            guard !vm.isWorkingPhase, !vm.isWritingProject, !providers.isEmpty else { return false }
            let group = DispatchGroup()
            let lock = NSLock()
            var collected: [URL] = []
            for p in providers {
                group.enter()
                _ = p.loadObject(ofClass: URL.self) { url, _ in
                    if let url {
                        lock.lock()
                        collected.append(url)
                        lock.unlock()
                    }
                    group.leave()
                }
            }
            group.notify(queue: .main) {
                let sorted = collected.sorted { $0.lastPathComponent < $1.lastPathComponent }
                guard !sorted.isEmpty else { return }
                Task { @MainActor in vm.ingestMultiple(urls: sorted) }
            }
            return true
        }
        .modifier(StudioAlertsModifier(vm: vm, active: !vm.hasModalSheet))
        .overlay(alignment: .bottom) {
            if !vm.hasModalSheet {
                StudioToastOverlay(vm: vm)
                    .padding(.bottom, 18)
            }
        }
        .overlay(alignment: .top) {
            if vm.isRunningBatch && !vm.showBatchQueue && !vm.hasModalSheet {
                Button {
                    vm.showBatchQueue = true
                } label: {
                    HStack(spacing: 8) {
                        ProgressView()
                            .controlSize(.small)
                            .tint(PlinthDesign.purple)
                        Text(vm.batchProgressSummary)
                            .font(PlinthDesign.bodyMediumFont(11.5))
                            .foregroundStyle(PlinthDesign.text)
                        Text("Show Queue")
                            .font(PlinthDesign.bodyFont(11))
                            .foregroundStyle(PlinthDesign.accentText)
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 7)
                    .background(.regularMaterial, in: Capsule())
                    .overlay(
                        Capsule().strokeBorder(PlinthDesign.purple.opacity(0.45), lineWidth: 1)
                    )
                    .shadow(color: .black.opacity(0.16), radius: 8, y: 3)
                }
                .buttonStyle(.plain)
                .padding(.top, 10)
            }
        }
        .dismissalConfirmationDialog(
            vm.quitRisk?.title ?? "",
            shouldPresent: vm.quitRisk != nil && !vm.quitConfirmed
        ) {
            Button("Quit Anyway", role: .destructive) { vm.confirmQuit() }
            Button(vm.quitRisk?.keepLabel ?? "Cancel", role: .cancel) {}
        } message: {
            Text(vm.quitRisk?.message ?? "")
        }
        .sheet(isPresented: $vm.showLiveExportSheet) {
            VStack(alignment: .leading, spacing: 12) {
                HStack {
                    PlinthLogoView(size: 22, style: .badge)
                    Text("Export Current Splat")
                        .font(PlinthDesign.titleFont(17))
                    Spacer()
                    Button("Done") { vm.showLiveExportSheet = false }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                        .keyboardShortcut(.cancelAction)
                }
                Divider()
                ExportStudioInspectorView(vm: vm)
            }
            .padding(18)
            .frame(width: 340, height: 560)
            .modifier(StudioAlertsModifier(vm: vm, active: true))
        }
        .sheet(isPresented: $vm.showBatchQueue) {
            BatchQueueView(vm: vm)
                .modifier(StudioAlertsModifier(vm: vm, active: true))
        }
        .sheet(isPresented: $vm.showModelsSheet) {
            ModelsManagerView(vm: vm)
                .modifier(StudioAlertsModifier(vm: vm, active: true))
        }
    }
}

private struct StudioAlertsModifier: ViewModifier {
    @ObservedObject var vm: StudioViewModel
    let active: Bool

    func body(content: Content) -> some View {
        content
            .alert(
                "Plinth Splat",
                isPresented: Binding(
                    get: { active && vm.lastError != nil },
                    set: { if !$0 { vm.lastError = nil } }
                )
            ) {
                Button("OK", role: .cancel) { vm.lastError = nil }
            } message: {
                Text(vm.lastError ?? "")
            }
            .alert(
                vm.discardPrompt?.risk.title ?? "",
                isPresented: Binding(
                    get: { active && vm.discardPrompt != nil },
                    set: { if !$0 { vm.discardPrompt = nil } }
                ),
                presenting: vm.discardPrompt
            ) { prompt in
                Button(prompt.risk.confirmLabel, role: .destructive) { vm.performDiscard(prompt.action) }
                Button(prompt.risk.keepLabel, role: .cancel) {}
            } message: { prompt in
                Text(prompt.risk.message)
            }
            .alert(
                "Replace existing files?",
                isPresented: Binding(
                    get: { active && vm.exportOverwritePrompt != nil },
                    set: { if !$0 { vm.exportOverwritePrompt = nil } }
                ),
                presenting: vm.exportOverwritePrompt
            ) { _ in
                Button("Replace", role: .destructive) { vm.confirmExportOverwrite() }
                Button("Keep Both") { vm.confirmExportKeepBoth() }
                Button("Cancel", role: .cancel) { vm.exportOverwritePrompt = nil }
            } message: { prompt in
                let list = prompt.existingNames.prefix(5).joined(separator: ", ")
                let extra = prompt.existingNames.count > 5 ? " and \(prompt.existingNames.count - 5) more" : ""
                Text("Already exists in '\(prompt.folderName)': \(list)\(extra).")
            }
    }
}

struct StudioToastOverlay: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        if let msg = vm.toastMessage, !msg.isEmpty {
            HStack(spacing: 8) {
                Image(systemName: vm.toastIsError ? "exclamationmark.triangle.fill" : "checkmark.circle.fill")
                    .font(.system(size: 12, weight: .semibold))
                    .foregroundStyle(vm.toastIsError ? PlinthDesign.coral : PlinthDesign.success)
                Text(msg)
                    .font(PlinthDesign.bodyMediumFont(11.5))
                    .foregroundStyle(PlinthDesign.text)
                    .lineLimit(2)
            }
            .padding(.horizontal, 14)
            .padding(.vertical, 8)
            .background(.regularMaterial, in: Capsule())
            .overlay(
                Capsule().strokeBorder(
                    (vm.toastIsError ? PlinthDesign.coral : PlinthDesign.separator).opacity(0.6),
                    lineWidth: 1
                )
            )
            .shadow(color: .black.opacity(0.18), radius: 10, y: 4)
            .allowsHitTesting(false)
            .transition(.move(edge: .bottom).combined(with: .opacity))
        }
    }
}

/// The scene above, its photos (and optional charts/logs) below, and what to do on the right.
private struct MainScreen: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let hidden = vm.canHideSceneInspector && !vm.showSceneInspector
        HStack(spacing: 0) {
            VSplitView {
                SceneArea(vm: vm)
                    .frame(maxWidth: .infinity, minHeight: 240, idealHeight: 580, maxHeight: .infinity)

                if hasBottomContent {
                    VStack(spacing: 0) {
                        if vm.showChartsStrip && !vm.metricsHistory.isEmpty {
                            LiveChartsStripView(vm: vm)
                            if !vm.displayPhotoPaths.isEmpty || vm.showLogDrawer {
                                Divider()
                            }
                        }

                        if !vm.displayPhotoPaths.isEmpty {
                            PhotoArea(vm: vm)
                        }

                        if vm.showLogDrawer {
                            if !vm.displayPhotoPaths.isEmpty {
                                Divider()
                            }
                            ConsoleLogDrawer(vm: vm)
                        }
                    }
                    .frame(maxWidth: .infinity, minHeight: 150, idealHeight: 230, maxHeight: .infinity)
                }
            }
            // Keep the edit controls mounted so collapsing the inspector
            // preserves the crop preview and expanded export options.
            HStack(spacing: 0) {
                Divider()
                StudioSidebar(vm: vm)
                    .frame(width: 296)
                    .background(PlinthDesign.background)
            }
            .frame(width: hidden ? 0 : nil)
            .clipped()
            .disabled(hidden)
            .accessibilityHidden(hidden)
            .allowsHitTesting(!hidden)
        }
        .onChange(of: vm.canHideSceneInspector) { _, allowed in
            if !allowed { vm.showSceneInspector = true }
        }
    }

    private var hasBottomContent: Bool {
        !vm.displayPhotoPaths.isEmpty ||
        (vm.showChartsStrip && !vm.metricsHistory.isEmpty) ||
        vm.showLogDrawer
    }
}

private struct SceneArea: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let maxCount = !vm.photoDiagnostics.isEmpty ? vm.photoDiagnostics.count : vm.displayPhotoPaths.count
        let selectedIdx: Int? = {
            if let idx = vm.selectedPhotoIndex, idx >= 0, idx < maxCount { return idx }
            return nil
        }()

        ZStack {
            if !vm.isWorkingPhase, !vm.isReadyPhase, vm.probe?.isVideo == true, let video = vm.selectedURL {
                VideoTrimView(videoURL: video, trim: $vm.preprocess.videoTrim).id(video)
            } else if vm.hasScene && (vm.isReadyPhase || vm.isWorkingPhase || vm.isSparsePreviewOnly) {
                MetalViewportView(vm: vm)
            } else if let idx = selectedIdx, !vm.isLoadingScene && (!vm.isPreprocessing || vm.isMaskingPreview) {
                PreTrainingPhotoPreview(vm: vm, index: idx)
            } else if !vm.isWorkingPhase, let first = vm.displayPhotoPaths.first {
                StudioInputPreview(vm: vm, path: first)
            } else {
                PlinthDesign.viewportBackground
                    .overlay {
                        VStack(spacing: 12) {
                            if vm.isLoadingScene || vm.isPreprocessing {
                                ProgressView()
                                    .controlSize(.regular)
                                    .tint(PlinthDesign.purple)
                            } else {
                                PlinthLogoView(size: 52, style: .badge)
                                    .opacity(0.9)
                            }
                            Text(placeholderText)
                                .font(PlinthDesign.bodyFont(12.5))
                        }
                        .foregroundStyle(.white.opacity(0.72))
                        .allowsHitTesting(false)
                    }
            }
        }
        .overlay(alignment: .bottomLeading) {
            if vm.hasScene, let idx = selectedIdx {
                PhotoCard(vm: vm, index: idx)
                    .padding(10)
            }
        }
    }

    private var placeholderText: String {
        if vm.isPreprocessing {
            return vm.statusMessage.isEmpty ? "Preparing photos & poses…" : vm.statusMessage
        }
        if vm.isLoadingScene {
            return "Loading dataset on Metal 4.1…"
        }
        return "The splat will appear here"
    }
}

private struct StudioSidebar: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        if vm.isWorkingPhase {
            WorkingSidebarView(vm: vm)
        } else if vm.isReadyPhase {
            ReadySidebarView(vm: vm)
        } else {
            ConfigureInspectorView(vm: vm)
        }
    }
}

struct ConsoleLogDrawer: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        VStack(spacing: 0) {
            HStack(spacing: 8) {
                Label("Console", systemImage: "terminal")
                    .font(PlinthDesign.bodyMediumFont(11))
                    .foregroundStyle(PlinthDesign.secondaryText)
                Spacer()
                Button("Clear") { vm.logs.removeAll() }
                    .buttonStyle(PlinthToolbarButtonStyle())
                Button("Close Console", systemImage: "xmark") {
                    vm.showLogDrawer = false
                }
                .labelStyle(.iconOnly)
                .buttonStyle(PlinthIconButtonStyle(size: 22))
            }
            .padding(.horizontal, 12)
            .padding(.vertical, 6)
            .background(PlinthDesign.background)

            Divider()

            ScrollViewReader { proxy in
                ScrollView {
                    LazyVStack(alignment: .leading, spacing: 2) {
                        ForEach(vm.logs) { entry in
                            HStack(alignment: .top, spacing: 8) {
                                Text(entry.timestamp, style: .time)
                                    .font(.system(size: 10, design: .monospaced))
                                    .foregroundStyle(.tertiary)
                                Text(entry.message)
                                    .font(.system(size: 11, design: .monospaced))
                                    .foregroundStyle(logColor(entry.level))
                                    .textSelection(.enabled)
                                Spacer()
                            }
                            .id(entry.id)
                        }
                    }
                    .padding(.horizontal, 12)
                    .padding(.vertical, 6)
                }
                .onChange(of: vm.logs.count) { _, _ in
                    if let last = vm.logs.last {
                        proxy.scrollTo(last.id, anchor: .bottom)
                    }
                }
            }
        }
        .frame(height: 136)
        .background(Color(nsColor: .textBackgroundColor))
    }

    private func logColor(_ level: LogEntry.Level) -> Color {
        switch level {
        case .info: return PlinthDesign.text.opacity(0.88)
        case .success: return PlinthDesign.success
        case .warning: return PlinthDesign.warning
        case .error: return PlinthDesign.coral
        }
    }
}
