import AppKit
import SwiftUI

@MainActor
final class StudioAppDelegate: NSObject, NSApplicationDelegate {
    var onOpenURLs: (([URL]) -> Void)?
    var pendingURLs: [URL] = []
    weak var viewModel: StudioViewModel?

    func application(_ application: NSApplication, open urls: [URL]) {
        if let handler = onOpenURLs {
            handler(urls)
        } else {
            pendingURLs.append(contentsOf: urls)
        }
    }

    func applicationShouldTerminateAfterLastWindowClosed(_ sender: NSApplication) -> Bool {
        true
    }

    func applicationShouldTerminate(_ sender: NSApplication) -> NSApplication.TerminateReply {
        guard let vm = viewModel else { return .terminateNow }
        guard askBeforeQuitting(vm) else { return .terminateCancel }
        guard vm.isAutosaving else { return .terminateNow }
        vm.afterAutosave { [weak self] in
            // Asks again if the autosave failed, even when quitConfirmed was set earlier for a running batch queue.
            let quit = vm.hasUnsavedSplat
                ? (self?.askBeforeQuitting(vm, ignorePreviousConfirmation: true) ?? true)
                : (self?.askBeforeQuitting(vm) ?? true)
            if !quit {
                vm.quitConfirmed = false
            }
            sender.reply(toApplicationShouldTerminate: quit)
            if !quit {
                // The window may already be closed; bring it back so the splat can be exported.
                sender.windows.first { $0.identifier?.rawValue.hasPrefix("main") == true }?.makeKeyAndOrderFront(nil)
            }
        }
        return .terminateLater
    }

    private func askBeforeQuitting(_ vm: StudioViewModel, ignorePreviousConfirmation: Bool = false) -> Bool {
        guard (ignorePreviousConfirmation || !vm.quitConfirmed), let risk = vm.quitRisk else { return true }
        let alert = NSAlert()
        alert.alertStyle = .warning
        alert.messageText = risk.title
        alert.informativeText = risk.message
        alert.addButton(withTitle: risk.keepLabel)
        alert.addButton(withTitle: "Quit Anyway").hasDestructiveAction = true
        guard alert.runModal() == .alertSecondButtonReturn else { return false }
        vm.confirmQuit()
        return true
    }
}

@main
struct InstantGSStudioApp: App {
    @NSApplicationDelegateAdaptor(StudioAppDelegate.self) private var appDelegate
    @StateObject private var vm = StudioViewModel()

    var body: some Scene {
        Window("Plinth Splat", id: "main") {
            ContentView(vm: vm)
                .tint(PlinthDesign.purple)
                .onAppear {
                    appDelegate.viewModel = vm
                    appDelegate.onOpenURLs = { urls in
                        Task { @MainActor in vm.ingestMultiple(urls: urls) }
                    }
                    if !appDelegate.pendingURLs.isEmpty {
                        let urls = appDelegate.pendingURLs
                        appDelegate.pendingURLs.removeAll()
                        vm.ingestMultiple(urls: urls)
                    }
                    // Also support CLI argument launch: PlinthSplat.app/Contents/MacOS/PlinthSplat <path>
                    let args = Array(CommandLine.arguments.dropFirst())
                    if let pathArg = args.first(where: { !$0.hasPrefix("-") }),
                       FileManager.default.fileExists(atPath: pathArg) {
                        vm.ingest(url: URL(fileURLWithPath: pathArg))
                    }
                }
        }
        .defaultSize(width: 1240, height: 860)
        .commands {
            CommandGroup(replacing: .appSettings) {
                Button("Models & Add-ons…") {
                    vm.openModelsSheet()
                }
                .keyboardShortcut(",", modifiers: .command)
            }

            CommandGroup(replacing: .newItem) {
                Button("Open Photos, Video, or Scene…") {
                    vm.openPanelForInput()
                }
                .keyboardShortcut("o", modifiers: .command)
                .disabled(vm.isWorkingPhase)

                Button("Batch Queue…") {
                    vm.showBatchQueue = true
                }
                .keyboardShortcut("b", modifiers: [.command, .shift])

                Button("Export…") {
                    if vm.isReadyPhase {
                        vm.readyTab = .export
                    } else if vm.hasScene {
                        vm.showLiveExportSheet = true
                    }
                    vm.stage = .export
                }
                .keyboardShortcut("e", modifiers: .command)
                .disabled(!vm.hasScene || vm.isSparsePreviewOnly)

                Button("Save Snapshot…") {
                    vm.saveSnapshotPNG()
                }
                .keyboardShortcut("s", modifiers: [.command, .shift])
                .disabled(!vm.hasScene || vm.isSparsePreviewOnly)

                Divider()

                Button("Start Over") {
                    vm.requestDiscard(.startOver)
                }
                .disabled(vm.probe == nil && !vm.hasScene)
            }

            CommandGroup(replacing: .undoRedo) {
                Button("Undo Edit") { vm.undo() }
                    .keyboardShortcut("z", modifiers: .command)
                    .disabled(!vm.snapshot.canUndo)
                Button("Redo Edit") { vm.redo() }
                    .keyboardShortcut("z", modifiers: [.command, .shift])
                    .disabled(!vm.snapshot.canRedo)
            }

            CommandGroup(before: .toolbar) {
                Button("Show Everything") {
                    vm.resetCameraOverview()
                }
                .keyboardShortcut("0", modifiers: .command)
                .disabled(!vm.hasScene)

                Button("Next Photo") {
                    vm.stepPhoto(1)
                }
                .keyboardShortcut(.rightArrow, modifiers: .command)
                .disabled(vm.displayPhotoPaths.isEmpty)

                Button("Previous Photo") {
                    vm.stepPhoto(-1)
                }
                .keyboardShortcut(.leftArrow, modifiers: .command)
                .disabled(vm.displayPhotoPaths.isEmpty)

                Toggle("Split GT", isOn: $vm.splitGT)
                    .keyboardShortcut("g", modifiers: .command)
                    .disabled(!vm.snapshot.splitGTAvailable)

                Toggle("Show Cameras", isOn: $vm.showCameras)
                    .keyboardShortcut("k", modifiers: .command)
                    .disabled(vm.snapshot.cameraCount == 0)

                Divider()

                Toggle("Show Live Charts", isOn: $vm.showChartsStrip)
                    .disabled(vm.metricsHistory.isEmpty)

                Toggle("Toggle Console Logs", isOn: $vm.showLogDrawer)
                    .keyboardShortcut("l", modifiers: .command)

                Divider()
            }

            CommandMenu("Pipeline") {
                Button("Make Splat") {
                    vm.requestDiscard(.retrain)
                }
                .keyboardShortcut("r", modifiers: .command)
                .disabled(vm.selectedURL == nil || vm.probe?.isTrainedScene == true || vm.isWorkingPhase)

                Button(vm.isRunningTraining ? "Pause Training" : "Resume Training") {
                    vm.togglePauseTraining()
                }
                .disabled(!vm.snapshot.isLiveTraining || vm.snapshot.isFinished)

                Divider()

                Button("Evaluate Train / Test") {
                    vm.runEvaluation()
                }
                .disabled(!vm.snapshot.isLiveTraining || vm.isEvaluating)

                Button("Hand Off to Edit Scene") {
                    vm.handoffToEdit()
                }
                .disabled(!vm.hasScene || vm.isProcessingEdit)
            }
        }
    }
}
