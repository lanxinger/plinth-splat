import AppKit
import SwiftUI
import UserNotifications

@MainActor
final class StudioAppDelegate: NSObject, NSApplicationDelegate, UNUserNotificationCenterDelegate {
    var onOpenURLs: (([URL]) -> Void)?
    var pendingURLs: [URL] = []
    weak var viewModel: StudioViewModel?

    func applicationDidFinishLaunching(_ notification: Notification) {
        if Bundle.main.bundleURL.pathExtension == "app" {
            UNUserNotificationCenter.current().delegate = self
        }
    }

    nonisolated func userNotificationCenter(
        _ center: UNUserNotificationCenter,
        willPresent notification: UNNotification,
        withCompletionHandler completionHandler: @escaping (UNNotificationPresentationOptions) -> Void
    ) {
        completionHandler([.banner, .sound])
    }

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
                Button("New Splat") { vm.requestDiscard(.startOver) }
                    .keyboardShortcut("n", modifiers: .command)
                    .disabled(vm.probe == nil || vm.isWritingProject || vm.isProcessingEdit)

                Button("Open Capture, Project, or Scene…") {
                    vm.openPanelForInput()
                }
                .keyboardShortcut("o", modifiers: .command)
                .disabled(vm.isWorkingPhase || vm.isWritingProject || vm.isProcessingEdit)

                Menu("Open Recent") {
                    if vm.recentItems.isEmpty {
                        Text("No Recent Captures")
                    } else {
                        ForEach(vm.recentItems) { item in
                            Button(item.name) {
                                vm.ingestMultiple(urls: [URL(fileURLWithPath: item.path)])
                            }
                        }
                        Divider()
                        Button("Clear Menu") {
                            vm.clearRecents()
                        }
                    }
                }
                .disabled(vm.recentItems.isEmpty || vm.isWorkingPhase || vm.isWritingProject || vm.isProcessingEdit)

                Divider()
                Button("Save Project…") { vm.saveStudioProject() }
                    .keyboardShortcut("s", modifiers: .command)
                    .disabled(!vm.canSaveStudioProject)
                Button("Save COLMAP Cameras…") { vm.saveCameras() }
                    .disabled(!vm.canSaveCameras)

                Button("Batch Queue…") {
                    vm.showBatchQueue = true
                }
                .keyboardShortcut("b", modifiers: [.command, .shift])

                Button("Export…") { vm.openExport() }
                .keyboardShortcut("e", modifiers: .command)
                .disabled(!vm.hasScene || vm.isSparsePreviewOnly || vm.isLoadingScene || vm.isPreprocessing || vm.isWritingProject)

                Button("Save Snapshot…") {
                    vm.saveSnapshotPNG()
                }
                .keyboardShortcut("s", modifiers: [.command, .shift])
                .disabled(!vm.hasScene || vm.isSparsePreviewOnly)

            }

            CommandGroup(replacing: .undoRedo) {
                Button(vm.isEditingTextField ? "Undo" : "Undo Edit") {
                    let editingText = vm.isEditingTextField || (NSApp.keyWindow?.firstResponder is NSTextView)
                    if editingText {
                        NSApp.sendAction(Selector(("undo:")), to: nil, from: nil)
                    } else {
                        vm.undo()
                    }
                }
                .keyboardShortcut("z", modifiers: .command)
                .disabled(vm.isWritingProject || (!vm.isEditingTextField && !vm.snapshot.canUndo))

                Button(vm.isEditingTextField ? "Redo" : "Redo Edit") {
                    let editingText = vm.isEditingTextField || (NSApp.keyWindow?.firstResponder is NSTextView)
                    if editingText {
                        NSApp.sendAction(Selector(("redo:")), to: nil, from: nil)
                    } else {
                        vm.redo()
                    }
                }
                .keyboardShortcut("z", modifiers: [.command, .shift])
                .disabled(vm.isWritingProject || (!vm.isEditingTextField && !vm.snapshot.canRedo))
            }

            CommandGroup(before: .toolbar) {
                Button(vm.showSceneInspector ? "Hide Inspector" : "Show Inspector") {
                    vm.showSceneInspector.toggle()
                }
                .keyboardShortcut("0", modifiers: [.option, .command])
                .disabled(!vm.canHideSceneInspector)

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

                Toggle("Compare with Original Photo", isOn: $vm.splitGT)
                    .keyboardShortcut("g", modifiers: .command)
                    .disabled(!vm.canComparePhoto)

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
                .disabled(!vm.canStartSplat)

                Button(vm.isRunningTraining ? "Pause Training" : "Resume Training") {
                    vm.togglePauseTraining()
                }
                .disabled(!vm.canPauseSplat)

                Button("Continue Project Training…") { vm.continueStudioProject() }
                    .disabled(!vm.canContinueStudioProject)

                Divider()

                Button("Evaluate Train / Test") {
                    vm.runEvaluation()
                }
                .disabled(vm.isWritingProject || (!vm.snapshot.isLiveTraining || vm.isEvaluating))

                Button("Finish Training Now") {
                    vm.requestFinishTrainingEarly()
                }
                .disabled(vm.isWritingProject || (!vm.snapshot.isLiveTraining || vm.snapshot.isFinished || vm.snapshot.iteration == 0 || vm.isProcessingEdit))

                Button("Hand Off to Edit Scene") {
                    vm.showSceneInspector = true
                    vm.requestHandoffToEdit(targetTab: .edit, autosave: true)
                }
                .disabled(vm.isWritingProject || (!vm.hasScene || vm.isProcessingEdit))
            }
        }
    }
}
