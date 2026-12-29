import Charts
import SwiftUI

struct WorkingSidebarView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        let s = vm.snapshot
        let frac = s.maxIterations > 0 ? min(1.0, Double(s.iteration) / Double(s.maxIterations)) : 0.0
        let remaining = max(0, Double(s.maxIterations) - Double(s.iteration))
        let eta = (s.itersPerSec > 0.1 && !s.isFinished) ? (remaining / s.itersPerSec) : 0.0
        let activeStep = vm.isPreprocessing ? 0 : (vm.isLoadingScene ? 1 : 2)
        let isPaused = (activeStep == 2 && !vm.isRunningTraining && !s.isFinished && !vm.isEvaluating)
        let headerTitle: String = {
            if vm.isEvaluating { return "Evaluating splat" }
            if isPaused { return "Training paused" }
            return "Making your splat"
        }()

        VStack(alignment: .leading, spacing: 18) {
            VStack(alignment: .leading, spacing: 4) {
                HStack(spacing: 8) {
                    PlinthLogoView(size: 22, style: .badge)
                    Text(headerTitle)
                        .font(PlinthDesign.titleFont(18))
                        .foregroundStyle(PlinthDesign.text)
                }
                Text(vm.activeModeSummary)
                    .font(PlinthDesign.bodyFont(11))
                    .foregroundStyle(PlinthDesign.secondaryText)
            }

            VStack(alignment: .leading, spacing: 14) {
                stepRow(
                    title: "Preparing photos & poses",
                    stepIndex: 0,
                    activeStep: activeStep,
                    fraction: activeStep == 0 ? vm.sfmProgress : nil,
                    isPaused: false
                )
                stepRow(
                    title: "Loading on Metal 4.1",
                    stepIndex: 1,
                    activeStep: activeStep,
                    fraction: vm.sceneLoadProgress,
                    isPaused: false
                )
                stepRow(
                    title: isPaused ? "Training (Paused)" : "Training",
                    stepIndex: 2,
                    activeStep: activeStep,
                    fraction: frac,
                    isPaused: isPaused
                )
            }

            if activeStep == 2 {
                VStack(alignment: .leading, spacing: 4) {
                    if isPaused {
                        Text("Paused at iteration \(Int(s.iteration).formatted()) of \(Int(s.maxIterations).formatted())")
                            .font(PlinthDesign.bodyMediumFont(11.5))
                            .foregroundStyle(PlinthDesign.warning)
                    } else if eta > 0.1 {
                        Text("\(formatDuration(eta)) left")
                            .font(PlinthDesign.bodyFont(11.5))
                            .foregroundStyle(PlinthDesign.secondaryText)
                    }
                    if s.gaussianCount > 0 {
                        Text("\(Int(s.gaussianCount).formatted()) splats")
                            .font(PlinthDesign.monoFont(11.5))
                            .foregroundStyle(PlinthDesign.secondaryText)
                    }
                }

                Grid(alignment: .leadingFirstTextBaseline, horizontalSpacing: 12, verticalSpacing: 5) {
                    detailGridRow("Iteration", "\(s.iteration) / \(s.maxIterations)")
                    detailGridRow("Loss", String(format: "%.4f", s.loss))
                    detailGridRow("Photo match", s.psnr > 0 ? formatPSNRWithQuality(Double(s.psnr), decimals: 2) : "—")
                    if let e = vm.evalResult {
                        detailGridRow("Eval Train", String(format: "%.2f dB / %.4f", e.trainPSNR, e.trainSSIM))
                        if e.testViews > 0 {
                            detailGridRow("Eval Test", String(format: "%.2f dB / %.4f", e.testPSNR, e.testSSIM))
                        }
                    } else if let lastEval = vm.evalCurveHistory.last {
                        detailGridRow("Test PSNR", String(format: "%.2f dB / %.4f", lastEval.testPSNR, lastEval.testSSIM))
                    }
                    detailGridRow("Speed", isPaused ? "Paused" : String(format: "%.1f it/s", s.itersPerSec))
                    detailGridRow("Memory", String(format: "%.0f MB", s.memoryMB))
                }
            } else {
                VStack(alignment: .leading, spacing: 4) {
                    Text(vm.statusMessage)
                        .font(PlinthDesign.bodyFont(11.5))
                        .foregroundStyle(PlinthDesign.secondaryText)
                        .fixedSize(horizontal: false, vertical: true)
                    if activeStep == 0 && vm.liveSfmCameras > 0 {
                        Text("\(vm.liveSfmCameras) cameras · \(formatCount(vm.liveSfmPoints)) sparse points")
                            .font(PlinthDesign.monoFont(10.5))
                            .foregroundStyle(PlinthDesign.tertiaryText)
                    }
                }
            }

            HStack(spacing: 8) {
                Toggle("Live Charts", isOn: $vm.showChartsStrip)
                    .toggleStyle(.checkbox)
                    .disabled(vm.metricsHistory.isEmpty)
                Spacer()
                Toggle("Logs", isOn: $vm.showLogDrawer)
                    .toggleStyle(.checkbox)
            }
            .font(PlinthDesign.bodyFont(11.5))

            Spacer()

            if vm.hasScene {
                gossamerNote("Drag to orbit, right-drag to pan, or use the wheel or pinch to zoom. Fly with WASD / QE. Double-click, double-tap or press R to reset. Space pauses training.")
            }

            VStack(spacing: 8) {
                if s.isLiveTraining && !s.isFinished {
                    if s.iteration > 0 {
                        Button("Finish Now") {
                            vm.requestFinishTrainingEarly()
                        }
                        .buttonStyle(PlinthPrimaryButtonStyle(compact: true, fullWidth: true))
                        .disabled(vm.isEvaluating || vm.isLoadingScene || vm.isProcessingEdit)
                    }

                    Button(vm.isRunningTraining ? "Pause" : "Resume") {
                        vm.togglePauseTraining()
                    }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                    .disabled(vm.isEvaluating || vm.isLoadingScene)

                    if vm.params.evalSplit {
                        Button(vm.isEvaluating ? "Evaluating…" : "Evaluate Train / Test") {
                            vm.runEvaluation()
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                        .disabled(vm.isEvaluating)
                    }

                    Button("Export Checkpoint…") {
                        vm.showLiveExportSheet = true
                    }
                    .buttonStyle(PlinthSecondaryButtonStyle(compact: true, fullWidth: true))
                    .disabled(!vm.hasScene || vm.isExporting)
                }

                Button("Cancel") {
                    vm.requestDiscard(.cancelWork)
                }
                .buttonStyle(PlinthDestructiveButtonStyle(compact: true, fullWidth: true))
                // With a photo open, Esc closes the photo instead.
                .keyboardShortcut(vm.selectedPhotoIndex == nil ? .cancelAction : nil)
            }
        }
        .padding(18)
        .frame(maxHeight: .infinity, alignment: .top)
    }

    @ViewBuilder
    private func stepRow(title: String, stepIndex: Int, activeStep: Int, fraction: Double?, isPaused: Bool) -> some View {
        let isDone = stepIndex < activeStep
        let isCurrent = stepIndex == activeStep
        let iconName = isDone ? "checkmark.circle.fill" : (isCurrent ? (isPaused ? "pause.circle.fill" : "circle.dotted") : "circle")
        let iconColor = isDone ? PlinthDesign.success : (isCurrent ? (isPaused ? PlinthDesign.warning : PlinthDesign.accentText) : PlinthDesign.secondaryText)
        VStack(alignment: .leading, spacing: 5) {
            Label {
                Text(title)
                    .font(isCurrent ? PlinthDesign.bodyMediumFont(12) : PlinthDesign.bodyFont(12))
            } icon: {
                Image(systemName: iconName)
                    .foregroundStyle(iconColor)
            }
            .foregroundStyle(isCurrent || isDone ? PlinthDesign.text : PlinthDesign.secondaryText)

            if isCurrent {
                if let fraction {
                    ProgressView(value: min(max(fraction, 0), 1))
                        .tint(isPaused ? PlinthDesign.warning : PlinthDesign.purple)
                        .accessibilityLabel(title)
                } else {
                    ProgressView()
                        .tint(PlinthDesign.purple)
                        .controlSize(.small)
                }
            }
        }
        .accessibilityElement(children: .combine)
        .accessibilityValue(isDone ? "Done" : (isCurrent ? (isPaused ? "Paused" : "In progress") : "Waiting"))
    }

    private func formatDuration(_ seconds: Double) -> String {
        if seconds < 10 { return "A few seconds" }
        if seconds < 55 { return "About \(Int((seconds / 5).rounded(.up)) * 5) seconds" }
        let minutes = (seconds / 30).rounded() / 2
        return minutes == 1 ? "About 1 minute" : "About \(minutes.formatted()) minutes"
    }
}

struct LiveChartsStripView: View {
    @ObservedObject var vm: StudioViewModel

    var body: some View {
        HStack(spacing: 10) {
            chartCard("Loss") {
                Chart(vm.metricsHistory) { s in
                    LineMark(x: .value("Iter", s.iteration), y: .value("Loss", s.loss))
                        .foregroundStyle(PlinthDesign.warning)
                        .interpolationMethod(.catmullRom)
                }
            }
            chartCard("PSNR (dB)") {
                Chart {
                    ForEach(vm.metricsHistory) { s in
                        LineMark(x: .value("Iter", s.iteration), y: .value("PSNR", s.psnr))
                            .foregroundStyle(PlinthDesign.purple)
                            .interpolationMethod(.catmullRom)
                    }
                    ForEach(vm.evalCurveHistory) { e in
                        LineMark(x: .value("Iter", e.iteration), y: .value("Test PSNR", e.testPSNR))
                            .foregroundStyle(PlinthDesign.success)
                            .lineStyle(StrokeStyle(lineWidth: 1.5, dash: [4, 2]))
                        PointMark(x: .value("Iter", e.iteration), y: .value("Test PSNR", e.testPSNR))
                            .foregroundStyle(PlinthDesign.success)
                            .symbolSize(18)
                    }
                }
            }
            chartCard("Gaussians") {
                Chart(vm.metricsHistory) { s in
                    AreaMark(x: .value("Iter", s.iteration), y: .value("Count", s.gaussians))
                        .foregroundStyle(PlinthDesign.cyan.opacity(0.20))
                    LineMark(x: .value("Iter", s.iteration), y: .value("Count", s.gaussians))
                        .foregroundStyle(PlinthDesign.cyan)
                }
            }
        }
        .padding(.horizontal, 12)
        .padding(.vertical, 8)
        .frame(height: 118)
        .background(PlinthDesign.background)
    }

    private func chartCard<C: View>(_ title: String, @ViewBuilder chart: () -> C) -> some View {
        VStack(alignment: .leading, spacing: 4) {
            Text(title)
                .font(PlinthDesign.bodyMediumFont(10.5))
                .foregroundStyle(PlinthDesign.secondaryText)
            chart()
                .chartXAxis(.hidden)
                .chartYAxis {
                    AxisMarks(position: .leading, values: .automatic(desiredCount: 3)) {
                        AxisValueLabel().font(.system(size: 9, design: .monospaced))
                    }
                }
        }
        .padding(8)
        .frame(maxWidth: .infinity, maxHeight: .infinity)
        .background(PlinthDesign.card, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
        .overlay(RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous).strokeBorder(PlinthDesign.cardBorder, lineWidth: 1))
    }
}
