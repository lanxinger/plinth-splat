import SwiftUI

struct ExportStudioInspectorView: View {
    @ObservedObject var vm: StudioViewModel
    @State private var showExportOptions = false
    @State private var showMeshOptions = false

    var body: some View {
        VStack(alignment: .leading, spacing: 12) {
            ScrollView {
                VStack(alignment: .leading, spacing: 14) {
                    // Destination
                    VStack(alignment: .leading, spacing: 6) {
                        Text("Destination")
                            .font(PlinthDesign.titleFont(13))
                        TextField("File base name", text: $vm.exportSelection.baseName)
                            .plinthTextFieldStyle(compact: true)
                        TextField("Output folder", text: $vm.exportSelection.outputDir)
                            .plinthTextFieldStyle(compact: true)
                        Button("Choose Folder…") {
                            vm.chooseOutputFolder(forExport: true)
                        }
                        .buttonStyle(PlinthSecondaryButtonStyle(compact: true))
                    }

                    Divider()

                    // Splat formats
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Splat Formats")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        Toggle("PlayCanvas SOG v3 (.sog)", isOn: $vm.exportSelection.exportSOG)
                            .font(PlinthDesign.bodyFont(11.5))
                        Toggle("\(IGSStudioEngine.spzExportLabel) (.spz)", isOn: $vm.exportSelection.exportSPZ)
                            .font(PlinthDesign.bodyFont(11.5))
                        Toggle("Web-Viewer Splat (.splat)", isOn: $vm.exportSelection.exportSplat)
                            .font(PlinthDesign.bodyFont(11.5))
                        Toggle(vm.snapshot.isLiveTraining ? "Checkpoint (PLY + cameras)" : "Standard 3DGS (.ply)",
                               isOn: $vm.exportSelection.exportPLY)
                            .font(PlinthDesign.bodyFont(11.5))

                        DisclosureGroup("Export Options", isExpanded: $showExportOptions) {
                            VStack(alignment: .leading, spacing: 8) {
                                if vm.exportSelection.exportSOG {
                                    Text("SOG Palette Size")
                                        .font(PlinthDesign.bodyFont(11))
                                        .foregroundStyle(PlinthDesign.secondaryText)
                                    PlinthSegmentedPicker(
                                        selection: $vm.exportSelection.sogPaletteSize,
                                        items: [0, 1024, 4096, 16384, 65536],
                                        label: {
                                            switch $0 {
                                            case 1024: return "1k"
                                            case 4096: return "4k"
                                            case 16384: return "16k"
                                            case 65536: return "64k"
                                            default: return "Auto"
                                            }
                                        },
                                        compact: true
                                    )
                                }

                                HStack {
                                    Text("Optional Decimate")
                                        .font(PlinthDesign.bodyFont(11))
                                        .foregroundStyle(PlinthDesign.secondaryText)
                                    Spacer()
                                    Text(vm.exportSelection.decimateTarget == 0 ? "Off" : formatCount(vm.exportSelection.decimateTarget))
                                        .font(PlinthDesign.monoFont(11))
                                        .foregroundStyle(PlinthDesign.text)
                                }
                                Slider(
                                    value: Binding(
                                        get: { Double(vm.exportSelection.decimateTarget) },
                                        set: { vm.exportSelection.decimateTarget = Int($0) }
                                    ),
                                    in: 0...500_000,
                                    step: 25_000
                                )
                            }
                            .padding(.top, 6)
                        }
                        .font(PlinthDesign.bodyMediumFont(11))
                        .foregroundStyle(PlinthDesign.text)
                    }

                    Divider()

                    // Textured Mesh formats
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Textured Mesh")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        Toggle("Apple Quick Look (.usdz)", isOn: $vm.exportSelection.exportUSDZ)
                            .font(PlinthDesign.bodyFont(11.5))
                        Toggle("glTF Binary (.glb)", isOn: $vm.exportSelection.exportGLB)
                            .font(PlinthDesign.bodyFont(11.5))
                        Toggle("Wavefront OBJ (.obj)", isOn: $vm.exportSelection.exportOBJ)
                            .font(PlinthDesign.bodyFont(11.5))

                        if vm.exportSelection.exportUSDZ || vm.exportSelection.exportGLB || vm.exportSelection.exportOBJ {
                            DisclosureGroup("Mesh Options", isExpanded: $showMeshOptions) {
                                VStack(alignment: .leading, spacing: 8) {
                                    Toggle("Photo-Projected UV Atlas", isOn: $vm.exportSelection.meshPhotoProject)
                                        .font(PlinthDesign.bodyFont(11))
                                    Toggle("Bake Texture Atlas", isOn: $vm.exportSelection.meshBakeTexture)
                                        .font(PlinthDesign.bodyFont(11))
                                    Stepper("TSDF Res: \(vm.exportSelection.meshResolution)",
                                            value: $vm.exportSelection.meshResolution, in: 128...384, step: 64)
                                        .font(PlinthDesign.bodyFont(11))
                                    Stepper("Target Faces: \(formatCount(vm.exportSelection.meshTargetFaces))",
                                            value: $vm.exportSelection.meshTargetFaces, in: 5_000...150_000, step: 5_000)
                                        .font(PlinthDesign.bodyFont(11))
                                    Text("Texture Size")
                                        .font(PlinthDesign.bodyFont(11))
                                        .foregroundStyle(PlinthDesign.secondaryText)
                                    PlinthSegmentedPicker(
                                        selection: $vm.exportSelection.meshAtlasRes,
                                        items: [1024, 2048, 4096],
                                        label: { "\($0)" },
                                        compact: true
                                    )
                                }
                                .padding(.top, 6)
                            }
                            .font(PlinthDesign.bodyMediumFont(11))
                            .foregroundStyle(PlinthDesign.text)
                        }
                    }

                    Divider()

                    // Turntable Video
                    VStack(alignment: .leading, spacing: 8) {
                        Text("Turntable Preview Video")
                            .font(PlinthDesign.titleFont(13))
                            .foregroundStyle(PlinthDesign.text)
                        Toggle("360° Turntable Video (.mp4)", isOn: $vm.exportSelection.exportMP4)
                            .font(PlinthDesign.bodyFont(11.5))
                        if vm.exportSelection.exportMP4 {
                            Text("Resolution")
                                .font(PlinthDesign.bodyFont(11))
                                .foregroundStyle(PlinthDesign.secondaryText)
                            PlinthSegmentedPicker(
                                selection: $vm.exportSelection.mp4Resolution,
                                items: [720, 1080],
                                label: { "\($0)p" },
                                compact: true
                            )
                            Text("Duration")
                                .font(PlinthDesign.bodyFont(11))
                                .foregroundStyle(PlinthDesign.secondaryText)
                            PlinthSegmentedPicker(
                                selection: $vm.exportSelection.mp4Seconds,
                                items: [4, 6, 8],
                                label: { "\($0)s" },
                                compact: true
                            )
                        }
                    }

                    // Recent outputs
                    if !vm.artifacts.isEmpty {
                        Divider()
                        VStack(alignment: .leading, spacing: 8) {
                            Text("Recent Outputs")
                                .font(PlinthDesign.titleFont(13))
                                .foregroundStyle(PlinthDesign.text)
                            ForEach(vm.artifacts) { art in
                                VStack(alignment: .leading, spacing: 4) {
                                    HStack(spacing: 6) {
                                        PlinthBadge(text: art.format, color: PlinthDesign.accentText)
                                        Spacer()
                                        Text(formatBytes(art.sizeBytes))
                                            .font(PlinthDesign.monoFont(10.5))
                                            .foregroundStyle(PlinthDesign.secondaryText)
                                        Text(String(format: "%.1fs", art.elapsedSec))
                                            .font(PlinthDesign.monoFont(10))
                                            .foregroundStyle(PlinthDesign.tertiaryText)
                                    }
                                    Text(art.summary)
                                        .font(PlinthDesign.bodyFont(10.5))
                                        .foregroundStyle(PlinthDesign.secondaryText)
                                    HStack(spacing: 6) {
                                        Button("Quick Look") { vm.previewArtifact(art.url) }
                                            .fixedSize(horizontal: true, vertical: false)
                                        Button("Finder") { vm.revealInFinder(art.url) }
                                            .fixedSize(horizontal: true, vertical: false)
                                        Button("Copy") { vm.copyPath(art.url) }
                                            .fixedSize(horizontal: true, vertical: false)
                                        Spacer(minLength: 0)
                                    }
                                    .buttonStyle(PlinthToolbarButtonStyle())
                                }
                                .padding(8)
                                .background(PlinthDesign.card, in: RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous))
                                .overlay(RoundedRectangle(cornerRadius: PlinthDesign.cornerRadius, style: .continuous).strokeBorder(PlinthDesign.cardBorder, lineWidth: 1))
                            }
                        }
                    }
                }
                .padding(.trailing, 2)
            }
            .scrollBounceBehavior(.basedOnSize)

            VStack(spacing: 8) {
                if !vm.exportStatusText.isEmpty {
                    HStack(spacing: 6) {
                        if vm.isExporting { ProgressView().controlSize(.small).tint(PlinthDesign.purple) }
                        Text(vm.exportStatusText)
                            .font(PlinthDesign.bodyFont(11))
                            .foregroundStyle(vm.exportHadFailures ? PlinthDesign.coral : PlinthDesign.secondaryText)
                        Spacer()
                    }
                }
                Button(vm.isExporting ? "Exporting…" : "Export Selected Formats") {
                    vm.requestSelectedExports()
                }
                .buttonStyle(PlinthPrimaryButtonStyle(fullWidth: true))
                .disabled(!vm.hasScene || vm.isExporting)
            }
        }
    }
}
