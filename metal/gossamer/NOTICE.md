# Gossamer camera helper

Based on [Fabric-Project/Gossamer](https://github.com/Fabric-Project/Gossamer/tree/b38dd6edd212cdb245537df8596fe1f7a6bd3be8) under the included Apache License 2.0. The upstream authors retain their respective copyrights.

Plinth builds a camera-only command-line entry point. Plinth changes the shader lookup in GPU.swift and PreviewScene.swift, splits a progress calculation in VGGTMu.swift for Swift type checking and retains measured feature observations in CameraRefiner.swift and ColmapScene.swift for export. In FeatureMatcher.swift and Matching.metal, Plinth distributes each descriptor row across a SIMD group. This preserves the candidate pairs, descriptor values, tie order and matching thresholds. The helper uses the original VGGT-μ inference, feature detection, placement and bundle adjustment algorithms.

The optional [VGGT-μ](https://github.com/davnords/VGGT-Mu) weights are distributed separately. They are subject to the [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
