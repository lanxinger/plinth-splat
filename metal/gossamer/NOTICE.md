# Gossamer camera helper

Plinth modifies PhotoFile.swift, PhotoSet.swift, ImageProcessor.swift and Refine/Features.swift to apply foreground masks to network crops and restrict SIFT keypoint selection to the turntable subject. CameraFinder.swift and CameraRefiner.swift allow recovery of unplaced views when triangulated foreground observations strongly support a pose.

Based on [Fabric-Project/Gossamer](https://github.com/Fabric-Project/Gossamer/tree/b38dd6edd212cdb245537df8596fe1f7a6bd3be8) under the included Apache License 2.0. The upstream authors retain their respective copyrights.

Plinth builds a camera-only command-line entry point. Plinth changes the shader lookup in GPU.swift and PreviewScene.swift, splits a progress calculation in VGGTMu.swift for Swift type checking and retains measured feature observations in CameraRefiner.swift and ColmapScene.swift for export. Plinth adds a tiled Metal implementation in DescriptorMatcher.swift and DescriptorMatcher.metal to compute forward and reverse scores together. FeatureMatcher.swift selects this implementation when available. The MPS fallback scans each descriptor row across a SIMD group in Matching.metal. This preserves the candidate pairs, descriptor values, tie order and matching thresholds. The helper uses the original VGGT-μ inference, feature detection, placement and bundle adjustment algorithms.

Plinth modifies Refine/Features.swift to dispatch FeatureBlur.metal on adjacent pixels in pairs. It retains the scalar blur in Features.metal as a fallback. Refine/FeatureMatcher.swift stores the original descriptor bytes for the GPU transpose path. DescriptorMatcher.metal expands one pair at a time, transposes the right operand before scoring, and unrolls the matrix and ranking loops. The CPU-packed tiled and MPS paths retain their original half-precision inputs.

Plinth also modifies CameraRefiner.swift and BundleAdjuster.swift to use CameraSolver.swift. It preserves stable match order, writes transposed camera block products into contiguous rows and solves four independent rows per SIMD operation during Cholesky factorization.

Plinth changes CameraRefiner.swift and FeatureMatcher.swift to allow matching the remaining image pairs concurrently with the initial solve. PairMatching.swift restores the original pair order before placement. CameraWork.swift limits this concurrency and the per-step point cache in BundleAdjuster.swift according to available memory. PairGeometry.swift uses the SIMD normal equations in CameraSolver.swift for the lower triangle of the six-parameter fit.

Plinth changes PhotoSet.swift, CameraFinder.swift and CameraRefiner.swift to support concurrent SIFT extraction, photo preparation and VGGT-μ inference. FeatureExtraction.swift reads immutable batches of cached photos when memory permits. BundleAdjuster.swift uses CameraSolver.swift to process groups of four adjacent camera and lens columns together.

Plinth changes CameraFinder.swift, CameraRefiner.swift and BundleAdjuster.swift to skip unused previews, pack measured observations directly, reuse identical triangulation fits and skip identity rig rotations. ColorMatch.swift uses ColorCalibration.swift to reuse scratch buffers for the exposure equations and solve RGB channels independently when memory permits. CameraWork.swift limits this concurrency.

Plinth adapts the rotated SIFT window from [c299c893](https://github.com/Fabric-Project/Gossamer/commit/c299c8936d62931321e93ef9f4164da4b4957ade) in FeatureDescriptors.metal and the reusable observation rows and color calculations from [4f18cfb2](https://github.com/Fabric-Project/Gossamer/commit/4f18cfb26bf666b045d030138247022509ef9b8f) in BundleAdjuster.swift, CameraRefiner.swift and ColorCalibration.swift. The helper keeps its exact matcher and convergence criteria.

SafeTensors.swift checks tensor sizes and offsets before loading weights, following [d36a3334](https://github.com/Fabric-Project/Gossamer/commit/d36a333489c83cf74925fe2f987510d1afd30789) and [51262af7](https://github.com/Fabric-Project/Gossamer/commit/51262af72266c60fa8ae9d8239563e5ca257cb76). PhotoSet.swift releases temporary objects after each batch. Plinth's Metal trainer adapts the temporary photo storage and read-ahead strategy from [2a5ce29d](https://github.com/Fabric-Project/Gossamer/commit/2a5ce29d85e22cd83c03a1e0a259e1adaf96e4c7) to COLMAP training images and masks.

The optional [VGGT-μ](https://github.com/davnords/VGGT-Mu) weights are distributed separately. They are subject to the [DINOv3 license](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md).
