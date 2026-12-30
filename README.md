<h1 align="center">Plinth Splat</h1>

<p align="center"><strong>Native Apple Silicon (Metal 4.1) 3D Gaussian Splatting engine, capture pipeline &amp; macOS Studio app</strong></p>

<p align="center">
  <img src="https://img.shields.io/badge/macOS-27%2B_·_Apple_Silicon-black?logo=apple" alt="macOS 27+ Apple Silicon">
  <img src="https://img.shields.io/badge/Metal-4.1_·_MetalFX-blue" alt="Metal 4.1 & MetalFX">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-green" alt="License: Apache 2.0"></a>
</p>

![Plinth Splat Studio showing a reconstructed rabbit sculpture, its masked reference photo, and the training summary](assets/studio-whitecube.webp)

*WhiteCube · Studio reconstructed the sculpture from 82 photos using the Quick preset.*

**Plinth Splat** (`lanxinger/plinth-splat`) is the Apple Silicon 3D Gaussian Splatting engine in the **Plinth** ecosystem alongside **Plinth** (iOS/macOS capture), [`colmap-metal`](https://github.com/lanxinger/colmap-metal) (Metal GPU SfM), **MetalSplatter**, and **SplatKit**. Built directly on **Metal 4.1**, **MetalFX**, **unified memory (`MTLResourceStorageModeShared`)**, **Accelerate/AMX**, **ImageIO**, and **SwiftUI**, it runs the entire pipeline locally on Mac — from raw iOS HEIC captures, Quick Scans, videos, or unposed photos through training, editing, and compressed splat or photo-textured USDZ/GLB export.

> **macOS version note:** Current builds target **macOS 27+ (Metal 4.1)**. For the final Metal 3.1 release (macOS 14–26), see [v0.4.0-metal](https://github.com/lanxinger/plinth-splat/releases/tag/v0.4.0-metal).

For the full CLI flag reference, architecture internals, and wave-by-wave benchmark history, see [metal/README.md](metal/README.md).

---

## Features & Architecture Highlights

- **Native Metal 4.1 Runtime & GPU-Driven Indirect Pipeline**: Uses `MTL4CommandQueue`, pooled `MTL4CommandBuffer`/`MTL4CommandAllocator`/`MTL4ArgumentTable`, per-slot `MTLResidencySet` diffing, unified compute+blit encoders with explicit barriers, `MTLSharedEvent` timeline sync, and single-command-buffer indirect dispatch with async `B=1` double-buffering.
- **High-Throughput Training & Quality Profile**: Parallel tile-list slicing (`> 512` splats/tile) for straggler tiles, 32-bit packed tile-depth radix sort (64-bit fallback), FP16 scaled `sh_rest` Adam moments (`50%` less optimizer memory), `uint8_t` CHW targets with LRU low-VRAM streaming, separable `11×11` Gaussian D-SSIM, `compact_box_mult` tail annealing, and auto-scaled Quality defaults (`>= 2500` iters).
- **2DGS Surfaces & Photo-Projected Textured Meshes**: Planar 2DGS disks (`--2dgs`), depth-normal consistency (`--lambda_normal`), order-invariant West/Welford depth-distortion regularization (`--lambda_distort`), GPU TSDF + Marching Tetrahedra extraction, Garland–Heckbert QEM decimation, and multi-view hardware-visibility photo-projected UV atlas baking to `.obj`, `.glb`, and `/usr/bin/usdchecker`-verified `.usdz`.
- **Advanced Reconstruction Controls**: Mip-Splatting 2D/3D anti-aliasing (`--mip_splatting`), gradient-weighted 3DGS-MCMC (`--mcmc`), zero-atomic per-view 3D bilateral grid (`--bilagrid`), affine appearance compensation (`--appearance`), analytical SE(3) pose refinement (`--opt_poses`), standalone `(cx, cy)` principal-point refinement (`--opt_pp`, `--native_pp`), SO(3) gravity prior (`--gravity_reg`), final-quarter EMA averaging (`--ema_final`), linear-light Cauchy-IRLS `ColorMatch` (`--color_match`), iOS EXIF EV100 exposure compensation (`--exif_exposure`), opacity training from foreground masks (`--transparent_background`) and visual-hull filtering (`--visual_hull_cull`), checkpoint resume (`--resume` / `--save_resume`), and periodic held-out eval (`--eval_every`).
- **Metal-Accelerated SfM, Turntable Mode & Monocular Priors**: Built-in zero-install `instantgs-sfm-metal` (wrapping `ColmapSparse.xcframework` from [`lanxinger/colmap-metal`](https://github.com/lanxinger/colmap-metal)) plus desktop `colmap-metal` `global_mapper` support, automatic SfM → neural pose fallback (**Depth Anything 3** / **VGGT-1B** on PyTorch MPS when SfM fails or registers `< 50%`, configurable via `--min-reg-frac` and `--neural-fallback-max-views`), **Turntable Mode (`--turntable`)** running foreground masking before posing (`--ImageReader.mask_path` on `colmap-metal`, feathered masked staging + original-RGB restore on `ColmapSparse` / neural pose), zero-LiDAR **Depth Anything V3** monocular depth (`pearson_disp`), and foreground auto-masking with **BiRefNet** (default) or fast **Apple Vision** (`--mask-backend vision`).
- **Interactive MetalFX Viewer & Compact Compression**: Real-time `instantgs-viewer` with **MetalFX Spatial & Temporal** upscaling, FP16 compact inference layout (`24 B/G`, `~36–40%` less VRAM, `18%` faster real-scene frame time), split-screen Ground Truth comparison, keyframe MP4 export, interactive `Edit Scene` tools (crop, brush delete, PCA auto-level, undo/redo), and Metal GPU **PlayCanvas SOG v3** k-means & Morton decimation, **SPZ v4**, `.splat`, and `.ply` export.

---

## Supported Inputs & Plinth Capture Pipeline

| Input | Handling |
| --- | --- |
| **Plinth iOS HEIC photos** | Native ImageIO/AVFoundation extractor (`instantgs-heic-extract`) reads orientation-matched images, embedded `AVDepthData`, EXIF/TIFF gravity metadata, and focal priors (plus sibling `_depth.TIF` / `_gravity.TXT` sidecars). Aligns world leveling and LiDAR metric scale after SfM and attaches `--gravity_reg`. |
| **Plinth `ARQuickScan.json`** | Direct native loader with embedded ARKit poses and depth maps; optional `--refine-arquickscan` runs Metal SIFT known-pose bundle adjustment via `instantgs-sfm-metal`. |
| **Unposed photo folders** | Auto-routes through built-in `ColmapSparse-Metal` (`2..256` images, `PINHOLE`/`SIMPLE_RADIAL`/`RADIAL`/`OPENCV`) or desktop `colmap-metal` (`global_mapper`), with automatic fallback to neural `DA3`/`VGGT` pose estimation if SfM fails or registers `< --min-reg-frac` (default `50%`, `<= 64` views). Add `--turntable` to mask out static backgrounds before posing. |
| **Walkthrough videos (`.mov`/`.mp4`)** | Studio selects sharp frames by camera motion and supports [frame-accurate trimming](metal/README.md#video-trimming) on compatible videos. The Python CLI samples the full video with `ffmpeg`. |
| **Polycam `keyframes/`** | Direct zero-conversion loader preferring `corrected_images`/`corrected_cameras` + LiDAR depth maps. |
| **Record3D (`metadata` + `rgbd/`)** | Direct loader with native macOS `libcompression` LZFSE `.depth` decoding and metric point-cloud init. |
| **COLMAP (`sparse/`)** | Binary (`.bin`) and text (`.txt`) sparse reconstructions with automatic lens undistortion (`SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL`, `OPENCV`, `FULL_OPENCV`, fisheye models). |
| **Nerfstudio / ARKit `transforms.json`** | Single or paired `transforms_train.json` + `transforms_test.json` with optional `depth_file_path` and `masks/`. |
| **Trained scenes** | Direct drag-and-drop viewing and editing of `.sog` (v2/v3), `.spz` (v2–v4), `.splat`, `.ply`, or trained model directories. Studio detects SH4 in SPZ, PLY and SOG files. |

---

## Plinth Splat Studio (`PlinthSplat.app`)

Studio is a native macOS 27+ app built with SwiftUI and Metal 4.1 on top of `libinstantgs_metal.a`.

| Browse the WhiteCube photos | Compare the photo with the splat (⌘G) |
| --- | --- |
| [![Photo browser with the rabbit sculpture selected and Object and Quick settings visible](assets/studio-input.webp)](assets/studio-input.webp) | [![Compare Photo with Cutout selected and a vertical divider between the rabbit photo on the left and the rendered splat on the right](assets/studio-compare.webp)](assets/studio-compare.webp) |

- **Photo Browser** accepts captures, videos, photo folders, Plinth projects and splat scenes. Studio skips paired Live Photo companion movies. Browse **All** photos or choose **Needs Attention** to find weak camera placements, exposure shifts and registration failures. Preview foreground masks, step through photos with ⌘← and ⌘→, or press ⌘0 for an overview.
- **Zero-Python Native Pipeline**: Runs **motion-spaced video frame extraction** (`AVAssetReader` Y-plane motion & sharpness scan + `AVFoundation`), Plinth HEIC depth/gravity extraction (`instantgs-heic-extract`), foreground masking (**CoreML BiRefNet** or built-in **Apple Vision** — zero downloads or Python), **Apple Vision `VNFeaturePrintObservation` adaptive top-12..20 pair retrieval** for built-in `instantgs-sfm-metal` and desktop `colmap-metal` (`matches_importer`), monocular depth (**CoreML DA3**), Metal SfM (`instantgs-sfm-metal` / desktop `colmap-metal`), and C++ gravity/LiDAR scale alignment (`plinth_align.mm`) natively inside the app bundle. Python is only invoked for optional PyTorch MPS neural pose (`DA3-Pose` / `VGGT-1B`) fallback.
- **Configure** the capture as *Object* to isolate the subject or *Environment* to keep the surrounding scene. Object mode enables **Train transparent background** by default. It uses the masks to train opacity, including along the outline. Turn it off to ignore pixels outside the masks.
- **Image Preparation** defaults to *Fast* for unposed photos and video. It uses Apple Vision masks and skips DA3. *Balanced* keeps the faster photo matching and uses BiRefNet and DA3 when available. *Maximum Quality* uses the full matching settings. The Batch Queue shares this choice. [See the preparation settings](metal/README.md#image-preparation).
- **Camera reuse** is on by default for automatic photo preparation. Drop an `images/` folder to see matching COLMAP or transforms cameras under **Image Preparation**, reveal their files in Finder or turn reuse off. Keep the same output folder to reuse a previous Studio solve. [How Studio checks cameras and detects fisheyes](metal/README.md#camera-reuse-and-fisheye-detection).
- **Fresh camera estimates** use **Metal Alignment** on 16–256 stills with the Fast preset and default camera settings. Enable **Object → Turntable capture** to align the masked foreground of a rotating subject. Choose **Models & Add-ons → Metal Alignment** to review the terms and download 241 MB. Studio falls back to COLMAP on a missing model, weak solution or failed solver. [Camera settings and build options](metal/README.md#metal-alignment).
- **Training Quality** is independent of Image Preparation. Choose *Quick* for a 3,000-step preview, *Standard* for 15,000 steps at Auto resolution or *High Quality* for 30,000 steps at full resolution. Quick uses up to half size with a 1,600 px limit on the longer edge and stops adding splats at 500,000. Larger starting clouds stay intact. Choose **Image Size → Half** for the previous Quick settings.
- **Training strategies** are on by default for all three Studio presets, including the Batch Queue. Each preset shuffles camera passes, prunes using optimizer history and prioritizes detail where multiple photos show errors. Adjust them individually under **Advanced Settings → Expert Tuning**. [Preset defaults and overrides](metal/README.md#training-strategies).
- **[Hold out test photos](metal/README.md#held-out-photos)** reserves entire source photos for evaluation, keeping all views of a 360° or fisheye photo together when a rig manifest is available. Studio marks them in the grid and reports PSNR and SSIM when training finishes.
- **Live training** shows the reconstruction in RGB or depth alongside progress, estimated time remaining, and optional **Live Charts**. Select a training photo and use **Compare Photo** (⌘G) to check the splat against the original. Drag to orbit and double-click or double-tap the viewport to reset the camera. Toggle camera positions with ⌘K, pause or resume with Space, and save a snapshot with ⇧⌘S.
- **[Save Project](metal/README.md#projects-and-camera-export)** (⌘S) writes a `.plinthsplat` package. Save while paused or after training finishes, before editing, to keep the optimizer. Keep the prepared dataset separately for **Continue Training**. **Save COLMAP Cameras** copies the original camera solve to a new folder without the photos.
- **Ready (`Summary | Edit | Export`)** lets you review test PSNR/SSIM and memory. Use the viewport’s inspector button or ⌥⌘0 to hide or restore the right panel. Edit with FP16 compact, Auto-Level, Recenter, AABB/Sphere crop, GPU Morton decimation and 10-level Undo/Redo. Export **SOG v3**, **SPZ v4**, `.splat`, `.ply`, native **360° turntable MP4** (`AVAssetWriter` H.264, `720p`/`1080p`, `4s`/`6s`/`8s`) and photo-projected textured `.usdz` / `.glb` / `.obj` meshes with Quick Look preview. Use **Batch Queue** (`⇧⌘B`) for unattended capture-to-export runs across multiple folders.

---

## Prerequisites & Build

- **Hardware / OS**: Apple Silicon Mac (M1/M2/M3/M4), **macOS 27+** with **Metal 4.1**
- **Toolchain**: Xcode 27+ Command Line Tools (`xcrun metal -std=metal4.1`)
- **Dependencies**:
  ```bash
  brew install cmake ninja glfw zstd
  ```
- **Studio camera helper** downloads and verifies a pinned Gossamer source archive on first build. Use `INSTANTGS_GOSSAMER_ARCHIVE` for an offline archive or configure with `-DINSTANTGS_BUILD_GOSSAMER=OFF` for a COLMAP-only native build. No network weights are bundled.
- **Optional `colmap-metal`**: CMake auto-discovers `ColmapSparse.xcframework` via `-DINSTANTGS_COLMAP_SPARSE_DIR=...`, `$COLMAP_METAL_DIR`, or a local `colmap-metal` checkout and builds `instantgs-sfm-metal` (bundling `sift.metallib` and third-party notices into Studio).

Clone and build:

```bash
git clone https://github.com/lanxinger/plinth-splat.git
cd plinth-splat
cmake -S . -B build -G Ninja
cmake --build build -j
```

Build and launch **Plinth Splat** (macOS Studio app):

```bash
cmake --build build -j --target instantgs-studio
open build/PlinthSplat.app
```

> **Download prebuilt `v1.4.1` binaries:** Notarized & signed `PlinthSplat.app` (`.dmg` + `.zip`), `InstantGS.app`, arm64 CLI tarball (including `instantgs-sfm-metal`, `instantgs-heic-extract` & `instantgs-vision-mask`), and Python MPS wheel are published on the [v1.4.1 Release](https://github.com/lanxinger/plinth-splat/releases/tag/v1.4.1).

> **Compatibility note:** Existing CLI, CMake target, and Python module names (`instantgs-train`, `instantgs-viewer`, `instantgs-sfm-metal`, `instantgs-heic-extract`, `instantgs_metal`) are intentionally kept stable while the macOS Studio app ships as `PlinthSplat.app` (`it.plinth.splat`).

---

## Usage Examples

### One-command capture pipeline (`capture_to_splat.py`)

For finer view-dependent color, select **SH 4** under **View-Dependent Lighting (SH)** in Studio or pass `--sh-degree 4` to the capture script. The default is SH3. See [training schedules and memory use](metal/README.md#spherical-harmonics-through-degree-4).

Exports `.ply`, `.splat`, `.spz` (v4), `.sog` (v3), and `.usdz` by default (pass `--no-sog` or `--no-usdz` to skip):

```bash
# Plinth iOS HEIC folder (auto-extracts embedded depth & gravity, runs Metal SfM, trains)
python3 metal/scripts/capture_to_splat.py /path/to/heic_capture --out ./out/object

# Plinth ARQuickScan.json with Metal SIFT known-pose BA refinement
python3 metal/scripts/capture_to_splat.py /path/to/quickscan --out ./out/scan --refine-arquickscan

# Walkthrough video (extracts sharp frames, runs SfM + optional DA3 mono-depth)
python3 metal/scripts/capture_to_splat.py /path/to/walkthrough.mov --out ./out/video --video-fps 2

# Turntable capture (runs BiRefNet before posing to mask static background, reuses masks for training)
python3 metal/scripts/capture_to_splat.py /path/to/turntable_photos --out ./out/turntable --turntable --transparent-background --visual-hull-cull
```

The CLI stops on `ffmpeg` decoding errors and replaces previously generated frames only after a successful run. If an older `video_frames` directory contains files but lacks the staging marker, choose a fresh `--out` directory to preserve those files.

### Training CLI (`instantgs-train`)

```bash
# Studio Quick preview for an unmasked scene, with held-out evaluation
./build/instantgs-train -s /path/to/scene -m ./out/quick -r -2 --iterations 3000 --eval \
  --max_gaussians 500000 --exif_exposure --shuffle_views --optimizer_prune_fraction 0.02 --multiview_error

# Quality Profile (7k iters, 11×11 D-SSIM, tail annealing, held-out eval + resume checkpoint)
./build/instantgs-train -s /path/to/scene -m ./out/scene_q7k --iterations 7000 --eval --eval_every 1000 --save_resume

# Isolate an object using masks and a single initial point filter
./build/instantgs-train -s /path/to/scene -m ./out/object --masks /path/to/masks \
  --transparent_background --visual_hull_cull

# 2DGS surface reconstruction + photo-projected textured USDZ/GLB mesh
./build/instantgs-train -s /path/to/scene -m ./out/scene_mesh --2dgs --lambda_normal 0.05 \
  --mesh_texture --mesh_faces 40000 --export_usdz ./out/scene.usdz --export_mesh ./out/scene.glb

# Gradient-weighted 3DGS-MCMC + mass-preserving GPU decimation to SOG v3
./build/instantgs-train -s /path/to/scene -m ./out/scene_mcmc --mcmc --mcmc_cap 150000 \
  --decimate 100000 --export_sog ./out/scene_100k.sog

# Resume from a saved checkpoint
./build/instantgs-train -s /path/to/scene -m ./out/scene_q7k --resume ./out/scene_q7k --iterations 15000 --eval
```

The CLI keeps each strategy opt-in. To use all three with any of the Studio training schedules, pass `--shuffle_views --optimizer_prune_fraction 0.02 --multiview_error`. See the four-scene comparisons for [Quick](metal/README.md#quick-training-comparison) and [Standard and High Quality](metal/README.md#standard-and-high-quality-training-comparison).

Like Studio Quick, the CLI preserves the full starting cloud, including when you resume. `--max_gaussians` limits growth during standard training. In MCMC mode, `--mcmc_cap` serves the same purpose. If the starting count exceeds the limit, the CLI warns you and training can finish above it. Normal pruning still applies.

Tight growth limits can reduce detail. If you only need a smaller deliverable, leave room for growth during training and use `--decimate N` on SPLAT, SPZ or SOG export. The PLY checkpoint keeps the full trained model.

Use the same `--eval` setting when saving and resuming. Add `--save_resume` again to save optimizer state at the new iteration. Replacing an iteration without that flag retires its previous optimizer state.

### Native Metal Viewer (`instantgs-viewer`)

```bash
./build/instantgs-viewer -m ./out/scene_q7k
./build/instantgs-viewer ./out/scene_100k.sog --upscale 0.67 --upscale_mode temporal
./build/instantgs-viewer --train -s /path/to/scene -m ./out/live -r 2 --iterations 3000 --eval
```

### Python & PyTorch MPS (`instantgs_metal`)

```bash
uv venv --python python3.13 build/venv
uv pip install --python build/venv/bin/python pybind11 numpy torch
uv pip install --python build/venv/bin/python --no-build-isolation -e metal/python
```

```python
import torch.nn.functional as F
import instantgs_metal as igs

rast = igs.MetalGaussianRasterizer()
cam = igs.make_camera_params(w2c_T_flat16, campos3, tan_fovx, tan_fovy)
pred = rast(means3D, scales, rotations, opacities, sh_dc, sh_rest, cam, W, H)  # device="mps"
F.l1_loss(pred, target).backward()
```

---

## Verified Apple M4 Pro Benchmarks

Measured on **Apple M4 Pro (24 GB unified memory)**, macOS 27.4 / Metal 4.1. Held-out test metrics use unified native-GT evaluation at unclipped 3DGS tails (`compact_box_mult = 1.0`).

### Quality Profile vs. Brush v1.0.0 (`-r 1 --eval`)

| Scene (native res) | Run | Final P | Train (s) | it/s | Peak RSS | Test PSNR / SSIM | LPIPS (Alex) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `playroom` (`1264×832`) | Brush v1.0.0 7k (`f2d=0.3`) | 586,697 | 163.0 | 42.9 | 2,017 MB | 29.95 / 0.9103 | — |
| `playroom` (`1264×832`) | **Plinth Splat 7k (W14/W16)** | 873,977 | **72.28** | **96.9** | **1,734 MB** | **30.33 / 0.9099** | **0.1771** |
| `playroom` (`1264×832`) | **Plinth Splat 15k (W13)** | 740,130 | **137.46** | **109.1** | **1,557 MB** | **30.54 / 0.9124** | — |
| `truck` (`979×546`) | Brush v1.0.0 7k (`f2d=0.3`) | 1,193,262 | 242.0 | 28.9 | 2,305 MB | 24.34 / 0.8639 | — |
| `truck` (`979×546`) | **Plinth Splat 7k (W14/W16)** | 995,017 | **90.30** | **77.5** | **1,728 MB** | **24.30 / 0.8726** | **0.1150** |
| `truck` (`979×546`) | **Plinth Splat 15k (W13)** | 877,534 | **170.29** | **88.1** | **1,608 MB** | **24.71 / 0.8788** | — |
| `train` (`980×545`) | **Plinth Splat 7k (W14/W16)** | 1,286,927 | **114.70** | **61.0** | **2,164 MB** | **20.63 / 0.8047** | **0.1791** |
| `drjohnson` (`1332×876`) | **Plinth Splat 7k (W14/W16)** | 1,352,989 | **98.45** | **71.1** | **2,549 MB** | **29.37 / 0.9047** | **0.2024** |

### Metal 4.1 Throughput, SfM & Compression

| Benchmark | Result |
| --- | ---: |
| Inference `P=100k @ 1280×720` (`289,350` pairs) | **`0.686 ms`** (**`1,458.5 FPS`**) |
| Inference `P=1M @ 1280×720` (`2,896,920` pairs) | **`2.668 ms`** (**`374.8 FPS`**) |
| Training `P=100k @ 800×600` (`train-test`) | **`2.927 ms/it`** (**`341.7 it/s`**) |
| Training `P=100k @ 1280×720` (`train-test`) | **`3.860 ms/it`** (**`259.0 it/s`**) |
| Metal SfM (`ColmapSparse-Metal`, 12 real `truck` images) | **12/12 views, 4,714 pts, `6.95s`** |
| Metal SfM (`COLMAP-Metal-Global`, 12 real `truck` images) | **12/12 views, `8.27s`** |
| Compression (`playroom`, SH3, `329,717` G) | PLY `72.78 MB` → legacy SPZ v2 `5.55 MB` (`13.11×`) → **SOG v3 `4.92 MB` (`15.07×`, `0.92s`)** → `100k` decimated **SOG v3 `1.51 MB` (`48.74×`, `0.27s`)** |

See [metal/README.md](metal/README.md) for full Wave 1–20 results, ablation notes, and low-VRAM benchmarks.

---

## Repository Layout & Tests

All Apple Silicon / Metal 4.1 code lives under `metal/` (plus `CMakeLists.txt` and ImGui's Metal backend). The original upstream Linux/CUDA reference implementation (`instantgs/`, `viewer/`, `train.py`, etc.) remains unmodified at the repo root for reference.

| Path | Contents |
| --- | --- |
| `metal/runtime/` | Metal 4.1 `MetalContext`, residency sets, uniform arenas, unified compute+blit encoder, `MTLSharedEvent` sync |
| `metal/shaders/` | Metal 4.1 kernels (`-std=metal4.1`): indirect dispatch, scan, radix sort, tile slicing, forward/backward, `11×11` D-SSIM, 2DGS, BilaGrid, TSDF, GPU image prep/undistortion, GPU SOG v3 k-means & decimation |
| `metal/rasterizer/` | `MetalRasterizer` inference & training pipelines |
| `metal/training/` | `MetalTrainer`, `DensityManager`, `LiveTrainSession`, MCMC, GPU KNN, structure tensor, SSIM evaluator |
| `metal/cli/` | `instantgs-train`, `instantgs-heic-extract`, `instantgs-sfm-metal`, `sfm_refine` (in-SfM `(cx, cy)` BA & P3P retry), COLMAP/transforms/Polycam/Record3D/ARQuickScan loaders, `ColorMatch` |
| `metal/viewer/` | Native `instantgs-viewer` with MetalFX Spatial/Temporal upscaling, live training, and `Edit Scene` |
| `metal/studio/` | Native SwiftUI + Metal 4.1 **Plinth Splat** macOS app (`PlinthSplat.app`, `it.plinth.splat`) and Obj-C++ bridge |
| `metal/common/` | `.sog` v3, `.spz` v4, `.splat`, quantized SH, QEM mesh decimation, photo-projected UV atlas, `.obj`/`.glb`/`.usdz` export |
| `metal/scripts/` | `capture_to_splat.py`, `neural_pose.py`, `auto_mask.py`, `fetch_tandt_db.py`, `benchmark_scenes.py`, `train_mps.py` |
| `metal/python/` | `instantgs_metal` package with pybind11 bindings and zero-copy PyTorch MPS autograd |
| `metal/homebrew/` | Homebrew formula (`instantgs-metal.rb`) for macOS arm64 |
| `metal/tests/` | Native verification suites, Studio engine and preparation tests, Python pipeline and bindings tests |

Native tests are off by default. CI enables them explicitly. To build them locally and run key suites with Metal GPU Shader Validation enabled, use the following commands.

```bash
cmake -S . -B build -G Ninja -DINSTANTGS_BUILD_TESTS=ON
cmake --build build
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave19-test
# Requires ColmapSparse and Truck images in build/datasets/truck/images.
# Set COLMAP_BIN to include the optional desktop global_mapper comparison.
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave20-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave22-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave23-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave24-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave25-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-metal-wave26-test
MTL_SHADER_VALIDATION=1 ./build/instantgs-studio-test
python3 -m unittest -v metal.tests.test_holdout
```

See [metal/README.md](metal/README.md#running-verification-suites) for the full test list.

---

## Credits & Upstream

Plinth Splat started as an Apple Silicon port of [**InstantGS**](https://github.com/jonggul2/InstantGS) by Jongyoon Kim and Jungdam Won (Seoul National University) and has since diverged into a full macOS / Metal 4.1 reconstruction engine and studio application. If you use the underlying InstantGS algorithm, please cite the original paper:

```bibtex
@misc{kim2026instantgs,
  title  = {{InstantGS}: Redesigning {3D} Gaussian Splatting for Subsecond Training},
  author = {Kim, Jongyoon and Won, Jungdam},
  year   = {2026},
  eprint = {2612.29510},
  archivePrefix = {arXiv},
  primaryClass = {cs.CV},
  url = {https://arxiv.org/abs/2612.29510}
}
```

Additional upstream projects, papers, and inspirations integrated or referenced here:
- [**colmap-metal**](https://github.com/lanxinger/colmap-metal) — Metal GPU SIFT + `ColmapSparse` & desktop `global_mapper` SfM
- [**PlayCanvas SOG v3**](https://github.com/playcanvas/splat-transform) — Compressed Gaussian scene format & over-unity opacity profile
- [**Niantic Labs SPZ**](https://github.com/nianticlabs/spz) — SPZ v4 export and v2–v4 import
- [**Brush**](https://github.com/ArthurBrussee/brush) & [**Gossamer**](https://github.com/Fabric-Project/Gossamer) — Quality schedule, parallel tile slicing, UI & calibration inspirations. [Gossamer 0.3](https://github.com/Fabric-Project/Gossamer/releases/tag/Releases/0.3) informed Studio’s project workflow, video trimming, whole-photo evaluation and batched PLY export. [Adaptation notes](metal/gossamer/NOTICE.md).
- [**NVIDIA PPISP**](https://github.com/nv-tlabs/ppisp) (Apache-2.0) — Physically-based per-photo/per-lens exposure, vignetting, color homography & tone curve ISP model
- **3D Gaussian Splatting**, **Mip-Splatting**, **2DGS**, **3DGS-MCMC**, **BilaGrid**, **Depth Anything V3**, **VGGT-1B**, **BiRefNet**, and **SAD-GS**

## License

Licensed under [Apache-2.0](LICENSE).
