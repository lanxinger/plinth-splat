#!/bin/bash
# Build the pinned upstream SfM code as a separate helper. No model weights in the app.
set -euo pipefail
build="$1"
here="$(cd "$(dirname "$0")" && pwd)"
rev=b38dd6edd212cdb245537df8596fe1f7a6bd3be8
sha=d32ec1c1df28e62efc1703b9da56f04657402014e42185f79ade3240a8d93b5f
cache="$build/_deps"
mkdir -p "$cache"
scratch="$(mktemp -d "$cache/gossamer.XXXXXX")"
trap 'rm -rf "$scratch"' EXIT
archive="${INSTANTGS_GOSSAMER_ARCHIVE:-$cache/gossamer-$rev.tar.gz}"
if [[ ! -f "$archive" && -z "${INSTANTGS_GOSSAMER_ARCHIVE:-}" ]]; then
    curl -fsSL --proto '=https' --retry 2 --connect-timeout 15 --max-time 120 \
        "https://codeload.github.com/Fabric-Project/Gossamer/tar.gz/$rev" -o "$scratch/source.tar.gz"
    archive="$scratch/source.tar.gz"
fi
if [[ ! -f "$archive" || "$(shasum -a 256 "$archive" | cut -d ' ' -f1)" != "$sha" ]]; then
    echo "Missing or incorrect Gossamer archive. Supply INSTANTGS_GOSSAMER_ARCHIVE or configure -DINSTANTGS_BUILD_GOSSAMER=OFF." >&2
    exit 1
fi
if [[ "$archive" == "$scratch/source.tar.gz" ]]; then
    archive="$cache/gossamer-$rev.tar.gz"
    mv "$scratch/source.tar.gz" "$archive"
fi
tar -xzf "$archive" -C "$scratch" --strip-components=1 \
    "Gossamer-$rev/GossamerCore/Sources/GossamerCore" "Gossamer-$rev/LICENSE" "Gossamer-$rev/NOTICE" "Gossamer-$rev/Model/DINOv3-LICENSE.md"
core="$scratch/GossamerCore/Sources/GossamerCore"
patch -s -d "$core" -p1 < "$here/../patches/gossamer-camera.patch"
patch -s -d "$core" -p1 < "$here/../patches/gossamer-solver.patch"
patch -s -d "$core" -p1 < "$here/../patches/gossamer-blur.patch"
patch -s -d "$core" -p1 < "$here/../patches/gossamer-work.patch"
patch -s -d "$core" -p1 < "$here/../patches/gossamer-features.patch"
patch -s -d "$core" -p1 < "$here/../patches/gossamer-refinement.patch"
patch -s -d "$core" -p1 < "$here/../patches/gossamer-loading.patch"
patch -s -d "$core" -p1 < "$here/../patches/gossamer-masks.patch"
if [[ -n "${2:-}" ]]; then
    xcrun -sdk macosx swiftc -swift-version 6 -parse-as-library -O -target arm64-apple-macosx15.0 \
        "$core/Splats.swift" "$core/VGGT/SafeTensors.swift" "$here/ForegroundMask.swift" "$here/../tests/test_gossamer_loading.swift" -o "$2"
fi
xcrun -sdk macosx swiftc -swift-version 6 -parse-as-library -O -whole-module-optimization \
    -target arm64-apple-macosx15.0 -module-name GossamerCore \
    "$core"/*.swift "$core"/*/*.swift "$here/CameraReport.swift" "$here/PlinthCamera.swift" "$here/ForegroundMask.swift" \
    "$here/DescriptorMatcher.swift" "$here/CameraSolver.swift" "$here/PreparationMemory.swift" "$here/CameraWork.swift" \
    "$here/PairMatching.swift" "$here/FeatureExtraction.swift" "$here/ColorCalibration.swift" -o "$scratch/instantgs-gossamer"
mkdir -p "$build/Gossamer"
cp -R "$core/Shaders" "$build/Gossamer/"
cp "$here/DescriptorMatcher.metal" "$here/FeatureBlur.metal" "$here/FeatureDescriptors.metal" "$build/Gossamer/Shaders/"
cp "$scratch/LICENSE" "$scratch/NOTICE" "$build/Gossamer/"
cp "$scratch/Model/DINOv3-LICENSE.md" "$build/Gossamer/"
cp "$here/NOTICE.md" "$build/Gossamer/NOTICE.md"
mv "$scratch/instantgs-gossamer" "$build/instantgs-gossamer"
