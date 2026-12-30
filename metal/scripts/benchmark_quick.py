#!/usr/bin/env python3
"""Compare training strategies for a Studio tier on four Tanks & Temples / Deep Blending scenes."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import statistics
import subprocess
import tempfile
import time

SCENES = {"Playroom": ("db", 225), "Train": ("tandt", 301),
          "DrJohnson": ("db", 263), "Truck": ("tandt", 251)}
# Validate the runner's actual final evaluation and settings before accepting its score.
# Steps, resolution, growth override, quality preset, bilateral grid, EMA, principal point.
PRESETS = {"quick": (3000, -2, 500000, 0, 0, 0, 0),
           "standard": (15000, -1, 0, 2, 1, 1, 0),
           "high-quality": (30000, 1, 0, 2, 1, 1, 1)}
# Order the switches as in quick_trial.mm.
MODES = {"Quick": (0, 0, 0), "Shuffle": (1, 0, 0), "Prune": (0, 0.02, 0),
         "Error": (0, 0, 1), "Combined": (1, 0.02, 1)}
PAIRS = {"Quick": MODES["Quick"], "Shuffle + Error": (1, 0, 1),
         "Shuffle + Prune": (1, MODES["Prune"][1], 0), "Prune + Error": (0, MODES["Prune"][1], 1)}


def tier_modes(tier, pairs=False):
    label = tier.replace("-", " ").title()
    return {label if k == "Quick" else k: v for k, v in (PAIRS if pairs else MODES).items()}


def run_trial(binary, root, seed, mode, switches, total, tier="quick"):
    with tempfile.TemporaryDirectory(dir=root.parent) as dest:
        cmd = [binary, root, dest, str(seed), *map(str, switches)]
        if tier != "quick":  # Preserve compatibility with original Quick control binaries.
            cmd.append(tier)
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    score = re.search(r"^SCORE (.+)$", p.stdout, re.M)
    if p.returncode or not score:
        raise RuntimeError(f"Trial failed ({p.returncode})\n{p.stdout[-2000:]}")
    preset = re.search(r"^PRESET (.+)$", p.stdout, re.M)
    if preset or tier != "quick":
        if not preset or preset[1].split() != [tier, *map(str, PRESETS[tier])]:
            raise ValueError(f"Expected {tier} settings, got {preset[1] if preset else 'no preset'}")
    limit = PRESETS[tier][2] or 2_000_000
    cols = score[1].split()
    initial, final, n, t = map(int, cols[:4])
    psnr, ssim, secs = map(float, cols[4:])
    train = re.findall("^TRAIN (.+)$", p.stdout, re.M)
    test = re.findall("^TEST (.+)$", p.stdout, re.M)
    if not (n == len(train) and t == len(test) and t > 0 and n + t == total == len(set(train + test))
            and 0 < initial and 0 < final <= max(initial, limit) and 0 < ssim <= 1
            and 0 < psnr < 100 and 0 < secs < float("inf")):
        raise ValueError(f"Bad score or data split: {cols}")
    sig = hashlib.sha256(json.dumps([train, test]).encode()).hexdigest()
    return dict(tier=tier, scene=root.name, seed=seed, mode=mode, initial=initial, final=final,
                train_views=n, test_views=t, split=sig, psnr=psnr, ssim=ssim, seconds=secs)


def report(rows, seeds, modes=None, tier="quick"):
    if modes is None:
        modes = tier_modes(tier)
    if any(r.get("tier", "quick") != tier for r in rows):
        raise ValueError("Mixed training tiers")
    control_mode = tier.replace("-", " ").title()
    lookup = {(r["scene"], r["seed"], r["mode"]): r for r in rows}
    if len(lookup) != len(rows) or set(lookup) != set(itertools.product(SCENES, seeds, modes)):
        raise ValueError("Incomplete or duplicate trials")
    for scene in SCENES:
        if len({(r["initial"], r["split"]) for r in rows if r["scene"] == scene}) != 1:
            raise ValueError(f"{scene} changed starting count or train/test split")
    settings = {"quick": "preview resolution and a 500,000 growth limit",
                "standard": "auto resolution, bilateral grid and final EMA",
                "high-quality": "full resolution, bilateral grid, final EMA and principal point refinement"}
    lines = [f"# Studio {control_mode} training comparison", "",
             f"Training seeds {', '.join(map(str, seeds))}. Each run uses {PRESETS[tier][0]:,} steps, "
             f"{settings[tier]}. All runs use SH3, progressive batching, EXIF normalization and no masks or depth. "
             "Each fresh Studio process trains four steps per call, with one final held-out evaluation. "
             "Times include that evaluation and exclude loading, the viewport and export.", "",
             f"The {control_mode} row is the control with all three strategies off. "
             "Shuffle visits cameras without replacement. Prune uses the lowest Adam opacity scores "
             f"(up to {MODES['Prune'][1]:.1%} per eligible event). Error prioritizes splats with repeated "
             "image residuals. Combined uses all three.", "",
             "Quality values are arithmetic means across seeds and scenes. Time changes compare the "
             "sums of matched runs. Pass requires higher mean PSNR and SSIM and at most 5% extra time "
             "on every scene. Paired wins count runs improving both quality measures.", "",
             "| Scene | Mode | PSNR | Δ dB | SSIM | Δ SSIM | Mean s | Δ time | Mean splats | Paired wins |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    passing = set(modes) - {control_mode}
    for scene in ["All", *SCENES]:
        pairs = list(itertools.product(SCENES if scene == "All" else [scene], seeds))
        base = [lookup[s, seed, control_mode] for s, seed in pairs]
        for mode in modes:
            group = [lookup[s, seed, mode] for s, seed in pairs]
            def mean(key):
                return statistics.mean(r[key] for r in group)
            def delta(key):
                return mean(key) - statistics.mean(r[key] for r in base)
            elapsed = sum(r["seconds"] for r in group)
            control = sum(r["seconds"] for r in base)
            dt = elapsed / control - 1
            wins = sum(r["psnr"] > b["psnr"] and r["ssim"] > b["ssim"] for r, b in zip(group, base))
            if elapsed > 1.05 * control or delta("psnr") <= 0 or delta("ssim") <= 0:
                passing.discard(mode)
            lines.append(f"| {scene} | {mode} | {mean('psnr'):.3f} | {delta('psnr'):+.3f} | "
                         f"{mean('ssim'):.5f} | {delta('ssim'):+.5f} | {mean('seconds'):.2f} | "
                         f"{dt:+.2%} | {mean('final'):,.0f} | {wins}/{len(group)} |")
    lines.extend(["", "Passed on all scenes — " + (", ".join(sorted(passing)) or "none"),
                  "", "[Individual trials](runs.json)", ""])
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, help="directory containing db/ and tandt/")
    parser.add_argument("--binary", type=Path, default=Path("build/instantgs-quick-trial"))
    parser.add_argument("--tier", choices=PRESETS, default="quick")
    parser.add_argument("--baseline", type=Path, help="optional separate control binary")
    parser.add_argument("--pairs", action="store_true", help="compare two-strategy combinations against the control")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 137, 2026])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    args.out = args.out or Path(f"output/{args.tier}-strategies")
    control_mode = args.tier.replace("-", " ").title()
    modes = tier_modes(args.tier, args.pairs)
    if "BENCH_WORK" not in os.environ:
        parser.error("Run through metal/scripts/benchmark_workspace.py")
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= v < 2**32 for v in args.seeds):
        parser.error("Use distinct unsigned 32-bit seeds")
    work = Path(os.environ["BENCH_WORK"])
    args.out.mkdir(parents=True, exist_ok=True)
    metrics = args.out / "runs.json"
    if metrics.exists():
        parser.error("Output already contains runs.json. Choose a new --out directory.")
    rows = []
    for i, (scene, (kind, total)) in enumerate(SCENES.items()):
        origin, root = args.datasets / kind / scene.lower(), work / scene
        shutil.copytree(origin / "images", root / "images", ignore=shutil.ignore_patterns(".*"))
        (root / "sparse/0").mkdir(parents=True)
        for name in ("cameras.bin", "images.bin", "points3D.bin"):
            shutil.copyfile(origin / "sparse/0" / name, root / "sparse/0" / name)
        reference = None
        for j, seed in enumerate(args.seeds):
            # Rotate and reverse order across scene/seed blocks to distribute warm-up and drift.
            block = i * len(args.seeds) + j
            order = list(modes)
            start = block % len(order)
            order = order[start:] + order[:start]
            if block % 2:
                order.reverse()
            for mode in order:
                binary = args.baseline if mode == control_mode and args.baseline else args.binary
                print(time.strftime("%H:%M:%S"), "Starting", args.tier, scene, seed, mode, flush=True)
                row = run_trial(binary.resolve(), root, seed, mode, modes[mode], total, args.tier)
                inputs = row["initial"], row["split"]
                if reference is not None and inputs != reference:
                    raise ValueError(f"{scene} changed starting count or train/test split")
                reference = inputs
                rows.append(row)
                pending = metrics.with_suffix(".tmp")
                pending.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
                pending.replace(metrics)
                print(time.strftime("%H:%M:%S"), len(rows), scene, seed, mode,
                      f"{row['psnr']:.4f} {row['ssim']:.6f} {row['seconds']:.3f}s {row['final']}", flush=True)
        shutil.rmtree(root)
    saved = json.loads(metrics.read_text())
    summary = report(saved, args.seeds, modes, args.tier)
    path = args.out / "README.md"
    path.write_text(summary)
    if saved != rows or path.read_text() != summary:
        raise RuntimeError("Report did not round-trip")
    print(summary)


if __name__ == "__main__":
    main()
