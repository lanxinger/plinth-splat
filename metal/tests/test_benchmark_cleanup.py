"""Exercise benchmark storage and cancellation without a GPU or a dataset."""
import contextlib
import io
import json
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

from metal.scripts import benchmark_quick, benchmark_scenes, benchmark_workspace


class QuickBenchmarkTests(unittest.TestCase):
    def test_tier_settings_and_growth_limits(self):
        def trial(tier, preset, count=750000):
            output = f"TRAIN a\nTEST b\n{preset}SCORE 100 {count} 1 1 27.1 0.85 12.5\n"
            with tempfile.TemporaryDirectory() as work, mock.patch.object(
                subprocess, "run", return_value=subprocess.CompletedProcess([], 0, stdout=output)
            ) as run:
                row = benchmark_quick.run_trial(Path("binary"), Path(work) / "scene", 42, "Shuffle",
                                                (1, 0, 0), 2, tier)
                self.assertEqual(run.call_args.args[0][7:], [] if tier == "quick" else [tier])
                self.assertEqual(row["tier"], tier)
                self.assertEqual(row["final"], count)

        standard = "PRESET standard 15000 -1 0 2 1 1 0\n"
        high = "PRESET high-quality 30000 1 0 2 1 1 1\n"
        trial("quick", "", 500000)  # Original control binaries predate the PRESET line.
        trial("standard", standard)
        trial("high-quality", high)
        for tier, preset, count in [("quick", "", 500001), ("standard", standard, 2000001),
                                    ("standard", "", 100), ("high-quality", standard, 100),
                                    ("high-quality", high.replace("30000", "15000"), 100)]:
            with self.subTest(tier=tier, preset=preset, count=count), self.assertRaises(ValueError):
                trial(tier, preset, count)

    def test_quality_and_time_must_pass_on_each_scene(self):
        rows = []
        for scene in benchmark_quick.SCENES:
            for seed in (42, 137):
                for mode in benchmark_quick.MODES:
                    improved = mode != "Quick"
                    rows.append(dict(scene=scene, seed=seed, mode=mode, initial=10, split=scene, final=100,
                                     psnr=26 if improved else 25, ssim=0.82 if improved else 0.8,
                                     seconds=105 if improved else 100))
        # A weak scene can hide behind a good global average in any metric.
        for row in rows:
            if row["scene"] == "Train":
                if row["mode"] == "Prune":
                    row["psnr"] = 24.9
                if row["mode"] == "Error":
                    row["ssim"] = 0.8
                if row["mode"] == "Combined":
                    row["seconds"] = 106
            elif row["mode"] == "Combined":
                row["seconds"] = 99
        summary = benchmark_quick.report(rows, [42, 137])
        self.assertIn("Passed on all scenes — Shuffle\n", summary)
        with self.assertRaisesRegex(ValueError, "Mixed training tiers"):
            benchmark_quick.report(rows, [42, 137], tier="standard")
        for tier, label in [("standard", "Standard"), ("high-quality", "High Quality")]:
            controls = benchmark_quick.tier_modes(tier, pairs=True)
            self.assertEqual(controls[label], (0, 0, 0))
            self.assertNotIn("Quick", controls)
            staged = [dict(r, tier=tier, mode=label if r["mode"] == "Quick" else r["mode"]) for r in rows]
            summary = benchmark_quick.report(staged, [42, 137], tier=tier)
            self.assertIn(f"# Studio {label} training comparison", summary)
            self.assertIn(f"The {label} row is the control with all three strategies off.", summary)
            self.assertIn("Passed on all scenes — Shuffle\n", summary)
        for invalid in [rows[:-1], rows + [rows[-1]]]:
            with self.assertRaises(ValueError):
                benchmark_quick.report(invalid, [42, 137])
        rows[-1]["split"] = "different"
        with self.assertRaisesRegex(ValueError, "split"):
            benchmark_quick.report(rows, [42, 137])


class BenchmarkCleanupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.out = self.root / "build"
        self.out.mkdir()
        self.runner = [sys.executable, benchmark_workspace.__file__, "--"]
        self.dataset = self.root / "datasets" / "truck"
        self.dataset.mkdir(parents=True)
        (self.dataset / "input").write_text("original")
        self.trainer = self.root / "fake trainer"
        self.trainer.write_text("""#!/usr/bin/env python3
import sys
from pathlib import Path
model = Path(sys.argv[sys.argv.index('-m') + 1])
iters = sys.argv[sys.argv.index('--iterations') + 1]
ply = model / 'point_cloud' / ('iteration_' + iters) / 'point_cloud.ply'
ply.parent.mkdir(parents=True)
ply.write_bytes(b'x' * 1048576)
(model / 'sfm_work').symlink_to(sys.argv[sys.argv.index('-s') + 1])
if iters == '2':
    sys.exit(7)
print('final gaussians=100, peak_rss=25.0 MB')
""")
        self.trainer.chmod(0o700)

    def scenes(self, *args):
        argv = ["benchmark_scenes.py", "--bin", str(self.trainer), "--datasets", str(self.dataset.parent),
                "--out-dir", str(self.out), "--scenes", "truck", *args]
        with mock.patch.object(sys, "argv", argv), contextlib.redirect_stdout(io.StringIO()), \
                contextlib.redirect_stderr(io.StringIO()):
            benchmark_scenes.main()
        return json.loads((self.out / "benchmark_results.json").read_text())

    def test_scoring_and_failed_training_release_each_model(self):
        previous = self.out / "truck_1"
        previous.mkdir()
        (previous / "keep").touch()
        scored = []

        def score(model, src, resolution, iters):
            self.assertTrue((Path(model) / f"point_cloud/iteration_{iters}/point_cloud.ply").exists())
            self.assertFalse(any(path.exists() for path in scored))
            scored.append(Path(model))
            return 0.125

        with mock.patch.dict(sys.modules, lpips=mock.Mock()), \
                mock.patch.object(benchmark_scenes, "compute_lpips_on_model", score):
            results = self.scenes("--iterations", "1", "2", "3", "--lpips")
        self.assertEqual([r["iterations"] for r in results], [1, 3])
        self.assertTrue(all(r["ply_mb"] == 1 and r["test_lpips"] == 0.125 for r in results))
        self.assertEqual(set(self.out.iterdir()), {previous, self.out / "benchmark_results.json"})
        self.assertEqual(list(previous.iterdir()), [previous / "keep"])
        self.assertEqual((self.dataset / "input").read_text(), "original")

    def test_scoring_error_cleans_workspace(self):
        with mock.patch.dict(sys.modules, lpips=mock.Mock()), \
                mock.patch.object(benchmark_scenes, "compute_lpips_on_model", side_effect=ValueError("score")), \
                self.assertRaisesRegex(ValueError, "score"):
            self.scenes("--iterations", "1", "--lpips")
        self.assertEqual(list(self.out.iterdir()), [])

    def test_keep_models(self):
        self.scenes("--iterations", "1", "--keep-models")
        retained = self.out / "truck_1/point_cloud/iteration_1/point_cloud.ply"
        self.assertTrue(retained.is_file())
        self.scenes("--iterations", "1")
        self.assertTrue(retained.is_file())

    def test_custom_run_keeps_reports_and_propagates_exit_status(self):
        for status in (0, 3):
            result = subprocess.run([*self.runner, "sh", "-c",
                                     'mkdir "$BENCH_WORK/sfm_work"; echo result > report; exit ' + str(status)],
                                    cwd=self.root)
            self.assertEqual(result.returncode, status)
            self.assertEqual((self.root / "report").read_text(), "result\n")
            self.assertEqual(list(self.out.iterdir()), [])

    def test_cancellation(self):
        for sig in (signal.SIGINT, signal.SIGTERM):
            with self.subTest(sig=sig):
                ready = self.root / "ready"
                with subprocess.Popen([*self.runner, "sh", "-c",
                                       'mkdir "$BENCH_WORK/images"; touch ready; exec sleep 15'], cwd=self.root) as proc:
                    try:
                        deadline = time.monotonic() + 5
                        while not ready.exists() and time.monotonic() < deadline:
                            time.sleep(0.01)
                        self.assertTrue(ready.exists())
                        proc.send_signal(sig)
                        self.assertEqual(proc.wait(timeout=5), 128 + sig)
                    finally:
                        if proc.poll() is None:
                            proc.kill()
                ready.unlink()
                self.assertEqual(list(self.out.iterdir()), [])

    def test_recover_crash_without_touching_live_or_unowned_paths(self):
        unrelated = self.out / ".plinth-bench-unrelated"
        unrelated.mkdir()
        link = self.out / ".plinth-bench-link"
        link.symlink_to(self.dataset)
        with benchmark_workspace.benchmark_workspace(self.out) as (active, _):
            # The worker inherits the lock and can outlive a force-quit runner.
            command = 'mkdir "$BENCH_WORK/depths"; echo ready; read -t 10 end; test -d "$BENCH_WORK/depths" && echo done'
            with subprocess.Popen([*self.runner, "bash", "-c", command], cwd=self.root, text=True,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE) as runner:
                self.assertEqual(runner.stdout.readline().strip(), "ready")
                runner.kill()
                runner.wait(timeout=5)
                subprocess.run([*self.runner, "true"], cwd=self.root, check=True)
                self.assertEqual(len(list(self.out.glob("*/depths"))), 1)
                runner.stdin.write("finish\n")
                runner.stdin.flush()
                self.assertEqual(runner.stdout.read().strip(), "done")
            subprocess.run([*self.runner, "true"], cwd=self.root, check=True)
            self.assertEqual(set(self.out.iterdir()), {active, unrelated, link})
        self.assertEqual(set(self.out.iterdir()), {unrelated, link})
        self.assertTrue((self.dataset / "input").exists())
