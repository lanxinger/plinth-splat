# Benchmark cleanup

Run one-off benchmarks, profiling, and preparation comparisons with
`python3 metal/scripts/benchmark_workspace.py -- <command>` from the repository root.
Use `$BENCH_WORK` for the run's staged photos, depth maps, masks, databases,
temporary builds, and checkpoints. Keep the whole pipeline, including scoring
and report validation, in that invocation and wait for its workers to finish.

Write the report, metrics, and any requested exports to `output/` outside
the workspace. Keep source datasets and reusable fixtures separate. The runner
deletes its workspace on exit, so future runs must not depend on it.

`metal/scripts/benchmark_scenes.py` already manages its own workspace. Use
`--keep-models` only when the models themselves are needed.
