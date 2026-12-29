#!/usr/bin/env python3
"""Run a benchmark with a private, disposable BENCH_WORK directory."""
import argparse
import fcntl
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
from contextlib import contextmanager, suppress
from functools import partial


_PREFIX = ".plinth-bench-"
_MARKER = ".plinth-benchmark-scratch"


def _remove_abandoned(parent):
    # A crash or SIGKILL can bypass finally. Only reclaim a workspace we
    # marked, and only after both the runner and its child released the lock.
    for path in parent.glob(_PREFIX + "*"):
        marker = path / _MARKER
        if path.is_symlink() or marker.is_symlink() or not marker.is_file():
            continue
        try:
            with marker.open("rb") as lock:
                if lock.read(128) != os.fsencode(path.name):
                    continue
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                if os.path.samestat(os.fstat(lock.fileno()), marker.lstat()):
                    shutil.rmtree(path)
        except (BlockingIOError, FileNotFoundError):
            continue


@contextmanager
def benchmark_workspace(parent):
    """Yield the temporary path and a command runner bound to its lifetime."""
    parent = Path(parent).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    _remove_abandoned(parent)
    with tempfile.TemporaryDirectory(prefix=_PREFIX, dir=parent) as name:
        work = Path(name)
        marker = work / _MARKER
        with marker.open("xb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            lock.write(os.fsencode(work.name))
            lock.flush()
            try:
                yield work, partial(_run, work, lock.fileno())
            finally:
                marker.unlink(missing_ok=True)


def _run(work, lock_fd, command, **options):
    """Keep the workspace leased to the child and stop its group on cancellation."""
    env = dict(os.environ, BENCH_WORK=str(work))
    with subprocess.Popen(command, env=env, pass_fds=(lock_fd,), start_new_session=True, **options) as child:
        try:
            stdout, stderr = child.communicate()
        except BaseException:
            with suppress(ProcessLookupError):
                os.killpg(child.pid, signal.SIGTERM)
            try:
                child.wait(timeout=3)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(child.pid, signal.SIGKILL)
            raise
        return subprocess.CompletedProcess(command, child.returncode, stdout, stderr)


def handle_signals():
    def cancel(signum, frame):
        raise SystemExit(128 + signum)

    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, cancel)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs=argparse.REMAINDER, help="command to run in the current directory")
    command = parser.parse_args().command
    if command[:1] == ["--"]:
        command = command[1:]
    if not command:
        parser.error("provide a command after --")
    with benchmark_workspace("build") as (_, run):
        result = run(command)
        return result.returncode if result.returncode >= 0 else 128 - result.returncode


if __name__ == "__main__":
    handle_signals()
    raise SystemExit(main())
