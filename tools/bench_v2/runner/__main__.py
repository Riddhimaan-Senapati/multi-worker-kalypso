"""Portable runner entry point: extract the ZIP and execute its archived code."""

import importlib.util
import sys
import tempfile
from pathlib import Path

from ..contracts import RunnerEnvironment, TrialResult
from ..processes import forward_signals, logged_process
from ..project import extract_project


def main():
    inputs = RunnerEnvironment.read()
    inputs.output_dir.mkdir(parents=True, exist_ok=True)
    try:
        native_root = Path(importlib.util.find_spec("vllm").origin).parent.parent
        with tempfile.TemporaryDirectory(prefix="kalypso-trial-") as directory:
            project = extract_project(inputs.project_zip, Path(directory), native_root)
            command = [sys.executable, "-m", "tools.bench_v2.runner.run"]
            with (
                logged_process(
                    command,
                    None,
                    project,
                    {"PYTHONPATH": str(project)},
                    stop_timeout=45,
                ) as process,
                forward_signals(process),
            ):
                status = process.wait()
        if status and not (inputs.output_dir / "result.json").exists():
            raise RuntimeError(f"Archived runner exited with status {status}")
        return status
    except Exception as exc:
        TrialResult(
            benchmark="unknown",
            coordinator=inputs.coordinator,
            repeat=inputs.repeat,
            error=str(exc),
        ).save(inputs.output_dir)
        print(f"Runner failed: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
