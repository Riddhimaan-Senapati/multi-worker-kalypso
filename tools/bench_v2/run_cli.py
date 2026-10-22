#!/usr/bin/env python3
"""Read config.yaml, save the project snapshot, and execute that snapshot."""

import os
import signal
import subprocess
import sys
from contextlib import suppress
from datetime import datetime, timezone

from configuration import ROOT, load_config
from project import create_project


def main():
    if len(sys.argv) != 1:
        raise SystemExit(
            "Edit tools/bench_v2/config.yaml; this command accepts no arguments."
        )
    config = load_config()
    output = (
        ROOT
        / "results/benchmarks"
        / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    )
    output.mkdir(parents=True)
    project = create_project(ROOT, output, config)
    environment = {
        **os.environ,
        "PYTHONPATH": str(project),
        "PYTHONUNBUFFERED": "1",
        "KALYPSO_RESULTS_DIR": str(output),
    }
    process = subprocess.Popen(
        [sys.executable, "-m", "tools.bench_v2.runner"],
        cwd=project,
        env=environment,
        start_new_session=True,
    )

    def stop(signum, frame):
        # Let the snapshot finish its own service cleanup and partial reports.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        signal.signal(signal.SIGTERM, signal.SIG_IGN)
        with suppress(ProcessLookupError):
            process.send_signal(signal.SIGINT)

    previous = {
        sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)
    }
    try:
        return process.wait()
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    raise SystemExit(main())
