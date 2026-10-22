"""Execute the archived benchmark project on the local machine."""

import os
import signal
import subprocess
import sys
from contextlib import suppress

from . import Provider, prepare_run


class LocalProvider(Provider):
    def run(self, config, root):
        output, project = prepare_run(config, root)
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
