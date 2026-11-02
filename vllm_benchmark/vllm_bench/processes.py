"""Own child process groups so cancellation also stops their children."""

import os
import signal
import subprocess
from contextlib import contextmanager, nullcontext, suppress

WINDOWS = os.name == "nt"


def _stop_group(process, sig):
    """Signal the child's process group; Windows has no groups, so end its tree."""
    if WINDOWS:
        subprocess.run(
            ["taskkill", "/T", "/F", "/PID", str(process.pid)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return
    with suppress(ProcessLookupError):
        os.killpg(process.pid, sig)


@contextmanager
def running_process(command, cwd, *, log=None, environment=None):
    with log.open("w") if log else nullcontext() as stream:
        process = subprocess.Popen(
            command,
            cwd=cwd,
            env={**os.environ, "PYTHONUNBUFFERED": "1", **(environment or {})},
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=not WINDOWS,
            creationflags=subprocess.CREATE_NEW_PROCESS_GROUP if WINDOWS else 0,
        )
        try:
            yield process
        finally:
            if process.poll() is None:
                _stop_group(process, signal.SIGTERM)
                with suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=10)
            if not WINDOWS or process.poll() is None:
                _stop_group(process, signal.SIGKILL if not WINDOWS else None)
            process.wait()
