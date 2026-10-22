"""Parallel service startup, readiness checks, logs, and process cleanup."""

import os
import signal
import subprocess
import time
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from threading import Lock, Thread

import requests

from ..settings import HOST, REPO_ROOT

LOG_COLORS = {
    "icp": "\033[36m",  # Cyan.
    "worker": "\033[33m",  # Yellow.
    "leader": "\033[35m",  # Magenta.
    "benchmark": "\033[32m",  # Green.
}


RESET_COLOR = "\033[0m"


LOG_LOCK = Lock()


def environment(**values):
    return {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "NO_COLOR": "1",  # Apply our own colors in the terminal, not in log files.
        "VLLM_LOGGING_COLOR": "0",
        "NO_PROXY": f"localhost,{HOST}",
        "no_proxy": f"localhost,{HOST}",
        **values,
    }


def engine_cache_environment(role):
    root = os.environ.get("VLLM_CACHE_ROOT")
    if not root:
        return {}
    return {
        "VLLM_CACHE_ROOT": str(Path(root) / role),
        "TRITON_CACHE_DIR": str(Path(root) / role / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(Path(root) / role / "inductor"),
    }


def stream_logs(stream, log_path):
    label = log_path.stem
    color = LOG_COLORS.get(label, LOG_COLORS["benchmark"])
    if label != "icp":
        label = f"{log_path.parent.name}/{label}"
    with stream, log_path.open("w", encoding="utf-8") as log:
        for line in stream:
            log.write(line)
            log.flush()
            with LOG_LOCK:
                print(f"{color}[{label}] {line.rstrip()}{RESET_COLOR}", flush=True)


@contextmanager
def logged_process(command, log_path, **env):
    """Stream stdout and stderr to both the terminal and a file."""
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=environment(**env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )
    log_thread = Thread(target=stream_logs, args=(process.stdout, log_path))
    log_thread.start()
    try:
        yield process
    finally:
        # Stop the entire group, including vLLM's engine subprocesses.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        log_thread.join()


@contextmanager
def servers(specifications, timeout=1800):
    """Launch all services before polling readiness; always clean up every process."""
    with ExitStack() as stack:
        processes = [
            (
                stack.enter_context(logged_process(command, log_path, **env)),
                port,
                log_path,
            )
            for command, port, log_path, env in specifications
        ]
        pending = {port for _, port, _ in processes}
        deadline = time.monotonic() + timeout
        while pending:
            for process, port, log_path in processes:
                if process.poll() is not None:
                    raise RuntimeError(f"Server exited; see {log_path}")
                if port not in pending:
                    continue
                try:
                    response = requests.get(f"http://{HOST}:{port}/health", timeout=1)
                    if response.status_code == 200:
                        pending.remove(port)
                except requests.RequestException:
                    pass
            if pending:
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"Services not ready after {timeout}s: {sorted(pending)}"
                    )
                time.sleep(1)
        yield
