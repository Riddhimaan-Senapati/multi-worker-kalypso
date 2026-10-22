"""Start services together, wait for health, and clean up owned processes."""

import os
import signal
import socket
import subprocess
import time
from contextlib import ExitStack, contextmanager, suppress

import requests

HOST = "127.0.0.1"


@contextmanager
def logged_process(command, log_path, root, environment=None):
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            cwd=root,
            env={
                **os.environ,
                "PYTHONUNBUFFERED": "1",
                "NO_COLOR": "1",
                "NO_PROXY": "localhost,127.0.0.1",
                **(environment or {}),
            },
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            yield process
        finally:
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            with suppress(subprocess.TimeoutExpired):
                process.wait(timeout=10)
            with suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            process.wait()


@contextmanager
def services(specifications, root, folder, timeout):
    for name, port, _, _ in specifications:
        with socket.socket() as connection:
            if connection.connect_ex((HOST, port)) == 0:
                raise RuntimeError(f"Port {port} is already in use ({name})")
    with ExitStack() as stack, requests.Session() as session:
        session.trust_env = False
        processes = [
            (
                name,
                port,
                stack.enter_context(
                    logged_process(command, folder / f"{name}.log", root, environment)
                ),
            )
            for name, port, command, environment in specifications
        ]
        pending = {port for _, port, _ in processes}
        deadline = time.monotonic() + timeout
        while pending:
            for name, port, process in processes:
                if process.poll() is not None:
                    raise RuntimeError(f"{name} exited; see {folder / (name + '.log')}")
                if port in pending:
                    try:
                        if (
                            session.get(
                                f"http://{HOST}:{port}/health", timeout=1
                            ).status_code
                            == 200
                        ):
                            pending.remove(port)
                    except requests.RequestException:
                        pass
            if time.monotonic() >= deadline and pending:
                raise TimeoutError(f"Startup timed out: ports {sorted(pending)}")
            if pending:
                time.sleep(1)
        yield processes


def wait_benchmark(process, services, timeout):
    deadline = time.monotonic() + timeout
    while process.poll() is None:
        for name, _, service in services:
            if service.poll() is not None:
                raise RuntimeError(f"{name} exited during the benchmark")
        if time.monotonic() >= deadline:
            raise TimeoutError("Benchmark timed out")
        time.sleep(0.1)
    if process.returncode:
        raise RuntimeError(
            f"Benchmark exited with status {process.returncode}; see benchmark.log"
        )
