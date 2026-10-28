#!/usr/bin/env python3
"""Receive a project tar.gz and stream container_startup.sh output as NDJSON."""

import hmac
import json
import os
import signal
import subprocess
import tarfile
import tempfile
import threading
from contextlib import suppress
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

RUN_LOCK = threading.Lock()
ACTIVE_PROCESS = None
MAX_UPLOAD = int(os.environ.get("KALYPSO_MAX_UPLOAD_BYTES", 2 * 1024**3))
MAX_EXTRACTED = int(os.environ.get("KALYPSO_MAX_EXTRACTED_BYTES", 8 * 1024**3))
RUNS_ROOT = Path(os.environ.get("KALYPSO_RUNS_DIR", "/workspace/runs"))


def extract_project(archive, destination):
    """Accept only directories and regular files confined to destination."""
    with tarfile.open(fileobj=archive, mode="r:gz") as bundle:
        total = 0
        for index, member in enumerate(bundle):
            if index >= 200_000:
                raise ValueError("Too many archive entries")
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination.resolve()):
                raise ValueError("Archive path escapes the project directory")
            if not (member.isfile() or member.isdir()):
                raise ValueError(
                    "Archive must contain only regular files and directories"
                )
            total += member.size
            if total > MAX_EXTRACTED:
                raise ValueError("Extracted project exceeds the size limit")
            bundle.extract(member, destination, filter="data")
    if not (destination / "container_startup.sh").is_file():
        raise ValueError("container_startup.sh must be at the archive root")


def stop_process(process):
    # Also stop children left behind by the startup script.
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=10)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != "/health":
            self.send_error(404)
            return
        body = json.dumps({"status": "ok", "busy": RUN_LOCK.locked()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def event(self, **values):
        self.wfile.write((json.dumps(values) + "\n").encode())
        self.wfile.flush()

    def do_POST(self):
        if self.path != "/run":
            self.send_error(404)
            return
        token = os.environ.get("KALYPSO_UPLOAD_TOKEN")
        if token and not hmac.compare_digest(
            self.headers.get("Authorization", ""), f"Bearer {token}"
        ):
            self.send_error(401, "Invalid upload token")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            length = 0
        if not 0 < length <= MAX_UPLOAD or self.headers.get("Transfer-Encoding"):
            self.send_error(413, "A bounded Content-Length is required")
            return
        if not RUN_LOCK.acquire(blocking=False):
            self.send_error(409, "Another project is running")
            return

        streaming = False
        try:
            project = self.receive_project(length)
            self.send_response(200)
            self.send_header("Content-Type", "application/x-ndjson")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("Connection", "close")
            self.end_headers()
            streaming = True
            self.run_project(project)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except (OSError, ValueError, tarfile.TarError) as error:
            if streaming:
                self.event(event="error", message=str(error))
            else:
                self.send_error(400, str(error))
        finally:
            RUN_LOCK.release()
            self.close_connection = True

    def receive_project(self, length):
        """Save the bounded upload to disk and extract it into a fresh run."""
        project = Path(tempfile.mkdtemp(prefix="run-", dir=RUNS_ROOT))
        self.connection.settimeout(120)
        with tempfile.TemporaryFile() as archive:
            while length:
                chunk = self.rfile.read(min(1024 * 1024, length))
                if not chunk:
                    raise ValueError("Incomplete upload")
                archive.write(chunk)
                length -= len(chunk)
            archive.seek(0)
            extract_project(archive, project)
        self.connection.settimeout(None)
        return project

    def run_project(self, project):
        """Run the uploaded startup script, saving and streaming its output."""
        global ACTIVE_PROCESS
        self.event(event="started", project=str(project))
        arguments = json.loads(os.environ.get("KALYPSO_STARTUP_ARGS", "[]"))
        process = subprocess.Popen(
            ["bash", "container_startup.sh", *arguments],
            cwd=project,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            errors="replace",
            start_new_session=True,
        )
        ACTIVE_PROCESS = process
        try:
            with (project / "container_startup.log").open("w") as log:
                for line in process.stdout:
                    log.write(line)
                    log.flush()
                    self.event(event="output", text=line)
            self.event(event="finished", exit_code=process.wait())
        finally:
            stop_process(process)
            process.stdout.close()
            ACTIVE_PROCESS = None


def shutdown(signum, frame):
    if ACTIVE_PROCESS is not None:
        stop_process(ACTIVE_PROCESS)
    raise SystemExit(0)


if __name__ == "__main__":
    RUNS_ROOT.mkdir(parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)
    server = ThreadingHTTPServer(("0.0.0.0", 8080), Handler)
    server.daemon_threads = True
    print("Kalypso upload server listening on :8080", flush=True)
    server.serve_forever()
