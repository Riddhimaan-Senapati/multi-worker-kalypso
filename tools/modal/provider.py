#!/usr/bin/env python3
"""Modal provider: submit trials, stop jobs, and download final results."""

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from threading import Event
from uuid import uuid4

from tools.bench_v2.cli.signals import stop_on_signals
from tools.bench_v2.reports.layout import data_path, downloaded_path, reserve_run
from tools.bench_v2.reports.recovery import recover_summary

from .config import BASE_IMAGE, DEFAULT_GPU, RESULTS_VOLUME_NAME
from .project_archive import create_archive

ROOT = Path(__file__).resolve().parents[2]
VOLUME = RESULTS_VOLUME_NAME
RUN_PATTERN = r"(?:v2/r\d{3,}_(?:biodex|medec)|\d{8}T\d{6}Z-[0-9a-f]{8})"
APP_PATTERN = r"ap-[A-Za-z0-9]+"


def modal_command(*args):
    return [sys.executable, "-u", "-m", "modal", *args]


def cli(*args):
    result = subprocess.run(
        modal_command(*args), cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    return result.stdout


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def resolve_run(reference):
    if re.fullmatch(r"r\d{3,}_(?:biodex|medec)", reference):
        reference = "v2/" + reference
    if re.fullmatch(RUN_PATTERN, reference):
        return reference, None
    match = re.search(APP_PATTERN, reference)
    if not match:
        raise ValueError("Provide a run ID, an app ID ap-..., or a Modal URL.")
    app_id = match.group()
    logs = cli("app", "logs", app_id, "--search", "Results volume:", "--tail", "50")
    match = re.search(rf"Results volume:\s*{VOLUME}/({RUN_PATTERN})", logs)
    if not match:
        raise ValueError(f"Run ID not found in the logs for {app_id}.")
    return match.group(1), app_id


def download_run(run_id, destination, volume=None):
    """Replace individual files atomically; interrupted downloads keep old copies."""
    import modal
    from modal.types import FileEntryType

    destination.mkdir(parents=True, exist_ok=True)
    volume = volume if volume is not None else modal.Volume.from_name(VOLUME)
    updated = 0
    entries = volume.listdir(run_id, recursive=True)
    if not entries:
        raise FileNotFoundError(f"Results are not available yet: {run_id}")
    for entry in entries:
        relative = PurePosixPath(entry.path).relative_to(run_id)
        if ".." in relative.parts:
            raise ValueError(f"Invalid remote path: {entry.path}")
        if entry.type != FileEntryType.FILE:
            continue
        target = downloaded_path(destination, relative)
        if target is None:
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(
                dir=target.parent, prefix=".download-", delete=False
            ) as stream:
                temporary = Path(stream.name)
                volume.read_file_into_fileobj(entry.path, stream)
            temporary.replace(target)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        updated += 1
    print(
        f"[{datetime.now():%H:%M:%S}] {updated} file(s) updated: {destination}",
        flush=True,
    )
    return destination


def app_state(app_id):
    apps = json.loads(cli("app", "list", "--json"))
    return next((app["state"] for app in apps if app["app_id"] == app_id), None)


def stop_app(app_id):
    if app_state(app_id) != "stopped":
        print(f"Stopping app {app_id}...", flush=True)
        cli("app", "stop", "--yes", app_id)
    deadline = time.monotonic() + 30
    while app_state(app_id) != "stopped":
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Could not confirm app {app_id} stopped")
        time.sleep(1)
    print(f"App {app_id}: stopped", flush=True)


def final_download(run_id, destination, preserve_manifest=False):
    """Download committed files after shutdown; retain the newest local manifest."""
    manifest = data_path(destination, "run.json")
    saved = json.loads(manifest.read_text()) if manifest.exists() else None
    for attempt in range(3):
        try:
            download_run(run_id, destination)
            if preserve_manifest and saved is not None:
                write_json(manifest, saved)
            recover_summary(destination)
            print(f"Results saved: {destination}", flush=True)
            return True
        except Exception as exc:
            if saved is not None:
                write_json(manifest, saved)
            print(f"Final download attempt {attempt + 1}/3 failed: {exc}", flush=True)
            if attempt < 2:
                time.sleep(1)
    print(
        f"Retry: python tools/bench_v2/cli/run_cli.py --download-only {run_id}",
        flush=True,
    )
    return False


def run_attached(run_id, destination, metadata, options):
    import modal

    # Import only after the source archive exists, so the GPU image mounts the
    # exact snapshot recorded in .local-run.json.
    os.environ["KALYPSO_PROJECT_ARCHIVE"] = str(
        data_path(destination, "project.tar.gz")
    )
    from . import run_modal_benchmarks as launcher

    stop = Event()
    result = None
    shutdown_ok = True
    downloaded = False
    with stop_on_signals(stop):
        try:
            with modal.enable_output(), launcher.app.run(detach=False):
                metadata["app_id"] = launcher.app.app_id
                write_json(data_path(destination, ".local-run.json"), metadata)
                result = launcher.run_trials(
                    **options,
                    run_id=run_id,
                    destination=destination,
                    stop=stop,
                )
        except Exception as exc:
            print(f"Run failed: {exc}", flush=True)
        finally:
            # Leaving the attached app context stops its containers. Confirm
            # shutdown before downloading, including on interrupted startup.
            app_id = metadata.get("app_id") or launcher.app.app_id
            if app_id:
                try:
                    stop_app(app_id)
                except Exception as exc:
                    shutdown_ok = False
                    print(f"Shutdown could not be confirmed: {exc}", flush=True)
            downloaded = final_download(run_id, destination, preserve_manifest=True)
    if stop.is_set():
        return 130
    return (
        0
        if result and result["status"] == "completed" and shutdown_ok and downloaded
        else 1
    )


def download(reference):
    """Download into v2, reusing a previously numbered local destination."""
    run_id, _ = resolve_run(reference)
    root = ROOT / "results/modal/v2"
    if run_id.startswith("v2/"):
        destination = ROOT / "results/modal" / run_id
        metadata_path = destination / "data/.local-run.json"
        if metadata_path.exists():
            run_id = json.loads(metadata_path.read_text())["run_id"]
    else:
        destination = None
        for metadata_path in root.glob("*/data/.local-run.json"):
            if json.loads(metadata_path.read_text()).get("run_id") == run_id:
                destination = metadata_path.parents[1]
                break
        if destination is None:
            import modal

            volume = modal.Volume.from_name(VOLUME)
            manifest = json.loads(b"".join(volume.read_file(f"{run_id}/run.json")))
            destination = reserve_run(root, manifest["benchmark"])
            write_json(data_path(destination, ".local-run.json"), {"run_id": run_id})
    return 0 if final_download(run_id, destination) else 1


def run(options):
    """Run an attached Modal app and download only after it has stopped."""
    options = dict(options)
    if not 1 <= options["trial_timeout"] <= 24 * 3600:
        raise ValueError("Modal trial timeout must be between 1 and 24 hours")
    options["gpu"] = options.get("gpu") or DEFAULT_GPU
    destination = reserve_run(ROOT / "results/modal/v2", options["benchmark"])
    shutil.copyfile(
        ROOT / "tools/bench_v2/cli/run_cli_last_run.yaml",
        data_path(destination, "run.yaml"),
    )
    # Local counters can be reused after folders are deleted; remote IDs cannot.
    run_id = (
        datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    )
    metadata = {"run_id": run_id, "image": BASE_IMAGE}
    print(f"Run ID: {run_id}\nResults: {destination}", flush=True)
    metadata["source_sha256"] = create_archive(
        ROOT,
        data_path(destination, "project.tar.gz"),
        benchmark=options["benchmark"],
        dataset_percentage=options["dataset_percentage"],
    )
    write_json(data_path(destination, ".local-run.json"), metadata)
    print(
        "Results download when the run ends. "
        "Ctrl+C stops jobs and saves partial results.",
        flush=True,
    )
    return run_attached(run_id, destination, metadata, options)
