#!/usr/bin/env python3
"""Modal GPU function and parallel trial scheduling.

The provider-independent entry point is tools/bench_v2/cli/run_cli.py. Each GPU trial
extracts the source archive and runs tools/modal/docker/container_startup.sh.
"""

import hashlib
import json
import os
import signal
import subprocess
import tarfile
import tempfile
import time
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from threading import Event
from uuid import uuid4

import modal

IMAGE_TAG = "viniciuscsreis/kalypso-runpod:latest"
RESULTS_VOLUME_NAME = "kalypso-benchmark-results"
CACHE_VOLUME_NAME = "kalypso-model-cache"
DEFAULT_GPU = "L40S:2"
if modal.is_local():
    try:
        from .config import (
            BASE_IMAGE,
            CACHE_VOLUME_NAME,
            DEFAULT_GPU,
            RESULTS_VOLUME_NAME,
        )
        from .project_archive import create_archive
    except ImportError:
        from config import (
            BASE_IMAGE,
            CACHE_VOLUME_NAME,
            DEFAULT_GPU,
            RESULTS_VOLUME_NAME,
        )
        from project_archive import create_archive
    IMAGE_TAG = BASE_IMAGE
LOCAL_ROOT = Path(__file__).resolve().parents[2]
RESULTS_ROOT = Path("/kalypso-results")
CACHE_ROOT = Path("/kalypso-cache")
PROJECT_ROOT = Path("/opt/kalypso-project")
IMAGE_SOURCE_MANIFEST = Path("/opt/kalypso/source-files.json")
PROJECT_ARCHIVE = Path("/kalypso-input/project.tar.gz")
COORDINATORS = (
    "round_robin",
    "affinity_hash",
    "anti_affinity",
    "cost_aware",
    "single_worker",
)


def trial_matrix(coordinators, runs):
    names = coordinators.split(",") if coordinators else COORDINATORS
    return [
        {"coordinator": name, "repeat": repeat, "path": f"trials/{name}/run_{repeat}"}
        for name in names
        for repeat in range(1, runs + 1)
    ]


image = modal.Image.from_registry(IMAGE_TAG).entrypoint([])

# copy=False mounts these inputs without rebuilding the dependency image.
if modal.is_local():
    if os.environ.get("KALYPSO_PROJECT_ARCHIVE"):
        project_archive = Path(os.environ["KALYPSO_PROJECT_ARCHIVE"])
    else:
        _archive_directory = tempfile.TemporaryDirectory(prefix="kalypso-modal-")
        project_archive = Path(_archive_directory.name) / "project.tar.gz"
        create_archive(LOCAL_ROOT, project_archive)
    image = image.add_local_file(project_archive, str(PROJECT_ARCHIVE), copy=False)

results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
cache_volume = modal.Volume.from_name(CACHE_VOLUME_NAME, create_if_missing=True)
app = modal.App("kalypso-benchmarks")


def extract_project(archive, destination):
    """Extract the source snapshot into a writable directory confined to this trial."""
    destination = destination.resolve()
    with tarfile.open(archive, "r:gz") as bundle:
        total = 0
        for index, member in enumerate(bundle):
            if index >= 200_000:
                raise ValueError("Too many archive entries")
            target = (destination / member.name).resolve()
            if not target.is_relative_to(destination):
                raise ValueError("Archive path escapes the project directory")
            if not (member.isfile() or member.isdir()):
                raise ValueError(
                    "Archive must contain only regular files and directories"
                )
            total += member.size
            if total > 8 * 1024**3:
                raise ValueError("Extracted project exceeds the size limit")
            bundle.extract(member, destination, filter="data")
    if not (destination / "tools/modal/docker/container_startup.sh").is_file():
        raise ValueError(
            "tools/modal/docker/container_startup.sh must be present "
            "in the project archive"
        )


def stop_process(process):
    """Stop the startup process group before removing its extracted checkout."""
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGTERM)
    with suppress(subprocess.TimeoutExpired):
        process.wait(timeout=30)
    with suppress(ProcessLookupError):
        os.killpg(process.pid, signal.SIGKILL)
    process.wait()


def run_project(archive, output, arguments, env):
    # A single-use container owns this checkout. Overlay Python sources while
    # retaining the image's installed native extensions and editable entry point.
    project = PROJECT_ROOT
    project.mkdir(parents=True, exist_ok=True)
    # Do not resurrect source files deleted since the image was built. The
    # manifest excludes generated native libraries, which must remain installed.
    if IMAGE_SOURCE_MANIFEST.exists():
        with tarfile.open(archive, "r:gz") as bundle:
            current_files = set(bundle.getnames())
        for name in json.loads(IMAGE_SOURCE_MANIFEST.read_text()):
            if name not in current_files:
                (project / name).unlink(missing_ok=True)
    extract_project(archive, project)
    command = ["bash", "tools/modal/docker/container_startup.sh", *arguments]
    process = None
    try:
        with (output / "console.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                cwd=project,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                start_new_session=True,
            )
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            returncode = process.wait()
            if returncode:
                raise subprocess.CalledProcessError(returncode, command)
    finally:
        if process is not None:
            stop_process(process)
            process.stdout.close()


@app.function(
    image=image,
    gpu=DEFAULT_GPU,
    cpu=8,
    memory=32768,
    timeout=24 * 60 * 60,
    retries=0,
    single_use_containers=True,
    # The image already contains files in /workspace/.cache; Modal requires
    # an empty mount point for the persistent cache volume.
    volumes={str(RESULTS_ROOT): results_volume, str(CACHE_ROOT): cache_volume},
)
def run_trial(
    model_fast: bool = False,
    model_awq: bool = False,
    minimal_kv_cache: bool = False,
    benchmark: str = "biodex",
    benchmark_file: str = "",
    icp_enabled: bool = True,
    sample: bool = False,
    runs: int = 1,
    coordinators: str = "",
    run_id: str = "",
    repeat: int = 1,
) -> str:
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id += "-" + uuid4().hex[:8]
    output = RESULTS_ROOT / run_id
    output.mkdir(parents=True)
    with PROJECT_ARCHIVE.open("rb") as archive:
        source_hash = hashlib.file_digest(archive, "sha256").hexdigest()
    env = {
        **os.environ,
        "PATH": "/opt/venv/bin:" + os.environ.get("PATH", ""),
        "PYTHONUNBUFFERED": "1",
        "KALYPSO_RESULTS_DIR": str(output),
        "HF_HOME": str(CACHE_ROOT / "huggingface"),
        "VLLM_CACHE_ROOT": str(CACHE_ROOT / "vllm" / source_hash),
        "XDG_CACHE_HOME": str(CACHE_ROOT),
    }
    arguments = [
        "--runs",
        str(runs),
        "--run-start",
        str(repeat),
        "--benchmark",
        benchmark,
    ]
    if benchmark_file:
        arguments.extend(["--benchmark-file", benchmark_file])
    if not icp_enabled:
        arguments.append("--skip-icp")
    if model_fast and model_awq:
        raise ValueError("--model-fast and --model-awq are mutually exclusive")
    if model_fast:
        arguments.append("--model-fast")
    if model_awq:
        arguments.append("--model-awq")
    if minimal_kv_cache:
        arguments.append("--minimal-kv-cache")
    if sample:
        arguments.append("--sample")
    arguments.append("--enforce-eager")
    if coordinators:
        arguments.extend(["--coordinators", *coordinators.split(",")])

    print(f"Image: {IMAGE_TAG}\nResults volume: {RESULTS_VOLUME_NAME}/{run_id}")
    print(
        f"Download: modal volume get {RESULTS_VOLUME_NAME} {run_id} ./results/modal",
        flush=True,
    )
    metadata = {
        "image": IMAGE_TAG,
        "model_fast": model_fast,
        "model_awq": model_awq,
        "minimal_kv_cache": minimal_kv_cache,
        "enforce_eager": True,
        "benchmark": benchmark,
        "sample": sample,
        "runs": runs,
        "coordinators": coordinators,
        "repeat": repeat,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2))
    try:
        run_project(PROJECT_ARCHIVE, output, arguments, env)
    except BaseException as exc:
        status = (
            "cancelled"
            if isinstance(exc, modal.exception.InputCancellation)
            else "failed"
        )
        metadata.update(status=status, error=str(exc))
        if isinstance(exc, Exception):
            # Keep remote startup timeouts distinct from the local get(timeout=0)
            # polling timeout, which the SDK also represents as TimeoutError.
            raise RuntimeError(f"Trial {run_id} failed: {exc}") from exc
        raise
    else:
        metadata["status"] = "completed"
    finally:
        metadata["finished_at"] = datetime.now(timezone.utc).isoformat()
        (output / "run.json").write_text(json.dumps(metadata, indent=2))
        # Preserve partial logs on ordinary failures as well as successful runs.
        results_volume.commit()
        cache_volume.commit()
        # Publish completion only after all benchmark files are committed.
        (output / "completion.json").write_text(
            json.dumps(
                {
                    "run_id": run_id,
                    "status": metadata["status"],
                    "results_committed": True,
                    "finished_at": metadata["finished_at"],
                },
                indent=2,
            )
        )
        results_volume.commit()
        print(f"Trial finished: {run_id}", flush=True)
    return run_id


def publish_manifest(run_id, metadata):
    """Upload small run metadata directly from the laptop, without a Function."""
    import io

    with results_volume.batch_upload(force=True) as upload:
        upload.put_file(
            io.BytesIO(json.dumps(metadata, indent=2).encode()), f"{run_id}/run.json"
        )


def cancel_trials(pending, grace_seconds=45):
    """Allow remote finally blocks to commit logs, then force-stop any stragglers."""
    for trial, call in pending:
        try:
            call.cancel()
        except Exception as exc:
            print(f"Could not cancel {trial['path']}: {exc}", flush=True)
    deadline = time.monotonic() + grace_seconds
    remaining = list(pending)
    while remaining and time.monotonic() < deadline:
        for trial, call in remaining[:]:
            try:
                call.get(timeout=0)
            except TimeoutError:
                continue
            except Exception:
                trial["status"] = "cancelled"
            else:
                trial["status"] = "completed"
            remaining.remove((trial, call))
        if remaining:
            time.sleep(0.5)
    for trial, call in remaining:
        trial["status"] = "cancelled"
        try:
            call.cancel(terminate_containers=True)
        except Exception as exc:
            print(f"Could not force-stop {trial['path']}: {exc}", flush=True)


def run_trials(
    model_fast=False,
    model_awq=False,
    minimal_kv_cache=False,
    benchmark="biodex",
    benchmark_file="",
    icp_enabled=True,
    sample=False,
    runs=5,
    coordinators="",
    run_id="",
    gpu=DEFAULT_GPU,
    trial_timeout=24 * 60 * 60,
    destination=None,
    stop=None,
):
    """Run orchestration on the laptop; only run_trial executes remotely."""
    if not run_id:
        run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid4().hex[:8]
        )
    destination = destination or LOCAL_ROOT / "results/modal" / run_id
    destination.mkdir(parents=True, exist_ok=True)
    stop = stop if stop is not None else Event()
    trials = trial_matrix(coordinators, runs)
    for trial in trials:
        # A baseline runs only the leader's engine.
        trial["gpu"] = (
            f"{gpu.split(':', 1)[0]}:1"
            if trial["coordinator"] == "single_worker"
            else gpu
        )
    metadata = {
        "image": IMAGE_TAG,
        "gpu": gpu,
        "runs": runs,
        "coordinators": coordinators or ",".join(COORDINATORS),
        "benchmark": benchmark,
        "sample": sample,
        "model_fast": model_fast,
        "model_awq": model_awq,
        "minimal_kv_cache": minimal_kv_cache,
        "enforce_eager": True,
        "trials": trials,
        "orchestration": "local",
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }

    def save():
        temporary = destination / ".run.json.tmp"
        temporary.write_text(json.dumps(metadata, indent=2))
        temporary.replace(destination / "run.json")

    print(
        f"Image: {IMAGE_TAG}\nResults volume: {RESULTS_VOLUME_NAME}/{run_id}",
        flush=True,
    )
    print(
        f"Submitting {len(trials)} GPU trial(s) in parallel from your laptop",
        flush=True,
    )
    pending = []
    failed = False
    try:
        save()
        publish_manifest(run_id, metadata)
        functions = {
            allocation: run_trial.with_options(gpu=allocation, timeout=trial_timeout)
            for allocation in dict.fromkeys(trial["gpu"] for trial in trials)
        }
        for trial in trials:
            if stop.is_set():
                break
            try:
                call = functions[trial["gpu"]].spawn(
                    model_fast=model_fast,
                    model_awq=model_awq,
                    minimal_kv_cache=minimal_kv_cache,
                    benchmark=benchmark,
                    benchmark_file=benchmark_file,
                    icp_enabled=icp_enabled,
                    sample=sample,
                    runs=1,
                    coordinators=trial["coordinator"],
                    run_id=f"{run_id}/{trial['path']}",
                    repeat=trial["repeat"],
                )
                trial.update(status="submitted", call_id=call.object_id)
                pending.append((trial, call))
                save()
            except Exception as exc:
                failed = True
                trial.update(status="failed", error=f"Submission failed: {exc}")
        while pending and not stop.is_set():
            for trial, call in pending[:]:
                if stop.is_set():
                    break
                try:
                    call.get(timeout=0)
                except TimeoutError:
                    continue
                except Exception as exc:
                    failed = True
                    trial.update(status="failed", error=str(exc))
                    print(f"Trial failed: {trial['path']}: {exc}", flush=True)
                else:
                    trial["status"] = "completed"
                pending.remove((trial, call))
                save()
            if pending:
                stop.wait(1)
    except BaseException as exc:
        failed = True
        metadata["error"] = str(exc)
        raise
    finally:
        if pending:
            cancel_trials(pending)
        for trial in trials:
            if "status" not in trial:
                trial["status"] = "cancelled" if stop.is_set() else "failed"
        metadata.update(
            status="cancelled"
            if stop.is_set()
            else "failed"
            if failed
            else "completed",
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        save()
        try:
            publish_manifest(run_id, metadata)
        except Exception as exc:
            print(f"Could not upload final metadata (saved locally): {exc}", flush=True)
    return metadata
