#!/usr/bin/env python3
"""Run the published Kalypso image: modal run tools/run_modal_benchmarks.py.

Uploads a compressed snapshot of the current project onto a reusable base.
Build dependencies separately with ./build_modal_docker.sh.
Override its tag locally with
KALYPSO_MODAL_IMAGE=viniciuscsreis/kalypso-runpod:your-tag.
"""

import json
import os
import re
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

IMAGE_TAG = os.environ.get(
    "KALYPSO_MODAL_IMAGE", "viniciuscsreis/kalypso-runpod:modal-base"
)
if modal.is_local():
    try:
        from .modal_project import create_archive, image_reference
    except ImportError:
        from modal_project import create_archive, image_reference
    IMAGE_TAG = image_reference(Path(__file__).resolve().parents[1])
LOCAL_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path("/kalypso-project")
RESULTS_ROOT = Path("/kalypso-results")
CACHE_ROOT = Path("/kalypso-cache")
RESULTS_VOLUME_NAME = "kalypso-benchmark-results"

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env({"KALYPSO_MODAL_IMAGE": IMAGE_TAG})
)

# copy=False mounts these inputs without rebuilding the dependency image.
if modal.is_local():
    if os.environ.get("KALYPSO_PROJECT_ARCHIVE"):
        project_archive = Path(os.environ["KALYPSO_PROJECT_ARCHIVE"])
    else:
        _archive_directory = tempfile.TemporaryDirectory(prefix="kalypso-modal-")
        project_archive = Path(_archive_directory.name) / "project.zip"
        create_archive(LOCAL_ROOT, project_archive)
    image = image.add_local_file(project_archive, "/kalypso-upload/project.zip")
    image = image.add_local_file(
        LOCAL_ROOT / "tools/modal_project.py", "/kalypso-upload/modal_project.py"
    )

results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
cache_volume = modal.Volume.from_name("kalypso-model-cache", create_if_missing=True)
app = modal.App("kalypso-benchmarks")

# The subprocess uses the image's original venv, including its CUDA extensions.
# Override the report location in the uploaded benchmark runner.
BENCHMARK_CODE = """
import os
import sys
from pathlib import Path
import vllm

assert Path(vllm.__file__).resolve().parent == Path.cwd() / "vllm", vllm.__file__

sys.path.insert(0, str(Path.cwd() / "tools"))
import run_and_report_benchmarks as benchmark

benchmark.OUTPUT_ROOT = Path(os.environ["KALYPSO_RESULTS_DIR"])
benchmark.main()
"""

SMOKE_TEST_CODE = """
from pathlib import Path
import torch
import vllm
import vllm._C
import vllm.entrypoints.openai.api_server
import vllm.v1.worker.gpu_worker
from vllm.vllm_flash_attn import flash_attn_varlen_func, get_scheduler_metadata
import faiss
from matplotlib.figure import Figure

assert Path(vllm.__file__).resolve().parent == Path.cwd() / "vllm", vllm.__file__
assert torch.cuda.is_available(), "No CUDA GPU visible"
print("Torch:", torch.__version__, "CUDA:", torch.version.cuda)
print("Kalypso:", vllm.__file__)
for index in range(torch.cuda.device_count()):
    print("GPU", index, torch.cuda.get_device_name(index))
    with torch.cuda.device(index):
        value = torch.ones(2, 2, device="cuda")
        assert (value @ value).sum().item() == 8
print("GPU/import smoke test: OK")
"""


@app.function(
    image=image,
    gpu="L40S:2",
    cpu=8,
    memory=32768,
    timeout=24 * 60 * 60,
    retries=0,
    # The image already contains files in /workspace/.cache; Modal requires
    # an empty mount point for the persistent cache volume.
    volumes={str(RESULTS_ROOT): results_volume, str(CACHE_ROOT): cache_volume},
)
def run_benchmarks(
    model_fast: bool = False,
    benchmark: str = "biodex",
    smoke_test: bool = False,
    sample: bool = False,
    runs: int = 5,
    coordinators: str = "",
    run_id: str = "",
) -> str:
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id += "-" + uuid4().hex[:8]
    output = RESULTS_ROOT / run_id
    output.mkdir(parents=True)
    env = {
        **os.environ,
        "PATH": "/opt/venv/bin:" + os.environ.get("PATH", ""),
        "PYTHONUNBUFFERED": "1",
        "PYTHONPATH": str(REPO_ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""),
        "KALYPSO_RESULTS_DIR": str(output),
        "HF_HOME": str(CACHE_ROOT / "huggingface"),
        "VLLM_CACHE_ROOT": str(CACHE_ROOT / "vllm"),
        "XDG_CACHE_HOME": str(CACHE_ROOT),
    }
    code = SMOKE_TEST_CODE if smoke_test else BENCHMARK_CODE
    command = ["/opt/venv/bin/python", "-u", "-c", code]
    if not smoke_test:
        if model_fast:
            command.append("--model-fast")
        if sample:
            command.append("--sample")
        command.extend(["--runs", str(runs), "--benchmark", benchmark])
        if coordinators:
            command.extend(["--coordinators", *coordinators.split(",")])

    print(f"Image: {IMAGE_TAG}\nResults volume: {RESULTS_VOLUME_NAME}/{run_id}")
    print(
        f"Download: modal volume get {RESULTS_VOLUME_NAME} {run_id} ./results/modal",
        flush=True,
    )
    metadata = {
        "image": IMAGE_TAG,
        "model_fast": model_fast,
        "benchmark": benchmark,
        "smoke_test": smoke_test,
        "sample": sample,
        "runs": runs,
        "coordinators": coordinators,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    (output / "run.json").write_text(json.dumps(metadata, indent=2))
    try:
        # Extract fresh Python sources; native extensions stay in the base checkout.
        subprocess.run(
            [
                "/opt/venv/bin/python",
                "/kalypso-upload/modal_project.py",
                "/kalypso-upload/project.zip",
                str(REPO_ROOT),
            ],
            check=True,
        )
        # Tee the complete console output while the benchmark saves its own
        # per-service logs, JSON reports, and plots beneath this run directory.
        with (output / "console.log").open("w", encoding="utf-8") as log:
            with subprocess.Popen(
                command,
                cwd=REPO_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            ) as process:
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                returncode = process.wait()
            if returncode:
                raise subprocess.CalledProcessError(returncode, command)
    except BaseException as exc:
        metadata.update(status="failed", error=str(exc))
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
        print("KALYPSO_RUN_FINISHED", flush=True)
    return run_id


@app.local_entrypoint()
def main(
    gpu: str = "L40S:2",
    model_fast: bool = False,
    benchmark: str = "biodex",
    smoke_test: bool = False,
    timeout_hours: int = 24,
    sample: bool = False,
    runs: int = 5,
    coordinators: str = "",
    download: bool = True,
    run_id: str = "",
):
    if not 1 <= timeout_hours <= 24:
        raise ValueError("--timeout-hours must be between 1 and 24")
    if benchmark not in {"biodex", "medec"}:
        raise ValueError("--benchmark must be biodex or medec")
    if runs < 1:
        raise ValueError("--runs must be positive")
    choices = {
        "round_robin",
        "affinity_hash",
        "anti_affinity",
        "cost_aware",
        "single_worker",
    }
    if coordinators:
        coordinators = ",".join(name.strip() for name in coordinators.split(","))
        if not set(coordinators.split(",")) <= choices:
            raise ValueError(
                f"--coordinators must be comma-separated values from {sorted(choices)}"
            )
    if not run_id:
        run_id = (
            datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            + "-"
            + uuid4().hex[:8]
        )
    if not re.fullmatch(r"\d{8}T\d{6}Z-[0-9a-f]{8}", run_id):
        raise ValueError("Invalid --run-id; expected YYYYMMDDTHHMMSSZ-xxxxxxxx")
    destination = LOCAL_ROOT / "results/modal" / run_id
    try:
        run_benchmarks.with_options(gpu=gpu, timeout=timeout_hours * 60 * 60).remote(
            model_fast=model_fast,
            benchmark=benchmark,
            smoke_test=smoke_test,
            sample=sample,
            runs=runs,
            coordinators=coordinators,
            run_id=run_id,
        )
    finally:
        print(
            f"Download: modal volume get {RESULTS_VOLUME_NAME} "
            f"{run_id} {destination.parent}"
        )
        if download:
            destination.parent.mkdir(parents=True, exist_ok=True)
            # The CLI preserves the remote run_id directory under an existing
            # destination. A nonexistent destination is treated as a file path.
            result = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "modal",
                    "volume",
                    "get",
                    RESULTS_VOLUME_NAME,
                    run_id,
                    str(destination.parent),
                ]
            )
            if result.returncode:
                print(
                    "Automatic download failed; retry using the command above.",
                    flush=True,
                )
                if sys.exc_info()[0] is None:
                    result.check_returncode()
            else:
                print(f"Downloaded results: {destination}", flush=True)
                for summary in destination.rglob("summary.md"):
                    print(f"Run summary: {summary}", flush=True)
