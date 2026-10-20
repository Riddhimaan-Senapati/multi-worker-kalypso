#!/usr/bin/env python3
"""Run the published Kalypso image: modal run tools/run_modal_benchmarks.py.

Uses the code already baked into the image. Override its tag locally with
KALYPSO_MODAL_IMAGE=viniciuscsreis/kalypso-runpod:your-tag.
"""

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

IMAGE_TAG = os.environ.get(
    "KALYPSO_MODAL_IMAGE", "viniciuscsreis/kalypso-runpod:v5-slim"
)
REPO_ROOT = Path("/workspace/multi-worker-kalypso")
RESULTS_ROOT = Path("/kalypso-results")
CACHE_ROOT = Path("/kalypso-cache")
RESULTS_VOLUME_NAME = "kalypso-benchmark-results"

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    .env({"KALYPSO_MODAL_IMAGE": IMAGE_TAG})
)
results_volume = modal.Volume.from_name(RESULTS_VOLUME_NAME, create_if_missing=True)
cache_volume = modal.Volume.from_name("kalypso-model-cache", create_if_missing=True)
app = modal.App("kalypso-benchmarks")

# The subprocess uses the image's original venv, including its CUDA extensions.
# Override the report location without changing the script baked into the image.
BENCHMARK_CODE = """
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / "tools"))
import run_and_report_benchmarks as benchmark

benchmark.OUTPUT_ROOT = Path(os.environ["KALYPSO_RESULTS_DIR"])
benchmark.main()
"""

SMOKE_TEST_CODE = """
import torch
import vllm
import vllm._C
import vllm.entrypoints.openai.api_server
import faiss
from matplotlib.figure import Figure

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
def run_benchmarks(model_fast: bool = False, smoke_test: bool = False) -> str:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_id += "-" + uuid4().hex[:8]
    output = RESULTS_ROOT / run_id
    output.mkdir(parents=True)
    env = {
        **os.environ,
        "PATH": "/opt/venv/bin:" + os.environ.get("PATH", ""),
        "PYTHONUNBUFFERED": "1",
        "KALYPSO_RESULTS_DIR": str(output),
        "HF_HOME": str(CACHE_ROOT / "huggingface"),
        "VLLM_CACHE_ROOT": str(CACHE_ROOT / "vllm"),
        "XDG_CACHE_HOME": str(CACHE_ROOT),
    }
    code = SMOKE_TEST_CODE if smoke_test else BENCHMARK_CODE
    command = ["/opt/venv/bin/python", "-u", "-c", code]
    if model_fast and not smoke_test:
        command.append("--model-fast")

    print(f"Image: {IMAGE_TAG}\nResults volume: {RESULTS_VOLUME_NAME}/{run_id}")
    print(
        f"Download: modal volume get {RESULTS_VOLUME_NAME} "
        f"{run_id} ./results/modal/{run_id}",
        flush=True,
    )
    (output / "run.json").write_text(
        json.dumps(
            {"image": IMAGE_TAG, "model_fast": model_fast, "smoke_test": smoke_test},
            indent=2,
        )
    )
    try:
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
    finally:
        # Preserve partial logs on ordinary failures as well as successful runs.
        results_volume.commit()
        cache_volume.commit()
    return run_id


@app.local_entrypoint()
def main(
    gpu: str = "L40S:2",
    model_fast: bool = False,
    smoke_test: bool = False,
    timeout_hours: int = 24,
):
    if not 1 <= timeout_hours <= 24:
        raise ValueError("--timeout-hours must be between 1 and 24")
    run_id = run_benchmarks.with_options(
        gpu=gpu, timeout=timeout_hours * 60 * 60
    ).remote(model_fast=model_fast, smoke_test=smoke_test)
    print(
        f"Download: modal volume get {RESULTS_VOLUME_NAME} "
        f"{run_id} ./results/modal/{run_id}"
    )
