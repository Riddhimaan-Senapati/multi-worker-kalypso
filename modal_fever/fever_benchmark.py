# SPDX-License-Identifier: Apache-2.0
"""Run the FEVER benchmark on Modal instead of a RunPod pod.

Additive harness: runpod.py, tools/ and docker/runpod/ stay the reference
implementation and are called, not copied. One Modal container holds the
pod's layout, because runpod.py drives its engines over 127.0.0.1:

  GPU 0  leader vLLM engine      (runpod.py)
  GPU 1  worker vLLM engine      (runpod.py, cluster_1w only)
  GPU 2  cascade model + ColBERT service

The kalypso-fever volume at /workspace holds the FEVER root, the Hugging
Face cache and results/. Modal has no A40; the default is L40S.

  modal run modal_fever/fever_benchmark.py --action probe
  modal run --detach modal_fever/fever_benchmark.py --action build
  modal run --detach modal_fever/fever_benchmark.py --action sample
  modal run --detach modal_fever/fever_benchmark.py --action full
"""

import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import modal

REPO_LOCAL = Path(__file__).resolve().parents[1]
REPO_REMOTE = "/repo"
VOLUME_NAME = "kalypso-fever"
RESULTS_REMOTE = "/workspace/results"
FEVER_ROOT = "/workspace/fever_icp"

GPU = os.environ.get("KALYPSO_MODAL_GPU", "L40S")
BASE_IMAGE = "viniciuscsreis/kalypso-runpod:cu129-with-ssh-v2"
DEFAULT_CASCADE = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_CASCADE_MEMORY = "0.28"
ICP_PORT = 8081
CASCADE_PORT = 8004
SERVICE_GPU = "2"

# The pod image ships /opt/venv and the precompiled vLLM wheel.
# tools/setup_runpod.sh installs the checkout editable and checks the
# imports; it only skips its GPU assertion while building the image.
image = (
    modal.Image.from_registry(BASE_IMAGE)
    .add_local_dir(
        str(REPO_LOCAL),
        REPO_REMOTE,
        copy=True,
        ignore=[".venv", "results", "**/__pycache__", "**/*.pyc"],
    )
    .run_commands(
        "cd /repo && KALYPSO_ALLOW_CPU_ONLY=1 bash tools/setup_runpod.sh"
    )
)

app = modal.App("kalypso-fever")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _hf_secret():
    """Attach HF_TOKEN only when the caller has one; Llama 3.1 is gated."""
    token = os.environ.get("HF_TOKEN")
    return [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []


def _fever_env():
    """The variables runpod.py and the FEVER client read; the image has the rest."""
    return dict(
        os.environ,
        FEVER_ROOT=FEVER_ROOT,
        FEVER_ICP_ADDRESS="127.0.0.1",
        FEVER_ICP_PORT=str(ICP_PORT),
        FEVER_CASCADE_API_BASE=f"http://127.0.0.1:{CASCADE_PORT}/v1",
    )


def _stream(command, env):
    """Run a command from the checkout and mirror its output into the log."""
    print(f"$ {' '.join(command)}", flush=True)
    process = subprocess.Popen(
        command,
        cwd=REPO_REMOTE,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in process.stdout:
        print(line.rstrip(), flush=True)
    if process.wait() != 0:
        raise RuntimeError(f"failed ({process.returncode}): {' '.join(command)}")


def _wait_for(label, url, ready, timeout_s, processes):
    """Poll an endpoint until ready() accepts it, failing fast if a service dies."""
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        for name, process in processes:
            if process.poll() is not None:
                raise RuntimeError(f"{name} exited with {process.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                if ready(json.loads(response.read())):
                    print(f"{label} ready", flush=True)
                    return
        except Exception:  # not up yet
            pass
        time.sleep(3)
    raise TimeoutError(f"{label} not ready after {timeout_s}s")


@app.function(image=image, gpu=GPU, cpu=4, memory=16 * 1024, timeout=20 * 60)
def probe():
    """Run the pod's own setup checks against a real GPU."""
    _stream(["bash", "tools/setup_runpod.sh"], _fever_env())


@app.function(
    image=image,
    gpu=GPU,
    cpu=8,
    memory=32 * 1024,
    volumes={"/workspace": volume},
    timeout=12 * 60 * 60,
)
def build_index():
    """Download FEVER and build the ColBERT index; reruns resume the work."""
    index = Path(
        FEVER_ROOT, "indexes/wikipedia/indexes/fever_factool_wikipedia_colbert"
    )
    existed = index.exists()
    try:
        _stream(["bash", "tools/build_fever_icp.sh"], _fever_env())
    except BaseException:
        if not existed and index.exists():
            # build_fever_icp.sh treats any index directory as complete.
            shutil.rmtree(index)
        raise
    finally:
        volume.commit()


@app.function(
    image=image,
    gpu=f"{GPU}:3",
    cpu=16,
    memory=64 * 1024,
    volumes={"/workspace": volume},
    timeout=6 * 60 * 60,
)
def benchmark(
    sample=True,
    scenarios=("single_gpu", "cluster_1w"),
    repeats=1,
    cascade_model=DEFAULT_CASCADE,
    cascade_memory=DEFAULT_CASCADE_MEMORY,
    total_timeout=None,
    engine_memory=None,
    startup_timeout=1800,
):
    """Start ColBERT and the cascade on GPU 2, then drive runpod.py unchanged."""
    env = dict(_fever_env(), FEVER_CASCADE_MODEL=cascade_model)
    service_env = dict(env, CUDA_VISIBLE_DEVICES=SERVICE_GPU)
    Path(RESULTS_REMOTE).mkdir(parents=True, exist_ok=True)
    services = [
        (
            "colbert",
            ["bash", "tools/serve_fever_icp.sh"],
            service_env,
            f"http://127.0.0.1:{ICP_PORT}/health",
            lambda payload: payload.get("backend") == "colbert",
        ),
        (
            "cascade",
            ["bash", "tools/serve_gpu.sh", "--model", cascade_model],
            dict(
                service_env,
                PORT=str(CASCADE_PORT),
                GPU_MEMORY_UTILIZATION=cascade_memory,
            ),
            f"http://127.0.0.1:{CASCADE_PORT}/v1/models",
            lambda payload: cascade_model
            in {item["id"] for item in payload.get("data", [])},
        ),
    ]
    processes = []
    try:
        for name, command, process_env, url, ready in services:
            processes.append(
                (
                    name,
                    subprocess.Popen(
                        command,
                        cwd=REPO_REMOTE,
                        env=process_env,
                        stdout=sys.stdout,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    ),
                )
            )
            _wait_for(name, url, ready, startup_timeout, processes)

        command = [
            sys.executable,
            "runpod.py",
            "--benchmarks", "fever",
            "--scenarios", *scenarios,
            "--repeats", str(repeats),
            "--startup-timeout", str(startup_timeout),
            "--output-dir", RESULTS_REMOTE,
        ]
        if sample:
            command.append("--sample")
        if total_timeout:
            command += ["--total-timeout", str(total_timeout)]
        if engine_memory:
            command += ["--gpu-memory-utilization", str(engine_memory)]
        _stream(command, env)
    finally:
        # Signal the group: vLLM and the ColBERT searcher leave CUDA children.
        for _, process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
        volume.commit()

    newest = max(Path(RESULTS_REMOTE).glob("runpod-*"), key=os.path.getmtime)
    return {"results_dir": str(newest)}


@app.local_entrypoint()
def main(
    action: str = "probe",
    repeats: int = 1,
    scenarios: str = "single_gpu,cluster_1w",
    cascade_model: str = DEFAULT_CASCADE,
    cascade_memory: str = DEFAULT_CASCADE_MEMORY,
    total_timeout: float = 0,
    startup_timeout: int = 1800,
    engine_memory: float = 0,
):
    """action: probe | build | sample | full; scenarios is comma-separated."""
    selected = tuple(part.strip() for part in scenarios.split(",") if part.strip())
    if not selected or any(
        part not in ("single_gpu", "cluster_1w") for part in selected
    ):
        raise SystemExit(f"bad scenarios {scenarios!r}")

    if action == "probe":
        probe.remote()
    elif action == "build":
        build_index.remote()
    elif action in ("sample", "full"):
        benchmark.with_options(secrets=_hf_secret()).remote(
            sample=action == "sample",
            scenarios=selected,
            repeats=repeats,
            cascade_model=cascade_model,
            cascade_memory=cascade_memory,
            total_timeout=total_timeout or None,
            startup_timeout=startup_timeout,
            engine_memory=engine_memory or None,
        )
    else:
        raise SystemExit(f"unknown action {action!r}; use probe|build|sample|full")
