# SPDX-License-Identifier: Apache-2.0
"""Run the FEVER benchmark on Modal through the shared upload image.

The dependency image is prebuilt; the working tree is uploaded per run, so a
source edit does not rebuild a 9 GB image. One container holds the pod's
layout because runpod.py drives its engines over 127.0.0.1:

  GPU 0  leader vLLM engine      (runpod.py)
  GPU 1  worker vLLM engine      (runpod.py, cluster_1w only)
  GPU 2  cascade model + ColBERT service

The kalypso-fever volume at /fever holds the FEVER root, the Hugging Face
cache and results/. Modal has no A40; the default is L40S.

  modal run modal_fever/fever_benchmark.py --action probe
  modal run --detach modal_fever/fever_benchmark.py --action build
  modal run --detach modal_fever/fever_benchmark.py --action sample
  modal run --detach modal_fever/fever_benchmark.py --action full
"""

import json
import os
import re
import secrets
import subprocess
import sys
import tempfile
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import modal

REPO_LOCAL = Path(__file__).resolve().parents[1]

IMAGE_TAG = "viniciuscsreis/kalypso-runpod:modal-base"
VOLUME_NAME = "kalypso-fever"
VOLUME_PATH = "/fever"
FEVER_ROOT = f"{VOLUME_PATH}/fever_icp"
RESULTS_ROOT = f"{VOLUME_PATH}/results"
GPU = os.environ.get("KALYPSO_MODAL_GPU", "L40S")
RUN_PATTERN = r"\d{8}T\d{6}Z-[0-9a-f]{8}"

# The base image is a CUDA *runtime* image: it has the libraries but no nvcc.
# ColBERT compiles decompress_residuals.cu during training, so the compiler has
# to be added. This is a cached layer on top of the registry image.
image = (
    modal.Image.from_registry(IMAGE_TAG)
    .run_commands(
        "apt-get update && apt-get install -y --no-install-recommends "
        "cuda-nvcc-12-9 cuda-cudart-dev-12-9 "
        "&& rm -rf /var/lib/apt/lists/*"
    )
    .run_commands(
        "python -m pip install 'litellm>=1.75.0,<2' && python -m pip check"
    )
    .entrypoint([])
)

# copy=False mounts the snapshot and the upload client at container start.
# A detached run can outlive this process, so the archive must not live in a
# TemporaryDirectory that Python deletes on exit.
if modal.is_local():
    sys.path.insert(0, str(REPO_LOCAL))
    from tools.upload_project import create_archive

    configured = os.environ.get("KALYPSO_PROJECT_ARCHIVE")
    if configured:
        _archive = Path(configured)
        if not _archive.is_file():
            create_archive(REPO_LOCAL, _archive)
    else:
        _archive = Path(tempfile.mkdtemp(prefix="kalypso-modal-")) / "project.tar.gz"
        create_archive(REPO_LOCAL, _archive)
    image = image.add_local_file(_archive, "/kalypso-upload/project.tar.gz")
    image = image.add_local_file(
        REPO_LOCAL / "tools/upload_project.py", "/kalypso-upload/upload_project.py"
    )

app = modal.App("kalypso-fever")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _hf_secret():
    """Attach HF_TOKEN only when the caller has one; Llama 3.1 is gated."""
    token = os.environ.get("HF_TOKEN")
    return [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []


def _write(path, value):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def _log_tail(path, lines=20):
    if not path.exists():
        return ""
    return "\n".join(path.read_text(errors="replace").splitlines()[-lines:])


def _wait_for_server(process, log_path, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                "HTTP upload server exited before becoming ready:\n"
                + _log_tail(log_path)
            )
        try:
            with urllib.request.urlopen(
                "http://127.0.0.1:8080/health", timeout=1
            ) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(0.1)
    raise TimeoutError(
        "HTTP upload server did not become ready:\n" + _log_tail(log_path)
    )


def _upload(arguments, output):
    """Start the image's upload server and stream the uploaded action's log."""
    env = {
        **os.environ,
        "PATH": "/opt/venv/bin:" + os.environ.get("PATH", ""),
        "PYTHONUNBUFFERED": "1",
        "KALYPSO_RUNS_DIR": "/tmp/kalypso-projects",
        "KALYPSO_UPLOAD_TOKEN": secrets.token_hex(32),
        "KALYPSO_STARTUP_ARGS": json.dumps(arguments),
        "KALYPSO_RUN_ID": output.name,
        "FEVER_ROOT": FEVER_ROOT,
        "KALYPSO_RESULTS_DIR": RESULTS_ROOT,
        "HF_HOME": f"{VOLUME_PATH}/.cache/huggingface",
        "VLLM_CACHE_ROOT": f"{VOLUME_PATH}/.cache/vllm",
        "XDG_CACHE_HOME": f"{VOLUME_PATH}/.cache",
        # Keep ColBERT's compiled CUDA extensions across cold starts.
        "TORCH_EXTENSIONS_DIR": f"{VOLUME_PATH}/.cache/torch_extensions",
        "NO_PROXY": "localhost,127.0.0.1",
        "no_proxy": "localhost,127.0.0.1",
    }
    command = [
        "/opt/venv/bin/python",
        "-u",
        "/kalypso-upload/upload_project.py",
        "http://127.0.0.1:8080",
        "--archive",
        "/kalypso-upload/project.tar.gz",
    ]
    server_log = output / "server.log"
    with server_log.open("w", encoding="utf-8") as server_output:
        server = subprocess.Popen(
            ["/opt/venv/bin/python", "-u", "/opt/kalypso/upload_server.py"],
            env=env,
            stdout=server_output,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_for_server(server, server_log)
            with (output / "console.log").open("w", encoding="utf-8") as log:
                with subprocess.Popen(
                    command,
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
            server.terminate()
            try:
                server.wait(timeout=15)
            except subprocess.TimeoutExpired:
                server.kill()
            server.wait()


def _action(arguments, run_id, action, gpu):
    """Run one action, preserve its log, then commit and publish completion."""
    if not re.fullmatch(RUN_PATTERN, run_id):
        raise ValueError("Invalid run ID")
    output = Path(RESULTS_ROOT) / "modal" / run_id
    output.mkdir(parents=True, exist_ok=True)
    metadata = {
        "run_id": run_id,
        "action": action,
        "image": IMAGE_TAG,
        "gpu": gpu,
        "arguments": arguments,
        "status": "running",
        "started_at": datetime.now(timezone.utc).isoformat(),
    }
    _write(output / "run.json", metadata)
    print(f"Image: {IMAGE_TAG}\nResults volume: {VOLUME_NAME}/results/modal/{run_id}")
    print(
        f"Download: modal volume get {VOLUME_NAME} "
        f"results/modal/{run_id} ./results/modal",
        flush=True,
    )
    status, error = "completed", None
    try:
        _upload(arguments, output)
    except BaseException as exc:
        status, error = "failed", str(exc)
        raise
    finally:
        metadata.update(
            status=status,
            error=error,
            finished_at=datetime.now(timezone.utc).isoformat(),
        )
        _write(output / "run.json", metadata)
        volume.commit()
        # Publish completion only after the run files are on the volume.
        _write(
            output / "completion.json",
            {
                "run_id": run_id,
                "status": status,
                "results_committed": True,
                "finished_at": metadata["finished_at"],
            },
        )
        volume.commit()
    return str(output)


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=16 * 1024,
    volumes={VOLUME_PATH: volume},
    timeout=20 * 60,
)
def probe(run_id, gpu):
    """Check the image, CUDA, and the imports FEVER needs on a real GPU."""
    return _action(["probe"], run_id, "probe", gpu)


@app.function(
    image=image,
    gpu=GPU,
    cpu=8,
    memory=32 * 1024,
    volumes={VOLUME_PATH: volume},
    timeout=12 * 60 * 60,
)
def build_index(run_id, gpu):
    """Download FEVER and build the ColBERT index; reruns resume the work."""
    return _action(["build"], run_id, "build", gpu)


@app.function(
    image=image,
    gpu=f"{GPU}:3",
    cpu=16,
    memory=64 * 1024,
    volumes={VOLUME_PATH: volume},
    timeout=8 * 60 * 60,
)
def benchmark(run_id, arguments, gpu):
    """Start ColBERT and the cascade on GPU 2, then drive runpod.py unchanged."""
    return _action(arguments, run_id, "benchmark", gpu)


@app.local_entrypoint()
def main(
    action: str = "probe",
    repeats: int = 1,
    scenarios: str = "single_gpu,cluster_1w",
    cascade_model: str = "Qwen/Qwen2.5-7B-Instruct",
    cascade_memory: str = "0.45",
    total_timeout: float = 0,
    startup_timeout: int = 1800,
    engine_memory: float = 0,
    run_id: str = "",
):
    """action: probe | build | sample | full; scenarios is comma-separated."""
    selected = tuple(part.strip() for part in scenarios.split(",") if part.strip())
    if not selected or any(
        part not in ("single_gpu", "cluster_1w") for part in selected
    ):
        raise SystemExit(f"bad scenarios {scenarios!r}")
    if repeats < 1:
        raise SystemExit("--repeats must be positive")
    if not run_id:
        run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id += "-" + uuid4().hex[:8]
    if not re.fullmatch(RUN_PATTERN, run_id):
        raise SystemExit("bad --run-id; expected YYYYMMDDTHHMMSSZ-xxxxxxxx")

    if action == "probe":
        probe.remote(run_id, GPU)
    elif action == "build":
        # Spawn and return. A blocking .remote() keeps the local client alive
        # for hours, and cancelling that client cancels the build.
        build_index.spawn(run_id, GPU)
    elif action in ("sample", "full"):
        arguments = [
            "benchmark",
            "--repeats",
            str(repeats),
            "--scenarios",
            *selected,
            "--cascade-model",
            cascade_model,
            "--cascade-memory",
            cascade_memory,
            "--startup-timeout",
            str(startup_timeout),
        ]
        if action == "sample":
            arguments.append("--sample")
        if total_timeout:
            arguments += ["--total-timeout", str(total_timeout)]
        if engine_memory:
            arguments += ["--engine-memory", str(engine_memory)]
        benchmark.with_options(secrets=_hf_secret()).spawn(run_id, arguments, GPU)
    else:
        raise SystemExit(f"unknown action {action!r}; use probe|build|sample|full")
    print(f"Run ID: {run_id}", flush=True)
    print(
        "Submitted. Follow with: modal app list, then modal app logs <app-id>",
        flush=True,
    )
    print(
        f"Download: modal volume get {VOLUME_NAME} "
        f"results/modal/{run_id} ./results/modal",
        flush=True,
    )
