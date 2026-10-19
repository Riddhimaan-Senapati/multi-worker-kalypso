# SPDX-License-Identifier: Apache-2.0
"""Run the FEVER benchmark on Modal instead of a RunPod pod.

This is an additive harness: runpod.py, tools/ and docker/runpod/ are
untouched. The Modal container reproduces the pod layout inside one
machine, because runpod.py drives its engines over 127.0.0.1:

  GPU 0  leader vLLM engine      (runpod.py)
  GPU 1  worker vLLM engine      (runpod.py, cluster_1w only)
  GPU 2  cascade model + ColBERT service

Everything persistent lives on the ``kalypso-fever`` Volume at
/workspace: the wiki-pages zip, wikipedia.tsv, the ColBERT index, the
FEVER venv, the Hugging Face cache and results/.

Usage (from the repository root):

  modal run modal_fever/fever_benchmark.py --action probe
  modal run --detach modal_fever/fever_benchmark.py --action build
  modal run --detach modal_fever/fever_benchmark.py --action sample
  modal run --detach modal_fever/fever_benchmark.py --action full

Modal has no A40. The default GPU is L40S, its closest match at 48 GB.
Override with KALYPSO_MODAL_GPU, e.g. KALYPSO_MODAL_GPU=A100-80GB.
"""

import json
import os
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
PYTHON = "/opt/venv/bin/python"
WHEEL = ("/opt/vllm-wheel/vllm-0.13.0rc4-cp38-abi3-manylinux_2_31"
         "_x86_64.whl")
BASE_IMAGE = "viniciuscsreis/kalypso-runpod:cu129-with-ssh-v2"
DEFAULT_CASCADE = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_CASCADE_MEMORY = "0.28"
ICP_PORT = 8081
CASCADE_PORT = 8004
COLBERT_GPU = "2"
CASCADE_GPU = "2"

# The pod image ships /opt/venv and the precompiled vLLM wheel. Installing the
# checkout editable at build time makes every later cold start skip
# tools/setup_runpod.sh, whose final step asserts a visible GPU and so cannot
# run while building an image. vllm/_C*.so lands in /repo, which is what
# tools/serve_gpu.sh checks for.
image = (
    modal.Image.from_registry(BASE_IMAGE)
    .add_local_dir(
        str(REPO_LOCAL),
        REPO_REMOTE,
        copy=True,
        ignore=[".venv", "results", "**/__pycache__", "**/*.pyc"],
    )
    .run_commands(
        "cd /repo && "
        "VLLM_TARGET_DEVICE=cuda VLLM_USE_PRECOMPILED=1 "
        f"VLLM_PRECOMPILED_WHEEL_LOCATION={WHEEL} "
        f"{PYTHON} -m pip install -e . --no-build-isolation --no-deps",
        f"{PYTHON} -m pip check",
        "test -d /repo/vllm && ls /repo/vllm/_C*.so",
    )
)

app = modal.App("kalypso-fever")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)


def _hf_secret():
    """Attach HF_TOKEN only when the caller has one; Llama 3.1 is gated."""
    token = os.environ.get("HF_TOKEN")
    return [modal.Secret.from_dict({"HF_TOKEN": token})] if token else []


def _fever_env():
    """Environment runpod.py and the FEVER client both read."""
    env = dict(os.environ)
    env.update(
        KALYPSO_VENV="/opt/venv",
        PATH=f"/opt/venv/bin:{env.get('PATH', '')}",
        HOST="127.0.0.1",
        HF_HOME="/workspace/.cache/huggingface",
        VLLM_CACHE_ROOT="/workspace/.cache/vllm",
        XDG_CACHE_HOME="/workspace/.cache",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        FEVER_ROOT=FEVER_ROOT,
        FEVER_ICP_ADDRESS="127.0.0.1",
        FEVER_ICP_PORT=str(ICP_PORT),
        FEVER_CASCADE_API_BASE=f"http://127.0.0.1:{CASCADE_PORT}/v1",
    )
    return env


def _stream(command, env, cwd=REPO_REMOTE):
    """Run a command and mirror its output into the Modal log."""
    print(f"$ {' '.join(command)}", flush=True)
    process = subprocess.Popen(
        command,
        cwd=cwd,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    for line in process.stdout:
        print(line.rstrip(), flush=True)
    code = process.wait()
    if code != 0:
        raise RuntimeError(f"command failed ({code}): {' '.join(command)}")
    return code


def _wait_for(label, url, ready, timeout_s, processes):
    """Poll an HTTP endpoint until ready() accepts the payload."""
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        for name, process in processes:
            if process.poll() is not None:
                raise RuntimeError(
                    f"{name} exited with {process.returncode} while waiting "
                    f"for {label}"
                )
        try:
            with urllib.request.urlopen(url, timeout=5) as response:
                payload = json.loads(response.read())
            if ready(payload):
                print(f"{label} ready: {payload}", flush=True)
                return payload
            last = payload
        except Exception as exc:  # not up yet
            last = exc
        time.sleep(3)
    raise TimeoutError(f"{label} not ready after {timeout_s}s; last={last!r}")


@app.function(
    image=image,
    gpu=GPU,
    cpu=4,
    memory=16 * 1024,
    timeout=20 * 60,
)
def probe():
    """Cheap check that the image, CUDA and the FEVER interpreter all work."""
    env = _fever_env()
    report = {}
    for label, command in (
        ("nvidia-smi", ["nvidia-smi", "-L"]),
        ("python3", ["python3", "--version"]),
        ("torch", [PYTHON, "-c", "import torch; print(torch.__version__, "
                                "torch.version.cuda, torch.cuda.is_available())"]),
        ("vllm", [PYTHON, "-c", "import vllm, vllm._C; print(vllm.__version__)"]),
        ("venv", ["bash", "-lc", "python3 -m venv /tmp/probe-venv && "
                                 "/tmp/probe-venv/bin/python -V"]),
    ):
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, env=env, timeout=300
            )
            output = (done.stdout or done.stderr).strip()
            report[label] = output if done.returncode == 0 else f"FAILED: {output}"
        except Exception as exc:
            report[label] = f"FAILED: {exc}"
    print(json.dumps(report, indent=2), flush=True)
    return report


@app.function(
    image=image,
    gpu=GPU,
    cpu=8,
    memory=32 * 1024,
    volumes={"/workspace": volume},
    timeout=12 * 60 * 60,
)
def build_index():
    """Download FEVER, convert wiki-pages, and build the ColBERT index.

    Idempotent: the script resumes the download and keeps an existing index,
    so a rerun costs only the pip resolve.
    """
    env = _fever_env()
    _stream(["bash", "tools/build_fever_icp.sh"], env)
    volume.commit()

    collection = Path(FEVER_ROOT, "collections/wikipedia.tsv")
    index = Path(FEVER_ROOT, "indexes/wikipedia/indexes/"
                 "fever_factool_wikipedia_colbert")
    rows = sum(1 for _ in collection.open(encoding="utf-8"))
    summary = {
        "collection_rows": rows,
        "index_present": index.is_dir(),
        "fever_root": FEVER_ROOT,
    }
    print(json.dumps(summary, indent=2), flush=True)
    return summary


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
    """Start ColBERT and the cascade, then drive runpod.py unchanged.

    Engines take GPUs 0 and 1 through CUDA_VISIBLE_DEVICES, exactly as on the
    pod. The cascade and ColBERT share GPU 2.
    """
    env = _fever_env()
    env["FEVER_CASCADE_MODEL"] = cascade_model
    Path(RESULTS_REMOTE).mkdir(parents=True, exist_ok=True)

    colbert_env = dict(env, CUDA_VISIBLE_DEVICES=COLBERT_GPU)
    cascade_env = dict(
        env,
        CUDA_VISIBLE_DEVICES=CASCADE_GPU,
        PORT=str(CASCADE_PORT),
        GPU_MEMORY_UTILIZATION=cascade_memory,
    )
    processes = []
    try:
        colbert = subprocess.Popen(
            ["bash", "tools/serve_fever_icp.sh"],
            cwd=REPO_REMOTE,
            env=colbert_env,
            stdout=sys.stdout,
            stderr=subprocess.STDOUT,
        )
        processes.append(("colbert", colbert))
        _wait_for(
            "colbert",
            f"http://127.0.0.1:{ICP_PORT}/health",
            lambda p: p.get("backend") == "colbert",
            timeout_s=startup_timeout,
            processes=processes,
        )

        cascade = subprocess.Popen(
            ["bash", "tools/serve_gpu.sh", "--model", cascade_model],
            cwd=REPO_REMOTE,
            env=cascade_env,
            stdout=sys.stdout,
            stderr=subprocess.STDOUT,
        )
        processes.append(("cascade", cascade))
        _wait_for(
            "cascade",
            f"http://127.0.0.1:{CASCADE_PORT}/v1/models",
            lambda p: cascade_model in {item["id"] for item in p.get("data", [])},
            timeout_s=startup_timeout,
            processes=processes,
        )

        command = [
            PYTHON,
            "runpod.py",
            "--benchmarks", "fever",
            "--scenarios", *scenarios,
            "--repeats", str(repeats),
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
        for name, process in processes:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    process.kill()
        volume.commit()

    summary = {"results_dir": RESULTS_REMOTE, "runs": [], "config": None}
    newest = max(Path(RESULTS_REMOTE).glob("runpod-*"), key=os.path.getmtime)
    config = json.loads((newest / "config.json").read_text())
    summary["config"] = {
        "run": newest.name,
        "model": config.get("model"),
        "sample": config.get("sample"),
        "scenarios": config.get("scenarios"),
        "gpu_inventory": config.get("gpu_inventory"),
        "estimate": json.loads((newest / "estimate.json").read_text()),
    }
    for log in sorted(newest.glob("*/*/client.log")):
        tail = log.read_text(errors="replace").strip().splitlines()[-25:]
        summary["runs"].append(
            {"log": str(log.relative_to(RESULTS_REMOTE)), "tail": tail}
        )
    print(json.dumps(summary, indent=2), flush=True)
    return summary


@app.local_entrypoint()
def main(
    action: str = "probe",
    sample: bool = True,
    repeats: int = 1,
    scenarios: str = "single_gpu,cluster_1w",
    cascade_model: str = DEFAULT_CASCADE,
    cascade_memory: str = DEFAULT_CASCADE_MEMORY,
    total_timeout: float = 0,
    startup_timeout: int = 1800,
    engine_memory: float = 0,
):
    """Dispatch an action from the command line.

    action: probe | build | sample | full
    scenarios: comma-separated, converted to runpod.py's space-separated form
    """
    known = ("single_gpu", "cluster_1w")
    selected = tuple(part.strip() for part in scenarios.split(",") if part.strip())
    if not selected or any(part not in known for part in selected):
        raise SystemExit(f"scenarios must be a subset of {known}, got {scenarios!r}")

    if action == "probe":
        result = probe.remote()
    elif action == "build":
        result = build_index.remote()
    elif action in ("sample", "full"):
        result = benchmark.with_options(secrets=_hf_secret()).remote(
            sample=(action == "sample"),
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

    print(json.dumps(result, indent=2), flush=True)
