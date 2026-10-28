#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one FEVER action inside the uploaded checkout.

Modal uploads this repository to a container built from the dependency image.
container_startup.sh installs the checkout, then calls this script with the
action the launcher chose. The pod's scripts and runpod.py are called
unchanged, so the pod remains the reference implementation.

Actions:
  probe      check the image, CUDA, and the imports FEVER needs
  build      download the corpus and build the ColBERT index
  benchmark  start ColBERT and the cascade on GPU 2, then run runpod.py
"""

import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FEVER_ROOT = Path(os.environ.get("FEVER_ROOT", "/fever/fever_icp"))
RESULTS_ROOT = Path(os.environ.get("KALYPSO_RESULTS_DIR", "/fever/results"))
ICP_PORT = int(os.environ.get("FEVER_ICP_PORT", "8081"))
CASCADE_PORT = int(os.environ.get("FEVER_CASCADE_PORT", "8004"))
SERVICE_GPU = "2"
INDEX = FEVER_ROOT / "indexes/wikipedia/indexes/fever_factool_wikipedia_colbert"

FEVER_IMPORTS = ("faiss", "fastapi", "matplotlib", "numpy", "requests", "vllm")


def environment():
    """Variables runpod.py, the clients, and the services read."""
    return dict(
        os.environ,
        VLLM_PYTHON=sys.executable,
        FEVER_ROOT=str(FEVER_ROOT),
        FEVER_ICP_ADDRESS="127.0.0.1",
        FEVER_ICP_PORT=str(ICP_PORT),
        FEVER_CASCADE_API_BASE=f"http://127.0.0.1:{CASCADE_PORT}/v1",
    )


def stream(command, env):
    """Run a command from the checkout and mirror its output into the log."""
    print(f"$ {' '.join(command)}", flush=True)
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    with process.stdout:
        for line in process.stdout:
            print(line.rstrip(), flush=True)
    if process.wait() != 0:
        raise RuntimeError(f"failed ({process.returncode}): {' '.join(command)}")


def wait_for(label, url, ready, timeout_s, processes):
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


def probe():
    """The startup script already ran tools/setup_runpod.sh on a real GPU."""
    import torch

    nvcc = shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc"
    if not Path(nvcc).exists():
        raise SystemExit("nvcc not found: ColBERT cannot build decompress_residuals_cpp")
    version = subprocess.run([nvcc, "--version"], capture_output=True, text=True)
    print(f"nvcc: {version.stdout.strip().splitlines()[-1]}")

    print(f"Torch: {torch.__version__} | CUDA: {torch.version.cuda}")
    print(f"Visible GPUs: {torch.cuda.device_count()}")
    if torch.cuda.device_count() < 1:
        raise SystemExit("No visible GPU. Check the Modal GPU allocation.")
    for name in FEVER_IMPORTS:
        __import__(name)
    print("FEVER runtime imports: OK")

    fever_python = FEVER_ROOT / "venv/bin/python"
    if fever_python.exists():
        # Compile now rather than at the end of a long index build.
        subprocess.run(
            [
                str(fever_python),
                "-c",
                "from colbert.indexing.codecs.residual import ResidualCodec;"
                "ResidualCodec.try_load_torch_extensions(True);"
                "print('ColBERT CUDA extension: OK')",
            ],
            check=True,
        )
    state = "present" if INDEX.exists() else "missing"
    print(f"FEVER root: {FEVER_ROOT} (index {state})")


def build():
    """Build the index; a failed first build leaves no index directory behind."""
    existed = INDEX.exists()
    try:
        stream(["bash", "tools/build_fever_icp.sh"], environment())
    except BaseException:
        if not existed and INDEX.exists():
            # build_fever_icp.sh treats any index directory as complete.
            shutil.rmtree(INDEX)
        raise


def benchmark(args):
    """Start the two services on GPU 2, then drive runpod.py unchanged."""
    env = dict(environment(), FEVER_CASCADE_MODEL=args.cascade_model)
    service_env = dict(env, CUDA_VISIBLE_DEVICES=SERVICE_GPU)
    run_id = os.environ.get("KALYPSO_RUN_ID")
    output_root = RESULTS_ROOT / "modal" / run_id if run_id else RESULTS_ROOT
    output_root.mkdir(parents=True, exist_ok=True)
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
            ["bash", "tools/serve_gpu.sh", "--model", args.cascade_model],
            dict(
                service_env,
                PORT=str(CASCADE_PORT),
                GPU_MEMORY_UTILIZATION=args.cascade_memory,
                MAX_NUM_BATCHED_TOKENS="512",
            ),
            f"http://127.0.0.1:{CASCADE_PORT}/v1/models",
            lambda payload: args.cascade_model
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
                        cwd=REPO_ROOT,
                        env=process_env,
                        stdout=sys.stdout,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    ),
                )
            )
            wait_for(name, url, ready, args.startup_timeout, processes)

        command = [
            sys.executable,
            "runpod.py",
            "--benchmarks",
            "fever",
            "--scenarios",
            *args.scenarios,
            "--repeats",
            str(args.repeats),
            "--startup-timeout",
            str(args.startup_timeout),
            "--output-dir",
            str(output_root),
        ]
        if args.sample:
            command.append("--sample")
        if args.total_timeout:
            command += ["--total-timeout", str(args.total_timeout)]
        if args.engine_memory:
            command += ["--gpu-memory-utilization", str(args.engine_memory)]
        stream(command, env)
    finally:
        # Signal the group: vLLM and the ColBERT searcher leave CUDA children.
        for _, process in processes:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
    # runpod.py writes both runpod-<stamp>/ and runpod-<stamp>.tar.gz.
    runs = [path for path in output_root.glob("runpod-*") if path.is_dir()]
    if not runs:
        raise RuntimeError(f"runpod.py wrote no results under {output_root}")
    newest = max(runs, key=os.path.getmtime)
    print(f"KALYPSO_RESULTS_DIR={newest}", flush=True)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    actions.add_parser("probe", help="check CUDA and the FEVER runtime imports")
    actions.add_parser("build", help="download the corpus and build the index")
    run = actions.add_parser("benchmark", help="start services and run runpod.py")
    run.add_argument("--sample", action="store_true")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument(
        "--scenarios",
        nargs="+",
        default=["single_gpu", "cluster_1w"],
        choices=("single_gpu", "cluster_1w"),
    )
    run.add_argument("--cascade-model", default="Qwen/Qwen2.5-7B-Instruct")
    run.add_argument("--cascade-memory", default="0.45")
    run.add_argument("--startup-timeout", type=int, default=1800)
    run.add_argument("--total-timeout", type=float, default=0)
    run.add_argument("--engine-memory", type=float, default=0)
    args = parser.parse_args(argv)
    if args.action == "benchmark" and args.repeats < 1:
        parser.error("--repeats must be positive")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.action == "probe":
        probe()
    elif args.action == "build":
        build()
    else:
        benchmark(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
