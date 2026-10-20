#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run with .venv/bin/python tools/run_and_report_benchmarks.py [--model-fast].

Automatically use up to two visible CUDA GPUs, sharing one if necessary,
or use the CPU when no CUDA GPUs are available.
"""

import json
import os
import signal
import statistics
import subprocess
import sys
import time
from contextlib import contextmanager, suppress
from datetime import datetime
from pathlib import Path
from threading import Lock, Thread

import requests
from matplotlib.figure import Figure

# Edit these constants to configure the experiment.
COORDINATORS = ["round_robin", "affinity_hash", "cost_aware", "single_worker"]
RUNS = 5
FULL_DATASET = True  # True uses the full BioDEX dataset; False uses the sample.
REPO_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_ROOT = REPO_ROOT / "results"
PYTHON = "python"
HOST = "127.0.0.1"
ICP_PORT = 8000
WORKER_PORT = 8001
LEADER_PORT = 8002

DEFAULT_MODEL = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "max_num_seqs": 128,
    "max_num_batched_tokens": 16384,
    "max_model_len": 32768,
    "gpu_memory_utilization": 0.95,
}
FAST_MODEL = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "max_num_seqs": 128,
    "max_num_batched_tokens": 8192,
    "max_model_len": 32768,
    "gpu_memory_utilization": 0.9,
}
CPU_MODEL = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "max_num_seqs": 2,
    "max_num_batched_tokens": 512,
    "max_model_len": 8192,
}
LOG_COLORS = {
    "icp": "\033[36m",  # Cyan.
    "worker": "\033[33m",  # Yellow.
    "leader": "\033[35m",  # Magenta.
    "benchmark": "\033[32m",  # Green.
}
RESET_COLOR = "\033[0m"
LOG_LOCK = Lock()


def environment(**values):
    return {
        **os.environ,
        "PYTHONUNBUFFERED": "1",
        "NO_COLOR": "1",  # Apply our own colors in the terminal, not in log files.
        "VLLM_LOGGING_COLOR": "0",
        "NO_PROXY": f"localhost,{HOST}",
        "no_proxy": f"localhost,{HOST}",
        **values,
    }


def stream_logs(stream, log_path):
    label = log_path.stem
    color = LOG_COLORS.get(label, LOG_COLORS["benchmark"])
    if label != "icp":
        label = f"{log_path.parent.name}/{label}"
    with stream, log_path.open("w", encoding="utf-8") as log:
        for line in stream:
            log.write(line)
            log.flush()
            with LOG_LOCK:
                print(f"{color}[{label}] {line.rstrip()}{RESET_COLOR}", flush=True)


@contextmanager
def logged_process(command, log_path, **env):
    """Stream stdout and stderr to both the terminal and a file."""
    process = subprocess.Popen(
        command,
        cwd=REPO_ROOT,
        env=environment(**env),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        start_new_session=True,
    )
    log_thread = Thread(target=stream_logs, args=(process.stdout, log_path))
    log_thread.start()
    try:
        yield process
    finally:
        # Stop the entire group, including vLLM's engine subprocesses.
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGTERM)
        with suppress(subprocess.TimeoutExpired):
            process.wait(timeout=10)
        with suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        log_thread.join()


@contextmanager
def server(command, port, log_path, **env):
    """Wait for model loading before starting the next server or benchmark."""
    with logged_process(command, log_path, **env) as process:
        while process.poll() is None:
            try:
                response = requests.get(f"http://{HOST}:{port}/health", timeout=1)
                if response.status_code == 200:
                    break
            except requests.RequestException:
                pass
            time.sleep(1)
        else:
            raise RuntimeError(f"Server exited; see {log_path}")
        yield


def run_benchmark(folder, run_id, model):
    response_path = folder / f"run_{run_id}.json"
    started = time.perf_counter()
    with logged_process(
        [
            str(PYTHON),
            "vllm/kalypso/benchmark/client_biodex_map_icp.py",
            "--model-name",
            model["model"],
            "--endpoint",
            f"http://{HOST}:{LEADER_PORT}/v1/semantic/query",
        ],
        folder / f"run_{run_id}.log",
        CUDA_VISIBLE_DEVICES="",
        FINAL_BENCHMARK=str(int(FULL_DATASET)),
        BIODEX_ICP_ADDRESS=HOST,
        BIODEX_ICP_PORT=str(ICP_PORT),
        BIODEX_RESULT_PATH=str(response_path),
    ) as process:
        returncode = process.wait()
        runtime = time.perf_counter() - started
        if returncode:
            raise subprocess.CalledProcessError(returncode, process.args)
    response = json.loads(response_path.read_text())
    # Compare row contents, ignoring row order and response IDs/timing.
    rows = sorted(json.dumps(row, sort_keys=True) for row in response["results"])
    return runtime, rows


def save_results(folder, runtimes, outputs):
    results = []
    for index, runtime in enumerate(runtimes):
        results.append(
            {
                "run_id": index + 1,
                "runtime_sec": runtime,
                "similar_to": [
                    other + 1
                    for other, rows in enumerate(outputs)
                    if rows == outputs[index]
                ],
            }
        )
    (folder / "result.json").write_text(json.dumps(results, indent=2))


def report(output, runtimes, model):
    summary = {
        name: {
            "median_sec": statistics.median(times),
            "avg_sec": statistics.mean(times),
        }
        for name, times in runtimes.items()
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2))
    fig = Figure(figsize=(10, 5), layout="constrained")
    ax = fig.subplots()
    positions = list(range(len(summary)))
    for offset, key, label, color in [
        (-0.2, "median_sec", "Median", "#2563eb"),
        (0.2, "avg_sec", "Average", "#ea580c"),
    ]:
        bars = ax.bar(
            [x + offset for x in positions],
            [values[key] for values in summary.values()],
            width=0.4,
            label=label,
            color=color,
        )
        ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.set_xticks(positions, list(summary))
    ax.set_ylabel("Benchmark runtime (seconds)")
    ax.set_title(f"BioDEX coordinator runtimes\n{model['model']}")
    ax.margins(y=0.18)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, alpha=0.2)
    ax.legend()
    fig.savefig(output / "runtime_comparison.png", dpi=160)
    fig.savefig(output / "runtime_comparison.svg")


def select_runtime():
    import torch

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not count:
        return CPU_MODEL.copy(), "", ""

    # Child processes need the original device IDs, not PyTorch's remapped IDs.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [device.strip() for device in visible.split(",")][:count]
        if visible is not None
        else [str(index) for index in range(count)]
    )
    model = (FAST_MODEL if "--model-fast" in sys.argv else DEFAULT_MODEL).copy()
    if count == 1:
        model = {**model, "gpu_memory_utilization": 0.5}
    return model, devices[min(count, 2) - 1], devices[0]


def main():
    model, worker_gpu, leader_gpu = select_runtime()
    cpu = not leader_gpu
    output = (
        OUTPUT_ROOT / datetime.now().strftime("result-%Y_%m_%d_%H_%M_%S")
    ).resolve()
    output.mkdir()
    print(f"Results: {output}\nModel: {model['model']}", flush=True)
    device_info = (
        "CPU"
        if cpu
        else f"CUDA: worker={worker_gpu}, leader={leader_gpu} "
        f"(memory utilization per server: {model['gpu_memory_utilization']})"
    )
    print(f"Devices: {device_info}", flush=True)

    serve_script = "tools/serve_cpu.sh" if cpu else "tools/serve_gpu.sh"
    serve_command = ["bash", serve_script, "--host", HOST]
    for key, value in model.items():
        if key != "model":
            serve_command.extend(["--" + key.replace("_", "-"), str(value)])

    runtimes = {}
    icp_command = [
        str(PYTHON),
        "vllm/kalypso/icp/vector_service.py",
        "--host",
        HOST,
        "--port",
        str(ICP_PORT),
        "--backend",
        "faiss",
    ]
    with server(icp_command, ICP_PORT, output / "icp.log", CUDA_VISIBLE_DEVICES=""):
        for name in COORDINATORS:
            folder = output / name
            folder.mkdir()
            runtimes[name] = []
            outputs = []
            leader_command = serve_command.copy()
            # Without --workers, the leader uses its local engine only.
            if name != "single_worker":
                leader_command.extend(
                    [
                        "--workers",
                        f"http://{HOST}:{WORKER_PORT}",
                        "--kalypso-coordinator",
                        name,
                    ]
                )

            print(f"[{name}] Starting worker and leader...", flush=True)
            with (
                server(
                    serve_command,
                    WORKER_PORT,
                    folder / "worker.log",
                    MODEL=model["model"],
                    CUDA_VISIBLE_DEVICES=worker_gpu,
                    PORT=str(WORKER_PORT),
                ),
                server(
                    leader_command,
                    LEADER_PORT,
                    folder / "leader.log",
                    MODEL=model["model"],
                    CUDA_VISIBLE_DEVICES=leader_gpu,
                    PORT=str(LEADER_PORT),
                ),
            ):
                for run_id in range(1, RUNS + 1):
                    print(f"[{name}] BioDEX run {run_id}/{RUNS}...", flush=True)
                    runtime, rows = run_benchmark(folder, run_id, model)
                    runtimes[name].append(runtime)
                    outputs.append(rows)
                    save_results(folder, runtimes[name], outputs)
                    print(f"[{name}] Run {run_id}: {runtime:.3f}s", flush=True)

    report(output, runtimes, model)
    print(f"Done. Report: {output / 'runtime_comparison.png'}")
    return output


if __name__ == "__main__":
    main()
