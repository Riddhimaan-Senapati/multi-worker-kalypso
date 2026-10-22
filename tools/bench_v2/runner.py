"""Execute local trials from the extracted project snapshot."""

import json
import os
import signal
import sys
import time
from pathlib import Path

from .configuration import CLIENTS, ROOT, load_config
from .measurements import deltas, monitor
from .processes import logged_process, services, wait_benchmark
from .reports import generate

ICP_PORT, WORKER_PORT, LEADER_PORT = 8000, 8001, 8002


def runtime():
    import torch

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(count)]
    return devices[:count]


def serve_command(config, port, devices, single_worker):
    options = dict(config["model_args"])
    options.update(
        host="127.0.0.1", port=port, enforce_eager=True, enable_prefix_caching=True
    )
    if not devices:
        options["swap_space"] = 0
    elif len(devices) == 1 and not single_worker:
        options["gpu_memory_utilization"] = min(
            options.get("gpu_memory_utilization", 0.45), 0.45
        )
    command = [
        sys.executable,
        "-m",
        "vllm.entrypoints.cli.main",
        "serve",
        config["model"],
    ]
    for name, value in options.items():
        if value is None:
            continue
        flag = "--" + name.replace("_", "-")
        if isinstance(value, bool):
            command.append(flag if value else "--no-" + name.replace("_", "-"))
        else:
            command.extend(
                [
                    flag,
                    json.dumps(value)
                    if isinstance(value, (dict, list))
                    else str(value),
                ]
            )
    return command, options


def cpu_environment():
    return {
        "CUDA_VISIBLE_DEVICES": "",
        "VLLM_TARGET_DEVICE": "cpu",
        "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
        "VLLM_CPU_OMP_THREADS_BIND": "nobind",
        "VLLM_CPU_KVCACHE_SPACE": os.environ.get("VLLM_CPU_KVCACHE_SPACE", "1"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "4"),
    }


def trial(config, output, coordinator, repeat, devices):
    folder = output / coordinator / f"run_{repeat}"
    folder.mkdir(parents=True)
    record = {
        "coordinator": coordinator,
        "repeat": repeat,
        "status": "failed",
        "engines": [],
    }
    single = coordinator == "single_worker"
    leader, options = serve_command(config, LEADER_PORT, devices, single)
    record["model_args"] = options
    environment = {} if devices else cpu_environment()
    leader_env = {"CUDA_VISIBLE_DEVICES": devices[0]} if devices else environment
    specifications = [("leader", LEADER_PORT, leader, leader_env)]
    ports = {"leader": LEADER_PORT}
    if not single:
        leader.extend(
            [
                "--workers",
                f"http://127.0.0.1:{WORKER_PORT}",
                "--kalypso-coordinator",
                coordinator,
            ]
        )
        worker, _ = serve_command(config, WORKER_PORT, devices, single)
        worker_env = (
            {"CUDA_VISIBLE_DEVICES": devices[min(1, len(devices) - 1)]}
            if devices
            else environment
        )
        specifications.append(("worker", WORKER_PORT, worker, worker_env))
        ports["worker"] = WORKER_PORT
    if config["benchmark"] == "biodex":
        specifications.append(
            (
                "icp",
                ICP_PORT,
                [
                    sys.executable,
                    "vllm/kalypso/icp/vector_service.py",
                    "--host",
                    "127.0.0.1",
                    "--port",
                    str(ICP_PORT),
                    "--backend",
                    "faiss",
                ],
                {"CUDA_VISIBLE_DEVICES": ""},
            )
        )
    service_names = ", ".join(s[0] for s in specifications)
    print(
        f"{coordinator}/{repeat}: starting {service_names} together",
        flush=True,
    )
    samples = []
    try:
        with services(
            specifications, ROOT, folder, config["startup_timeout"]
        ) as running:
            print(
                f"{coordinator}/{repeat}: healthy; running benchmark (logs: {folder})",
                flush=True,
            )
            with monitor(ports, folder, config["sample_interval"]) as samples:
                command = [
                    sys.executable,
                    f"vllm/kalypso/benchmark/{CLIENTS[config['benchmark']]}",
                    "--model-name",
                    config["model"],
                    "--endpoint",
                    f"http://127.0.0.1:{LEADER_PORT}/v1/semantic/query",
                ]
                benchmark_env = {
                    "CUDA_VISIBLE_DEVICES": "",
                    "FINAL_BENCHMARK": "1",
                    "KALYPSO_RESULT_PATH": str(folder / "response.json"),
                    "BIODEX_ICP_ADDRESS": "127.0.0.1",
                    "BIODEX_ICP_PORT": str(ICP_PORT),
                    "BIODEX_ARTICLE_DIR": str(ROOT / "data/full/biodex/articles_500"),
                    "BIODEX_REACTION_DIR": str(ROOT / "data/full/biodex/reactions"),
                    "MEDEC_CSV": str(
                        ROOT / "data/full/medec/MEDEC-TrainingSet-1000.csv"
                    ),
                }
                started = time.perf_counter()
                try:
                    with logged_process(
                        command, folder / "benchmark.log", ROOT, benchmark_env
                    ) as process:
                        wait_benchmark(process, running, config["benchmark_timeout"])
                finally:
                    record["runtime_sec"] = time.perf_counter() - started
                response = json.loads((folder / "response.json").read_text())
                record.update(
                    status="ok",
                    latency_sec=response.get("latency_sec"),
                    output_rows=len(response.get("results", [])),
                )
    except Exception as exc:
        record["error"] = str(exc)
        print(f"{coordinator}/{repeat}: {exc}", flush=True)
    except KeyboardInterrupt:
        record.update(status="cancelled", error="Interrupted")
        raise
    finally:
        if samples and record.get("runtime_sec"):
            record["engines"] = deltas(
                samples[0]["engines"], samples[-1]["engines"], record["runtime_sec"]
            )
        (folder / "result.json").write_text(json.dumps(record, indent=2))
    return record


def run():
    config = load_config()
    output = Path(os.environ["KALYPSO_RESULTS_DIR"])
    devices = runtime()
    print(f"Runtime: {'CUDA ' + ','.join(devices) if devices else 'CPU'}", flush=True)
    print(
        "ICP: enabled" if config["benchmark"] == "biodex" else "ICP: skipped (MedEC)",
        flush=True,
    )
    try:
        coordinators = (
            [os.environ["KALYPSO_COORDINATOR"]]
            if os.environ.get("KALYPSO_TRIAL")
            else config["coordinators"]
        )
        repeats = (
            [int(os.environ["KALYPSO_REPEAT"])]
            if os.environ.get("KALYPSO_TRIAL")
            else range(1, config["runs"] + 1)
        )
        for coordinator in coordinators:
            for repeat in repeats:
                trial(config, output, coordinator, repeat, devices)
    finally:
        paths = (
            [
                output
                / os.environ["KALYPSO_COORDINATOR"]
                / f"run_{os.environ['KALYPSO_REPEAT']}"
                / "result.json"
            ]
            if os.environ.get("KALYPSO_TRIAL")
            else sorted(output.glob("*/run_*/result.json"))
        )
        records = [json.loads(path.read_text()) for path in paths if path.exists()]
        if not os.environ.get("KALYPSO_TRIAL"):
            generate(output, records)
    return 0 if records and all(r["status"] == "ok" for r in records) else 1


def interrupted(signum, frame):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


if __name__ == "__main__":
    signal.signal(signal.SIGINT, interrupted)
    signal.signal(signal.SIGTERM, interrupted)
    try:
        raise SystemExit(run())
    except KeyboardInterrupt:
        raise SystemExit(130) from None
