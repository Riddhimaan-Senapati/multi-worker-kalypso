"""Device selection, server commands, and the services required by a trial."""

import json
import os
import sys

ICP_PORT, WORKER_PORT, LEADER_PORT = 8000, 8001, 8002


def runtime():
    import torch

    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = visible.split(",") if visible else [str(i) for i in range(count)]
    return devices[:count]


def serve_command(config, port, devices, single_worker):
    options = dict(config.model_args)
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
        config.model,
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


def specifications(config, inputs, devices):
    single = inputs.coordinator == "single_worker"
    leader, options = serve_command(config, LEADER_PORT, devices, single)
    environment = {} if devices else cpu_environment()
    leader_env = {"CUDA_VISIBLE_DEVICES": devices[0]} if devices else environment
    result = [("leader", LEADER_PORT, leader, leader_env)]
    ports = {"leader": LEADER_PORT}
    if not single:
        leader.extend(
            [
                "--workers",
                f"http://127.0.0.1:{WORKER_PORT}",
                "--kalypso-coordinator",
                inputs.coordinator,
            ]
        )
        worker, _ = serve_command(config, WORKER_PORT, devices, single)
        worker_env = (
            {"CUDA_VISIBLE_DEVICES": devices[min(1, len(devices) - 1)]}
            if devices
            else environment
        )
        result.append(("worker", WORKER_PORT, worker, worker_env))
        ports["worker"] = WORKER_PORT
    if inputs.start_icp:
        result.append(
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
    return result, ports, options
