"""Device selection, engine cache setup, and server command construction."""

import json
import os
from pathlib import Path

from bench_v2.settings import HOST

from .constants import DEFAULT_MODEL_ARGS


def select_runtime(model_name, model_args, single_worker=False):
    import torch

    model = {**DEFAULT_MODEL_ARGS, **model_args, "model": model_name}
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not count:
        return model, "", ""
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [device.strip() for device in visible.split(",")][:count]
        if visible is not None
        else [str(index) for index in range(count)]
    )
    if count == 1 and not single_worker:
        # Two engines share one GPU; each can use at most half its memory.
        model["gpu_memory_utilization"] = min(model["gpu_memory_utilization"], 0.5)
    return model, devices[min(count, 2) - 1], devices[0]


def configure_engine_cache(cpu):
    """Namespace GPU caches by device and software stack."""
    cache_root = os.environ.get("VLLM_CACHE_ROOT")
    if cache_root and not cpu:
        import torch

        stack = (
            f"{torch.cuda.get_device_name(0)}-{torch.__version__}-{torch.version.cuda}"
        )
        os.environ["VLLM_CACHE_ROOT"] = str(Path(cache_root) / stack.replace("/", "_"))


def build_serve_command(model, cpu):
    """Build the server command from model options and the selected device."""
    serve_script = "tools/serve_cpu.sh" if cpu else "tools/serve_gpu.sh"
    serve_command = ["bash", serve_script, "--host", HOST]
    for key, value in model.items():
        if key == "model" or value is None:
            continue
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            serve_command.append(flag if value else "--no-" + key.replace("_", "-"))
        else:
            value = json.dumps(value) if isinstance(value, (dict, list)) else str(value)
            serve_command.extend([flag, value])
    serve_command.append("--enforce-eager")
    return serve_command
