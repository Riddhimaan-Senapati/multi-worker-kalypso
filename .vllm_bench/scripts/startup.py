"""Kalypso-specific source overlay and server options; the CLI owns containers."""

import importlib.util
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import urlsplit

from vllm_bench import bench_util


def source_environment():
    """Use current Python sources with the image's installed native libraries."""
    project = bench_util.get_project_dir()
    native = Path(importlib.util.find_spec("vllm").origin).parent
    overlay = Path(tempfile.mkdtemp(prefix="kalypso-source-"))
    shutil.copytree(
        project / "vllm",
        overlay / "vllm",
        copy_function=os.symlink,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "*.so"),
    )
    # Wheels also supply generated Python packages such as FlashAttention.
    # Keep fork files first, then fill missing files from the installed wheel.
    for file in native.rglob("*"):
        if not file.is_file() or "__pycache__" in file.parts or file.suffix == ".pyc":
            continue
        target = overlay / "vllm" / file.relative_to(native)
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            target.symlink_to(file.resolve())
    return {
        **os.environ,
        "PYTHONPATH": str(overlay),
        # `python -m` must not prepend the mounted working directory: its native
        # libraries may have been compiled for the host rather than the container.
        "PYTHONSAFEPATH": "1",
    }


def start_engine():
    service = bench_util.get_service()
    options = bench_util.get_service_args()
    model = options.pop("model")
    options.update(
        host="0.0.0.0",
        port=urlsplit(service["url"]).port,
    )
    options.setdefault("enforce_eager", True)
    options.setdefault("enable_prefix_caching", True)
    options.setdefault("disable_uvicorn_access_log", True)
    environment = source_environment()
    environment.update(MODEL=model, VLLM_PYTHON=sys.executable)
    launcher = "serve_cpu.sh"
    if bench_util.is_gpu_available():
        launcher = "serve_gpu.sh"
        count = bench_util.get_gpu_count()
        index = (
            count - 1
            if service["role"] == "leader"
            else (service["replica"] - 1) % count
        )
        environment["CUDA_VISIBLE_DEVICES"] = str(index)
        # nvidia-smi sees allocated hardware even when the image runs CPU vLLM.
        subprocess.run(
            [
                sys.executable,
                "-c",
                "import importlib.metadata as metadata; import torch; "
                "from vllm.platforms import current_platform; "
                "print('torch:', torch.__version__, 'CUDA:', torch.version.cuda, "
                "'vllm:', metadata.version('vllm'), "
                "'platform:', current_platform.device_type, flush=True); "
                "assert torch.cuda.is_available() and current_platform.is_cuda(), "
                "'An NVIDIA GPU is allocated, but PyTorch/vLLM cannot use CUDA. "
                "Use a CUDA-enabled image and check its NVIDIA driver support.'",
            ],
            cwd=bench_util.get_project_dir(),
            env=environment,
            check=True,
        )
    command = ["bash", str(bench_util.get_project_dir() / "tools" / launcher)]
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
    workers = bench_util.get_worker_urls()
    if service["role"] == "leader" and workers:
        command.extend(["--workers", *workers])
        command.extend(
            ["--kalypso-coordinator", bench_util.get_scenario_arg("coordinator")]
        )
    bench_util.get_output_dir().joinpath("startup.json").write_text(
        json.dumps(
            {
                "command": command,
                "model": model,
                "gpu_count": bench_util.get_gpu_count(),
            },
            indent=2,
        )
    )
    os.execvpe("bash", command, environment)
