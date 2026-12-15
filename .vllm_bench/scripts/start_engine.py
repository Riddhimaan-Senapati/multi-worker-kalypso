"""Configure Kalypso engines; the CLI utility handles the runtime setup.

vllm_bench pins each engine to one GPU: the leader takes the last, other
replicas rotate from GPU 0. A service's ``gpu_devices`` overrides that with one
CUDA_VISIBLE_DEVICES value per replica, e.g. ["0,1", "2,3"]; an engine on more
than one GPU runs tensor-parallel across them. ``tensor_parallel_size``, if
given, must match the number of GPUs listed.

vllm_bench's startup.json records the GPU it pinned, not the override, so each
engine also writes layout.json beside it with the GPUs and TP it really used,
plus each GPU's model and memory as nvidia-smi reports them, so runs that mix
GPU types (tools/modal_mixed_gpu.py) or get a larger card than requested show
it.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

from vllm_bench import bench_util, enviroment


def replica_devices(service, args):
    """Return this replica's CUDA_VISIBLE_DEVICES from gpu_devices, or None."""
    devices = args.get("gpu_devices")
    tp = args.get("tensor_parallel_size")
    if devices is None:
        if tp not in (None, 1):
            raise ValueError(
                f"{service.name}: tensor_parallel_size={tp} needs gpu_devices, "
                "because vllm_bench pins each engine to a single GPU"
            )
        return None
    if isinstance(devices, (str, int)):
        devices = [devices]
    if not isinstance(devices, list) or len(devices) < service.replica:
        raise ValueError(
            f"{service.name}: gpu_devices needs an entry for replica "
            f"{service.replica}, got {devices!r}"
        )
    entry = str(devices[service.replica - 1]).replace(" ", "")
    gpus = entry.split(",")
    if not all(gpu.isdigit() for gpu in gpus) or len(set(gpus)) != len(gpus):
        raise ValueError(f"{service.name}: invalid gpu_devices entry {entry!r}")
    if tp is not None and tp != len(gpus):
        raise ValueError(
            f"{service.name}: tensor_parallel_size={tp} but gpu_devices "
            f"lists {len(gpus)} GPUs ({entry})"
        )
    return entry


def satellite_gpu(service, args):
    """Check a ``modal_gpu`` replica runs in its own sandbox; return its GPU.

    tools/modal_mixed_gpu.py starts such a replica in a sandbox of that GPU
    type and sets KALYPSO_SATELLITE_GPU. Plain vllm_bench ignores modal_gpu
    and would start it beside the leader, on the leader's GPU.
    """
    gpu = args.get("modal_gpu")
    if isinstance(gpu, list):
        gpu = gpu[service.replica - 1] if len(gpu) >= service.replica else None
    if gpu is None:
        return None
    running = os.environ.get("KALYPSO_SATELLITE_GPU")
    if running != str(gpu).strip():
        raise RuntimeError(
            f"{service.name}: modal_gpu={gpu!r} needs its own sandbox; run this "
            "config through tools/modal_mixed_gpu.py, not vllm_bench"
        )
    return running


def gpu_models(devices):
    """Return index, name and memory of the GPUs in ``devices`` (all if None)."""
    try:
        output = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=index,name,memory.total",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    wanted = None if devices is None else set(devices.split(","))
    models = []
    for line in output.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) == 3 and (wanted is None or fields[0] in wanted):
            models.append(
                {"index": int(fields[0]), "name": fields[1], "memory": fields[2]}
            )
    return models


def write_layout(service, options, devices, gpu_available, sandbox_gpu=None):
    """Record the engine's GPUs, TP and memory share in layout.json."""
    if devices is None and gpu_available:
        # The pin bench_util.start_engine applies when gpu_devices is unset.
        count = bench_util.get_gpu_count()
        devices = str(
            count - 1 if service.role == "leader" else (service.replica - 1) % count
        )
    record = {
        "service": service.name,
        "role": service.role,
        "model": options["model"],
        "cuda_visible_devices": devices,
        "tensor_parallel_size": options.get("tensor_parallel_size") or 1,
        "gpu_memory_utilization": options.get("gpu_memory_utilization"),
        "kv_cache_memory_bytes": options.get("kv_cache_memory_bytes"),
        "gpus": gpu_models(devices) if gpu_available else None,
        # The GPU of this engine's own sandbox (modal_gpu), if it has one.
        "satellite_gpu": sandbox_gpu,
    }
    path = bench_util.get_output_dir() / "layout.json"
    path.write_text(json.dumps(record, indent=2))


def start_engine():
    gpu_available = bench_util.is_gpu_available()
    virtual_env = Path("/opt/venv" if gpu_available else "/opt/venv-cpu")
    python = virtual_env / "bin" / "python"
    # Providers replace the image entrypoint. Select its runtime before the
    # utility locates wheel libraries and passes sys.executable to the launcher.
    if python.is_file():
        os.environ.update(
            VIRTUAL_ENV=str(virtual_env),
            VLLM_TARGET_DEVICE="cuda" if gpu_available else "cpu",
            PATH=f"{virtual_env / 'bin'}:{os.environ['PATH']}",
        )
        if sys.executable != str(python):
            os.execve(str(python), [str(python), *sys.argv], os.environ)

    service = enviroment.get_service()
    args = service.args
    options = {
        "model": args["model"],
        "dtype": args.get("dtype"),
        "max_model_len": args.get("max_model_len"),
        "max_num_seqs": args.get("max_num_seqs"),
        "max_num_batched_tokens": args.get("max_num_batched_tokens"),
        "gpu_memory_utilization": args.get("gpu_memory_utilization"),
        "tensor_parallel_size": args.get("tensor_parallel_size"),
        "kv_cache_memory_bytes": args.get("kv_cache_memory_bytes"),
        "attention_backend": args.get("attention_backend"),
        "enforce_eager": args.get("enforce_eager", True),
        "enable_prefix_caching": args.get("enable_prefix_caching", True),
        "disable_uvicorn_access_log": args.get("disable_uvicorn_access_log", True),
        "host": "0.0.0.0",
        "port": service.port,
    }
    launcher = "serve_gpu.sh" if gpu_available else "serve_cpu.sh"
    command = ["bash", str(enviroment.project_dir / "tools" / launcher)]
    sandbox_gpu = satellite_gpu(service, args)
    devices = replica_devices(service, args)
    if devices is not None:
        options["tensor_parallel_size"] = len(devices.split(","))
        command = ["env", f"CUDA_VISIBLE_DEVICES={devices}", *command]
    write_layout(service, options, devices, gpu_available, sandbox_gpu)
    workers = [worker.url for worker in enviroment.workers]
    if service.role == "leader" and workers:
        command.extend(["--workers", *workers])
        options["kalypso_coordinator"] = enviroment.get_arg(
            "coordinator", scope="scenario"
        )
    bench_util.start_engine(command, options)


if __name__ == "__main__":
    start_engine()
