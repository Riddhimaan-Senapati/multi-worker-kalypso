"""Configure Kalypso engines; the CLI utility handles the runtime setup."""

import os
import sys
from pathlib import Path

from vllm_bench import bench_util, enviroment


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
    workers = [worker.url for worker in enviroment.workers]
    if service.role == "leader" and workers:
        command.extend(["--workers", *workers])
        options["kalypso_coordinator"] = enviroment.get_arg(
            "coordinator", scope="scenario"
        )
    bench_util.start_engine(command, options)


if __name__ == "__main__":
    start_engine()
