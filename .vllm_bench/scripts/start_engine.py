"""Configure Kalypso engines; the CLI utility handles the runtime setup."""

from vllm_bench import bench_util, enviroment


def start_engine():
    service = enviroment.get_service()
    options = service.args
    options.update(host="0.0.0.0", port=service.port)
    options.setdefault("enforce_eager", True)
    options.setdefault("enable_prefix_caching", True)
    options.setdefault("disable_uvicorn_access_log", True)
    launcher = "serve_gpu.sh" if bench_util.is_gpu_available() else "serve_cpu.sh"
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
