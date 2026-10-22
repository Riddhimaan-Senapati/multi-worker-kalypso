"""Run benchmark trials with fresh services and collect their reports."""

import json
import os

from bench_v2.datasets import local_dataset_environment
from bench_v2.executor import execute
from bench_v2.executor.processes import engine_cache_environment
from bench_v2.reports import Reports
from bench_v2.reports.aggregate import aggregate_trials
from bench_v2.reports.layout import data_path
from bench_v2.settings import (
    HOST,
    ICP_PORT,
    LEADER_PORT,
    PYTHON,
    REPO_ROOT,
    WORKER_PORT,
)

from .arguments import parse_execution_args
from .constants import BENCHMARKS
from .file_utils import prepare_output_directory
from .runtime import build_serve_command, configure_engine_cache, select_runtime


def execute_benchmarks(argv=None, *, args=None):
    args = args if args is not None else parse_execution_args(argv)
    if args.aggregate:
        return aggregate_trials(args.aggregate)
    model, worker_gpu, leader_gpu = select_runtime(
        args.model,
        args.model_args,
        single_worker=args.coordinators == ["single_worker"],
    )
    cpu = not leader_gpu
    output = prepare_output_directory()
    print(
        f"Results: {output}\nBenchmark: {args.benchmark}\nModel: {model['model']}",
        flush=True,
    )
    device_info = (
        "CPU"
        if cpu
        else f"CUDA: worker={worker_gpu}, leader={leader_gpu} "
        f"(memory utilization per server: {model['gpu_memory_utilization']})"
    )
    print(f"Devices: {device_info}", flush=True)
    print(
        f"Limits: context={model['max_model_len']}, "
        f"sequences={model['max_num_seqs']}, "
        f"prefill batch={model['max_num_batched_tokens']}",
        flush=True,
    )

    configure_engine_cache(cpu)
    serve_command = build_serve_command(model, cpu)

    dataset_env = (
        {}
        if os.environ.get("KALYPSO_TRIAL")
        else local_dataset_environment(
            REPO_ROOT, output, args.benchmark, args.dataset_percentage
        )
    )
    reports = Reports(output, model, args.benchmark)
    icp_enabled = args.icp_enabled
    benchmark_label = BENCHMARKS[args.benchmark]["label"]
    print(
        "ICP: enabled"
        if icp_enabled
        else f"ICP: skipped ({benchmark_label} does not require it)",
        flush=True,
    )
    data_path(output, "config.json").write_text(
        json.dumps(
            {
                "model": model,
                "benchmark": args.benchmark,
                "benchmark_file": str(args.benchmark_file),
                "icp_enabled": icp_enabled,
                "dataset_percentage": args.dataset_percentage,
                "enforce_eager": True,
                "cudagraph_capture_sizes": [],
                "runs": args.runs,
                "coordinators": args.coordinators,
                "cache_policy": (
                    "Leader and workers restart before every run; "
                    "each run starts with an empty prefix cache."
                ),
            },
            indent=2,
        )
    )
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
    try:
        for name in args.coordinators:
            folder = data_path(output, f"coordinators/{name}/result.json").parent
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

            for run_id in range(args.run_start, args.run_start + args.runs):
                server_folder = folder / f"run_{run_id}_servers"
                server_folder.mkdir()
                specifications = [
                    (
                        leader_command,
                        LEADER_PORT,
                        server_folder / "leader.log",
                        dict(
                            MODEL=model["model"],
                            CUDA_VISIBLE_DEVICES=leader_gpu,
                            PORT=str(LEADER_PORT),
                            **engine_cache_environment("leader"),
                        ),
                    ),
                ]
                if name != "single_worker":
                    specifications.append(
                        (
                            serve_command,
                            WORKER_PORT,
                            server_folder / "worker.log",
                            dict(
                                MODEL=model["model"],
                                CUDA_VISIBLE_DEVICES=worker_gpu,
                                PORT=str(WORKER_PORT),
                                **engine_cache_environment("worker"),
                            ),
                        )
                    )
                if icp_enabled:
                    specifications.append(
                        (
                            icp_command,
                            ICP_PORT,
                            server_folder / "icp.log",
                            dict(CUDA_VISIBLE_DEVICES=""),
                        )
                    )
                services = ", ".join(spec[2].stem for spec in specifications)
                print(
                    f"[{name}] Run {run_id}: starting fresh {services} in parallel...",
                    flush=True,
                )
                command = [
                    str(PYTHON),
                    str(args.benchmark_file),
                    "--model-name",
                    model["model"],
                    "--endpoint",
                    f"http://{HOST}:{LEADER_PORT}/v1/semantic/query",
                ]
                ports = [LEADER_PORT] + (
                    [WORKER_PORT] if name != "single_worker" else []
                )
                execute(
                    specifications,
                    command,
                    folder / f"run_{run_id}.log",
                    {
                        "CUDA_VISIBLE_DEVICES": "",
                        "FINAL_BENCHMARK": "1",
                        **dataset_env,
                        "BIODEX_ICP_ADDRESS": HOST,
                        "BIODEX_ICP_PORT": str(ICP_PORT),
                        "KALYPSO_RESULT_PATH": str(folder / f"run_{run_id}.json"),
                    },
                    reports.trial(name, run_id, folder, server_folder, ports),
                )

    finally:
        if not os.environ.get("KALYPSO_TRIAL"):
            reports.generate()

    print(f"Done. Results: {output}")
    return output
