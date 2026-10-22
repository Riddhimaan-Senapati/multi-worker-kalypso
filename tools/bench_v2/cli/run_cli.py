"""Provider-independent benchmark configuration and command-line entry point."""

import argparse
import importlib
import json
import os
import signal
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


from bench_v2.executor import execute
from bench_v2.executor.processes import engine_cache_environment
from bench_v2.reports import Reports
from bench_v2.reports.aggregate import aggregate_trials
from bench_v2.settings import (
    HOST,
    ICP_PORT,
    LEADER_PORT,
    OUTPUT_ROOT,
    PYTHON,
    REPO_ROOT,
    WORKER_PORT,
)

COORDINATORS = [
    "round_robin",
    "affinity_hash",
    "anti_affinity",
    "cost_aware",
    "single_worker",
]


RUNS = 5


BENCHMARKS = {
    "biodex": {"label": "BioDEX", "client": "client_biodex_map_icp.py", "icp": True},
    "medec": {
        "label": "MedEC",
        "client": "client_medec_filter_map_map.py",
        "icp": False,
    },
}


FULL_DATASET = True


DEFAULT_MODEL = {
    "model": "Qwen/Qwen2.5-7B-Instruct",
    "max_num_seqs": 128,
    "max_num_batched_tokens": 16384,
    "max_model_len": 32768,
    "gpu_memory_utilization": 0.95,
}


AWQ_MODEL = {
    **DEFAULT_MODEL,
    "model": "Qwen/Qwen2.5-7B-Instruct-AWQ",
    "quantization": "awq",
    # FlashInfer may JIT-compile T4 kernels; the runtime image has no nvcc.
    "attention_backend": "TRITON_ATTN",
}


FAST_MODEL = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "max_num_seqs": 128,
    "max_num_batched_tokens": 8192,
    "max_model_len": 32768,
    "gpu_memory_utilization": 0.9,
}


MINIMAL_KV_CACHE = {
    "max_num_seqs": 128,
    "max_num_batched_tokens": 8192,
    "max_model_len": 8192,
}


CPU_MODEL = {
    "model": "Qwen/Qwen2.5-0.5B-Instruct",
    "max_num_seqs": 2,
    "max_num_batched_tokens": 512,
    "max_model_len": 8192,
}


def select_runtime(
    model_fast=False, minimal_kv_cache=False, model_awq=False, single_worker=False
):
    import torch

    if model_fast and model_awq:
        raise ValueError("--model-fast and --model-awq are mutually exclusive")
    count = torch.cuda.device_count() if torch.cuda.is_available() else 0
    if not count:
        if model_awq:
            raise ValueError("--model-awq requires a supported CUDA GPU")
        return CPU_MODEL.copy(), "", ""

    # Child processes need the original device IDs, not PyTorch's remapped IDs.
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = (
        [device.strip() for device in visible.split(",")][:count]
        if visible is not None
        else [str(index) for index in range(count)]
    )
    preset = AWQ_MODEL if model_awq else FAST_MODEL if model_fast else DEFAULT_MODEL
    model = preset.copy()
    if minimal_kv_cache:
        model.update(MINIMAL_KV_CACHE)
    if count == 1 and not single_worker:
        # Two engines share this device only in multi-worker configurations.
        model = {**model, "gpu_memory_utilization": 0.5}
    return model, devices[min(count, 2) - 1], devices[0]


def prompt(label, default, convert=str):
    """Ask until a value is valid; Enter accepts the displayed default."""
    while True:
        try:
            answer = input(f"{label} [{default}]: ").strip()
            return convert(answer if answer else str(default))
        except ValueError as exc:
            print(f"Invalid value: {exc}")
        except EOFError:
            raise ValueError(
                "Interactive input ended. Use --non-interactive --config run.json "
                "for unattended runs."
            ) from None


def choice(*values):
    def convert(value):
        if value not in values:
            raise ValueError(f"choose from {', '.join(values)}")
        return value

    return convert


def ask_questions(args):
    args.benchmark = prompt("Benchmark", args.benchmark, choice("biodex", "medec"))
    model = "fast" if args.model_fast else "awq" if args.model_awq else "default"
    model = prompt("Model (default/fast/awq)", model, choice("default", "fast", "awq"))
    args.model_fast, args.model_awq = model == "fast", model == "awq"

    args.gpu = prompt(
        "GPU allocation per trial (blank uses provider default)", args.gpu
    )

    def runs(value):
        value = int(value)
        if value < 1:
            raise ValueError("must be a positive integer")
        return value

    args.runs = prompt("Repeats per coordinator", args.runs, runs)
    from_names = ", ".join(COORDINATORS)
    print(f"Available coordinators: {from_names}")

    def coordinators(value):
        names = (
            [name.strip() for name in value.split(",")]
            if value not in {"", "all"}
            else []
        )
        if len(names) != len(set(names)) or not set(names) <= set(COORDINATORS):
            raise ValueError("use unique coordinator names separated by commas")
        return ",".join(names)

    args.coordinators = prompt(
        "Coordinators (comma-separated names or all)",
        args.coordinators or "all",
        coordinators,
    )
    for name, label in (
        ("sample", "Use sample data"),
        ("minimal_kv_cache", "Use minimal KV cache"),
    ):
        answer = prompt(
            label + " (yes/no)",
            "yes" if getattr(args, name) else "no",
            choice("yes", "no", "y", "n"),
        )
        setattr(args, name, answer in {"yes", "y"})

    def hours(value):
        value = int(value)
        if value < 1:
            raise ValueError("must be positive")
        return value

    args.timeout_hours = prompt("Trial timeout in hours", args.timeout_hours, hours)


def add_benchmark_arguments(parser):
    models = parser.add_mutually_exclusive_group()
    for flag in ("--model-fast", "--model-awq"):
        models.add_argument(flag, action=argparse.BooleanOptionalAction, default=False)
    for flag in ("--minimal-kv-cache", "--sample"):
        parser.add_argument(flag, action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        default=True,
        help="Always enabled: skip compilation and CUDA graphs.",
    )
    parser.add_argument(
        "--gpu",
        default="",
        help="Provider GPU allocation; blank uses the provider default.",
    )
    parser.add_argument("--runs", type=int, default=5, help="Repeats per coordinator.")
    parser.add_argument(
        "--coordinators", default="", help="Comma-separated coordinator names."
    )
    parser.add_argument("--benchmark", choices=BENCHMARKS, default="biodex")
    parser.add_argument("--timeout-hours", type=int, default=24)


def benchmark_options(args, parser):
    if args.runs < 1:
        parser.error("--runs must be positive")
    if args.timeout_hours < 1:
        parser.error("--timeout-hours must be positive")
    names = (
        [name.strip() for name in args.coordinators.split(",")]
        if args.coordinators
        else list(COORDINATORS)
    )
    if not set(names) <= set(COORDINATORS) or len(names) != len(set(names)):
        parser.error(
            f"--coordinators must contain unique names from {list(COORDINATORS)}"
        )
    return {
        name: getattr(args, name)
        for name in (
            "gpu",
            "runs",
            "benchmark",
            "model_fast",
            "model_awq",
            "minimal_kv_cache",
            "sample",
        )
    } | {"coordinators": ",".join(names), "trial_timeout": args.timeout_hours * 3600}


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Configure and run benchmarks with the selected provider.",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Use JSON/CLI settings without asking questions.",
    )
    parser.add_argument(
        "--config",
        metavar="JSON_OR_FILE",
        help="JSON object or path to a JSON file; CLI flags override its values.",
    )
    parser.add_argument("--provider", choices=("modal", "local"), default="modal")
    parser.add_argument(
        "--download-only",
        metavar="RUN_ID",
        help="Download an existing provider run and exit without launching jobs.",
    )
    add_benchmark_arguments(parser)
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config:
        try:
            source = preliminary.config
            config = json.loads(
                source
                if source.lstrip().startswith(("{", "["))
                else Path(source).read_text()
            )
            if not isinstance(config, dict):
                raise ValueError("config must be a JSON object")
            actions = {
                action.dest: action
                for action in parser._actions
                if action.dest not in {"help", "config", "non_interactive"}
            }
            for key, value in config.items():
                if key not in actions:
                    raise ValueError(f"unknown config key: {key}")
                action = actions[key]
                expected = action.type or (
                    bool
                    if isinstance(
                        action,
                        (argparse.BooleanOptionalAction, argparse._StoreTrueAction),
                    )
                    else str
                )
                valid = type(value) is expected
                if not valid:
                    raise ValueError(f"{key} must be {expected.__name__}")
                if action.choices and value not in action.choices:
                    raise ValueError(f"{key} must be one of {action.choices}")
            parser.set_defaults(**config)
        except (OSError, ValueError) as exc:
            parser.error(f"invalid --config: {exc}")
    args = parser.parse_args(argv)
    if not args.non_interactive and not args.download_only:
        ask_questions(args)
    if args.model_fast and args.model_awq:
        parser.error("--model-fast and --model-awq are mutually exclusive")
    if not args.enforce_eager:
        parser.error("enforce_eager must be true")
    options = benchmark_options(args, parser)
    options.update(
        benchmark_file="vllm/kalypso/benchmark/" + BENCHMARKS[args.benchmark]["client"],
        icp_enabled=BENCHMARKS[args.benchmark]["icp"],
    )
    return args, options


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--execute-trial" in argv:
        argv.remove("--execute-trial")

        def interrupt_benchmark(signum, frame):
            raise KeyboardInterrupt("Benchmark cancelled")

        signal.signal(signal.SIGTERM, interrupt_benchmark)
        execute_benchmarks(argv)
        return 0
    args, options = parse_args(argv)
    if args.provider == "local":
        if args.download_only:
            raise ValueError("--download-only requires a remote provider")
        args.coordinators = options["coordinators"].split(",")
        args.run_start = 1
        args.aggregate = None
        args.benchmark_file = REPO_ROOT / options["benchmark_file"]
        args.icp_enabled = options["icp_enabled"]
        execute_benchmarks(args=args)
        return 0
    provider = importlib.import_module(f"tools.{args.provider}.provider")
    if args.download_only:
        return provider.download(args.download_only)
    return provider.run(options)


def parse_execution_args(argv=None):
    parser = argparse.ArgumentParser(
        description="Execute a configured benchmark trial inside the runtime."
    )
    models = parser.add_mutually_exclusive_group()
    models.add_argument("--model-fast", action="store_true")
    models.add_argument(
        "--model-awq",
        action="store_true",
        help="Use the official Qwen2.5-7B-Instruct-AWQ 4-bit model on CUDA GPUs.",
    )
    parser.add_argument(
        "--minimal-kv-cache",
        action="store_true",
        help=(
            "Use an 8192-token context, 128 concurrent sequences, and an 8192-token "
            "prefill batch on GPUs. Keeps the selected model and memory fraction; "
            "CPU mode retains its smaller preset."
        ),
    )
    parser.add_argument(
        "--benchmark",
        choices=BENCHMARKS,
        default="biodex",
        help="Benchmark workload (default: biodex).",
    )
    parser.add_argument(
        "--sample",
        action="store_true",
        default=not FULL_DATASET,
        help="Use the selected benchmark's bundled 10-record sample.",
    )
    parser.add_argument(
        "--runs", type=int, default=RUNS, help="Repeats per coordinator (default: 5)."
    )
    parser.add_argument(
        "--coordinators", nargs="+", choices=COORDINATORS, default=COORDINATORS
    )
    parser.add_argument(
        "--enforce-eager",
        action="store_true",
        default=True,
        help="Always enabled: skip compilation and CUDA graphs; may slow inference.",
    )
    parser.add_argument("--benchmark-file", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--skip-icp", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--run-start", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument("--aggregate", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.runs < 1 or args.run_start < 1:
        parser.error("--runs and --run-start must be positive")
    args.benchmark_file = args.benchmark_file or (
        REPO_ROOT / "vllm/kalypso/benchmark" / BENCHMARKS[args.benchmark]["client"]
    )
    args.icp_enabled = BENCHMARKS[args.benchmark]["icp"] and not args.skip_icp
    return args


def execute_benchmarks(argv=None, *, args=None):
    args = args if args is not None else parse_execution_args(argv)
    if args.aggregate:
        return aggregate_trials(args.aggregate)
    model, worker_gpu, leader_gpu = select_runtime(
        args.model_fast,
        args.minimal_kv_cache,
        args.model_awq,
        single_worker=args.coordinators == ["single_worker"],
    )
    cpu = not leader_gpu
    output = (
        OUTPUT_ROOT / datetime.now().strftime("result-%Y_%m_%d_%H_%M_%S")
    ).resolve()
    output.mkdir(parents=True)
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

    serve_script = "tools/serve_cpu.sh" if cpu else "tools/serve_gpu.sh"
    # Namespace artifacts by the actual device/software stack, then by role to
    # avoid two engines writing the same cache files during parallel startup.
    cache_root = os.environ.get("VLLM_CACHE_ROOT")
    if cache_root and not cpu:
        import torch

        stack = (
            f"{torch.cuda.get_device_name(0)}-{torch.__version__}-{torch.version.cuda}"
        )
        os.environ["VLLM_CACHE_ROOT"] = str(Path(cache_root) / stack.replace("/", "_"))

    serve_command = ["bash", serve_script, "--host", HOST]
    serve_command.append("--enforce-eager")
    for key, value in model.items():
        if key != "model":
            serve_command.extend(["--" + key.replace("_", "-"), str(value)])

    reports = Reports(output, model, args.benchmark)
    icp_enabled = args.icp_enabled
    benchmark_label = BENCHMARKS[args.benchmark]["label"]
    print(
        "ICP: enabled"
        if icp_enabled
        else f"ICP: skipped ({benchmark_label} does not require it)",
        flush=True,
    )
    (output / "config.json").write_text(
        json.dumps(
            {
                "model": model,
                "benchmark": args.benchmark,
                "benchmark_file": str(args.benchmark_file),
                "icp_enabled": icp_enabled,
                "sample": args.sample,
                "minimal_kv_cache": args.minimal_kv_cache,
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
            folder = output / name
            folder.mkdir()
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
                        "FINAL_BENCHMARK": str(int(not args.sample)),
                        "BIODEX_ICP_ADDRESS": HOST,
                        "BIODEX_ICP_PORT": str(ICP_PORT),
                        "KALYPSO_RESULT_PATH": str(folder / f"run_{run_id}.json"),
                    },
                    reports.trial(name, run_id, folder, server_folder, ports),
                )

    finally:
        reports.generate()

    print(f"Done. Report: {output / 'runtime_comparison.png'}")
    return output


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
