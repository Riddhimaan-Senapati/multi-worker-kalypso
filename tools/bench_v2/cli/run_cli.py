"""Provider-independent benchmark configuration and command-line entry point."""

import argparse
import importlib
import json
import os
import shutil
import signal
import sys
from datetime import datetime
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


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


LAST_RUN_PATH = Path(__file__).with_name("run_cli_last_run.yaml")


RUNS = 5


BENCHMARKS = {
    "biodex": {"label": "BioDEX", "client": "client_biodex_map_icp.py", "icp": True},
    "medec": {
        "label": "MedEC",
        "client": "client_medec_filter_map_map.py",
        "icp": False,
    },
}


DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"
DEFAULT_MODEL_ARGS = {
    "max_model_len": 32768,
    "max_num_seqs": 128,
    "max_num_batched_tokens": 16384,
    "gpu_memory_utilization": 0.95,
    "dtype": "float16",
    "quantization": None,
    "attention_backend": None,
}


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


def add_model_arguments(parser):
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID.")
    parser.add_argument(
        "--model-args",
        type=yaml.safe_load,
        default=DEFAULT_MODEL_ARGS.copy(),
        help="YAML/JSON mapping of vLLM options: max_model_len, max_num_seqs, etc.",
    )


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
                "Interactive input ended. Use --non-interactive --config run.yaml "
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
    args.model = prompt("Hugging Face model ID", args.model)
    args.model_args = prompt(
        "Model args (YAML/JSON mapping)",
        json.dumps(args.model_args),
        yaml.safe_load,
    )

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

    def percentage(value):
        value = float(value)
        if not 0 < value <= 1:
            raise ValueError("must be greater than 0 and at most 1")
        return value

    args.dataset_percentage = prompt(
        "Dataset fraction (0.1 = 10%, 1 = all)", args.dataset_percentage, percentage
    )

    def hours(value):
        value = int(value)
        if value < 1:
            raise ValueError("must be positive")
        return value

    args.timeout_hours = prompt("Trial timeout in hours", args.timeout_hours, hours)


def add_benchmark_arguments(parser):
    add_model_arguments(parser)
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
    parser.add_argument(
        "--dataset-percentage",
        type=float,
        default=1.0,
        help="Fraction of full input data: 0.1 = 10%%, 1 = all (0 < value <= 1).",
    )
    parser.add_argument("--timeout-hours", type=int, default=24)


def benchmark_options(args, parser):
    if not isinstance(args.model_args, dict):
        parser.error("--model-args must be a YAML/JSON mapping")
    args.model_args = {**DEFAULT_MODEL_ARGS, **args.model_args}
    if not 0 < args.dataset_percentage <= 1:
        parser.error("--dataset-percentage must be greater than 0 and at most 1")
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
            "model",
            "model_args",
            "dataset_percentage",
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
        help="Use YAML/JSON/CLI settings without asking questions.",
    )
    saved_settings = parser.add_mutually_exclusive_group()
    saved_settings.add_argument(
        "--rerun",
        action="store_true",
        help="Run the last saved settings without asking questions.",
    )
    saved_settings.add_argument(
        "--config",
        metavar="YAML_OR_FILE",
        help="Path to a YAML/JSON file or inline mapping; CLI flags override values.",
    )
    parser.add_argument("--provider", choices=("modal", "local"), default="modal")
    parser.add_argument(
        "--download-only",
        metavar="RUN_ID",
        help="Download an existing provider run and exit without launching jobs.",
    )
    add_benchmark_arguments(parser)
    config = {}
    preliminary, _ = parser.parse_known_args(argv)
    if preliminary.config or preliminary.rerun:
        try:
            source = str(LAST_RUN_PATH) if preliminary.rerun else preliminary.config
            config = yaml.safe_load(
                source
                if source.lstrip().startswith(("{", "["))
                or "\n" in source
                or ": " in source
                else Path(source).read_text()
            )
            if not isinstance(config, dict):
                raise ValueError("config must be a YAML mapping")
            actions = {
                action.dest: action
                for action in parser._actions
                if action.dest not in {"help", "config", "rerun", "non_interactive"}
            }
            for key, value in config.items():
                if key not in actions:
                    raise ValueError(f"unknown config key: {key}")
                action = actions[key]
                expected = (
                    dict
                    if key == "model_args"
                    else action.type
                    or (
                        bool
                        if isinstance(
                            action,
                            (argparse.BooleanOptionalAction, argparse._StoreTrueAction),
                        )
                        else str
                    )
                )
                valid = (
                    type(value) in (int, float)
                    if expected is float
                    else type(value) is expected
                )
                if not valid:
                    raise ValueError(f"{key} must be {expected.__name__}")
                if expected is float:
                    config[key] = float(value)
                if action.choices and value not in action.choices:
                    raise ValueError(f"{key} must be one of {action.choices}")
            parser.set_defaults(**config)
        except (OSError, ValueError, yaml.YAMLError) as exc:
            parser.error(f"cannot load run settings: {exc}")
    args = parser.parse_args(argv)
    if isinstance(args.model_args, dict):
        args.model_args = {**config.get("model_args", {}), **args.model_args}
    if not args.non_interactive and not args.download_only and not args.rerun:
        ask_questions(args)
    if not args.enforce_eager:
        parser.error("enforce_eager must be true")
    options = benchmark_options(args, parser)
    options.update(
        benchmark_file="vllm/kalypso/benchmark/" + BENCHMARKS[args.benchmark]["client"],
        icp_enabled=BENCHMARKS[args.benchmark]["icp"],
    )
    return args, options


def save_last_run(settings):
    comments = {
        "provider": "Execution provider: modal or local.",
        "benchmark": "Benchmark: biodex or medec.",
        "gpu": (
            "Modal GPU allocation: TYPE:COUNT, e.g. T4:2, L40S:2, H100:2.\n"
            "IDs: T4, L4, A10, L40S, A100, A100-40GB, A100-80GB,\n"
            "RTX-PRO-6000, H100, H100!, H200, B200, B200+, B300.\n"
            "Choose GPUs compatible with the image; B300 requires CUDA 13.1+.\n"
            'Use "" for the provider default. single_worker requests one GPU.\n'
            "See https://modal.com/docs/guide/gpu"
        ),
        "runs": "Positive number of repeats per coordinator.",
        "coordinators": (
            'Comma-separated coordinator names; use "" to run all.\n'
            "Available: " + ", ".join(COORDINATORS)
        ),
        "model": (
            "Hugging Face model ID, e.g. Qwen/Qwen2.5-7B-Instruct-AWQ,\n"
            "Qwen/Qwen2.5-7B-Instruct, or Qwen/Qwen2.5-0.5B-Instruct."
        ),
        "model_args": (
            "vLLM server options (names use underscores).\n"
            "max_model_len: total context tokens, including input and output.\n"
            "max_num_seqs: maximum concurrent sequences per engine.\n"
            "max_num_batched_tokens: maximum tokens per scheduler iteration.\n"
            "gpu_memory_utilization: fraction of GPU memory per engine.\n"
            "Lower batch sizes and memory fractions leave room for temporary tensors.\n"
            "dtype: model activation type, e.g. float16 or bfloat16.\n"
            "quantization: awq for the AWQ model; null for unquantized models.\n"
            "attention_backend: TRITON_ATTN for the T4 AWQ setup; null for auto."
        ),
        "dataset_percentage": (
            "Fraction of the full dataset: 0.1 = 10%, 0.2 = 20%, 1 = all.\n"
            "Any value greater than 0 and at most 1; record counts round up.\n"
            "Uses the first records in dataset order for repeatable comparisons.\n"
            "BioDEX scales articles and keeps all reaction reference entries."
        ),
        "timeout_hours": "Trial timeout in hours; Modal accepts 1 through 24.",
        "enforce_eager": "Always true: skip compilation and CUDA graph capture.",
    }
    sections = [
        "# Last execution settings. Edit values, then run: python run_cli.py --rerun"
    ]
    for name, value in settings.items():
        comment = "\n".join("# " + line for line in comments[name].splitlines())
        sections.append(
            comment + "\n" + yaml.safe_dump({name: value}, sort_keys=False).rstrip()
        )
    LAST_RUN_PATH.write_text("\n\n".join(sections) + "\n")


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
    if not args.download_only:
        settings = {
            name: getattr(args, name)
            for name in (
                "provider",
                "benchmark",
                "model",
                "model_args",
                "gpu",
                "runs",
                "coordinators",
                "dataset_percentage",
                "timeout_hours",
                "enforce_eager",
            )
        }
        save_last_run(settings)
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
    add_model_arguments(parser)
    parser.add_argument(
        "--benchmark",
        choices=BENCHMARKS,
        default="biodex",
        help="Benchmark workload (default: biodex).",
    )
    parser.add_argument(
        "--dataset-percentage",
        type=float,
        default=1.0,
        help="Fraction of full input data (0 < value <= 1).",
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
    if not isinstance(args.model_args, dict):
        parser.error("--model-args must be a YAML/JSON mapping")
    if not 0 < args.dataset_percentage <= 1:
        parser.error("--dataset-percentage must be greater than 0 and at most 1")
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
        args.model,
        args.model_args,
        single_worker=args.coordinators == ["single_worker"],
    )
    cpu = not leader_gpu
    output = (
        OUTPUT_ROOT
        if os.environ.get("KALYPSO_TRIAL")
        else OUTPUT_ROOT / datetime.now().strftime("result-%Y_%m_%d_%H_%M_%S")
    ).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if not os.environ.get("KALYPSO_TRIAL"):
        shutil.copyfile(LAST_RUN_PATH, data_path(output, "run.yaml"))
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


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
