"""Command-line argument definitions, parsing, and option validation."""

import argparse
from pathlib import Path

import yaml

from bench_v2.settings import REPO_ROOT

from .configuration import load_config, validate_config
from .constants import (
    BENCHMARKS,
    COORDINATORS,
    DEFAULT_MODEL,
    DEFAULT_MODEL_ARGS,
    LAST_RUN_PATH,
    RUNS,
)
from .questions import ask_questions


def add_model_arguments(parser):
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Hugging Face model ID.")
    parser.add_argument(
        "--model-args",
        type=yaml.safe_load,
        default=DEFAULT_MODEL_ARGS.copy(),
        help="YAML/JSON mapping of vLLM options: max_model_len, max_num_seqs, etc.",
    )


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
    parser.add_argument(
        "--runs", type=int, default=RUNS, help="Repeats per coordinator."
    )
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
            config = load_config(source)
            validate_config(config, parser)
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
