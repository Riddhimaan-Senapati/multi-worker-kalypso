"""Provider-independent benchmark command-line entry point."""

import importlib
import signal
import sys
from pathlib import Path

# Support both direct script execution and module imports.
sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from bench_v2.cli.arguments import parse_args
from bench_v2.cli.configuration import save_last_run
from bench_v2.cli.execution import execute_benchmarks
from bench_v2.settings import REPO_ROOT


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


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        raise SystemExit(130) from None
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        raise SystemExit(1) from None
