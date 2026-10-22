"""One trial: start services, measure the benchmark, and save data. No reports."""

import json
import signal
import time
from pathlib import Path

from ..configuration import load_config
from ..contracts import RunnerEnvironment, TrialResult
from ..processes import services
from . import benchmark
from .gpu import gpu_monitor
from .metrics import deltas, monitor
from .services import runtime, specifications


def run_trial(config, inputs, project):
    output = inputs.output_dir
    output.mkdir(parents=True, exist_ok=True)
    result = TrialResult(
        benchmark=config.benchmark, coordinator=inputs.coordinator, repeat=inputs.repeat
    )
    (output / "config.yaml").write_text(
        (project / "tools/bench_v2/config.yaml").read_text()
    )
    samples = []
    try:
        devices = runtime()
        result.devices = devices
        specs, ports, result.model_args = specifications(config, inputs, devices)
        print(
            f"Starting {', '.join(spec[0] for spec in specs)}; output: {output}",
            flush=True,
        )
        with (
            gpu_monitor(output / "gpu_samples.jsonl", config.sample_interval),
            services(specs, project, output, config.startup_timeout) as running,
        ):
            print("Services healthy; running benchmark", flush=True)
            with monitor(ports, output, config.sample_interval) as samples:
                started = time.perf_counter()
                try:
                    benchmark.execute(config, inputs, project, running)
                finally:
                    result.runtime_sec = time.perf_counter() - started
            response = json.loads((output / "response.json").read_text())
            result.status = "ok"
            result.latency_sec = response.get("latency_sec")
            result.output_rows = len(response.get("results", []))
    except KeyboardInterrupt:
        result.status, result.error = "cancelled", "Interrupted"
    except Exception as exc:
        result.error = str(exc)
        print(f"Trial failed: {exc}", flush=True)
    finally:
        if samples:
            before, after = samples[0]["engines"], samples[-1]["engines"]
            (output / "metrics_before.json").write_text(json.dumps(before, indent=2))
            (output / "metrics_after.json").write_text(json.dumps(after, indent=2))
            if result.runtime_sec:
                result.engines = deltas(before, after, result.runtime_sec)
        result.save(output)
    return 130 if result.status == "cancelled" else 0 if result.status == "ok" else 1


def interrupt(signum, frame):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    raise KeyboardInterrupt


def main():
    project = Path(__file__).resolve().parents[3]
    inputs = RunnerEnvironment.read()
    config = load_config(project / "tools/bench_v2/config.yaml")
    signal.signal(signal.SIGINT, interrupt)
    signal.signal(signal.SIGTERM, interrupt)
    return run_trial(config, inputs, project)


if __name__ == "__main__":
    raise SystemExit(main())
