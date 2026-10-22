"""Execute the existing benchmark client and preserve its full response."""

import sys

from ..benchmarks import BENCHMARKS, client_environment
from ..processes import logged_process, wait_benchmark
from .services import ICP_PORT, LEADER_PORT


def execute(config, inputs, project, running_services):
    command = [
        sys.executable,
        f"vllm/kalypso/benchmark/{BENCHMARKS[config.benchmark].client}",
        "--model-name",
        config.model,
        "--endpoint",
        f"http://127.0.0.1:{LEADER_PORT}/v1/semantic/query",
    ]
    environment = client_environment(project, inputs.output_dir, ICP_PORT)
    with logged_process(
        command, inputs.output_dir / "benchmark.log", project, environment
    ) as process:
        wait_benchmark(process, running_services, config.benchmark_timeout)
