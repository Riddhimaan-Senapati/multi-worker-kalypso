"""Run one local process at a time; cleanup completes before reporting."""

import sys

from ..benchmarks import BENCHMARKS
from ..contracts import RunnerEnvironment
from ..processes import forward_signals, logged_process
from .base import Provider


class LocalProvider(Provider):
    def execute(self, prepared):
        failed = False
        for trial in prepared.trials:
            output = prepared.output / trial.directory
            output.mkdir(parents=True)
            inputs = RunnerEnvironment(
                project_zip=prepared.archive,
                output_dir=output,
                coordinator=trial.coordinator,
                repeat=trial.repeat,
                start_icp=BENCHMARKS[prepared.config.benchmark].start_icp,
            )
            print(f"Running {trial.coordinator}/{trial.repeat}: {output}", flush=True)
            command = [sys.executable, "-m", "tools.bench_v2.runner"]
            with (
                logged_process(
                    command,
                    output / "runner.log",
                    prepared.root,
                    inputs.as_env(),
                    stop_timeout=60,
                ) as process,
                forward_signals(process),
            ):
                status = process.wait()
            if status == 130:
                return 130
            failed = failed or status != 0
        return 1 if failed else 0
