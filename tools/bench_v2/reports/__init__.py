"""Report lifecycle: collect measurements, persist trials, and generate results."""

import json
import time
from contextlib import ExitStack, contextmanager

from ..settings import LEADER_PORT
from .aggregate import aggregate_trials  # noqa: F401
from .gpu import gpu_monitor, report_gpu
from .metrics import (
    metric_deltas,
    metrics_snapshot,
    scheduler_deltas,
    scheduler_monitor,
)
from .runtime import report, save_results
from .scheduler import report_scheduler
from .workers import report_workers, worker_monitor


class Reports:
    def __init__(self, output, model, benchmark):
        self.output = output
        self.model = model
        self.benchmark = benchmark
        self.records = []
        self.successes = {}

    def trial(self, coordinator, run_id, folder, server_folder, ports):
        return TrialReport(self, coordinator, run_id, folder, server_folder, ports)

    def generate(self):
        runtimes = {
            name: [run[1] for run in runs] for name, runs in self.successes.items()
        }
        report(self.output, runtimes, self.model, benchmark=self.benchmark)
        report_workers(self.output, self.records, benchmark=self.benchmark)
        report_scheduler(self.output, self.records)
        report_gpu(self.output, self.records)


class TrialReport:
    def __init__(self, reports, coordinator, run_id, folder, server_folder, ports):
        self.reports = reports
        self.folder = folder
        self.server_folder = server_folder
        self.ports = ports
        self.record = {
            "coordinator": coordinator,
            "benchmark": reports.benchmark,
            "run_id": run_id,
            "status": "failed",
            "engines": [],
        }
        self.prefix = folder / f"run_{run_id}"

    def __enter__(self):
        self.monitors = ExitStack()
        self.record["gpu_samples"] = self.monitors.enter_context(
            gpu_monitor(self.prefix.with_name(self.prefix.name + "_gpu.jsonl"))
        )
        return self

    def __exit__(self, exc_type, exc, traceback):
        try:
            self.monitors.close()
        finally:
            if exc is not None:
                self.record.update(status="failed", error=str(exc))
            self.reports.records.append(self.record)
            self.save("metrics", self.record)

    def save(self, suffix, data):
        self.prefix.with_name(self.prefix.name + f"_{suffix}.json").write_text(
            json.dumps(data, indent=2)
        )

    @contextmanager
    def query(self):
        """Measure the query while services are alive, including on cancellation."""
        before = metrics_snapshot(self.ports)
        self.save("metrics_before", before)
        started = time.perf_counter()
        samples = []
        try:
            with (
                worker_monitor(self.server_folder, self.ports),
                scheduler_monitor(
                    self.folder, self.record["run_id"], ports=self.ports
                ) as samples,
            ):
                # Client runtime excludes monitor startup and final scrapes.
                started = time.perf_counter()
                try:
                    yield
                finally:
                    self.record["runtime_sec"] = time.perf_counter() - started
            response = json.loads(self.prefix.with_suffix(".json").read_text())
            rows = sorted(
                json.dumps(row, sort_keys=True) for row in response["results"]
            )
            self.record.update(
                status="ok",
                latency_sec=response.get("latency_sec"),
                output_rows=len(rows),
            )
            runs = self.reports.successes.setdefault(self.record["coordinator"], [])
            runs.append((self.record["run_id"], self.record["runtime_sec"], rows))
            ids, times, outputs = map(list, zip(*runs))
            save_results(self.folder, times, outputs, ids)
        finally:
            after = metrics_snapshot(self.ports)
            self.save("metrics_after", after)
            self.record["scheduler"] = scheduler_deltas(
                before[str(LEADER_PORT)], after[str(LEADER_PORT)]
            )
            self.record["scheduler_samples"] = samples
            self.record["engines"] = metric_deltas(before, after)
