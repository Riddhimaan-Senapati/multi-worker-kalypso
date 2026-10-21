# SPDX-License-Identifier: Apache-2.0
"""Reporting checks without starting model servers or downloading models."""

import json
import tempfile
import unittest
from contextlib import nullcontext
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import Mock, patch

from tools import run_and_report_benchmarks as bench


class BenchmarkReportingTests(unittest.TestCase):
    def test_anti_affinity_is_available_and_included_by_default(self):
        self.assertIn("anti_affinity", bench.parse_args([]).coordinators)
        args = bench.parse_args(
            ["--benchmark", "medec", "--coordinators", "affinity_hash", "anti_affinity"]
        )
        self.assertEqual(args.coordinators, ["affinity_hash", "anti_affinity"])

    def test_benchmark_selection_and_sample(self):
        self.assertEqual(bench.parse_args([]).benchmark, "biodex")
        args = bench.parse_args(["--benchmark", "medec", "--sample", "--runs", "1"])
        self.assertEqual(args.benchmark, "medec")
        self.assertTrue(args.sample)

    def test_both_clients_save_responses_for_the_reporter(self):
        received = []
        response = {"results": [{"answer": "corrected"}], "latency_sec": 1.25}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                received.append(
                    json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                )
                body = json.dumps(response).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=http.serve_forever, daemon=True)
        thread.start()
        try:
            with (
                tempfile.TemporaryDirectory() as temp,
                patch.object(bench, "LEADER_PORT", http.server_port),
            ):
                for name in ("biodex", "medec"):
                    with self.subTest(benchmark=name):
                        folder = Path(temp) / name
                        folder.mkdir()
                        runtime, rows, latency = bench.run_benchmark(
                            folder,
                            1,
                            {"model": "test-model"},
                            full_dataset=False,
                            benchmark=name,
                        )
                        self.assertGreater(runtime, 0)
                        self.assertEqual(rows, ['{"answer": "corrected"}'])
                        self.assertEqual(latency, 1.25)
                        self.assertEqual(
                            json.loads((folder / "run_1.json").read_text()), response
                        )
                        self.assertEqual(received[-1]["model_name"], "test-model")
                        self.assertIn("sample_data", received[-1]["data_path"])
                self.assertEqual(
                    [op["op"] for op in received[-1]["ops"]],
                    ["sem_filter", "sem_map", "sem_map"],
                )
        finally:
            http.shutdown()
            http.server_close()
            thread.join()

    def test_medec_configuration_and_reports_skip_icp(self):
        args = bench.parse_args(
            [
                "--benchmark",
                "medec",
                "--sample",
                "--runs",
                "1",
                "--coordinators",
                "single_worker",
            ]
        )
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(bench, "OUTPUT_ROOT", Path(temp)),
            patch.object(bench, "parse_args", return_value=args),
            patch.object(
                bench, "select_runtime", return_value=(bench.CPU_MODEL, "", "")
            ),
            patch.object(
                bench, "server", side_effect=lambda *a, **kw: nullcontext()
            ) as server,
            patch.object(bench, "worker_monitor", return_value=nullcontext()),
            patch.object(bench, "scheduler_monitor", return_value=nullcontext([])),
            patch.object(
                bench,
                "metrics_snapshot",
                return_value={str(bench.LEADER_PORT): {"values": {}}},
            ),
            patch.object(bench, "run_benchmark", return_value=(1.0, [], 0.5)) as run,
            patch.object(bench, "report") as report,
            patch.object(bench, "report_workers") as workers,
            patch.object(bench, "report_scheduler"),
        ):
            output = bench.main()
            self.assertEqual(
                json.loads((output / "config.json").read_text())["benchmark"], "medec"
            )
            self.assertEqual(server.call_count, 1)  # leader only; no worker or ICP
            self.assertEqual(
                run.call_args.kwargs, {"full_dataset": False, "benchmark": "medec"}
            )
            self.assertEqual(report.call_args.kwargs["benchmark"], "medec")
            self.assertEqual(workers.call_args.kwargs["benchmark"], "medec")

    def test_snapshot_sums_labels_and_records_unreachable_engine(self):
        response = Mock(
            text=(
                "# HELP ignored\n"
                'vllm:prompt_tokens_total{engine="0"} 10\n'
                'vllm:prompt_tokens_total{engine="1"} 20\n'
            )
        )
        with patch.object(
            bench.requests,
            "get",
            side_effect=[response, bench.requests.ConnectionError("offline")],
        ):
            values = bench.metrics_snapshot([8002, 8001])
        self.assertEqual(values["8002"]["values"]["vllm:prompt_tokens_total"], 30)
        self.assertIn("offline", values["8001"]["error"])

    def test_counter_resets_and_missing_metrics_are_not_zero_work(self):
        metric = bench.COUNTERS["prompt_tokens"]
        before = {"8002": {"values": {metric: 100}}}
        after = {"8002": {"values": {metric: 10}}}
        row = bench.metric_deltas(before, after)[0]
        self.assertIsNone(row["prompt_tokens"])
        self.assertIsNone(row["cache_hits"])
        self.assertEqual(row["engine"], "leader")

    def test_scheduler_counters_created_during_first_query_start_at_zero(self):
        before = {"values": {"kalypso:scheduler_info": 1}}
        after = {
            "values": {
                "kalypso:scheduler_info": 1,
                "kalypso:tasks_completed_total": 10,
                "kalypso:task_retries_total": 2,
            }
        }
        counts = bench.scheduler_deltas(before, after)
        self.assertEqual(counts["completed"], 10)
        self.assertEqual(counts["retries"], 2)
        self.assertEqual(counts["failed"], 0)
        self.assertEqual(bench.scheduler_deltas({"values": {}}, after), {})

    def test_scheduler_monitor_and_reports(self):
        values = {
            "kalypso:scheduler_info": 1,
            "kalypso:tasks_completed_total": 4,
            "kalypso:tasks_queued": 2,
        }
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            with (
                patch.object(
                    bench,
                    "metrics_snapshot",
                    return_value={str(bench.LEADER_PORT): {"values": values}},
                ),
                bench.scheduler_monitor(output, 1) as samples,
            ):
                pass
            self.assertEqual(len(samples), 2)
            self.assertEqual(samples[0]["queued"], 2)
            counts = {key: 0 for key in bench.SCHEDULER_COUNTERS}
            counts.update(
                completed=4, queue_wait_sum=1, queue_wait_count=4, transport_retries=2
            )
            record = {
                "coordinator": "round_robin",
                "run_id": 1,
                "status": "ok",
                "scheduler": counts,
                "scheduler_samples": samples,
            }
            bench.report_scheduler(output, [record])
            for name in (
                "scheduler.csv",
                "task_counts.png",
                "queue_peak.png",
                "task_wait_time.png",
                "task_queue_timeline.png",
                "http_retries.png",
            ):
                self.assertGreater((output / name).stat().st_size, 0)
            self.assertIn("4.0", (output / "summary.md").read_text())
            self.assertIn("HTTP retries", (output / "summary.md").read_text())
            self.assertIn("transport_retries", (output / "scheduler.csv").read_text())

    def test_startup_failure_still_generates_partial_summary(self):
        with tempfile.TemporaryDirectory() as temp:
            with (
                patch.object(bench, "OUTPUT_ROOT", Path(temp)),
                patch.object(
                    bench.sys, "argv", ["benchmark", "--sample", "--runs", "1"]
                ),
                patch.object(
                    bench, "select_runtime", return_value=(bench.CPU_MODEL, "", "")
                ),
                patch.object(
                    bench, "server", side_effect=RuntimeError("startup failed")
                ),
                self.assertRaisesRegex(RuntimeError, "startup failed"),
            ):
                bench.main()
            summary = next(Path(temp).rglob("summary.md"))
            self.assertIn("check service logs", summary.read_text())
            self.assertEqual(
                json.loads((summary.parent / "summary.json").read_text()), {}
            )

    def test_worker_monitor_logs_final_snapshot_for_short_runs(self):
        class Handler(BaseHTTPRequestHandler):
            tokens = 0

            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(
                    (
                        f"vllm:prompt_tokens_total {self.tokens}\n"
                        "kalypso:scheduler_info 1\n"
                        'kalypso:tasks_queued{stage="1"} 3\n'
                        'kalypso:tasks_completed_total{stage="1"} 8\n'
                        'kalypso:task_retries_total{stage="1"} 2\n'
                    ).encode()
                )

            def log_message(self, *args):
                pass

        http = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = Thread(target=http.serve_forever)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as temp:
                folder = Path(temp)
                with bench.worker_monitor(folder, [http.server_port]):
                    Handler.tokens = 27
                text = (folder / "workers.log").read_text()
                self.assertEqual(text.count("PROMPT_TOK"), 2)
                self.assertIn("27", text)
                self.assertNotIn("DOWN", text)
                lines = text.splitlines()
                row = dict(zip(lines[-2].split(), lines[-1].split()))
                self.assertEqual(row["K_QUEUE"], "3")
                self.assertEqual(row["K_DONE"], "8")
                self.assertEqual(row["K_RETRY"], "2")
        finally:
            http.shutdown()
            http.server_close()
            thread.join()

    def test_reports_include_charts_and_preserve_failed_runs(self):
        engines = [
            {
                "engine": "leader",
                "port": "8002",
                "requests": 5,
                "prompt_tokens": 100,
                "generation_tokens": 10,
                "cache_queries": 100,
                "cache_hits": 80,
                "preemptions": 0,
                "error": "",
            }
        ]
        records = [
            {
                "coordinator": "single_worker",
                "run_id": 1,
                "status": "ok",
                "latency_sec": 2,
                "runtime_sec": 3,
                "engines": engines,
            },
            {
                "coordinator": "round_robin",
                "run_id": 1,
                "status": "failed",
                "error": "query failed",
                "engines": [],
            },
        ]
        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            bench.report_workers(output, records)
            for name in (
                "summary.md",
                "per_engine.csv",
                "latency.png",
                "cache_hit_rate.png",
                "engine_load.png",
            ):
                self.assertGreater((output / name).stat().st_size, 0)
            summary = (output / "summary.md").read_text()
            self.assertIn("80.00", summary)
            self.assertIn("Failed queries: 1", summary)
            self.assertEqual(
                json.loads((output / "worker_metrics.json").read_text()), records
            )


if __name__ == "__main__":
    unittest.main()
