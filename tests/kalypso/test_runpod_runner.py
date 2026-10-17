"""CPU-only tests for RunPod orchestration; no vLLM imports or GPU required."""
import contextlib
import importlib.util
import io
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("runpod_runner", ROOT / "runpod.py")
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class RunnerTests(unittest.TestCase):
    def run_suite(self, tmp, failure=False, interrupted=False, expired=False, fail_fast=False, model=None):
        started = []
        stopped = []

        class FakeProcess:
            def __init__(self, command, env, log):
                self.command = command
                self.proc = self
                self.returncode = 0
                started.append((command, env))
                log.write_text("fake log\n")
                if "--_client" in command:
                    directory = Path(command[4])
                    if failure and command[3] == "medec":
                        self.returncode = 1
                    else:
                        runner.save(directory / "response.json", {
                            "latency_sec": 2 if "single_gpu" in str(directory) else 1,
                            "num_output_rows": 13, "request_id": "fake",
                        })
                        runner.save(directory / "http.json", {"client_latency_sec": 2.1})
                        runner.save(directory / "input.json", {"num_input_rows": 1000})

            def ready(self, port, timeout, budget=None):
                if budget:
                    budget.check()

            def poll(self):
                if interrupted and "--_client" in self.command:
                    raise KeyboardInterrupt
                if expired and "--_client" in self.command:
                    return None
                return self.returncode if "--_client" in self.command else None

            def stop(self):
                stopped.append(self.command)

        class FakeBudget:
            def __init__(self, *_):
                pass

            def check(self):
                if expired and any("--_client" in command for command, _ in started):
                    raise runner.BudgetExceeded("Test budget expired")

        args = ["runpod.py", "--output-dir", tmp, "--benchmarks", "medec", "contract-nli", "fever",
                "--ssh-host", "example.com", "--ssh-port", "12345"]
        if fail_fast:
            args.append("--fail-fast")
        if model:
            args.extend(["--model", model])
        with patch.object(runner, "RunBudget", FakeBudget), patch.object(sys, "argv", args), patch.dict(sys.modules, {"requests": object()}), \
                patch.object(runner, "Process", FakeProcess), patch.object(runner, "free_port"), \
                patch.object(runner, "fetch", side_effect=OSError("no ColBERT service")), \
                patch.object(subprocess, "check_output", return_value="0, GPU-a, A40, 48GB\n1, GPU-b, A40, 48GB\n"), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = runner.main()
        self.assertEqual(code, 124 if expired else 130 if interrupted else 1)
        self.assertEqual(len(started), len(stopped))
        folder = sorted(p for p in Path(tmp).glob("runpod-*") if p.is_dir())[-1]
        report = json.loads((folder / "report.json").read_text())
        if interrupted or expired:
            self.assertEqual(report["benchmarks"][0]["status"], "budget_exceeded" if expired else "interrupted")
            self.assertEqual(len(report["benchmarks"]), 6)
            if expired:
                self.assertTrue(all(r["status"] == "budget_exceeded" for r in report["benchmarks"]))
                self.assertEqual(sum("--_client" in command for command, _ in started), 1)
            self.assertTrue(Path(str(folder) + ".tar.gz").exists())
            return
        self.assertEqual(len(report["benchmarks"]), 6)
        self.assertTrue(Path(str(folder) + ".tar.gz").exists())
        self.assertIn("scp -P 12345", out.getvalue())
        servers = [(cmd, env) for cmd, env in started if "tools/serve_gpu.sh" in cmd]
        expected_devices = ["0", "0", "1", "0", "1", "0"] if failure and not fail_fast else ["0", "1", "0"]
        self.assertEqual([env["CUDA_VISIBLE_DEVICES"] for _, env in servers], expected_devices)
        self.assertIn("--workers", servers[-1][0])
        self.assertNotIn("--workers", servers[0][0])
        self.assertTrue(all(env["MAX_NUM_SEQS"] == "128" for _, env in servers))
        self.assertTrue(all(env["MAX_NUM_BATCHED_TOKENS"] == "16384" for _, env in servers))
        self.assertTrue(all(env["GPU_MEMORY_UTILIZATION"] == "0.95" for _, env in servers))
        expected_model = model or "Qwen/Qwen2.5-7B-Instruct"
        self.assertTrue(all(env["MODEL"] == expected_model for _, env in servers))
        self.assertTrue(all("--enable-chunked-prefill" in cmd for cmd, _ in servers))
        clients = [cmd for cmd, _ in started if "--_client" in cmd]
        self.assertTrue(all(cmd[-2] == expected_model for cmd in clients))
        for scenario in ("single_gpu", "cluster_1w"):
            rows = json.loads((folder / scenario / "report.json").read_text())["benchmarks"]
            self.assertEqual(rows[0]["status"], "failed" if failure else "ok")
            self.assertEqual(rows[1]["status"], "blocked" if failure and fail_fast else "ok")
            if failure and not fail_fast:
                self.assertEqual(rows[1]["engine_generation"], 2)
            self.assertEqual(rows[2]["status"], "blocked")
        if not failure:
            self.assertIn("2.000", (folder / "comparison.md").read_text())

    def test_success_blocked_fever_and_unique_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_suite(tmp)
            self.run_suite(tmp)
            self.assertEqual(len(list(Path(tmp).glob("*.tar.gz"))), 2)

    def test_custom_model_reaches_both_engines_and_clients(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_suite(tmp, model="custom/7b")

    def test_client_failure_restarts_engines_and_runs_next_benchmark(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_suite(tmp, failure=True)

    def test_fail_fast_blocks_remaining_benchmarks(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_suite(tmp, failure=True, fail_fast=True)

    def test_total_budget_saves_report_and_never_starts_next_client(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_suite(tmp, expired=True)

    def test_interrupt_preserves_partial_report_and_stops_servers(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_suite(tmp, interrupted=True)

    def test_estimate_is_offline_and_keeps_unknown_full_suite_total(self):
        args = ["runpod.py", "--suite", "all", "--estimate", "--timeout", "contract-nli=2400",
                "--total-timeout", "900"]
        with patch.object(sys, "argv", args), patch.object(subprocess, "check_output") as gpu, \
                patch.object(runner, "Process") as process, contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(runner.main(), 0)
        gpu.assert_not_called()
        process.assert_not_called()
        self.assertNotIn("360–900 s", out.getvalue())
        self.assertIn("7B profile has no measured ETA", out.getvalue())
        self.assertIn("cap 2400 s", out.getvalue())
        self.assertIn("completion time is unknown", out.getvalue())

    def test_estimate_suppresses_extrapolation_for_other_model(self):
        with patch.object(sys, "argv", ["runpod.py", "--estimate", "--model", "other/model"]), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(runner.main(), 0)
        self.assertIn("numeric request estimates suppressed", out.getvalue())
        self.assertNotIn("13.7–14", out.getvalue())

    def test_old_calibration_requires_explicit_legacy_profile(self):
        with patch.object(sys, "argv", ["runpod.py", "--estimate", "--profile", "a40-0.5b"]), \
                patch.dict(os.environ, {}, clear=True), contextlib.redirect_stdout(io.StringIO()) as out:
            self.assertEqual(runner.main(), 0)
        self.assertIn("13.7–14", out.getvalue())

    def test_model_environment_and_explicit_argument_override_profile(self):
        for extra, expected in (([], "env/model"), (["--model", "cli/model"], "cli/model")):
            with patch.object(sys, "argv", ["runpod.py", "--estimate", *extra]), \
                    patch.dict(os.environ, {"MODEL": "env/model"}), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(runner.main(), 0)
            self.assertIn(f"model: {expected};", out.getvalue())
            self.assertNotIn("13.7–14", out.getvalue())

    def test_7b_wrapper_allows_single_gpu_and_model_overrides_offline(self):
        result = subprocess.run(["bash", str(ROOT / "tools/benchmark_a40_7b.sh"), "--estimate",
                                 "--model", "custom/model", "--scenarios", "single_gpu",
                                 "--gpu-memory-utilization", "0.9"],
                                env=dict(os.environ, KALYPSO_PYTHON=sys.executable),
                                capture_output=True, text=True, check=True)
        self.assertIn("model: custom/model; memory: 0.9", result.stdout)
        self.assertNotIn("cluster_1w/medec", result.stdout)

    def test_serving_scripts_consume_model_flag_and_preserve_options(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "tools").mkdir()
            venv = directory / ".venv"
            (venv / "bin").mkdir(parents=True)
            (venv / "bin/activate").write_text(f'export PATH="{venv}/bin:$PATH"\n')
            (venv / "bin/python").write_text("#!/bin/bash\nexit 0\n")
            (venv / "bin/vllm").write_text('#!/bin/bash\nprintf "%s\\n" "$@"\n')
            for executable in (venv / "bin/python", venv / "bin/vllm"):
                executable.chmod(0o755)
            for script in ("serve_gpu.sh", "serve_cpu.sh"):
                path = directory / "tools" / script
                path.write_text((ROOT / "tools" / script).read_text())
                for model_args in (["--model", "custom/model"], ["--model=custom/model"]):
                    with self.subTest(script=script, model_args=model_args):
                        result = subprocess.run(["bash", str(path), *model_args,
                                                 "--max-model-len", "32768"],
                                                env=dict(os.environ, KALYPSO_VENV=str(venv), MODEL="env/model"),
                                                capture_output=True, text=True, check=True)
                        args = result.stdout.splitlines()
                        self.assertEqual(args[:2], ["serve", "custom/model"])
                        self.assertEqual(args[-2:], ["--max-model-len", "32768"])
                        self.assertNotIn("--model", args)
                missing = subprocess.run(["bash", str(path), "--model"], capture_output=True)
                self.assertEqual(missing.returncode, 2)

    def test_tuner_does_not_rank_incomplete_or_changed_output_workloads(self):
        spec = importlib.util.spec_from_file_location("tuner", ROOT / "tools/tune_a40_7b.py")
        tuner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tuner)
        def trial(times, outputs):
            return tuner.summarize_trial({"benchmarks": [dict(status="ok", latency_sec=t, num_output_rows=n)
                for t, n in zip(times, outputs)]}, 128, 16384)
        first = trial([30, 20, 22], [14, 14, 14])
        changed = trial([10, 5, 5], [2, 2, 2])
        matched = trial([28, 18, 16], [14, 14, 14])
        self.assertIsNone(tuner.select_candidate([first, changed]))
        self.assertIs(tuner.select_candidate([first, changed, matched]), matched)
        self.assertEqual(first["first_seconds"], 30)
        self.assertEqual(first["cached_median_seconds"], 21)
        matched["complete"] = False
        self.assertIsNone(tuner.select_candidate([first, matched]))

    def test_tuner_runs_grid_with_shared_budget_and_preserves_reports(self):
        spec = importlib.util.spec_from_file_location("tuner", ROOT / "tools/tune_a40_7b.py")
        tuner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(tuner)
        commands = []
        class Trial:
            def __init__(self, command, **kwargs):
                commands.append(command)
                output = Path(command[command.index("--output-dir") + 1]) / "runpod-test"
                output.mkdir(parents=True)
                seqs = int(command[command.index("--max-num-seqs") + 1])
                runner.save(output / "report.json", {"benchmarks": [
                    dict(status="ok", latency_sec=100 / seqs, num_output_rows=14) for _ in range(3)]})
            def wait(self):
                return 0
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(sys, "argv", ["tune_a40_7b.py", "--model", "custom/model", "--budget", "900", "--output-dir", tmp]), \
                patch.object(tuner.subprocess, "Popen", Trial), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(tuner.main(), 0)
            report = json.loads(next(Path(tmp).glob("tune-*/tuning.json")).read_text())
            self.assertEqual(len(report["trials"]), 3)
            self.assertEqual(report["candidate"]["max_num_seqs"], 256)
            self.assertTrue(all(Path(trial["report"]).exists() for trial in report["trials"]))
        limits = [float(cmd[cmd.index("--total-timeout") + 1]) for cmd in commands]
        self.assertTrue(900 >= limits[0] >= limits[1] >= limits[2] > 0)
        self.assertTrue(all(cmd[cmd.index("--model") + 1] == "custom/model" for cmd in commands))

    def test_invalid_time_limits_are_rejected_before_gpu_access(self):
        for option in (["--timeout", "medec=nan"], ["--total-timeout", "-1"],
                       ["--timeout", "unknown=20"], ["--icp-http-timeout", "0"]):
            with self.subTest(option=option), patch.object(sys, "argv", ["runpod.py", "--estimate", *option]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                runner.main()

    def test_budget_check_uses_monotonic_time(self):
        with patch.object(runner.time, "monotonic", side_effect=[10, 19, 20]):
            budget = runner.RunBudget(10)
            budget.check()
            with self.assertRaises(runner.BudgetExceeded):
                budget.check()

    def test_occupied_port_is_rejected(self):
        with socket.socket() as sock:
            sock.bind(("0.0.0.0", 0))
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                runner.free_port(sock.getsockname()[1])

    def test_port_reuse_after_http_connection_closes(self):
        with socket.socket() as listener, socket.socket() as client:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            listener.listen()
            client.connect(("127.0.0.1", port))
            connection, _ = listener.accept()
            connection.close()
            self.assertEqual(client.recv(1), b"")
        runner.free_port(port)

    def test_real_process_group_cleanup(self):
        with tempfile.TemporaryDirectory() as tmp:
            process = runner.Process([sys.executable, "-c", "import time; time.sleep(60)"],
                                     dict(os.environ), Path(tmp) / "process.log")
            time.sleep(0.1)
            process.stop()
            self.assertIsNotNone(process.proc.returncode)
            with self.assertRaises(ProcessLookupError):
                os.killpg(process.proc.pid, 0)

    def test_client_captures_full_response_and_request(self):
        response = {"results": [{"idx": 7, "outputs": ["answer"]}],
                    "num_output_rows": 1, "latency_sec": 0.1}
        fake_requests = types.ModuleType("requests")
        fake_requests.post = lambda *a, **kw: types.SimpleNamespace(
            text=json.dumps(response), status_code=200,
            raise_for_status=lambda: None, json=lambda: response)
        with tempfile.TemporaryDirectory() as tmp, \
                patch.dict(sys.modules, {"requests": fake_requests}), \
                patch.dict(os.environ, {"FINAL_BENCHMARK": "0"}), \
                patch.object(sys, "argv", ["runpod.py", "--_client", "medec", tmp, "test-model", "8000"]), \
                patch.object(sys, "path", list(sys.path)), contextlib.redirect_stdout(io.StringIO()):
            runner.client_main()
            output = Path(tmp)
            self.assertEqual(json.loads((output / "response.json").read_text()), response)
            self.assertEqual(json.loads((output / "request.json").read_text())["model_name"], "test-model")
            self.assertGreater(json.loads((output / "input.json").read_text())["num_input_rows"], 0)

    def test_shell_cluster_assigns_separate_devices_and_cleans_up(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "start_cluster_1w.sh").write_text((ROOT / "tools/start_cluster_1w.sh").read_text())
            fake_server = directory / "serve_gpu.sh"
            fake_server.write_text("#!/bin/bash\n" +
                                  'echo "$CUDA_VISIBLE_DEVICES $PORT $*" >> "$ASSIGNMENTS"\n' +
                                  'exec sleep 60\n')
            for command in ("nvidia-smi", "curl"):
                executable = directory / command
                executable.write_text("#!/bin/bash\nexit 0\n")
                executable.chmod(0o755)
            assignments = directory / "assignments"
            env = dict(os.environ, PATH=str(directory) + os.pathsep + os.environ["PATH"],
                       ASSIGNMENTS=str(assignments), LEADER_GPU="GPU-leader", WORKER_GPU="GPU-worker",
                       PORT="18000", WORKER_PORT="18001")
            process = runner.Process(["bash", str(directory / "start_cluster_1w.sh"), "--gpu",
                                      "--max-model-len", "8192"], env, directory / "cluster.log")
            try:
                deadline = time.monotonic() + 5
                while time.monotonic() < deadline:
                    if assignments.exists() and len(assignments.read_text().splitlines()) == 2:
                        break
                    time.sleep(0.1)
                lines = assignments.read_text().splitlines()
                self.assertEqual(len(lines), 2)
                self.assertTrue(lines[0].startswith("GPU-worker 18001 "))
                self.assertTrue(lines[1].startswith("GPU-leader 18000 "))
                self.assertIn("--workers 127.0.0.1:18001", lines[1])
                self.assertTrue(all("--tensor-parallel-size 1" in line for line in lines))
            finally:
                process.stop()
            self.assertIsNotNone(process.proc.returncode)

    def test_csv_input_count_handles_multiline_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "data.csv"
            path.write_text('data\n"first\nsecond"\nthird\n')
            self.assertEqual(runner.count_input(path), 2)


if __name__ == "__main__":
    unittest.main()
