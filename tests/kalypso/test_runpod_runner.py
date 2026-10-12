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
    def run_suite(self, tmp, failure=False, interrupted=False):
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
                    if failure:
                        self.returncode = 1
                    else:
                        runner.save(directory / "response.json", {
                            "latency_sec": 2 if "single_gpu" in str(directory) else 1,
                            "num_output_rows": 13, "request_id": "fake",
                        })
                        runner.save(directory / "http.json", {"client_latency_sec": 2.1})
                        runner.save(directory / "input.json", {"num_input_rows": 1000})

            def ready(self, *_):
                pass

            def poll(self):
                if interrupted and "--_client" in self.command:
                    raise KeyboardInterrupt
                return self.returncode if "--_client" in self.command else None

            def stop(self):
                stopped.append(self.command)

        args = ["runpod.py", "--output-dir", tmp, "--benchmarks", "medec", "contract-nli", "fever",
                "--ssh-host", "example.com", "--ssh-port", "12345"]
        with patch.object(sys, "argv", args), patch.dict(sys.modules, {"requests": object()}), \
                patch.object(runner, "Process", FakeProcess), patch.object(runner, "free_port"), \
                patch.object(runner, "fetch", side_effect=OSError("no ColBERT service")), \
                patch.object(subprocess, "check_output", return_value="0, GPU-a, A40, 48GB\n1, GPU-b, A40, 48GB\n"), \
                contextlib.redirect_stdout(io.StringIO()) as out:
            code = runner.main()
        self.assertEqual(code, 130 if interrupted else 1)
        self.assertEqual(len(started), len(stopped))
        folder = sorted(p for p in Path(tmp).glob("runpod-*") if p.is_dir())[-1]
        report = json.loads((folder / "report.json").read_text())
        if interrupted:
            self.assertEqual(report["benchmarks"][0]["status"], "interrupted")
            self.assertTrue(Path(str(folder) + ".tar.gz").exists())
            return
        self.assertEqual(len(report["benchmarks"]), 6)
        self.assertTrue(Path(str(folder) + ".tar.gz").exists())
        self.assertIn("scp -P 12345", out.getvalue())
        servers = [(cmd, env) for cmd, env in started if "tools/serve_gpu.sh" in cmd]
        self.assertEqual([env["CUDA_VISIBLE_DEVICES"] for _, env in servers], ["0", "1", "0"])
        self.assertIn("--workers", servers[-1][0])
        self.assertNotIn("--workers", servers[0][0])
        for scenario in ("single_gpu", "cluster_1w"):
            rows = json.loads((folder / scenario / "report.json").read_text())["benchmarks"]
            self.assertEqual(rows[0]["status"], "failed" if failure else "ok")
            self.assertEqual(rows[1]["status"], "blocked" if failure else "ok")
            self.assertEqual(rows[2]["status"], "blocked")
        if not failure:
            self.assertIn("2.000", (folder / "comparison.md").read_text())

    def test_success_blocked_fever_and_unique_reports(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_suite(tmp)
            self.run_suite(tmp)
            self.assertEqual(len(list(Path(tmp).glob("*.tar.gz"))), 2)

    def test_client_failure_blocks_remaining_and_stops_servers(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_suite(tmp, failure=True)

    def test_interrupt_preserves_partial_report_and_stops_servers(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.run_suite(tmp, interrupted=True)

    def test_occupied_port_is_rejected(self):
        with socket.socket() as sock:
            sock.bind(("0.0.0.0", 0))
            with self.assertRaisesRegex(RuntimeError, "occupied"):
                runner.free_port(sock.getsockname()[1])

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
