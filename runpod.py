#!/usr/bin/env python3
"""Run the four Kalypso clients on one GPU, then on a leader + worker.

Run with the Python environment installed by tools/setup_runpod.sh.
Only processes created by this script are stopped. See --help and
 docker/runpod/README.md for external FEVER prerequisites.
"""
from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import os
from pathlib import Path
import runpy
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request

ROOT = Path(__file__).resolve().parent
CLIENTS = {
    "medec": "client_medec_filter_map_map.py",
    "contract-nli": "client_contract_nli_filter_join_map.py",
    "biodex": "client_biodex_map_icp.py",
    "fever": "client_fever_factool_map_search_filter_op.py",
}


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def fetch(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=3) as response:
        return response.read()


def free_port(port):
    with socket.socket() as sock:
        try:
            sock.bind(("0.0.0.0", port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} is occupied. Stop the existing server first.") from exc


class Process:
    def __init__(self, command, env, log):
        self.log = log.open("w")
        self.proc = subprocess.Popen(command, cwd=ROOT, env=env,
                                     stdout=self.log, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        self.path = log

    def stop(self):
        # Signal the group even if its parent exited: CUDA subprocesses may remain.
        try:
            os.killpg(self.proc.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            # Give the parent time to handle TERM and reap it before probing.
            try:
                self.proc.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(self.proc.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.2)
        try:
            os.killpg(self.proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        self.proc.wait()
        self.log.close()

    def ready(self, port, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"Service exited ({self.proc.returncode}); see {self.path}")
            try:
                fetch(f"http://127.0.0.1:{port}/health")
                return
            except Exception:
                time.sleep(1)
        raise TimeoutError(f"Service startup timed out; see {self.path}")


def count_input(path):
    path = Path(path)
    if path.is_dir():
        return len(list(path.glob("*.txt")))
    if path.suffix == ".csv":
        with path.open(newline="", encoding="utf-8-sig") as f:
            return sum(1 for _ in csv.DictReader(f))
    return None


def client_main():
    """Run the original client unchanged, capturing its complete HTTP response."""
    import requests

    name, output, model, port = sys.argv[2:]
    output = Path(output)
    original_post = requests.post

    def post(url, *args, **kwargs):
        semantic = url.rstrip("/").endswith("/v1/semantic/query")
        if semantic:
            payload = kwargs.get("json", {})
            save(output / "request.json", payload)
            save(output / "input.json", {
                "data_path": payload.get("data_path"),
                "num_input_rows": count_input(payload["data_path"]),
            })
        started = time.perf_counter()
        response = original_post(url, *args, **kwargs)
        if semantic:
            save(output / "http.json", {"status_code": response.status_code,
                                        "client_latency_sec": time.perf_counter() - started})
            (output / "response.json").write_text(response.text)
        return response

    requests.post = post
    sys.path.insert(0, str(ROOT / "vllm/kalypso/benchmark"))
    sys.argv = [CLIENTS[name], "--model-name", model, "--port", port]
    runpy.run_path(str(ROOT / "vllm/kalypso/benchmark" / CLIENTS[name]), run_name="__main__")


def report(directory, rows, config):
    save(directory / "report.json", {"config": config, "benchmarks": rows})
    lines = [f"# Kalypso: {directory.name}", "",
             "Times measure the semantic query request, excluding server startup.",
             "No accuracy scoring. Prefix caching is enabled; repetitions may reuse KV cache.",
             "Cluster includes leader inference plus one remote worker (two engines).", "",
             "| Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(k, "—")) for k in
                     ("benchmark", "repeat", "status", "num_input_rows", "num_output_rows",
                      "latency_sec", "client_latency_sec")) + " |")
    for row in rows:
        if row.get("error"):
            lines.extend(["", f"- {row['benchmark']} ({row['repeat']}): {row['error']}"])
    (directory / "report.md").write_text("\n".join(lines) + "\n")


def copy_command(archive, args):
    connection = os.environ.get("SSH_CONNECTION", "").split()
    host = args.ssh_host or "POD_PUBLIC_IP"
    port = args.ssh_port or "EXTERNAL_SSH_PORT"
    if not args.ssh_host and connection:
        print("RunPod may map a different external IP/port; use Connect → SSH over exposed TCP.")
    source = f"{args.ssh_user}@{host}:{shlex.quote(str(archive))}"
    print("\nRun on your LOCAL machine to download the results:")
    print(f"scp -P {shlex.quote(str(port))} {shlex.quote(source)} ./")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-0.5B-Instruct")
    parser.add_argument("--gpus", nargs=2, default=["0", "1"], metavar=("LEADER", "WORKER"))
    parser.add_argument("--sample", action="store_true", help="Use bundled samples; default: full datasets")
    parser.add_argument("--benchmarks", nargs="+", choices=CLIENTS, default=list(CLIENTS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--worker-port", type=int, default=8001)
    parser.add_argument("--startup-timeout", type=float, default=1200)
    parser.add_argument("--benchmark-timeout", type=float, default=7200)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--ssh-host", help="Public SSH IP from RunPod Connect")
    parser.add_argument("--ssh-port", type=int, help="External mapped SSH port from RunPod Connect")
    parser.add_argument("--ssh-user", default="root")
    args = parser.parse_args()
    if args.repeats < 1 or min(args.startup_timeout, args.benchmark_timeout) <= 0:
        parser.error("Repeats and timeouts must be positive")
    if args.gpus[0] == args.gpus[1]:
        parser.error("Two distinct GPU IDs/UUIDs are required")
    if args.port == args.worker_port or not all(0 < p < 65536 for p in (args.port, args.worker_port)):
        parser.error("Server ports must be distinct and between 1 and 65535")
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("GPU memory utilization must be between 0 and 1")
    import requests  # Fail before starting servers if client dependencies are absent.
    del requests
    for port in (args.port, args.worker_port):
        free_port(port)
    inventory = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader"
    ], text=True)
    available = {field.strip() for line in inventory.splitlines() for field in line.split(",")[:2]}
    if not set(args.gpus) <= available:
        parser.error(f"GPU IDs/UUIDs not available:\n{inventory}")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = args.output_dir.resolve() / f"runpod-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "output_dir": str(output), "gpu_inventory": inventory,
              "python": sys.executable, "started_utc": stamp}
    for key, command in (("git_revision", ["git", "rev-parse", "HEAD"]),
                         ("git_status", ["git", "status", "--short"])):
        config[key] = subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    save(output / "config.json", config)
    base = dict(os.environ, MODEL=args.model, GPU_MEMORY_UTILIZATION=str(args.gpu_memory_utilization),
                FINAL_BENCHMARK="0" if args.sample else "1", PYTHONUNBUFFERED="1",
                HOST="127.0.0.1", VLLM_ENABLE_V1_MULTIPROCESSING="0")
    # Reject inherited path overrides: both scenarios must use the selected vendored data.
    for key in ("MEDEC_CSV", "CONTRACT_NLI_CONTRACT_DIR", "CONTRACT_NLI_HYPOTHESIS_DIR",
                "BIODEX_ARTICLE_DIR", "BIODEX_REACTION_DIR", "FEVER_CLAIMS_CSV"):
        base.pop(key, None)
    flags = ["--max-model-len", str(args.max_model_len), "--tensor-parallel-size", "1"]
    all_rows = []
    interrupted = False
    try:
        for scenario in ("single_gpu", "cluster_1w"):
            directory = output / scenario
            directory.mkdir()
            rows, processes = [], []
            scenario_error = None
            try:
                def start(command, env, log, port):
                    free_port(port)
                    process = Process(command, env, directory / log)
                    processes.append(process)
                    process.ready(port, args.startup_timeout)
                    return process

                print(f"\nStarting {scenario}: GPU {args.gpus[0]}" +
                      (f" + GPU {args.gpus[1]}" if scenario == "cluster_1w" else ""), flush=True)
                if scenario == "cluster_1w":
                    start(["bash", "tools/serve_gpu.sh", *flags],
                          dict(base, CUDA_VISIBLE_DEVICES=args.gpus[1], PORT=str(args.worker_port)),
                          "worker.log", args.worker_port)
                leader_cmd = ["bash", "tools/serve_gpu.sh", *flags]
                if scenario == "cluster_1w":
                    leader_cmd += ["--workers", f"127.0.0.1:{args.worker_port}"]
                start(leader_cmd, dict(base, CUDA_VISIBLE_DEVICES=args.gpus[0], PORT=str(args.port)),
                      "leader.log", args.port)
                for name in args.benchmarks:
                    blocked = None
                    if name == "biodex" and not scenario_error:
                        host = base.get("BIODEX_ICP_ADDRESS", "127.0.0.1")
                        port = int(base.get("BIODEX_ICP_PORT", "8080"))
                        try:
                            try:
                                health = json.loads(fetch(f"http://{host}:{port}/health"))
                            except Exception:
                                if host not in ("127.0.0.1", "localhost"):
                                    raise RuntimeError("External BioDEX ICP service is unavailable")
                                start([sys.executable, "vllm/kalypso/icp/vector_service.py", "--port", str(port)],
                                      dict(base, CUDA_VISIBLE_DEVICES=""), "biodex-icp.log", port)
                                health = json.loads(fetch(f"http://{host}:{port}/health"))
                            if health.get("backend") != "faiss":
                                raise RuntimeError("BioDEX requires the FAISS ICP backend")
                        except Exception as exc:
                            blocked = f"BioDEX ICP unavailable: {exc}. Requires faiss-cpu and sentence-transformers."
                    if name == "fever" and not scenario_error:
                        try:
                            host = base.get("FEVER_ICP_ADDRESS", "127.0.0.1")
                            port = base.get("FEVER_ICP_PORT", "8080")
                            health = json.loads(fetch(f"http://{host}:{port}/health"))
                            if health.get("backend") != "colbert":
                                raise RuntimeError("FEVER requires a separate ColBERT service with a Wikipedia index")
                            api = base.get("FEVER_CASCADE_API_BASE", "http://localhost:8004/v1")
                            models = json.loads(fetch(api.rstrip("/") + "/models"))
                            model = base.get("FEVER_CASCADE_MODEL", "meta-llama/Llama-3.1-8B-Instruct")
                            if model not in {item["id"] for item in models["data"]}:
                                raise RuntimeError(f"Cascade server does not serve {model}")
                        except Exception as exc:
                            blocked = f"FEVER prerequisites unavailable: {exc}. Configure FEVER_ICP_ADDRESS/PORT and FEVER_CASCADE_API_BASE/MODEL."
                    for repeat in range(1, args.repeats + 1):
                        row = {"scenario": scenario, "benchmark": name, "repeat": repeat, "status": "pending"}
                        rows.append(row)
                        if scenario_error or blocked:
                            row.update(status="blocked", error=scenario_error or blocked)
                        else:
                            run_dir = directory / f"{name}-{repeat:02}"
                            run_dir.mkdir()
                            print(f"[{scenario}] {name} {repeat}/{args.repeats}", flush=True)
                            process = Process([sys.executable, str(ROOT / "runpod.py"), "--_client", name,
                                               str(run_dir), args.model, str(args.port)], base, run_dir / "client.log")
                            try:
                                deadline = time.monotonic() + args.benchmark_timeout
                                heartbeat = time.monotonic() + 30
                                while process.proc.poll() is None:
                                    if any(p.proc.poll() is not None for p in processes):
                                        raise RuntimeError("A server/service exited; inspect service logs")
                                    if time.monotonic() >= deadline:
                                        raise TimeoutError("Benchmark timeout; servers will be stopped")
                                    if time.monotonic() >= heartbeat:
                                        print(f"[{scenario}] {name} still running; log: {run_dir / 'client.log'}", flush=True)
                                        heartbeat = time.monotonic() + 30
                                    time.sleep(0.5)
                                if process.proc.returncode:
                                    raise RuntimeError(f"Client exited {process.proc.returncode}; see {run_dir / 'client.log'}")
                                response = json.loads((run_dir / "response.json").read_text())
                                row.update(json.loads((run_dir / "http.json").read_text()))
                                row.update(json.loads((run_dir / "input.json").read_text()))
                                row.update(status="ok", latency_sec=response["latency_sec"],
                                           num_output_rows=response["num_output_rows"],
                                           request_id=response["request_id"])
                            except Exception as exc:
                                row.update(status="failed", error=str(exc))
                                scenario_error = "Scenario stopped after a failed benchmark to avoid outstanding requests"
                            finally:
                                process.stop()
                        print(f"[{scenario}] {name}: {row['status']} " + str(row.get("latency_sec", row.get("error", ""))), flush=True)
                        report(directory, rows, config)
            except Exception as exc:
                rows.append({"scenario": scenario, "benchmark": "startup", "repeat": 0,
                             "status": "failed", "error": str(exc)})
                print(f"[{scenario}] ERROR: {exc}", flush=True)
            finally:
                for process in reversed(processes):
                    process.stop()
                for row in rows:
                    if row["status"] == "pending":
                        row.update(status="interrupted", error="Execution interrupted")
                report(directory, rows, config)
                all_rows.extend(rows)
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted; owned servers stopped and partial results saved.")
    finally:
        report(output, all_rows, config)
        comparison = ["# Single GPU vs leader + worker", "",
                      "Ratio = single GPU seconds / cluster seconds. Greater than 1 means faster cluster.",
                      "Compare output counts too: different outputs can mean different amounts of work.", "",
                      "| Benchmark | Repeat | Single seconds | Cluster seconds | Ratio | Outputs single / cluster |",
                      "| --- | --- | --- | --- | --- | --- |"]
        for row in all_rows:
            if row["scenario"] != "single_gpu" or row["status"] != "ok":
                continue
            peer = next((r for r in all_rows if r["scenario"] == "cluster_1w"
                         and r["benchmark"] == row["benchmark"] and r["repeat"] == row["repeat"]
                         and r["status"] == "ok"), None)
            if peer and peer["latency_sec"] > 0:
                ratio = row["latency_sec"] / peer["latency_sec"]
                comparison.append(f"| {row['benchmark']} | {row['repeat']} | {row['latency_sec']} | "
                                  f"{peer['latency_sec']} | {ratio:.3f} | "
                                  f"{row['num_output_rows']} / {peer['num_output_rows']} |")
        (output / "comparison.md").write_text("\n".join(comparison) + "\n")
        import tarfile
        archive = Path(str(output) + ".tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(output, arcname=output.name)
        print(f"\nReports: {output}\nArchive: {archive}")
        copy_command(archive, args)
    return 130 if interrupted else (1 if any(r["status"] != "ok" for r in all_rows) else 0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_client":
        client_main()
    else:
        def interrupted_signal(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted_signal)
        sys.exit(main())
