#!/usr/bin/env python3
"""Run bounded Kalypso benchmark suites on one GPU and/or a leader + worker.

Run with the Python environment installed by tools/setup_runpod.sh.
Only processes created by this script are stopped. See --help and
docker/runpod/README.md for external FEVER prerequisites.
"""
from __future__ import annotations

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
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


SUITES = {"short": ["medec"], "large": ["medec", "contract-nli", "biodex"], "all": list(CLIENTS)}
DEFAULT_TIMEOUTS = {"medec": 900, "contract-nli": 3600, "biodex": 3600, "fever": 3600}
PROFILES = {
    "a40-7b": dict(model="Qwen/Qwen2.5-7B-Instruct", max_num_seqs=128,
                   max_num_batched_tokens=16384, max_model_len=32768,
                   gpu_memory_utilization=0.95, icp_gpu="cpu"),
    "a40-0.5b": dict(model="Qwen/Qwen2.5-0.5B-Instruct", max_num_seqs=128,
                     max_num_batched_tokens=8192, max_model_len=32768,
                     gpu_memory_utilization=0.7, icp_gpu="auto"),
}


class BudgetExceeded(TimeoutError):
    """The total experiment budget expired; cleanup must still run."""


class RunBudget:
    def __init__(self, seconds=None):
        self.deadline = time.monotonic() + seconds if seconds is not None else None

    def check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise BudgetExceeded("Total experiment budget exhausted")


def estimate_plan(args):
    history = json.loads((ROOT / "tools/runpod_estimates.json").read_text())
    calibration = history["calibration"]
    applicable = not args.sample and all(getattr(args, key) == calibration[key] for key in (
        "model", "max_num_seqs", "max_num_batched_tokens", "max_model_len", "gpu_memory_utilization"))
    rows, unknown = [], []
    subtotal = [0.0, 0.0]
    startup = [0.0, 0.0]
    for scenario in args.scenarios:
        for i, value in enumerate(calibration["startup_seconds_per_engine"]):
            startup[i] += value * (2 if scenario == "cluster_1w" else 1)
        for name in args.benchmarks:
            historical = history["benchmarks"][name]
            seconds = historical.get(scenario, {}).get("seconds") if applicable else None
            row = {"scenario": scenario, "benchmark": name, "kind": historical["kind"] if applicable else "uncalibrated",
                   "seconds_per_request": seconds, "repeats": args.repeats,
                   "timeout_seconds": args.timeouts[name],
                   "basis": historical["basis"] if applicable else "No completed measurement for this configuration; historical 0.5B timings do not apply."}
            if seconds:
                for i, value in enumerate(seconds):
                    subtotal[i] += value * args.repeats
            else:
                unknown.append(f"{scenario}/{name}")
            rows.append(row)
    return {"calibration": calibration, "applicable_to_configuration": applicable,
            "gpu_verified": False, "benchmarks": rows,
            "startup_seconds": startup if applicable else None,
            "known_request_subtotal_seconds": subtotal,
            "total_seconds": [subtotal[i] + startup[i] for i in (0, 1)] if applicable and not unknown else None,
            "unknown_benchmarks": unknown, "total_budget_seconds": args.total_timeout,
            "notes": "Historical calibration: A40 + Qwen2.5-0.5B at 0.7 memory. The 7B profile has no measured ETA. Time limits are spending budgets, not completion estimates. Cleanup, restart and initial model downloads add time."}


def print_estimate(plan):
    print("A40 runtime estimate (seconds per request; startup excluded):")
    for row in plan["benchmarks"]:
        seconds = row["seconds_per_request"]
        duration = f"{seconds[0]:g}–{seconds[1]:g} s" if seconds else "unknown"
        print(f"  {row['scenario']}/{row['benchmark']}: {duration} ({row['kind']}); cap {row['timeout_seconds']:g} s")
    if plan["total_seconds"]:
        print("Estimated selected-suite total including startup: " +
              "–".join(f"{s / 60:.1f}" for s in plan["total_seconds"]) + " min")
    else:
        print("Full-suite completion time is unknown; missing timings: " + ", ".join(plan["unknown_benchmarks"]))
    print(plan["notes"])
    if not plan["applicable_to_configuration"]:
        print("Configuration differs from calibration; numeric request estimates suppressed.")
    if plan["total_budget_seconds"]:
        print(f"Total work budget: {plan['total_budget_seconds'] / 60:g} min; process cleanup follows.")


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def fetch(url):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(url, timeout=3) as response:
        return response.read()


METRIC_PREFIXES = ("kalypso:", "vllm:")


def parse_metrics(text):
    """Sum every sample of one metric name across its label sets."""
    values = {}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        try:
            sample, raw = line.rsplit(" ", 1)
            value = float(raw)
        except ValueError:
            continue
        name = sample.split("{", 1)[0]
        values[name] = values.get(name, 0.0) + value
    return values


def snapshot_metrics(ports):
    """Read /metrics from each engine; a failure is kept per port, not raised."""
    snapshot = {}
    for port in ports:
        try:
            snapshot[str(port)] = parse_metrics(
                fetch(f"http://127.0.0.1:{port}/metrics").decode("utf-8", "replace"))
        except Exception as exc:
            snapshot[str(port)] = {"error": str(exc)}
    return snapshot


def metric_deltas(before, after):
    """Counter changes for one repeat. A restarted engine has no useful delta."""
    deltas = {}
    for port, values in after.items():
        previous = before.get(port, {})
        if "error" in values or "error" in previous:
            deltas[port] = {"error": values.get("error") or previous.get("error")}
            continue
        deltas[port] = {name: value - previous.get(name, 0.0)
                        for name, value in values.items()
                        if name.startswith(METRIC_PREFIXES)}
    return deltas


def free_port(port):
    with socket.socket() as sock:
        # A stopped HTTP server can leave TIME_WAIT sockets on this port.
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("0.0.0.0", port))
        except OSError as exc:
            raise RuntimeError(f"Port {port} is occupied. Stop the existing server first.") from exc


class Process:
    def __init__(self, command, env, log):
        self.log = log.open("w")
        try:
            self.proc = subprocess.Popen(command, cwd=ROOT, env=env,
                                         stdout=self.log, stderr=subprocess.STDOUT,
                                         start_new_session=True)
        except BaseException:
            self.log.close()
            raise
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

    def ready(self, port, timeout, budget=None):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if budget is not None:
                budget.check()
            if self.proc.poll() is not None:
                raise RuntimeError(f"Service exited ({self.proc.returncode}); see {self.path}")
            try:
                fetch(f"http://127.0.0.1:{port}/health")
                return
            except Exception:
                time.sleep(1)
        raise TimeoutError(f"Service startup timed out; see {self.path}")


def stop_all(processes):
    """Stop independent process groups together, so grace periods overlap."""
    if processes:
        with ThreadPoolExecutor(max_workers=len(processes)) as pool:
            futures = [pool.submit(process.stop) for process in processes]
            for future in futures:
                future.result()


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
        started_utc = dt.datetime.now(dt.timezone.utc).isoformat()
        started = time.perf_counter()
        response = original_post(url, *args, **kwargs)
        if semantic:
            save(output / "http.json", {"status_code": response.status_code,
                                        "client_latency_sec": time.perf_counter() - started,
                                        "request_started_utc": started_utc,
                                        "request_finished_utc": dt.datetime.now(dt.timezone.utc).isoformat()})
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
             "| Scenario | Benchmark | Repeat | Status | Inputs | Outputs | Server seconds | Client seconds | Elapsed seconds | Limit seconds |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for row in rows:
        lines.append("| " + " | ".join(str(row.get(k, "—")) for k in
                     ("scenario", "benchmark", "repeat", "status", "num_input_rows", "num_output_rows",
                      "latency_sec", "client_latency_sec", "elapsed_sec", "timeout_seconds")) + " |")
    for row in rows:
        if row.get("error"):
            lines.extend(["", f"- {row['benchmark']} ({row['repeat']}): {row['error']}"])
    metric_rows, metric_errors = [], []
    for row in rows:
        for port, values in (row.get("metrics") or {}).items():
            if "error" in values:
                metric_errors.append(
                    f"- {row['scenario']} {row['benchmark']} ({row['repeat']}) "
                    f"port {port}: {values['error']}")
                continue
            engine = "leader" if port == str(config.get("port")) else f"worker:{port}"
            queries = values.get("vllm:prefix_cache_queries_total", 0.0)
            hits = values.get("vllm:prefix_cache_hits_total", 0.0)
            metric_rows.append(
                "| " + " | ".join(str(value) for value in (
                    row["scenario"], row["repeat"], engine,
                    f"{values.get('kalypso:tasks_started_total', 0.0):g}",
                    f"{values.get('kalypso:tasks_completed_total', 0.0):g}",
                    f"{values.get('kalypso:task_retries_total', 0.0):g}",
                    f"{values.get('kalypso:tasks_failed_total', 0.0):g}",
                    f"{values.get('kalypso:forced_admissions_total', 0.0):g}",
                    f"{values.get('kalypso:task_queue_wait_seconds_count', 0.0):g}",
                    f"{values.get('kalypso:task_queue_wait_seconds_sum', 0.0):.3f}",
                    f"{values.get('kalypso:task_execution_seconds_sum', 0.0):.3f}",
                    f"{values.get('vllm:request_success_total', 0.0):g}",
                    f"{values.get('vllm:prompt_tokens_total', 0.0):g}",
                    f"{values.get('vllm:generation_tokens_total', 0.0):g}",
                    f"{100 * hits / queries:.1f}%" if queries else "—",
                )) + " |"
            )
    if metric_rows:
        lines += ["", "## Pipeline metrics", "",
                  "Counter changes for each repeat, summed over label sets. "
                  "The worker runs plain vLLM, so kalypso:* counters appear on the leader only.", "",
                  "| Scenario | Repeat | Engine | Tasks | Completed | Retried | Failed | "
                  "Forced | Queue waits | Queue wait s | Exec s | Requests | Prompt tok | "
                  "Gen tok | Cache hit |",
                  "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | "
                  "--- | --- | --- | --- |"]
        lines += metric_rows
    if metric_errors:
        lines += ["", "Metrics unavailable:"] + metric_errors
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
    parser.add_argument("--profile", choices=PROFILES, default="a40-7b",
                        help="Hardware starting configuration; a40-7b is not yet GPU-calibrated")
    parser.add_argument("--model", default=os.environ.get("MODEL"),
                        help="Hugging Face model ID or local path; overrides MODEL and the profile")
    parser.add_argument("--gpus", nargs=2, default=["0", "1"], metavar=("LEADER", "WORKER"))
    parser.add_argument("--sample", action="store_true", help="Use bundled samples; default: full datasets")
    parser.add_argument("--suite", choices=SUITES, default="short",
                        help="short: MEDEC; large: MEDEC, Contract-NLI, BioDEX; all: includes FEVER")
    parser.add_argument("--benchmarks", nargs="+", choices=CLIENTS, help="Overrides --suite")
    parser.add_argument("--estimate", action="store_true", help="Print estimates without GPU, network or server access")
    parser.add_argument("--total-timeout", type=float, help="Global work budget in seconds, including startup")
    parser.add_argument("--timeout", action="append", default=[], metavar="BENCHMARK=SECONDS",
                        help="Per-benchmark override; repeat for different benchmarks")
    parser.add_argument("--fail-fast", action="store_true", help="Block remaining tests after a client failure")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("--max-num-seqs", type=int,
                        help="Concurrent sequences per GPU; A40 starting configuration")
    parser.add_argument("--max-num-batched-tokens", type=int,
                        help="Token budget per scheduler step, per GPU")
    parser.add_argument("--scenarios", nargs="+", choices=("single_gpu", "cluster_1w"),
                        default=["single_gpu", "cluster_1w"])
    parser.add_argument("--gpu-memory-utilization", type=float)
    parser.add_argument("--icp-gpu",
                        help="BioDEX embedding device: auto (leader GPU), cpu, or GPU ID/UUID")
    parser.add_argument("--icp-http-timeout", type=float, default=600,
                        help="ICP HTTP timeout, including index construction (seconds)")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--worker-port", type=int, default=8001)
    parser.add_argument("--startup-timeout", type=float, default=1200)
    parser.add_argument("--benchmark-timeout", type=float,
                        help="Fallback limit for every benchmark; default: MEDEC 900 s, others 3600 s")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--ssh-host", help="Public SSH IP from RunPod Connect")
    parser.add_argument("--ssh-port", type=int, help="External mapped SSH port from RunPod Connect")
    parser.add_argument("--ssh-user", default="root")
    args = parser.parse_args()
    for key, value in PROFILES[args.profile].items():
        if getattr(args, key) is None:
            setattr(args, key, value)
    args.benchmarks = list(dict.fromkeys(args.benchmarks or SUITES[args.suite]))
    args.scenarios = list(dict.fromkeys(args.scenarios))
    args.timeouts = {name: args.benchmark_timeout if args.benchmark_timeout is not None else DEFAULT_TIMEOUTS[name]
                     for name in CLIENTS}
    for override in args.timeout:
        try:
            name, value = override.split("=", 1)
            if name not in CLIENTS:
                raise ValueError
            args.timeouts[name] = float(value)
        except ValueError:
            parser.error("Use --timeout BENCHMARK=SECONDS with a known benchmark")
    limits = [args.startup_timeout, args.icp_http_timeout, *args.timeouts.values()]
    if args.benchmark_timeout is not None:
        limits.append(args.benchmark_timeout)
    if args.total_timeout is not None:
        limits.append(args.total_timeout)
    import math
    if args.repeats < 1 or any(not math.isfinite(value) or value <= 0 for value in limits):
        parser.error("Repeats and timeouts must be positive")
    if args.icp_gpu == "auto":
        args.icp_gpu = args.gpus[0]
    elif args.icp_gpu == "cpu":
        args.icp_gpu = None
    if args.max_model_len < 1:
        parser.error("Model context length must be positive")
    if args.max_num_seqs < 1 or args.max_num_batched_tokens < args.max_num_seqs:
        parser.error("Batch token budget must be at least the positive sequence limit")
    if "cluster_1w" in args.scenarios and args.gpus[0] == args.gpus[1]:
        parser.error("Two distinct GPU IDs/UUIDs are required")
    if args.port == args.worker_port or not all(0 < p < 65536 for p in (args.port, args.worker_port)):
        parser.error("Server ports must be distinct and between 1 and 65535")
    if not 0 < args.gpu_memory_utilization < 1:
        parser.error("GPU memory utilization must be between 0 and 1")
    plan = estimate_plan(args)
    print(f"Profile: {args.profile}; model: {args.model}; memory: {args.gpu_memory_utilization:g}; "
          f"sequences: {args.max_num_seqs}; batch tokens: {args.max_num_batched_tokens}; context: {args.max_model_len}")
    print_estimate(plan)
    if args.estimate:
        return 0
    import requests  # Fail before starting servers if client dependencies are absent.
    del requests
    for port in ([args.port, args.worker_port] if "cluster_1w" in args.scenarios else [args.port]):
        free_port(port)
    inventory = subprocess.check_output([
        "nvidia-smi", "--query-gpu=index,uuid,name,memory.total", "--format=csv,noheader"
    ], text=True)
    available = {field.strip() for line in inventory.splitlines() for field in line.split(",")[:2]}
    required_gpus = args.gpus if "cluster_1w" in args.scenarios else args.gpus[:1]
    if not set(required_gpus) <= available:
        parser.error(f"GPU IDs/UUIDs not available:\n{inventory}")
    if args.icp_gpu and args.icp_gpu not in available:
        parser.error("ICP GPU ID/UUID is not available")
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = args.output_dir.resolve() / f"runpod-{stamp}"
    output.mkdir(parents=True, exist_ok=False)
    config = {**vars(args), "output_dir": str(output), "gpu_inventory": inventory,
              "python": sys.executable, "started_utc": stamp}
    for key, command in (("git_revision", ["git", "rev-parse", "HEAD"]),
                         ("git_status", ["git", "status", "--short"])):
        config[key] = subprocess.run(command, cwd=ROOT, capture_output=True, text=True).stdout.strip()
    selected_gpu_lines = [line for line in inventory.splitlines()
                          if set(required_gpus).intersection(field.strip() for field in line.split(",")[:2])]
    plan["gpu_verified"] = all("A40" in line for line in selected_gpu_lines)
    save(output / "config.json", config)
    save(output / "estimate.json", plan)
    base = dict(os.environ, MODEL=args.model, VLLM_PYTHON=sys.executable,
                GPU_MEMORY_UTILIZATION=str(args.gpu_memory_utilization),
                FINAL_BENCHMARK="0" if args.sample else "1", PYTHONUNBUFFERED="1",
                HOST="127.0.0.1", VLLM_ENABLE_V1_MULTIPROCESSING="0",
                KALYPSO_VENV=os.environ.get("KALYPSO_VENV", sys.prefix))
    # Reject inherited path overrides: both scenarios must use the selected vendored data.
    for key in ("MEDEC_CSV", "CONTRACT_NLI_CONTRACT_DIR", "CONTRACT_NLI_HYPOTHESIS_DIR",
                "BIODEX_ARTICLE_DIR", "BIODEX_REACTION_DIR", "FEVER_CLAIMS_CSV"):
        base.pop(key, None)
    base.update(MAX_NUM_SEQS=str(args.max_num_seqs),
                MAX_NUM_BATCHED_TOKENS=str(args.max_num_batched_tokens),
                KALYPSO_ICP_HTTP_TIMEOUT=str(args.icp_http_timeout))
    flags = ["--max-model-len", str(args.max_model_len), "--tensor-parallel-size", "1",
             "--enable-chunked-prefill"]
    all_rows = []
    interrupted = False
    budget_exceeded = False
    run_started = time.monotonic()
    budget = RunBudget(args.total_timeout)
    try:
        for scenario in args.scenarios:
            budget.check()
            directory = output / scenario
            directory.mkdir()
            rows, processes, engines = [], [], []
            engine_generation = 0
            scenario_error = None
            try:
                def start(command, env, log, port):
                    budget.check()
                    free_port(port)
                    process = Process(command, env, directory / log)
                    processes.append(process)
                    started = time.monotonic()
                    try:
                        process.ready(port, args.startup_timeout, budget)
                    except BaseException:
                        process.stop()
                        processes.remove(process)
                        raise
                    config.setdefault("service_startups", []).append({
                        "scenario": scenario, "log": log, "elapsed_sec": round(time.monotonic() - started, 3)})
                    return process

                monitor = Process([
                    "nvidia-smi", "--query-gpu=timestamp,index,utilization.gpu,utilization.memory,memory.used,memory.total",
                    "--format=csv", "--loop=2", "--id=" + ",".join(required_gpus),
                ], base, directory / "gpu.csv")
                processes.append(monitor)
                print(f"\nStarting {scenario}: GPU {args.gpus[0]}" +
                      (f" + GPU {args.gpus[1]}" if scenario == "cluster_1w" else ""), flush=True)
                def stop_engines():
                    stop_all(engines)
                    for engine in engines:
                        processes.remove(engine)
                    engines.clear()

                def ensure_engines():
                    nonlocal engine_generation
                    if engines:
                        return
                    budget.check()
                    engine_generation += 1
                    suffix = "" if engine_generation == 1 else f"-restart-{engine_generation}"
                    if scenario == "cluster_1w":
                        engines.append(start(["bash", "tools/serve_gpu.sh", *flags],
                                             dict(base, CUDA_VISIBLE_DEVICES=args.gpus[1], PORT=str(args.worker_port)),
                                             f"worker{suffix}.log", args.worker_port))
                    command = ["bash", "tools/serve_gpu.sh", *flags]
                    if scenario == "cluster_1w":
                        command += ["--workers", f"127.0.0.1:{args.worker_port}"]
                    engines.append(start(command, dict(base, CUDA_VISIBLE_DEVICES=args.gpus[0], PORT=str(args.port)),
                                         f"leader{suffix}.log", args.port))

                for name in args.benchmarks:
                    budget.check()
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
                                      dict(base, CUDA_VISIBLE_DEVICES=args.icp_gpu or ""), "biodex-icp.log", port)
                                health = json.loads(fetch(f"http://{host}:{port}/health"))
                            if health.get("backend") != "faiss":
                                raise RuntimeError("BioDEX requires the FAISS ICP backend")
                        except BudgetExceeded:
                            raise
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
                        except BudgetExceeded:
                            raise
                        except Exception as exc:
                            blocked = f"FEVER prerequisites unavailable: {exc}. Configure FEVER_ICP_ADDRESS/PORT and FEVER_CASCADE_API_BASE/MODEL."
                    for repeat in range(1, args.repeats + 1):
                        budget.check()
                        row = {"scenario": scenario, "benchmark": name, "repeat": repeat, "status": "pending",
                               "timeout_seconds": args.timeouts[name]}
                        rows.append(row)
                        if scenario_error or blocked:
                            row.update(status="blocked", error=scenario_error or blocked)
                        else:
                            ensure_engines()
                            row["engine_generation"] = engine_generation
                            ports = [args.port] + ([args.worker_port] if scenario == "cluster_1w" else [])
                            metrics_before = snapshot_metrics(ports)
                            run_dir = directory / f"{name}-{repeat:02}"
                            run_dir.mkdir()
                            print(f"[{scenario}] {name} {repeat}/{args.repeats}", flush=True)
                            started = time.monotonic()
                            process = Process([sys.executable, str(ROOT / "runpod.py"), "--_client", name,
                                               str(run_dir), args.model, str(args.port)], base, run_dir / "client.log")
                            try:
                                deadline = time.monotonic() + args.timeouts[name]
                                heartbeat = time.monotonic() + 30
                                while process.proc.poll() is None:
                                    budget.check()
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
                            except BudgetExceeded:
                                row.update(status="budget_exceeded", error="Total experiment budget exhausted")
                                raise
                            except Exception as exc:
                                row.update(status="timeout" if isinstance(exc, TimeoutError) else "failed", error=str(exc))
                                if args.fail_fast:
                                    scenario_error = "Scenario stopped after a failed benchmark (--fail-fast)"
                            finally:
                                row["elapsed_sec"] = round(time.monotonic() - started, 3)
                                metrics_after = snapshot_metrics(ports)
                                save(run_dir / "metrics_before.json", metrics_before)
                                save(run_dir / "metrics_after.json", metrics_after)
                                row["metrics"] = metric_deltas(metrics_before, metrics_after)
                                process.stop()
                                if (run_dir / "input.json").exists():
                                    row.update(json.loads((run_dir / "input.json").read_text()))
                                if row["status"] != "ok":
                                    stop_engines()
                        print(f"[{scenario}] {name}: {row['status']} " + str(row.get("latency_sec", row.get("error", ""))), flush=True)
                        report(directory, rows, config)
            except BudgetExceeded:
                budget_exceeded = True
                raise
            except Exception as exc:
                for row in rows:
                    if row["status"] == "pending":
                        row.update(status="failed", error=str(exc))
                rows.append({"scenario": scenario, "benchmark": "startup", "repeat": 0,
                             "status": "failed", "error": str(exc)})
                print(f"[{scenario}] ERROR: {exc}", flush=True)
            finally:
                stop_all(processes)
                for row in rows:
                    if row["status"] == "pending":
                        row.update(status="budget_exceeded" if budget_exceeded else "interrupted", error="Execution stopped before client completion")
                report(directory, rows, config)
                all_rows.extend(rows)
    except BudgetExceeded:
        budget_exceeded = True
        print("Total budget exhausted; owned servers stopped and partial results saved.")
    except KeyboardInterrupt:
        interrupted = True
        print("Interrupted; owned servers stopped and partial results saved.")
    finally:
        config["elapsed_total_sec"] = round(time.monotonic() - run_started, 3)
        config["finished_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        config["stop_reason"] = "total_timeout" if budget_exceeded else "interrupted" if interrupted else "finished"
        for scenario in args.scenarios:
            directory = output / scenario
            directory.mkdir(exist_ok=True)
            for name in args.benchmarks:
                for repeat in range(1, args.repeats + 1):
                    if not any(r["scenario"] == scenario and r["benchmark"] == name and r["repeat"] == repeat for r in all_rows):
                        all_rows.append({"scenario": scenario, "benchmark": name, "repeat": repeat,
                                         "status": "budget_exceeded" if budget_exceeded else "interrupted" if interrupted else "blocked",
                                         "timeout_seconds": args.timeouts[name], "error": "Benchmark was not started"})
            report(directory, [r for r in all_rows if r["scenario"] == scenario], config)
        save(output / "config.json", config)
        report(output, all_rows, config)
        comparison = ["# Single GPU vs leader + worker", "",
                      "Ratio = single GPU seconds / cluster seconds. Greater than 1 means faster cluster.",
                      "Compare output counts too: different outputs can mean different amounts of work.", "",
                      "| Benchmark | Repeat | Single seconds | Cluster seconds | Ratio | Outputs single / cluster | Same output count? |",
                      "| --- | --- | --- | --- | --- | --- | --- |"]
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
                                  f"{row['num_output_rows']} / {peer['num_output_rows']} | "
                                  f"{'yes' if row['num_output_rows'] == peer['num_output_rows'] else 'NO'} |")
        (output / "comparison.md").write_text("\n".join(comparison) + "\n")
        import tarfile
        archive = Path(str(output) + ".tar.gz")
        with tarfile.open(archive, "w:gz") as tar:
            tar.add(output, arcname=output.name)
        print(f"\nReports: {output}\nArchive: {archive}")
        copy_command(archive, args)
    return 124 if budget_exceeded else 130 if interrupted else (1 if any(r["status"] != "ok" for r in all_rows) else 0)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--_client":
        client_main()
    else:
        def interrupted_signal(*_):
            raise KeyboardInterrupt
        signal.signal(signal.SIGTERM, interrupted_signal)
        sys.exit(main())
