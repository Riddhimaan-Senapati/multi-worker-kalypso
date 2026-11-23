#!/usr/bin/env python3
"""Run the Contract-NLI benchmark under several Kalypso coordinators on CPU.

For each repeat and configuration this script starts fresh engines, waits
for /health, snapshots every engine's /metrics, sends the Contract-NLI
query built by the benchmark client, snapshots /metrics again and stops the
engines. Repeats are interleaved (C0 C1 ... then C0 C1 ... again) so slow
drift on the machine affects every configuration alike.

    python tools/kalypso_bench/run_matrix.py --contracts 3 --repeats 1
    python tools/kalypso_bench/run_matrix.py --configs C0 C1 C2 C3 --repeats 3

Summarize the output folder with tools/kalypso_bench/summarize.py.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BENCH_DIR = ROOT / "vllm/kalypso/benchmark"
SAMPLE_ROOT = BENCH_DIR / "sample_data/contract-nli"
FULL_ZIP = ROOT / "data/full/contract-nli.zip"
FULL_ROOT = ROOT / "data/full/contract-nli"
MODEL = os.environ.get("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")

LEADER_PORT = 8000
WORKER_PORTS = (8001, 8002)

# id: (directory name, coordinator or None for one engine, remote workers)
CONFIGS = {
    "C0": ("C0_single", None, 0),
    "C1": ("C1_round_robin_1w", "round_robin", 1),
    "C2": ("C2_affinity_hash_1w", "affinity_hash", 1),
    "C3": ("C3_cost_aware_1w", "cost_aware", 1),
    "C4": ("C4_round_robin_2w", "round_robin", 2),
    "C5": ("C5_affinity_hash_2w", "affinity_hash", 2),
    "C6": ("C6_cost_aware_2w", "cost_aware", 2),
    "C7": ("C7_lmetric_1w", "lmetric", 1),
    "C8": ("C8_lmetric_2w", "lmetric", 2),
}


def log(message: str) -> None:
    print(f"[{dt.datetime.now():%H:%M:%S}] {message}", flush=True)


# Data preparation

def contract_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.txt"), key=lambda p: int(p.stem))


def prepare_data(args, out_dir: Path) -> dict:
    """Copy the selected contracts and hypotheses into out_dir/data so the
    exact inputs are kept with the results."""
    if args.source == "full":
        if not FULL_ROOT.exists():
            log(f"Extracting {FULL_ZIP.name}")
            with zipfile.ZipFile(FULL_ZIP) as archive:
                archive.extractall(FULL_ZIP.parent)
        source = FULL_ROOT
    else:
        source = SAMPLE_ROOT

    contracts = contract_files(source / "contracts")
    hypotheses = contract_files(source / "hypotheses")
    skipped = []
    if args.max_contract_tokens:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(MODEL)
        kept = []
        # With --contracts N the loop stops once N contracts are kept, so
        # "skipped" lists only the long contracts seen before that point, not
        # every contract over the limit. This avoids tokenizing the whole
        # full dataset when only a few contracts are needed.
        for path in contracts:
            n = len(tokenizer.encode(path.read_text(encoding="utf-8")))
            (kept if n <= args.max_contract_tokens else skipped).append(path)
            if args.contracts and len(kept) == args.contracts:
                break
        contracts = kept
    if args.contracts:
        contracts = contracts[: args.contracts]
    if args.hypotheses:
        hypotheses = hypotheses[: args.hypotheses]

    data = out_dir / "data"
    for name, files in (("contracts", contracts), ("hypotheses", hypotheses)):
        (data / name).mkdir(parents=True, exist_ok=True)
        for path in files:
            shutil.copy2(path, data / name / path.name)
    return {
        "source": args.source,
        "contract_dir": str(data / "contracts"),
        "hypothesis_dir": str(data / "hypotheses"),
        "contracts": [p.stem for p in contracts],
        "hypotheses": [p.stem for p in hypotheses],
        "skipped_over_token_limit": [p.stem for p in skipped],
    }


def build_payload(data: dict) -> dict:
    """Build the query with the benchmark client's own builder and prompts."""
    # The client imports its sibling modules (scenarios, cli_utils) by bare name,
    # so it is importable only once BENCH_DIR is on sys.path. Keep this import
    # here: at the top of the file it runs before the path is set and fails.
    sys.path.insert(0, str(BENCH_DIR))
    import client_contract_nli_filter_join_map as client  # pyright: ignore[reportMissingImports]

    return client.build_query(
        data["contract_dir"], data["hypothesis_dir"], model_name=MODEL
    ).build()


# Engines

def http_get(url: str, timeout: float = 2.0) -> str | None:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return response.read().decode()
    except OSError:
        return None


def port_in_use(port: int) -> bool:
    return http_get(f"http://127.0.0.1:{port}/health", timeout=1) is not None or bool(
        listening_pids(port)
    )


def listening_pids(port: int) -> list[int]:
    out = subprocess.run(
        ["lsof", "-nP", f"-iTCP:{port}", "-sTCP:LISTEN", "-t"],
        capture_output=True, text=True,
    ).stdout
    return [int(pid) for pid in out.split()]


def start_engines(config: str, args, log_path: Path):
    _, coordinator, workers = CONFIGS[config]
    env = dict(
        os.environ,
        OMP_NUM_THREADS=str(args.threads),
        NO_COLOR="1",
        PYTHONUNBUFFERED="1",
        PORT=str(LEADER_PORT),
        MODEL=MODEL,
    )
    common = ["--max-model-len", str(args.max_model_len)]
    if coordinator is None:
        command = ["bash", "tools/serve_cpu.sh", *common]
    else:
        env["WORKER_PORTS"] = " ".join(str(p) for p in WORKER_PORTS[:workers])
        command = [
            "bash", "tools/start_cluster_2w.sh", *common,
            "--kalypso-coordinator", coordinator,
        ]
    ports = [LEADER_PORT, *WORKER_PORTS[:workers]]
    log_file = log_path.open("w")
    process = subprocess.Popen(
        command, cwd=ROOT, env=env, stdout=log_file, stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    return process, log_file, ports, command


def wait_healthy(process, ports: list[int], timeout: float) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            return False
        if all(http_get(f"http://127.0.0.1:{p}/health", 1) is not None for p in ports):
            return True
        time.sleep(2)
    return False


def stop_engines(process, log_file, ports: list[int]) -> None:
    """SIGTERM the launcher's session; the cluster script's trap stops its
    children. Anything still listening afterwards is killed by port."""
    try:
        os.killpg(process.pid, signal.SIGTERM)
    except ProcessLookupError:
        pass
    try:
        process.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline and any(listening_pids(p) for p in ports):
        time.sleep(1)
    for port in ports:
        for pid in listening_pids(port):
            log(f"Killing leftover pid {pid} on port {port}")
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    log_file.close()


class SleepWatch:
    """Detect machine sleep while a query runs. A thread wakes every second;
    a wall-clock jump much larger than that means the process was suspended,
    which makes the run's timing meaningless."""

    def __init__(self, threshold: float = 5.0):
        self.threshold = threshold
        self.slept_sec = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        last = time.time()
        while not self._stop.wait(1.0):
            now = time.time()
            if now - last > 1.0 + self.threshold:
                self.slept_sec += now - last - 1.0
            last = now

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()


# Metrics

def snapshot(ports: list[int]) -> dict[str, dict[str, float]]:
    """Sum every vllm:* sample per metric name (across labels) per engine."""
    result = {}
    for port in ports:
        text = http_get(f"http://127.0.0.1:{port}/metrics", timeout=5) or ""
        values: dict[str, float] = {}
        for line in text.splitlines():
            if not line.startswith("vllm:"):
                continue
            name = line.split("{", 1)[0].split(" ", 1)[0]
            try:
                values[name] = values.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
            except ValueError:
                continue
        result[str(port)] = values
    return result


# One run

def run_once(config: str, repeat: int, args, payload: dict, out_dir: Path) -> dict:
    run_dir = out_dir / CONFIGS[config][0] / f"contract-nli-{repeat:02d}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "request.json").write_text(json.dumps(payload, indent=2))
    record = {
        "config": config, "config_name": CONFIGS[config][0],
        "coordinator": CONFIGS[config][1], "workers": CONFIGS[config][2],
        "repeat": repeat, "status": "failed",
        "error": "interrupted before the query finished",
    }

    busy = [p for p in (LEADER_PORT, *WORKER_PORTS) if port_in_use(p)]
    if busy:
        record["error"] = f"ports already in use: {busy}"
        (run_dir / "run.json").write_text(json.dumps(record, indent=2))
        raise SystemExit(f"Ports {busy} are in use; stop other servers first.")

    process, log_file, ports, command = start_engines(config, args, run_dir / "engines.log")
    record.update(ports=ports, command=command)
    started = time.monotonic()
    try:
        if not wait_healthy(process, ports, args.startup_timeout):
            record["error"] = "engines did not become healthy (see engines.log)"
            return record
        record["startup_sec"] = round(time.monotonic() - started, 1)

        before = snapshot(ports)
        request = urllib.request.Request(
            f"http://127.0.0.1:{LEADER_PORT}/v1/semantic/query",
            data=json.dumps(payload).encode(),
            headers={"Content-Type": "application/json"},
        )
        t0 = time.monotonic()
        record.pop("error")
        with SleepWatch() as sleep_watch:
            try:
                with urllib.request.urlopen(request, timeout=args.run_timeout) as response:
                    body = response.read().decode()
                record["http_status"] = 200
            except urllib.error.HTTPError as error:
                body = error.read().decode(errors="replace")
                record["http_status"] = error.code
            except OSError as error:
                body = ""
                record["error"] = f"request failed: {error!r}"
            finally:
                if "http_status" not in record and "error" not in record:
                    record["error"] = "interrupted during the query"
        record["client_latency_sec"] = round(time.monotonic() - t0, 3)
        record["slept_sec"] = round(sleep_watch.slept_sec, 1)
        after = snapshot(ports)

        (run_dir / "metrics_before.json").write_text(json.dumps(before, indent=2))
        (run_dir / "metrics_after.json").write_text(json.dumps(after, indent=2))
        if body:
            (run_dir / "response.json").write_text(body)
        if record.get("http_status") == 200:
            response = json.loads(body)
            record.update(
                status="ok",
                server_latency_sec=response.get("latency_sec"),
                num_output_rows=response.get("num_output_rows"),
            )
            # A valid answer (nothing matched), so the run still counts, but
            # if every config returns 0 rows the query is likely broken.
            if not record["num_output_rows"]:
                record["warning"] = "query returned 0 output rows"
        elif "error" not in record:
            record["error"] = f"HTTP {record.get('http_status')}: {body[:500]}"
        if record["slept_sec"] > 0:
            record["status"] = "invalid"
            record["error"] = (f"machine slept for about {record['slept_sec']:.0f} s "
                               "during the query; timing is not valid")
        return record
    finally:
        stop_engines(process, log_file, ports)
        (run_dir / "run.json").write_text(json.dumps(record, indent=2))


def machine_info() -> dict:
    def sysctl(key):
        out = subprocess.run(["sysctl", "-n", key], capture_output=True, text=True)
        return out.stdout.strip() or None

    def git(*cmd):
        out = subprocess.run(["git", *cmd], cwd=ROOT, capture_output=True, text=True)
        return out.stdout.strip()

    return {
        "platform": platform.platform(),
        "cpu": sysctl("machdep.cpu.brand_string"),
        "cpu_count": os.cpu_count(),
        "memory_bytes": int(sysctl("hw.memsize") or 0),
        "python": sys.version.split()[0],
        "git_revision": git("rev-parse", "HEAD"),
        "git_branch": git("branch", "--show-current"),
        "git_dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--configs", nargs="+", default=["C0", "C1", "C2", "C3"],
                        choices=list(CONFIGS))
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--source", choices=("sample", "full"), default="sample")
    parser.add_argument("--contracts", type=int, help="Use only the first N contracts")
    parser.add_argument("--hypotheses", type=int, help="Use only the first N hypotheses")
    parser.add_argument("--max-contract-tokens", type=int, default=7000,
                        help="Skip contracts longer than this (0 keeps all)")
    parser.add_argument("--threads", type=int, default=3, help="OMP threads per engine")
    parser.add_argument("--max-model-len", type=int, default=8192)
    parser.add_argument("--startup-timeout", type=float, default=600)
    parser.add_argument("--run-timeout", type=float, default=7200)
    parser.add_argument("--cooldown", type=float, default=5,
                        help="Seconds to pause between runs")
    parser.add_argument("--output-dir", type=Path,
                        default=ROOT / "results/contract-nli-mac")
    args = parser.parse_args()
    # Turn SIGTERM/SIGHUP (closed terminal, ended session) into a normal exit
    # so the current run's engines are stopped and its run.json is written.
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, lambda signum, _frame: sys.exit(128 + signum))

    out_dir = args.output_dir / dt.datetime.now().strftime("%Y%m%dT%H%M%S")
    out_dir.mkdir(parents=True)
    data = prepare_data(args, out_dir)
    payload = build_payload(data)
    (out_dir / "config.json").write_text(json.dumps({
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "model": MODEL,
        "data": data,
        "configs": {c: CONFIGS[c] for c in args.configs},
        "machine": machine_info(),
        "started": dt.datetime.now().isoformat(timespec="seconds"),
    }, indent=2))
    log(f"Output: {out_dir}")
    log("Keep the lid open and the Mac awake; runs during which it sleeps are "
        "marked invalid.")
    log(f"{len(data['contracts'])} contracts x {len(data['hypotheses'])} hypotheses, "
        f"configs {' '.join(args.configs)}, {args.repeats} repeat(s)")

    total = len(args.configs) * args.repeats
    done = 0
    for repeat in range(1, args.repeats + 1):
        for config in args.configs:
            done += 1
            log(f"Run {done}/{total}: {CONFIGS[config][0]} repeat {repeat}")
            record = run_once(config, repeat, args, payload, out_dir)
            if record["status"] == "ok":
                log(f"  ok: {record['client_latency_sec']} s, "
                    f"{record['num_output_rows']} output rows")
                if "warning" in record:
                    log(f"  WARNING: {record['warning']}")
            else:
                log(f"  FAILED: {record.get('error')}")
            time.sleep(args.cooldown)
    log(f"Finished. Summarize with: python tools/kalypso_bench/summarize.py {out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
