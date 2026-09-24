"""Launch two vLLMs and send ten fixture queries concurrently."""

import argparse
import asyncio
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import time

import httpx

REPO = Path(__file__).resolve().parents[1]
FIXTURES = REPO / "tests/kalypso/fixtures/cluster_requests"


def log(message):
    print(f"[{datetime.now():%H:%M:%S}] {message}", flush=True)


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def check_ports(ports):
    sockets = []
    try:
        for port in ports:
            if not 1 <= port <= 65535:
                raise ValueError(f"Invalid port: {port}")
            sock = socket.socket()
            sockets.append(sock)
            sock.bind(("127.0.0.1", port))
    finally:
        for sock in sockets:
            sock.close()


def require_running(processes):
    for role, process in processes.items():
        if process.poll() is not None:
            raise RuntimeError(f"{role} exited with code {process.returncode}; check its log")


async def wait_ready(client, role, url, processes, timeout):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        require_running(processes)
        try:
            response = await client.get(f"{url}/health", timeout=2)
            if response.status_code == 200:
                log(f"{role} ready: {url}")
                return
        except httpx.HTTPError:
            pass
        await asyncio.sleep(1)
    raise TimeoutError(f"{role} did not become ready within {timeout}s")


async def wait_registered(leader_log, worker_url, processes, timeout):
    deadline = time.monotonic() + timeout
    marker = f"[Kalypso leader] Health check OK for {worker_url}"
    while time.monotonic() < deadline:
        require_running(processes)
        if marker in leader_log.read_text(errors="replace"):
            log("Worker registered and leader health check passed")
            return
        await asyncio.sleep(0.5)
    raise TimeoutError("Leader never confirmed the worker as healthy")


def validate_response(body, data):
    """Check completeness/protocol, not the model's semantic accuracy."""
    if not isinstance(data, dict):
        return ["Response must be a JSON object"]
    expected_rows = len(body["records"])
    rows = data.get("results")
    if not isinstance(rows, list):
        return ["Response is missing its results list"]
    errors = []
    if data.get("num_output_rows") != expected_rows or len(rows) != expected_rows:
        errors.append(f"Expected {expected_rows} output rows")
    if any(not isinstance(row, dict) for row in rows):
        return errors + ["Each result must be an object"]
    indices = [row.get("idx") for row in rows]
    if any(type(idx) is not int for idx in indices) or sorted(indices) != list(range(expected_rows)):
        errors.append("Missing or duplicate original row indices")
    for row in rows:
        outputs = row.get("outputs")
        if not isinstance(outputs, list) or len(outputs) != len(body["ops"]):
            errors.append(f"Row {row.get('idx')} has missing operator outputs")
        elif any(
            not isinstance(item, dict)
            or not isinstance(item.get("value"), str)
            or not item["value"].strip()
            for item in outputs
        ):
            errors.append(f"Row {row.get('idx')} contains an empty/non-text output")
    return errors


async def send_request(client, gate, index, body, run_dir, url):
    await gate.wait()
    started = time.monotonic()
    response_path = run_dir / f"response{index}.json"
    report = {
        "fixture": f"request{index}.json",
        "response": str(response_path),
        "started_at": datetime.now().astimezone().isoformat(),
        "status": "failed",
    }
    log(f"Request {index:02d} sending: requests/request{index}.json")
    try:
        response = await client.post(f"{url}/v1/semantic/query", json=body)
        report["http_status"] = response.status_code
        try:
            data = response.json()
        except ValueError:
            data = {"error": "Non-JSON response", "body": response.text}
        save_json(response_path, data)
        errors = ([] if response.status_code == 200 else [f"HTTP {response.status_code}"])
        errors.extend(validate_response(body, data))
        report["errors"] = errors
        if isinstance(data, dict):
            report["request_id"] = data.get("request_id")
            report["output_rows"] = data.get("num_output_rows")
        if not errors:
            report["status"] = "passed"
    except Exception as exc:
        report["errors"] = [f"{type(exc).__name__}: {exc}"]
        save_json(response_path, {"error": report["errors"][0]})
    report["elapsed_seconds"] = round(time.monotonic() - started, 3)
    log(
        f"Request {index:02d} {report['status'].upper()} "
        f"({report['elapsed_seconds']:.1f}s) -> {response_path}"
    )
    return report


def verify_dispatch(leader_log, worker_log):
    leader_text = leader_log.read_text(errors="replace")
    worker_text = worker_log.read_text(errors="replace")
    dispatched = set(re.findall(r"Query (\w+): round-robin partition of \d+ rows across 2 nodes", leader_text))
    completed = set(re.findall(r"Query (\w+): all 2 shards finished", leader_text))
    received = set(re.findall(r"Received prepared query (\w+) shard 1", worker_text))
    worker_done = set(re.findall(r"Finished query (\w+) shard 1", worker_text))
    return {
        "passed": len(dispatched) == 10 and dispatched == completed == received == worker_done,
        "leader_dispatched": len(dispatched),
        "leader_completed": len(completed),
        "worker_received": len(received),
        "worker_completed": len(worker_done),
        "query_ids": sorted(dispatched),
    }


async def stop_processes(processes):
    # Own process groups include vLLM's engine children. Never stop existing servers.
    for role, process in reversed(list(processes.items())):
        if process.poll() is None:
            log(f"Stopping {role.lower()} (PID {process.pid})")
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    for process in processes.values():
        try:
            await asyncio.to_thread(process.wait, timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            await asyncio.to_thread(process.wait)


async def run(args):
    run_dir = Path("/tmp") / f"run_{datetime.now():%Y%m%d_%H%M%S_%f}"
    run_dir.mkdir()
    requests_dir = run_dir / "requests"
    requests_dir.mkdir()
    leader_log, worker_log = run_dir / "a.txt", run_dir / "b.txt"
    summary = {"status": "failed", "run_directory": str(run_dir), "requests": []}
    processes, handles = {}, []
    started = time.monotonic()
    log(f"Run directory: {run_dir}")
    log(f"Leader logs saved to file: {leader_log}")
    log(f"Worker logs saved to file: {worker_log}")
    leader_log.touch()
    worker_log.touch()

    def start(role, port, log_path, extra):
        env = dict(os.environ, PORT=str(port), PYTHONUNBUFFERED="1")
        env.setdefault("OMP_NUM_THREADS", "2")
        env.setdefault("VLLM_CPU_KVCACHE_SPACE", "1")
        if args.model:
            env["MODEL"] = args.model
        handle = log_path.open("w")
        handles.append(handle)
        process = subprocess.Popen(
            ["bash", str(REPO / "tools/serve_macos.sh"), *extra],
            cwd=REPO, env=env, stdout=handle, stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        processes[role] = process
        log(f"{role} started (PID {process.pid}); waiting for model readiness")

    try:
        check_ports([args.leader_port, args.worker_port])
        fixtures = []
        for index in range(1, 11):
            path = args.fixtures / f"request{index}.json"
            body = json.loads(path.read_text())
            if len(body.get("records", [])) < 2 or not body.get("ops"):
                raise ValueError(f"{path}: need at least two rows and an operator")
            if any(op.get("op") != "sem_map" for op in body["ops"]):
                raise ValueError(f"{path}: this completeness check expects sem_map operators")
            fixtures.append(body)
            shutil.copyfile(path, requests_dir / path.name)
        if len({json.dumps(body, sort_keys=True) for body in fixtures}) != 10:
            raise ValueError("The 10 request fixtures must be different")
        leader_url = f"http://127.0.0.1:{args.leader_port}"
        worker_url = f"http://127.0.0.1:{args.worker_port}"
        summary.update(leader_url=leader_url, worker_url=worker_url,
                       fixture_directory=str(args.fixtures.resolve()))
        async with httpx.AsyncClient(trust_env=False) as readiness:
            start("Leader", args.leader_port, leader_log, [])
            await wait_ready(readiness, "Leader", leader_url, processes, args.startup_timeout)
            start("Worker", args.worker_port, worker_log,
                  ["--leader-url", leader_url, "--worker-url", worker_url])
            await wait_ready(readiness, "Worker", worker_url, processes, args.startup_timeout)
            await wait_registered(leader_log, worker_url, processes, 30)

        log(f"Fixtures: {args.fixtures.resolve()}")
        log("Sending 10 different requests concurrently to the leader")
        log("Each server queues its shards; requests are concurrent, not all GPU work")
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(args.request_timeout, connect=5), trust_env=False,
            limits=httpx.Limits(max_connections=10, max_keepalive_connections=10),
        ) as client:
            gate = asyncio.Event()
            tasks = [asyncio.create_task(send_request(
                client, gate, index, body, run_dir, leader_url,
            )) for index, body in enumerate(fixtures, 1)]
            gate.set()
            summary["requests"] = await asyncio.gather(*tasks)
            summary["dispatch"] = verify_dispatch(leader_log, worker_log)
            summary["pins_remaining"] = {}
            for role, url in (("leader", leader_url), ("worker", worker_url)):
                response = await client.get(f"{url}/v1/semantic/pinned", timeout=5)
                response.raise_for_status()
                summary["pins_remaining"][role] = response.json()["count"]
        passed = sum(report["status"] == "passed" for report in summary["requests"])
        success = (passed == 10 and summary["dispatch"]["passed"]
                   and all(count == 0 for count in summary["pins_remaining"].values()))
        summary["status"] = "passed" if success else "failed"
        log(f"Responses passed: {passed}/10")
        log(f"Worker completed {summary['dispatch']['worker_completed']}/10 distributed shards")
        log(f"Remaining pins: {summary['pins_remaining']}")
    except asyncio.CancelledError:
        summary["status"] = "interrupted"
        raise
    except Exception as exc:
        summary["error"] = f"{type(exc).__name__}: {exc}"
        log(f"FAILED: {summary['error']}")
    finally:
        await stop_processes(processes)
        for handle in handles:
            handle.close()
        summary["elapsed_seconds"] = round(time.monotonic() - started, 3)
        save_json(run_dir / "summary.json", summary)
        log(f"{summary['status'].upper()}: {run_dir / 'summary.json'}")
        log("All logs, fixture snapshots, and responses are preserved")
    return 0 if summary["status"] == "passed" else 1


async def main(args):
    task = asyncio.current_task()
    asyncio.get_running_loop().add_signal_handler(signal.SIGTERM, task.cancel)
    return await run(args)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--leader-port", type=int, default=int(os.getenv("LEADER_PORT", "18100")))
    parser.add_argument("--worker-port", type=int, default=int(os.getenv("WORKER_PORT", "18101")))
    parser.add_argument("--model", default=os.getenv("MODEL"))
    parser.add_argument("--fixtures", type=Path, default=FIXTURES)
    parser.add_argument("--startup-timeout", type=float, default=300)
    parser.add_argument("--request-timeout", type=float, default=600)
    try:
        raise SystemExit(asyncio.run(main(parser.parse_args())))
    except (KeyboardInterrupt, asyncio.CancelledError):
        raise SystemExit(130)
