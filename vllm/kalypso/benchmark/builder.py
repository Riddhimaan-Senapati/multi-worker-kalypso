"""The request, timer and summary shared by the benchmark clients.

Each client adds its own operator methods to SemanticQueryBuilder.
"""

import json
import os
import threading
import time
from contextlib import contextmanager

import requests

TIMER_INTERVAL_SECONDS = int(os.environ.get("QLLM_TIMER_INTERVAL_SECONDS", "60"))


class SemanticQueryBuilder:
    """A plan under construction. Subclasses add the operators they need."""

    def __init__(self, data_path: str, model_name: str | None = None):
        self.data_path = data_path
        self.model_name = model_name
        self.plan = []

    def sem_map(self, prompt: str):
        self.plan.append({"op": "sem_map", "args": {"prompt": prompt}})
        return self

    def build(self) -> dict:
        payload = {"data_path": self.data_path, "ops": self.plan}
        if self.model_name is not None:
            payload["model_name"] = self.model_name
        return payload

    def execute(self, endpoint: str, *, echo_errors: bool = False):
        """Post the plan and return `(payload, elapsed)`.

        `echo_errors` prints the server's error body before re-raising.
        """
        payload = self.build()
        print(json.dumps(payload, indent=2))

        start = time.perf_counter()
        with request_timer("QLLM request"):
            response = requests.post(
                endpoint,
                json=payload,
                headers={"Content-Type": "application/json"},
            )
        elapsed = time.perf_counter() - start

        try:
            response.raise_for_status()
        except requests.HTTPError:
            if echo_errors:
                print("Server error response:")
                print(response.text)
            raise
        print(f"Request latency: {elapsed:.3f} seconds")
        return response.json(), elapsed


@contextmanager
def request_timer(label: str, interval_seconds: int = TIMER_INTERVAL_SECONDS):
    start = time.perf_counter()
    stop_event = threading.Event()

    def log_elapsed():
        while not stop_event.wait(interval_seconds):
            elapsed = time.perf_counter() - start
            print(f"  TIMER: {label} still running ({elapsed:.0f}s)", flush=True)

    timer_thread = threading.Thread(target=log_elapsed, daemon=True)
    timer_thread.start()
    try:
        yield
    finally:
        stop_event.set()
        timer_thread.join(timeout=1)


def response_summary(result: dict) -> dict:
    return {
        "request_id": result.get("request_id"),
        "predicate_result": result.get("predicate_result"),
        "num_output_rows": result.get("num_output_rows"),
        "latency_sec": result.get("latency_sec"),
        "response_keys": sorted(result.keys()),
    }


def check_cascade_server(api_base: str):
    models_url = f"{api_base.rstrip('/')}/models"
    try:
        response = requests.get(models_url, timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Cascade vLLM server is not reachable at {models_url}") from exc
