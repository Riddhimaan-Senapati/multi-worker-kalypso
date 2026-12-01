import json
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import requests

import scenarios
from cli_utils import dataset_path, parse_query_args


DEFAULT_MEDEC_CSV = dataset_path(
    "MEDEC-TrainingSet-1000.csv",
    "medec/MEDEC-TrainingSet-1000.csv",
)
DEFAULT_CASCADE_MODEL = "meta-llama/Llama-3.1-8B-Instruct"
DEFAULT_CASCADE_API_BASE = "http://localhost:8006/v1"
DEFAULT_CASCADE_LOW_THRESHOLD = 0.5
DEFAULT_CASCADE_HIGH_THRESHOLD = 1.0
TIMER_INTERVAL_SECONDS = int(os.environ.get("QLLM_TIMER_INTERVAL_SECONDS", "60"))
# Output bounds for the two maps. A sentence ID is a few tokens and a
# corrected sentence well under 256; without a bound, a run-on answer retries
# up to SemMap's 8192-token limit and decides the whole query's latency.
ID_MAP_MAX_TOKENS = int(os.environ.get("MEDEC_ID_MAP_MAX_TOKENS", "16"))
CORRECTION_MAP_MAX_TOKENS = int(
    os.environ.get("MEDEC_CORRECTION_MAP_MAX_TOKENS", "256")
)


def _response_summary(result: dict) -> dict:
    return {
        "request_id": result.get("request_id"),
        "predicate_result": result.get("predicate_result"),
        "num_output_rows": result.get("num_output_rows"),
        "latency_sec": result.get("latency_sec"),
        "response_keys": sorted(result.keys()),
    }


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


def _results_head(result: dict, limit: int = 5):
    rows = result.get("results")
    if not isinstance(rows, list):
        return result
    return rows[:limit]


def _check_cascade_server(api_base: str):
    models_url = f"{api_base.rstrip('/')}/models"
    try:
        response = requests.get(models_url, timeout=10)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(f"Cascade vLLM server is not reachable at {models_url}") from exc


class SemanticQueryBuilder:
    def __init__(self, data_path: str, model_name: str | None = None, blocking: bool = False):
        self.data_path = data_path
        self.model_name = model_name
        self.blocking = blocking
        self.plan = []

    def sem_filter(
        self,
        prompt: str,
        *,
        cascade: bool = False,
        cascade_model: str | None = None,
        cascade_api_base: str | None = None,
        cascade_max_tokens: int = 8,
        cascade_low_threshold: float | None = None,
        cascade_high_threshold: float | None = None,
    ):
        args = {
            "prompt": prompt,
        }
        if cascade:
            args.update({
                "cascade": True,
                "cascade_model": cascade_model or DEFAULT_CASCADE_MODEL,
                "cascade_api_base": cascade_api_base or DEFAULT_CASCADE_API_BASE,
                "cascade_max_tokens": cascade_max_tokens,
                "cascade_low_threshold": (
                    cascade_low_threshold
                    if cascade_low_threshold is not None
                    else DEFAULT_CASCADE_LOW_THRESHOLD
                ),
                "cascade_high_threshold": (
                    cascade_high_threshold
                    if cascade_high_threshold is not None
                    else DEFAULT_CASCADE_HIGH_THRESHOLD
                ),
            })

        self.plan.append(
            {
                "op": "sem_filter",
                "args": args,
            }
        )
        return self

    def sem_map(self, prompt: str, *, max_tokens: int | None = None):
        args = {"prompt": prompt}
        if max_tokens is not None:
            args["max_tokens"] = max_tokens
        self.plan.append(
            {
                "op": "sem_map",
                "args": args,
            }
        )
        return self

    def build(self) -> dict:
        payload = {
            "data_path": self.data_path,
            "ops": self.plan,
            "blocking": self.blocking,
        }
        if self.model_name is not None:
            payload["model_name"] = self.model_name
        return payload

    def execute(self, endpoint: str):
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

        response.raise_for_status()
        print(f"Request latency: {elapsed:.3f} seconds")
        return response.json(), elapsed


def main(*, blocking: bool = False):
    model_name, endpoint = parse_query_args()

    medec_csv = os.environ.get("MEDEC_CSV", str(DEFAULT_MEDEC_CSV))
    filter_only = os.environ.get("MEDEC_FILTER_ONLY", "0") == "1"

    query = (
        SemanticQueryBuilder(medec_csv, model_name=model_name, blocking=blocking)
        .sem_filter(
            scenarios.MEDEC_ERROR_FILTER,
        )
        .sem_map(
            scenarios.MEDEC_ERROR_SENTENCE_ID_MAP,
            max_tokens=ID_MAP_MAX_TOKENS,
        )
        .sem_map(
            scenarios.MEDEC_CORRECTED_SENTENCE_MAP,
            max_tokens=CORRECTION_MAP_MAX_TOKENS,
        )
    )

    result, latency = query.execute(endpoint)

    if result_path := os.environ.get("KALYPSO_RESULT_PATH"):
        Path(result_path).write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("\nResponse Summary:")
    print(json.dumps(_response_summary(result), indent=2))
    print(f"\nTotal request time: {latency:.3f} seconds")


if __name__ == "__main__":
    main()
