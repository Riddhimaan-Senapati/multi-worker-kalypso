# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import time
from urllib.parse import SplitResult, urlsplit, urlunsplit

import httpx

from vllm.logger import init_logger

logger = init_logger(__name__)


def parse_worker_urls(workers: list[str] | None) -> list[SplitResult] | None:
    """Validate startup worker addresses and return parsed HTTP(S) URLs."""
    if workers is None:
        return None
    if not isinstance(workers, list) or not workers:
        raise ValueError("--workers must contain at least one worker address")
    urls = []
    for address in workers:
        if (
            not isinstance(address, str)
            or not address
            or any(char.isspace() for char in address)
        ):
            raise ValueError(f"Invalid --workers address: {address!r}")
        shorthand = "://" not in address
        try:
            url = urlsplit(f"http://{address}" if shorthand else address)
            port = url.port
            if (
                url.scheme not in ("http", "https")
                or not url.hostname
                or url.query
                or url.fragment
                or (shorthand and port is None)
                or (port is not None and not 1 <= port <= 65535)
            ):
                raise ValueError("expected an HTTP(S) URL or host:port address")
        except ValueError as exc:
            raise ValueError(f"Invalid --workers address {address!r}: {exc}") from exc
        urls.append(url)
    return urls


KV_BUDGET_PATH = "/v1/kalypso/kv_budget"
# Statuses a reverse proxy returns while the worker behind it is not up yet.
PROXY_NOT_READY = frozenset({502, 503, 504})


def engine_kv_budget(per_gpu_budget: int, parallel_config) -> int:
    """Return one engine's Kalypso KV budget in bytes.

    Each GPU holds the KV cache of its layers (pipeline) and heads (tensor),
    so the engine's budget is its per-GPU budget times TP x PP.
    """
    if per_gpu_budget <= 0:
        raise ValueError("Kalypso requires a positive GPU KV-cache budget")
    return (
        int(per_gpu_budget)
        * parallel_config.tensor_parallel_size
        * parallel_config.pipeline_parallel_size
    )


def _kv_budget_url(url: SplitResult) -> str:
    path = url.path.rstrip("/")
    if path.endswith("/v1"):
        path = path[: -len("/v1")]
    return urlunsplit((url.scheme, url.netloc, path + KV_BUDGET_PATH, "", ""))


async def fetch_worker_kv_budgets(
    urls: list[SplitResult],
    *,
    timeout: float = 1800.0,
    interval: float = 5.0,
    client: httpx.AsyncClient | None = None,
) -> list[int]:
    """Ask each remote worker for its KV budget, in the order given.

    Workers may still be loading when the leader starts, so connection errors
    are retried until ``timeout`` seconds pass, as are 502, 503 and 504: a
    proxy in front of a worker, such as a Modal tunnel to another sandbox,
    answers those until the worker listens. Any other HTTP error or a
    malformed answer fails at once: the worker is up but cannot report a
    budget.
    """
    owned = client is None
    if owned:
        client = httpx.AsyncClient(timeout=10.0)
    deadline = time.monotonic() + timeout

    async def fetch(url: SplitResult) -> int:
        endpoint = _kv_budget_url(url)
        waiting = False
        while True:
            try:
                response = await client.get(endpoint)
                if response.status_code not in PROXY_NOT_READY:
                    break
                reason: object = f"HTTP {response.status_code}"
            except httpx.TransportError as exc:
                reason = exc
            if time.monotonic() >= deadline:
                raise RuntimeError(
                    f"Kalypso worker {url.geturl()} did not answer "
                    f"{KV_BUDGET_PATH} within {timeout:.0f} s: {reason!r}"
                ) from (reason if isinstance(reason, Exception) else None)
            if not waiting:
                logger.info("Waiting for Kalypso worker %s", url.geturl())
                waiting = True
            await asyncio.sleep(interval)
        if response.status_code != 200:
            raise RuntimeError(
                f"Kalypso worker {url.geturl()} answered {KV_BUDGET_PATH} with "
                f"HTTP {response.status_code}; is it running this vLLM fork?"
            )
        try:
            budget = response.json()["kv_budget_bytes"]
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(
                f"Kalypso worker {url.geturl()} sent a malformed KV budget"
            ) from exc
        if isinstance(budget, bool) or not isinstance(budget, int) or budget <= 0:
            raise RuntimeError(
                f"Kalypso worker {url.geturl()} reported KV budget {budget!r}"
            )
        return budget

    try:
        return list(await asyncio.gather(*(fetch(url) for url in urls)))
    finally:
        if owned:
            await client.aclose()
