# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import math
import random
from urllib.parse import ParseResult, SplitResult

import httpx
from fastapi import Request

from vllm.kalypso.metrics import scheduler_metrics
from vllm.logger import init_logger

from .executor import CompletionResult
from .vllm_executor import VLLMExecutor

logger = init_logger(__name__)
RETRYABLE_ERRORS = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)


class RemoteExecutor(VLLMExecutor):
    """Call a remote vLLM's completion endpoints using virtual pinning.

    The caller supplies a parsed server URL, optionally ending in /v1, and
    the model name served by that endpoint. Call aclose() when finished;
    an injected HTTP client remains owned by the caller.

    Virtual-pinning inference calls retry selected transport errors on the same
    worker. A lost response can result in duplicate GPU work; this is not an
    exactly-once protocol. HTTP error statuses and read/pool timeouts propagate.
    """

    def __init__(
        self,
        model: str,
        url: ParseResult | SplitResult | httpx.URL,
        *,
        client: httpx.AsyncClient | None = None,
        max_retries: int = 2,
        retry_backoff: float = 0.5,
    ):
        super().__init__(model)
        if not isinstance(max_retries, int) or max_retries < 0:
            raise ValueError("max_retries must be a nonnegative integer")
        if not math.isfinite(retry_backoff) or retry_backoff < 0:
            raise ValueError("retry_backoff must be finite and nonnegative")
        self.max_retries = max_retries
        self.retry_backoff = retry_backoff
        if isinstance(url, (ParseResult, SplitResult)):
            url = httpx.URL(url.geturl())
        elif not isinstance(url, httpx.URL):
            raise TypeError("RemoteExecutor requires an already parsed URL")
        if (
            url.scheme not in ("http", "https")
            or not url.host
            or url.query
            or url.fragment
        ):
            raise ValueError("RemoteExecutor requires an absolute HTTP(S) server URL")
        path = url.path.rstrip("/")
        if not path.endswith("/v1"):
            path += "/v1"
        self.base_url = url.copy_with(path=path + "/")
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.AsyncClient(timeout=httpx.Timeout(None, connect=120.0))
        )

    async def _post_with_retry(self, endpoint, body, headers):
        for attempt in range(self.max_retries + 1):
            try:
                return await self._client.post(
                    self.base_url.join(endpoint),
                    json=body,
                    headers=headers,
                )
            except httpx.TransportError as exc:
                error = type(exc).__name__
                metrics = scheduler_metrics()
                if not isinstance(exc, RETRYABLE_ERRORS) or attempt == self.max_retries:
                    metrics.transport_failures.labels(endpoint, error).inc()
                    logger.error(
                        "Remote inference failed after %d attempt(s): "
                        "worker=%s:%s endpoint=%s error=%s",
                        attempt + 1,
                        self.base_url.host,
                        self.base_url.port,
                        endpoint,
                        error,
                    )
                    raise
                delay = min(30.0, self.retry_backoff * 2**attempt)
                delay *= random.uniform(0.8, 1.2)
                logger.warning(
                    "Retrying remote inference after %s: worker=%s:%s "
                    "endpoint=%s retry=%d/%d delay=%.3fs",
                    error,
                    self.base_url.host,
                    self.base_url.port,
                    endpoint,
                    attempt + 1,
                    self.max_retries,
                    delay,
                )
                # Cancellation during backoff must not schedule another request.
                await asyncio.sleep(delay)
                metrics.transport_retries.labels(endpoint, error).inc()

    async def _complete(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool,
        priority: int,
        *,
        chat: bool,
    ) -> CompletionResult:
        if pin:
            raise NotImplementedError("RemoteExecutor supports virtual pinning only")
        build = self._build_chat_request if chat else self._build_request
        request = build(prompt, max_tokens, pin, priority)
        endpoint = "chat/completions" if chat else "completions"
        authorization = raw_request.headers.get("authorization")
        response = await self._post_with_retry(
            endpoint,
            request.model_dump(mode="json", exclude_none=True, exclude_unset=True),
            {"Authorization": authorization} if authorization else {},
        )
        response.raise_for_status()
        data = response.json()
        choice = data["choices"][0]
        return CompletionResult(
            text=choice["message"]["content"] if chat else choice["text"],
            request_id=data["id"],
            finish_reason=choice.get("finish_reason", ""),
        )

    async def complete(
        self,
        *,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
    ) -> CompletionResult:
        return await self._complete(
            raw_request, prompt, max_tokens, pin, priority, chat=False
        )

    async def chatcomplete(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
    ) -> CompletionResult:
        return await self._complete(
            raw_request, prompt, max_tokens, pin, priority, chat=True
        )

    async def unpin(self, raw_request: Request, request_id: str):
        raise NotImplementedError("RemoteExecutor does not support unpin")

    async def abort(self, raw_request: Request, request_id: str):
        raise NotImplementedError("RemoteExecutor does not support abort")

    async def aclose(self):
        if self._owns_client:
            await self._client.aclose()
