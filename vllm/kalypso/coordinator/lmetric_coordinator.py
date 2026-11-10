# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Hashable

from fastapi import Request

from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker

from .coordinator import Coordinator


class LMetricCoordinator(Coordinator):
    """Send each request to the worker with the least P-token x batch size.

    Follows LMetric from "Simple is Better: Multiplication May Be All You
    Need for LLM Request Scheduling" (OSDI '26):

    p_tokens(r, w) = uncached_input_tokens(r, w) + queued_prefill_tokens(w)
    score(r, w)    = p_tokens(r, w) * (batch_size(w) + 1)

    batch_size(w) is the number of requests this coordinator has in flight on
    w, and queued_prefill_tokens(w) the uncached input tokens of those
    requests. Both are tracked here, since CompletionResult carries no usage
    and Kalypso has no scheduler metrics. A request's prefill tokens stay
    queued until the whole call returns, so the queue is an upper bound.

    The product needs no weights. The + 1 counts the incoming request, as the
    paper's BS.update(1) does (Fig. 17b). Uncached tokens are floored at 1,
    our own addition: the engine recomputes the last prompt token on a full
    hit, and a 0 would score 0 at any batch size. Ties go to fewer P-tokens,
    then to the lower index.

    A request is cheaper on the worker that served the last request with the
    same affinity key, as in CostAwareCoordinator. Join fan-out shares the
    left row's key, so a burst of requests on one prefix can pile onto one
    worker, the paper's KV-cache hotspot. If hotspot_ratio is set, a worker
    whose batch is larger than hotspot_ratio * (smallest batch + 1) is left
    out of the candidates. This is a simple cap, not the paper's two-phase
    detector.
    """

    def __init__(
        self,
        workers: list[Worker],
        *,
        token_length: Callable[[object], int],
        hotspot_ratio: float | None = None,
    ):
        super().__init__(workers)
        if hotspot_ratio is not None and hotspot_ratio < 1:
            raise ValueError("hotspot_ratio must be at least 1")
        self.batch_size = [0] * len(self.workers)
        self.queued_prefill_tokens = [0] * len(self.workers)
        self._token_length = token_length
        self.hotspot_ratio = hotspot_ratio
        # affinity key -> (worker index, tokens believed cached there).
        # Unbounded on purpose: a dropped key would only lose a discount.
        self._affinity: dict[Hashable, tuple[int, int]] = {}

    def _candidates(self) -> list[int]:
        indices = range(len(self.workers))
        if self.hotspot_ratio is None:
            return list(indices)
        limit = self.hotspot_ratio * (min(self.batch_size) + 1)
        # The least loaded worker always stays, since ratio >= 1.
        return [index for index in indices if self.batch_size[index] <= limit]

    def choose(
        self,
        prompt,
        affinity_key: Hashable | None = None,
        input_tokens: int | None = None,
    ) -> tuple[int, int, int]:
        """Return (worker index, uncached tokens there, input tokens)."""
        if input_tokens is None:
            input_tokens = self._token_length(prompt)
        entry = None if affinity_key is None else self._affinity.get(affinity_key)
        last_worker = entry[0] if entry is not None else None
        tokens_cached = entry[1] if entry is not None else 0
        best = None
        for index in self._candidates():
            cached = min(tokens_cached, input_tokens) if last_worker == index else 0
            uncached = max(1, input_tokens - cached)
            p_tokens = uncached + self.queued_prefill_tokens[index]
            score = p_tokens * (self.batch_size[index] + 1)
            key = (score, p_tokens, index)
            if best is None or key < best[0]:
                best = (key, uncached)
        (_, _, index), uncached = best
        return index, uncached, input_tokens

    async def execute(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
        affinity_key: Hashable | None = None,
        input_tokens: int | None = None,
    ) -> CompletionResult:
        self._require_virtual_pinning(pin)
        # No await between choose() and the bookkeeping below, so concurrent
        # coroutines on the event loop always see each other's dispatches.
        index, uncached, input_tokens = self.choose(
            prompt, affinity_key, input_tokens
        )
        self.batch_size[index] += 1
        self.queued_prefill_tokens[index] += uncached
        try:
            result = await self.workers[index].get_executor().execute(
                raw_request=raw_request,
                prompt=prompt,
                max_tokens=max_tokens,
                pin=False,
                priority=priority,
            )
        finally:
            self.batch_size[index] -= 1
            self.queued_prefill_tokens[index] -= uncached
        if affinity_key is not None:
            self._affinity[affinity_key] = (index, input_tokens)
        return result
