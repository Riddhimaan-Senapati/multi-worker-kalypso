# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections import OrderedDict
from collections.abc import Callable, Hashable

from fastapi import Request

from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker

from .coordinator import Coordinator


class CostAwareCoordinator(Coordinator):
    """Send each request to the worker with the least total cost.

    cost(r, w)  = A * uncached_input_tokens(r, w) + B * max_tokens(r)
    total(r, w) = outstanding_cost(w) + cost(r, w)

    max_tokens is the operator's output bound (8 for filters, Kalypso's
    learned bound for maps), used here as the output estimate.

    A request is cheaper on the worker that served the last request with the
    same affinity key, because that worker likely still holds the shared
    prefix in its KV cache. The outstanding term spreads load: without it,
    every uncached request would cost the same everywhere and all of them
    would go to the first worker.
    """

    def __init__(
        self,
        workers: list[Worker],
        *,
        token_length: Callable[[object], int],
        input_weight: float = 1.0,
        output_weight: float = 40.0,
        affinity_capacity: int = 100,
    ):
        if not workers:
            raise ValueError("CostAwareCoordinator requires at least one worker")
        self.workers = tuple(workers)
        self.outstanding_cost = [0.0] * len(self.workers)
        self._token_length = token_length
        self.input_weight = input_weight
        self.output_weight = output_weight
        # affinity key -> (worker index, tokens believed cached there)
        self._affinity: OrderedDict[Hashable, tuple[int, int]] = OrderedDict()
        self._affinity_capacity = affinity_capacity

    def _cost(self, input_tokens: int, cached_tokens: int, output_tokens: int) -> float:
        uncached = max(0, input_tokens - cached_tokens)
        return self.input_weight * uncached + self.output_weight * output_tokens

    def choose(
        self,
        prompt,
        max_tokens: int,
        affinity_key: Hashable | None = None,
        input_tokens: int | None = None,
    ) -> tuple[int, float, int]:
        """Return (worker index, this request's cost there, input tokens)."""
        if input_tokens is None:
            input_tokens = self._token_length(prompt)
        sticky = self._affinity.get(affinity_key) if affinity_key is not None else None
        best = None
        for index in range(len(self.workers)):
            cached = min(sticky[1], input_tokens) if sticky and sticky[0] == index else 0
            cost = self._cost(input_tokens, cached, max_tokens)
            total = self.outstanding_cost[index] + cost
            if best is None or total < best[0]:
                best = (total, index, cost)
        _, index, cost = best
        return index, cost, input_tokens

    def _remember(self, key: Hashable, index: int, tokens: int) -> None:
        self._affinity[key] = (index, tokens)
        self._affinity.move_to_end(key)
        while len(self._affinity) > self._affinity_capacity:
            self._affinity.popitem(last=False)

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
        if pin:
            raise NotImplementedError(
                "CostAwareCoordinator supports virtual pinning only"
            )
        # No await between choose() and the bookkeeping below, so concurrent
        # coroutines on the event loop always see each other's dispatches.
        index, cost, input_tokens = self.choose(
            prompt, max_tokens, affinity_key, input_tokens
        )
        self.outstanding_cost[index] += cost
        try:
            result = await self.workers[index].get_executor().execute(
                raw_request=raw_request,
                prompt=prompt,
                max_tokens=max_tokens,
                pin=False,
                priority=priority,
            )
        finally:
            self.outstanding_cost[index] -= cost
        if affinity_key is not None:
            self._remember(affinity_key, index, input_tokens)
        return result

    async def unpin(self, raw_request: Request, request_id: str):
        raise NotImplementedError("CostAwareCoordinator does not support unpin")

    async def abort(self, raw_request: Request, request_id: str):
        raise NotImplementedError("CostAwareCoordinator does not support abort")
