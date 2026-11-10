# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import abstractmethod
from collections.abc import Callable, Hashable

from fastapi import Request

from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker

from .coordinator import Coordinator


class PrefixAwareCoordinator(Coordinator):
    """Dispatch shared by coordinators that score cached prefixes and load.

    Subclasses return (worker index, load charged, input tokens) from
    choose() and apply that load in _charge(index, load, sign).
    """

    def __init__(self, workers: list[Worker], *, token_length: Callable[[object], int]):
        super().__init__(workers)
        self._token_length = token_length
        # affinity key -> (worker index, tokens believed cached there).
        # Unbounded on purpose: a dropped key would only lose a discount.
        self._affinity: dict[Hashable, tuple[int, int]] = {}

    def _cache_entry(self, affinity_key: Hashable | None) -> tuple[int | None, int]:
        entry = None if affinity_key is None else self._affinity.get(affinity_key)
        return entry if entry is not None else (None, 0)

    @abstractmethod
    def choose(
        self,
        prompt,
        max_tokens: int,
        affinity_key: Hashable | None = None,
        input_tokens: int | None = None,
    ) -> tuple[int, float, int]:
        pass

    @abstractmethod
    def _charge(self, index: int, load: float, sign: int) -> None:
        pass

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
        index, load, input_tokens = self.choose(
            prompt, max_tokens, affinity_key, input_tokens
        )
        self._charge(index, load, 1)
        try:
            result = await self.workers[index].get_executor().execute(
                raw_request=raw_request,
                prompt=prompt,
                max_tokens=max_tokens,
                pin=False,
                priority=priority,
            )
        finally:
            self._charge(index, load, -1)
        if affinity_key is not None:
            self._affinity[affinity_key] = (index, input_tokens)
        return result


class CostAwareCoordinator(PrefixAwareCoordinator):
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
    ):
        super().__init__(workers, token_length=token_length)
        self.outstanding_cost = [0.0] * len(self.workers)
        self.input_weight = input_weight
        self.output_weight = output_weight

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
        last_worker, tokens_cached = self._cache_entry(affinity_key)
        best = None
        for index in range(len(self.workers)):
            cached = min(tokens_cached, input_tokens) if last_worker == index else 0
            cost = self._cost(input_tokens, cached, max_tokens)
            total = self.outstanding_cost[index] + cost
            if best is None or total < best[0]:
                best = (total, index, cost)
        _, index, cost = best
        return index, cost, input_tokens

    def _charge(self, index: int, load: float, sign: int) -> None:
        self.outstanding_cost[index] += sign * load
