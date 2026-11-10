# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Callable, Hashable

from vllm.kalypso.worker import Worker

from .cost_aware_coordinator import PrefixAwareCoordinator


class LMetricCoordinator(PrefixAwareCoordinator):
    """Send each request to the worker with the least P-token x BS.

    LMetric, from "Simple is Better: Multiplication May Be All You Need for
    LLM Request Scheduling" (OSDI '26, Fig. 17b):

    p_tokens(r, w) = new_prefill_tokens(r, w) + queued_prefill_tokens(w)
    score(r, w)    = p_tokens(r, w) * (batch_size(w) + 1)

    Both terms count the incoming request, as in the paper. The paper reads
    engine state; here batch_size is this coordinator's in-flight count and
    the queue its in-flight new tokens, held until the call returns. Cached
    prefixes come from the affinity map, as in CostAwareCoordinator. Ties go
    to fewer P-tokens, then the lower index.
    """

    def __init__(self, workers: list[Worker], *, token_length: Callable[[object], int]):
        super().__init__(workers, token_length=token_length)
        self.batch_size = [0] * len(self.workers)
        self.queued_prefill_tokens = [0] * len(self.workers)

    def choose(
        self,
        prompt,
        max_tokens: int = 0,
        affinity_key: Hashable | None = None,
        input_tokens: int | None = None,
    ) -> tuple[int, int, int]:
        """Return (worker index, new prefill tokens there, input tokens)."""
        if input_tokens is None:
            input_tokens = self._token_length(prompt)
        last_worker, tokens_cached = self._cache_entry(affinity_key)
        best = None
        for index in range(len(self.workers)):
            cached = min(tokens_cached, input_tokens) if last_worker == index else 0
            # At least one token: the engine recomputes the last prompt token
            # on a full hit, and a 0 would score 0 at any batch size.
            new_tokens = max(1, input_tokens - cached)
            p_tokens = new_tokens + self.queued_prefill_tokens[index]
            key = (p_tokens * (self.batch_size[index] + 1), p_tokens, index)
            if best is None or key < best[0]:
                best = (key, new_tokens)
        (_, _, index), new_tokens = best
        return index, new_tokens, input_tokens

    def _charge(self, index: int, load: int, sign: int) -> None:
        self.batch_size[index] += sign
        self.queued_prefill_tokens[index] += sign * load
