# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Hashable

from fastapi import Request

from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker

from .coordinator import Coordinator


class AffinityHashCoordinator(Coordinator):
    """Route matching keys to the same worker without storing key assignments.

    Uses hash(key) % worker_count; keyless requests use round robin. Routing
    needs O(1) extra space beyond the base coordinator's worker references,
    independent of the number of requests or distinct keys. Keys must be
    hashable and keep a stable hash during their lifetime.

    Affinity holds within this process for a fixed worker order and count.
    Python hashes may differ after restart. This policy does not track load
    or migrate hot keys to other workers.
    """

    def __init__(self, workers: list[Worker]):
        super().__init__(workers)
        self._next_worker_index = 0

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
        if affinity_key is None:
            index = self._next_worker_index
            self._next_worker_index = (index + 1) % len(self.workers)
        else:
            index = hash(affinity_key) % len(self.workers)
        return (
            await self.workers[index]
            .get_executor()
            .execute(
                raw_request=raw_request,
                prompt=prompt,
                max_tokens=max_tokens,
                pin=False,
                priority=priority,
            )
        )
