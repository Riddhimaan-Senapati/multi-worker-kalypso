# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from collections.abc import Hashable

from fastapi import Request

from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker

from .coordinator import Coordinator


class AntiAffinityCoordinator(Coordinator):
    """Rotate consecutive submissions for each root across workers.

    The first submission uses the same hash placement as affinity_hash;
    subsequent submissions advance one worker (0 -> 1 -> 0 with two workers).
    Retries and concurrent join children count as submissions, even if an
    earlier attempt fails. With one worker all calls use that worker. Keyless
    calls use independent round robin. This does not disable prefix caching.

    Stores one last-worker index per key, scoped to its query. QueryProcessor
    calls finish_query to release this state after success, failure or
    cancellation. No full routing history is retained.
    """

    def __init__(self, workers: list[Worker]):
        super().__init__(workers)
        self._last_workers: dict[int, dict[Hashable, int]] = {}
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
            last_workers = self._last_workers.setdefault(id(raw_request), {})
            previous = last_workers.get(affinity_key)
            index = (
                hash(affinity_key) % len(self.workers)
                if previous is None
                else (previous + 1) % len(self.workers)
            )
            # Record before awaiting, so concurrent calls see dispatch order
            # rather than the order in which earlier requests complete.
            last_workers[affinity_key] = index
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

    def finish_query(self, raw_request: Request) -> None:
        self._last_workers.pop(id(raw_request), None)
