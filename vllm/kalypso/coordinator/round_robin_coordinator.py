# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from itertools import cycle

from fastapi import Request

from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker

from .coordinator import Coordinator


class RoundRobinCoordinator(Coordinator):
    """Cycle through supplied workers for execution with virtual pinning."""

    def __init__(self, workers: list[Worker]):
        super().__init__(workers)
        self._next_worker = cycle(self.workers)

    async def execute(
        self,
        raw_request: Request,
        prompt,
        max_tokens: int,
        pin: bool = False,
        priority: int = 0,
        affinity_key=None,
        input_tokens: int | None = None,
    ) -> CompletionResult:
        self._require_virtual_pinning(pin)
        worker = next(self._next_worker)
        return await worker.get_executor().execute(
            raw_request=raw_request,
            prompt=prompt,
            max_tokens=max_tokens,
            pin=False,
            priority=priority,
        )
