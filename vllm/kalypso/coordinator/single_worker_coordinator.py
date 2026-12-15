# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from fastapi import Request

from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker

from .coordinator import Coordinator


class SingleWorkerCoordinator(Coordinator):
    def __init__(self, worker: Worker):
        self.worker = worker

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
        return await self.worker.get_executor().execute(
            raw_request=raw_request,
            prompt=prompt,
            max_tokens=max_tokens,
            pin=pin,
            priority=priority,
        )

    async def unpin(self, raw_request: Request, request_id: str):
        await self.worker.get_executor().unpin(raw_request, request_id)

    async def abort(self, raw_request: Request, request_id: str):
        await self.worker.get_executor().abort(raw_request, request_id)
