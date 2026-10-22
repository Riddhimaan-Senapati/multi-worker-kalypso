# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod

from fastapi import Request

from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker


class Coordinator(ABC):
    """Interface used by semantic operators to execute work."""

    def __init__(self, workers: list[Worker]):
        if not workers:
            raise ValueError(f"{type(self).__name__} requires at least one worker")
        self.workers = tuple(workers)

    @abstractmethod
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
        """Run one LLM request on a worker chosen by the implementation.

        The last two arguments are routing hints and are never sent to vLLM.
        affinity_key marks requests that share a prompt prefix, and
        input_tokens is the prompt length if the caller already counted it.
        """
        pass

    def _require_virtual_pinning(self, pin: bool) -> None:
        if pin:
            raise NotImplementedError(
                f"{type(self).__name__} supports virtual pinning only"
            )

    def finish_query(self, raw_request: Request) -> None:
        """Release query-scoped routing state after inference tasks stop."""
        return None

    async def unpin(self, raw_request: Request, request_id: str):
        raise NotImplementedError(f"{type(self).__name__} does not support unpin")

    async def abort(self, raw_request: Request, request_id: str):
        raise NotImplementedError(f"{type(self).__name__} does not support abort")
