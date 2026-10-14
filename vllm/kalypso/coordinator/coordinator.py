# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from abc import ABC, abstractmethod

from fastapi import Request

from vllm.kalypso.execution.executor import CompletionResult


class Coordinator(ABC):
    """Interface used by semantic operators to execute work."""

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

    @abstractmethod
    async def unpin(self, raw_request: Request, request_id: str):
        pass

    @abstractmethod
    async def abort(self, raw_request: Request, request_id: str):
        pass
