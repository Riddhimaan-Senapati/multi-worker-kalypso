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
    ) -> CompletionResult:
        pass

    @abstractmethod
    async def unpin(self, raw_request: Request, request_id: str):
        pass

    @abstractmethod
    async def abort(self, raw_request: Request, request_id: str):
        pass
