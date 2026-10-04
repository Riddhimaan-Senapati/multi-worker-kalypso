# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from vllm.kalypso.execution.executor import LLMExecutor


class Worker:
    """A worker exposes its executor through the same local or remote interface."""

    def __init__(self, executor: LLMExecutor):
        self._executor = executor

    def get_executor(self) -> LLMExecutor:
        """Return this worker's executor."""
        return self._executor
