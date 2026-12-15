# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only checks: python -m unittest discover -s tests/kalypso."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from vllm.kalypso.coordinator.round_robin_coordinator import RoundRobinCoordinator
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker


class RoundRobinCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_worker_list_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one worker"):
            RoundRobinCoordinator([])

    async def test_one_worker_receives_every_call(self):
        result = CompletionResult("answer", "request-id", "stop")
        executor = SimpleNamespace(execute=AsyncMock(return_value=result))
        coordinator = RoundRobinCoordinator([Worker(executor)])
        raw_request = object()
        for _ in range(3):
            self.assertIs(await coordinator.execute(raw_request, "prompt", 12), result)
        self.assertEqual(executor.execute.await_count, 3)
        executor.execute.assert_awaited_with(
            raw_request=raw_request,
            prompt="prompt",
            max_tokens=12,
            pin=False,
            priority=0,
        )

    async def test_concurrent_text_and_chat_calls_follow_worker_order(self):
        executors = []
        starts = []
        for index in range(3):

            async def execute(*, prompt, index=index, **kwargs):
                starts.append(index)
                await asyncio.sleep(0)
                return CompletionResult(str(index), f"request-{index}", "stop")

            executors.append(SimpleNamespace(execute=AsyncMock(side_effect=execute)))
        coordinator = RoundRobinCoordinator([Worker(e) for e in executors])
        raw_request = object()
        prompts = [
            "text" if i % 2 == 0 else [{"role": "user", "content": "chat"}]
            for i in range(9)
        ]
        results = await asyncio.gather(
            *(
                coordinator.execute(raw_request, prompt, 12, priority=7)
                for prompt in prompts
            )
        )
        self.assertEqual(starts, [0, 1, 2] * 3)
        self.assertEqual([r.text for r in results], ["0", "1", "2"] * 3)
        for index, executor in enumerate(executors):
            self.assertEqual(executor.execute.await_count, 3)
            for call, prompt in zip(
                executor.execute.await_args_list, prompts[index::3]
            ):
                self.assertEqual(
                    call.kwargs,
                    {
                        "raw_request": raw_request,
                        "prompt": prompt,
                        "max_tokens": 12,
                        "pin": False,
                        "priority": 7,
                    },
                )

    async def test_pin_unpin_and_abort_are_not_implemented(self):
        result = CompletionResult("answer", "request-id", "stop")
        executor = SimpleNamespace(
            execute=AsyncMock(return_value=result), unpin=AsyncMock(), abort=AsyncMock()
        )
        coordinator = RoundRobinCoordinator([Worker(executor)])
        raw_request = object()
        with self.assertRaisesRegex(NotImplementedError, "virtual pinning"):
            await coordinator.execute(raw_request, "prompt", 12, pin=True)
        with self.assertRaisesRegex(NotImplementedError, "does not support unpin"):
            await coordinator.unpin(raw_request, "request-id")
        with self.assertRaisesRegex(NotImplementedError, "does not support abort"):
            await coordinator.abort(raw_request, "request-id")
        executor.execute.assert_not_awaited()
        executor.unpin.assert_not_awaited()
        executor.abort.assert_not_awaited()

    async def test_worker_errors_propagate_and_next_call_uses_next_worker(self):
        first = SimpleNamespace(
            execute=AsyncMock(side_effect=RuntimeError("worker failed"))
        )
        result = CompletionResult("answer", "request-id", "stop")
        second = SimpleNamespace(execute=AsyncMock(return_value=result))
        coordinator = RoundRobinCoordinator([Worker(first), Worker(second)])
        raw_request = object()
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            await coordinator.execute(raw_request, "prompt", 12)
        second.execute.assert_not_awaited()
        self.assertIs(await coordinator.execute(raw_request, "next", 12), result)
        self.assertEqual(first.execute.await_count, 1)
        self.assertEqual(second.execute.await_count, 1)


if __name__ == "__main__":
    unittest.main()
