# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only checks: python -m unittest discover -s tests/kalypso."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from vllm.kalypso.coordinator import AffinityHashCoordinator
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.query_processor import QueryProcessor
from vllm.kalypso.worker import Worker


class AffinityHashCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    def make_coordinator(self, count=3):
        executors = [
            SimpleNamespace(
                execute=AsyncMock(return_value=CompletionResult(str(i), str(i), "stop"))
            )
            for i in range(count)
        ]
        return AffinityHashCoordinator([Worker(e) for e in executors]), executors

    async def test_equal_keys_route_together_with_interleaved_concurrent_calls(self):
        coordinator, executors = self.make_coordinator()
        keys = [(17, 4), "row", 0, -12, (17, 4), "row", 0, -12]
        results = await asyncio.gather(
            *(
                coordinator.execute(object(), f"prompt {i}", i + 1, affinity_key=key)
                for i, key in enumerate(keys)
            )
        )
        self.assertEqual(
            [result.text for result in results],
            [str(hash(key) % 3) for key in keys],
        )
        self.assertEqual(sum(e.execute.await_count for e in executors), len(keys))

    async def test_integer_keys_spread_work_across_workers(self):
        coordinator, executors = self.make_coordinator()
        for key in range(30):
            result = await coordinator.execute(object(), "p", 1, affinity_key=key)
            self.assertEqual(result.text, str(key % 3))
        self.assertEqual([e.execute.await_count for e in executors], [10, 10, 10])

    async def test_keyless_round_robin_is_independent_of_keyed_calls(self):
        coordinator, _ = self.make_coordinator()
        results = []
        for _ in range(6):
            results.append(await coordinator.execute(object(), "p", 1))
            await coordinator.execute(object(), "p", 1, affinity_key=0)
        self.assertEqual([r.text for r in results], ["0", "1", "2"] * 2)

    async def test_executor_receives_arguments_without_routing_hints(self):
        coordinator, executors = self.make_coordinator(count=1)
        raw_request = object()
        prompt = [{"role": "user", "content": "question"}]
        result = await coordinator.execute(
            raw_request, prompt, 12, priority=7, affinity_key="row", input_tokens=5
        )
        self.assertIs(result, executors[0].execute.return_value)
        executors[0].execute.assert_awaited_once_with(
            raw_request=raw_request, prompt=prompt, max_tokens=12, pin=False, priority=7
        )

    async def test_failure_preserves_key_affinity(self):
        coordinator, executors = self.make_coordinator()
        executors[1].execute.side_effect = RuntimeError("worker failed")
        for _ in range(2):
            with self.assertRaisesRegex(RuntimeError, "worker failed"):
                await coordinator.execute(object(), "p", 1, affinity_key=1)
        self.assertEqual([e.execute.await_count for e in executors], [0, 2, 0])

    async def test_requires_workers_and_virtual_pinning(self):
        with self.assertRaisesRegex(ValueError, "at least one worker"):
            AffinityHashCoordinator([])
        coordinator, executors = self.make_coordinator()
        with self.assertRaisesRegex(NotImplementedError, "virtual pinning"):
            await coordinator.execute(object(), "p", 1, pin=True)
        with self.assertRaisesRegex(NotImplementedError, "does not support unpin"):
            await coordinator.unpin(object(), "id")
        with self.assertRaisesRegex(NotImplementedError, "does not support abort"):
            await coordinator.abort(object(), "id")
        for executor in executors:
            executor.execute.assert_not_awaited()

    async def test_query_processor_selects_affinity_hash(self):
        with patch("vllm.kalypso.query_processor.KVMemoryManager.init"):
            processor = QueryProcessor(
                "test-model",
                100,
                workers=[Worker(object())],
                coordinator="affinity_hash",
            )
        self.assertIsInstance(processor.coordinator, AffinityHashCoordinator)


if __name__ == "__main__":
    unittest.main()
