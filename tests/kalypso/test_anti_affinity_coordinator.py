# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU checks for per-root rotation and query lifecycle cleanup."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from vllm.kalypso.coordinator import AntiAffinityCoordinator
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.query_processor import QueryProcessor
from vllm.kalypso.worker import Worker


class AntiAffinityCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    def make_coordinator(self, count=2):
        executors = [
            SimpleNamespace(
                execute=AsyncMock(return_value=CompletionResult(str(i), str(i), "stop"))
            )
            for i in range(count)
        ]
        return AntiAffinityCoordinator([Worker(e) for e in executors]), executors

    async def test_interleaved_roots_alternate_independently(self):
        coordinator, _ = self.make_coordinator()
        request = object()
        keys = [0, 1, 0, 0, 1, 1]
        results = [
            await coordinator.execute(request, "p", 1, affinity_key=key) for key in keys
        ]
        self.assertEqual([r.text for r in results], ["0", "1", "1", "0", "0", "1"])

    async def test_more_than_two_workers_rotate_in_order(self):
        coordinator, _ = self.make_coordinator(3)
        request = object()
        results = [
            await coordinator.execute(request, "p", 1, affinity_key=2) for _ in range(5)
        ]
        self.assertEqual([r.text for r in results], ["2", "0", "1", "2", "0"])

    async def test_concurrent_calls_advance_before_completion(self):
        coordinator, executors = self.make_coordinator()
        entered, release = asyncio.Event(), asyncio.Event()

        async def slow_first(**kwargs):
            entered.set()
            await release.wait()
            return CompletionResult("0", "slow", "stop")

        executors[0].execute.side_effect = slow_first
        request = object()
        first = asyncio.create_task(
            coordinator.execute(request, "p", 1, affinity_key=0)
        )
        try:
            await asyncio.wait_for(entered.wait(), timeout=1)
            second = await coordinator.execute(request, "p", 1, affinity_key=0)
            self.assertEqual(second.text, "1")
        finally:
            release.set()
            await first
        # The first call completed last; it must not overwrite dispatch state.
        third = await coordinator.execute(request, "p", 1, affinity_key=0)
        self.assertEqual(third.text, "0")

    async def test_failed_submission_still_advances(self):
        coordinator, executors = self.make_coordinator()
        executors[0].execute.side_effect = RuntimeError("down")
        request = object()
        with self.assertRaisesRegex(RuntimeError, "down"):
            await coordinator.execute(request, "p", 1, affinity_key=0)
        result = await coordinator.execute(request, "retry", 1, affinity_key=0)
        self.assertEqual(result.text, "1")

    async def test_keyless_rotation_is_independent_and_one_worker_is_supported(self):
        coordinator, _ = self.make_coordinator()
        request = object()
        result = await coordinator.execute(request, "p", 1)
        self.assertEqual(result.text, "0")
        await coordinator.execute(request, "p", 1, affinity_key=0)
        result = await coordinator.execute(request, "p", 1)
        self.assertEqual(result.text, "1")
        single, _ = self.make_coordinator(1)
        for _ in range(3):
            self.assertEqual(
                (await single.execute(request, "p", 1, affinity_key=0)).text, "0"
            )

    async def test_finish_query_releases_only_its_own_state(self):
        coordinator, _ = self.make_coordinator()
        first, second = object(), object()
        for request in (first, second):
            await coordinator.execute(request, "p", 1, affinity_key=0)
        coordinator.finish_query(first)
        coordinator.finish_query(first)  # cleanup is idempotent
        self.assertNotIn(id(first), coordinator._last_workers)
        self.assertEqual(
            (await coordinator.execute(second, "p", 1, affinity_key=0)).text, "1"
        )
        self.assertEqual(
            (await coordinator.execute(first, "p", 1, affinity_key=0)).text, "0"
        )

    async def test_executor_receives_no_routing_hints(self):
        coordinator, executors = self.make_coordinator()
        request = object()
        await coordinator.execute(
            request, "p", 12, priority=7, affinity_key=1, input_tokens=5
        )
        executors[1].execute.assert_awaited_once_with(
            raw_request=request, prompt="p", max_tokens=12, pin=False, priority=7
        )

    async def test_requires_workers_and_virtual_pinning(self):
        with self.assertRaisesRegex(ValueError, "at least one worker"):
            AntiAffinityCoordinator([])
        coordinator, executors = self.make_coordinator()
        with self.assertRaisesRegex(NotImplementedError, "virtual pinning"):
            await coordinator.execute(object(), "p", 1, pin=True, affinity_key=0)
        self.assertEqual(coordinator._last_workers, {})
        for executor in executors:
            executor.execute.assert_not_awaited()

    async def test_query_processor_selects_policy_and_cleans_every_exit(self):
        for error in (None, RuntimeError("query failed"), asyncio.CancelledError()):
            with self.subTest(error=type(error).__name__):
                with patch("vllm.kalypso.query_processor.KVMemoryManager.init"):
                    processor = QueryProcessor(
                        "test-model",
                        100,
                        workers=self.make_coordinator()[0].workers,
                        coordinator="anti_affinity",
                    )
                self.assertIsInstance(processor.coordinator, AntiAffinityCoordinator)
                request, query = object(), object()

                async def execute(raw_request, query, processor=processor, error=error):
                    await processor.coordinator.execute(
                        raw_request, "p", 1, affinity_key=0
                    )
                    if error is not None:
                        raise error
                    return ["done"]

                plan = SimpleNamespace(execute=execute)
                with (
                    patch(
                        "vllm.kalypso.query_processor.SemanticPlan", return_value=plan
                    ),
                    patch.object(processor, "_cleanup_query_pins", new=AsyncMock()),
                ):
                    if error is None:
                        self.assertEqual(
                            await processor.execute(request, query), ["done"]
                        )
                    else:
                        with self.assertRaises(type(error)):
                            await processor.execute(request, query)
                self.assertEqual(processor.coordinator._last_workers, {})


if __name__ == "__main__":
    unittest.main()
