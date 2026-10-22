"""CPU-only anti-affinity routing and query lifecycle checks."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from vllm.kalypso.coordinator import AntiAffinityCoordinator
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.query_processor import QueryProcessor
from vllm.kalypso.worker import Worker


class AntiAffinityCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    def make_coordinator(self):
        executors = [
            SimpleNamespace(
                execute=AsyncMock(return_value=CompletionResult(str(i), str(i), "stop"))
            )
            for i in range(3)
        ]
        return AntiAffinityCoordinator([Worker(e) for e in executors]), executors

    async def test_concurrent_same_key_submissions_rotate_in_dispatch_order(self):
        coordinator, _ = self.make_coordinator()
        request = object()
        results = await asyncio.gather(
            *(
                coordinator.execute(request, "prompt", 1, affinity_key=0)
                for _ in range(7)
            )
        )
        self.assertEqual([r.text for r in results], ["0", "1", "2", "0", "1", "2", "0"])

    async def test_queries_have_independent_rotation_and_keyless_round_robin(self):
        coordinator, _ = self.make_coordinator()
        first, second = object(), object()
        for request, expected in [(first, "0"), (first, "1"), (second, "0")]:
            result = await coordinator.execute(request, "p", 1, affinity_key=0)
            self.assertEqual(result.text, expected)
        results = [await coordinator.execute(first, "p", 1) for _ in range(4)]
        self.assertEqual([r.text for r in results], ["0", "1", "2", "0"])

    async def test_failed_submission_advances_rotation(self):
        coordinator, executors = self.make_coordinator()
        request = object()
        executors[0].execute.side_effect = RuntimeError("worker failed")
        with self.assertRaisesRegex(RuntimeError, "worker failed"):
            await coordinator.execute(request, "p", 1, affinity_key=0)
        result = await coordinator.execute(request, "p", 1, affinity_key=0)
        self.assertEqual(result.text, "1")

    async def test_query_processor_releases_state_on_success_failure_and_cancel(self):
        for error in [None, RuntimeError("query failed"), asyncio.CancelledError()]:
            with self.subTest(error=error):
                coordinator, _ = self.make_coordinator()
                request = object()
                with patch("vllm.kalypso.query_processor.KVMemoryManager.init"):
                    processor = QueryProcessor(
                        "test-model",
                        100,
                        workers=coordinator.workers,
                        coordinator="anti_affinity",
                    )
                self.assertIsInstance(processor.coordinator, AntiAffinityCoordinator)
                await processor.coordinator.execute(request, "p", 1, affinity_key=0)
                processor._cleanup_query_pins = AsyncMock()
                plan = SimpleNamespace(
                    execute=AsyncMock(side_effect=error, return_value={})
                )
                with patch(
                    "vllm.kalypso.query_processor.SemanticPlan", return_value=plan
                ):
                    if error is None:
                        await processor.execute(request, object())
                    else:
                        with self.assertRaises(type(error)):
                            await processor.execute(request, object())
                processor._cleanup_query_pins.assert_awaited_once()
                result = await processor.coordinator.execute(
                    request, "p", 1, affinity_key=0
                )
                self.assertEqual(
                    result.text, "0", "a finished query must not retain routing state"
                )

    async def test_physical_pinning_is_rejected_without_dispatch(self):
        coordinator, executors = self.make_coordinator()
        with self.assertRaisesRegex(NotImplementedError, "virtual pinning"):
            await coordinator.execute(object(), "p", 1, pin=True)
        for executor in executors:
            executor.execute.assert_not_awaited()


if __name__ == "__main__":
    unittest.main()
