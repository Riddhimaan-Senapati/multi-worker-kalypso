# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only checks: python -m unittest discover -s tests/kalypso."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from vllm.kalypso.coordinator import LMetricCoordinator
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.query_processor import QueryProcessor
from vllm.kalypso.worker import Worker


def fake_worker(name, delay=0.0):
    async def execute(**kwargs):
        await asyncio.sleep(delay)
        return CompletionResult(name, f"{name}-id", "stop")

    return Worker(SimpleNamespace(execute=AsyncMock(side_effect=execute)))


def word_count(prompt):
    return len(prompt.split())


class LMetricCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    def make(self, count=2, **kwargs):
        workers = [fake_worker("abc"[i]) for i in range(count)]
        return LMetricCoordinator(workers, token_length=word_count, **kwargs)

    async def test_empty_worker_list_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one worker"):
            LMetricCoordinator([], token_length=word_count)

    async def test_hotspot_ratio_below_one_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least 1"):
            self.make(hotspot_ratio=0.5)

    async def test_score_is_p_tokens_times_batch_size_plus_one(self):
        coordinator = self.make()
        coordinator.batch_size = [3, 0]
        coordinator.queued_prefill_tokens = [10, 200]
        # a: (5 + 10) * 4 = 60; b: (5 + 200) * 1 = 205.
        index, uncached, input_tokens = coordinator.choose("one two three four five")
        self.assertEqual((index, uncached, input_tokens), (0, 5, 5))
        coordinator.batch_size = [20, 0]
        # a: 15 * 21 = 315 > 205.
        self.assertEqual(coordinator.choose("one two three four five")[0], 1)

    async def test_ties_go_to_fewer_p_tokens_then_lower_index(self):
        coordinator = self.make(3)
        # All score 20; c has the fewest P-tokens.
        coordinator.batch_size = [1, 1, 3]
        coordinator.queued_prefill_tokens = [9, 9, 4]
        self.assertEqual(coordinator.choose("x", input_tokens=1)[0], 2)
        coordinator.batch_size = [0, 0, 0]
        coordinator.queued_prefill_tokens = [0, 0, 0]
        self.assertEqual(coordinator.choose("x", input_tokens=1)[0], 0)

    async def test_idle_workers_split_concurrent_requests(self):
        coordinator = LMetricCoordinator(
            [fake_worker("a", 0.01), fake_worker("b", 0.01)],
            token_length=word_count,
        )
        results = await asyncio.gather(
            *(coordinator.execute(object(), "x " * 100, 8) for _ in range(4))
        )
        self.assertEqual(sorted(r.text for r in results), ["a", "a", "b", "b"])
        self.assertEqual(coordinator.batch_size, [0, 0])
        self.assertEqual(coordinator.queued_prefill_tokens, [0, 0])

    async def test_same_key_returns_to_the_cached_worker(self):
        coordinator = self.make()
        prefix = "context " * 500
        first = await coordinator.execute(object(), prefix + "filter", 8, affinity_key=7)
        cached = "ab".index(first.text)
        # The cached worker is busier but only has to prefill one new token.
        coordinator.batch_size[cached] = 5
        second = await coordinator.execute(object(), prefix + "map", 64, affinity_key=7)
        self.assertEqual(first.text, second.text)

    async def test_key_moves_when_the_cached_worker_is_backed_up(self):
        coordinator = self.make()
        await coordinator.execute(object(), "context " * 50, 8, affinity_key=1)
        cached_worker = coordinator._affinity[1][0]
        coordinator.queued_prefill_tokens[cached_worker] = 1_000_000
        result = await coordinator.execute(object(), "context " * 50, 8, affinity_key=1)
        self.assertEqual(result.text, "ab"[1 - cached_worker])
        self.assertEqual(coordinator._affinity[1][0], 1 - cached_worker)

    async def test_hotspot_ratio_caps_the_cached_worker(self):
        prompt = "context " * 500 + "row"
        for ratio, expected in ((None, 0), (4, 1)):
            coordinator = self.make(hotspot_ratio=ratio)
            coordinator._affinity[1] = (0, 501)
            coordinator.batch_size = [13, 2]
            self.assertEqual(
                coordinator.choose(prompt, affinity_key=1)[0], expected, ratio
            )

    async def test_fully_cached_burst_spills_to_other_workers(self):
        # Join fan-out: many pairs share the left row's key and prefix.
        coordinator = LMetricCoordinator(
            [fake_worker("a", 0.01), fake_worker("b", 0.01)],
            token_length=word_count,
        )
        coordinator._affinity[1] = (0, 600)
        results = await asyncio.gather(
            *(
                coordinator.execute(object(), "p", 8, affinity_key=1, input_tokens=590)
                for _ in range(50)
            )
        )
        self.assertIn("b", {r.text for r in results})

    async def test_dispatch_counts_only_uncached_tokens(self):
        started = asyncio.Event()
        release = asyncio.Event()

        async def execute(**kwargs):
            started.set()
            await release.wait()
            return CompletionResult("a", "id", "stop")

        executor = SimpleNamespace(execute=AsyncMock(side_effect=execute))
        coordinator = LMetricCoordinator([Worker(executor)], token_length=word_count)
        coordinator._affinity[1] = (0, 3)
        task = asyncio.create_task(
            coordinator.execute(object(), "a b c d e", 8, affinity_key=1)
        )
        await started.wait()
        self.assertEqual(coordinator.batch_size, [1])
        self.assertEqual(coordinator.queued_prefill_tokens, [2])
        release.set()
        await task
        self.assertEqual(coordinator.batch_size, [0])
        self.assertEqual(coordinator.queued_prefill_tokens, [0])
        self.assertEqual(coordinator._affinity[1], (0, 5))

    async def test_given_input_tokens_skip_the_tokenizer(self):
        def fail(prompt):
            raise AssertionError("tokenizer should not run")

        coordinator = LMetricCoordinator([fake_worker("a")], token_length=fail)
        await coordinator.execute(object(), "p", 1, input_tokens=5)

    async def test_routing_hints_are_not_sent_to_the_executor(self):
        executor = SimpleNamespace(
            execute=AsyncMock(return_value=CompletionResult("a", "id", "stop"))
        )
        coordinator = LMetricCoordinator([Worker(executor)], token_length=word_count)
        raw_request = object()
        await coordinator.execute(
            raw_request, "p", 12, priority=3, affinity_key=1, input_tokens=1,
        )
        executor.execute.assert_awaited_once_with(
            raw_request=raw_request, prompt="p", max_tokens=12, pin=False, priority=3
        )

    async def test_pinning_unpin_and_abort_are_refused(self):
        coordinator = self.make(1)
        with self.assertRaisesRegex(NotImplementedError, "virtual pinning"):
            await coordinator.execute(object(), "p", 1, pin=True)
        with self.assertRaisesRegex(NotImplementedError, "does not support unpin"):
            await coordinator.unpin(object(), "id")
        with self.assertRaisesRegex(NotImplementedError, "does not support abort"):
            await coordinator.abort(object(), "id")

    async def test_load_is_released_when_the_worker_fails(self):
        executor = SimpleNamespace(execute=AsyncMock(side_effect=RuntimeError("down")))
        coordinator = LMetricCoordinator([Worker(executor)], token_length=word_count)
        with self.assertRaises(RuntimeError):
            await coordinator.execute(object(), "p q", 1, affinity_key=3)
        self.assertEqual(coordinator.batch_size, [0])
        self.assertEqual(coordinator.queued_prefill_tokens, [0])
        self.assertNotIn(3, coordinator._affinity)

    async def test_query_processor_selects_lmetric(self):
        manager = SimpleNamespace(token_length=word_count)
        with (
            patch("vllm.kalypso.query_processor.KVMemoryManager.init"),
            patch(
                "vllm.kalypso.query_processor.KVMemoryManager.get_instance",
                return_value=manager,
            ),
        ):
            processor = QueryProcessor(
                "test-model", 100, workers=[Worker(object())], coordinator="lmetric",
            )
        self.assertIsInstance(processor.coordinator, LMetricCoordinator)
        self.assertEqual(processor.coordinator._token_length("a b"), 2)


if __name__ == "__main__":
    unittest.main()
