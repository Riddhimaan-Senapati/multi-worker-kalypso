# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only checks: python -m unittest discover -s tests/kalypso."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from vllm.kalypso.coordinator import CostAwareCoordinator
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.worker import Worker


def fake_worker(name, delay=0.0):
    async def execute(**kwargs):
        await asyncio.sleep(delay)
        return CompletionResult(name, f"{name}-id", "stop")

    return Worker(SimpleNamespace(execute=AsyncMock(side_effect=execute)))


def word_count(prompt):
    return len(prompt.split())


class CostAwareCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def test_empty_worker_list_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "at least one worker"):
            CostAwareCoordinator([], token_length=word_count)

    async def test_idle_workers_split_concurrent_requests(self):
        coordinator = CostAwareCoordinator(
            [fake_worker("a", 0.01), fake_worker("b", 0.01)],
            token_length=word_count,
        )
        results = await asyncio.gather(
            *(coordinator.execute(object(), "x " * 100, 8) for _ in range(4))
        )
        self.assertEqual(sorted(r.text for r in results), ["a", "a", "b", "b"])

    async def test_same_key_returns_to_the_cached_worker(self):
        coordinator = CostAwareCoordinator(
            [fake_worker("a"), fake_worker("b")], token_length=word_count
        )
        prefix = "context " * 500
        first = await coordinator.execute(object(), prefix + "filter", 8, affinity_key=7)
        cached = "ab".index(first.text)
        # Some load on the cached worker, but less than the 500 cached tokens.
        coordinator.outstanding_cost[cached] = 300
        second = await coordinator.execute(object(), prefix + "map", 64, affinity_key=7)
        self.assertEqual(first.text, second.text)

    async def test_key_moves_when_the_cached_worker_is_backed_up(self):
        coordinator = CostAwareCoordinator(
            [fake_worker("a"), fake_worker("b")], token_length=word_count
        )
        await coordinator.execute(object(), "context " * 50, 8, affinity_key=1)
        cached_worker = coordinator._affinity[1][0]
        coordinator.outstanding_cost[cached_worker] = 1_000_000
        result = await coordinator.execute(object(), "context " * 50, 8, affinity_key=1)
        self.assertEqual(result.text, "ab"[1 - cached_worker])
        self.assertEqual(coordinator._affinity[1][0], 1 - cached_worker)

    async def test_cost_weights_input_and_max_tokens(self):
        coordinator = CostAwareCoordinator(
            [fake_worker("a")], token_length=word_count,
            input_weight=2, output_weight=10,
        )
        _, cost, input_tokens = coordinator.choose("one two three", 8)
        self.assertEqual(input_tokens, 3)
        self.assertEqual(cost, 2 * 3 + 10 * 8)

    async def test_given_input_tokens_skip_the_tokenizer(self):
        def fail(prompt):
            raise AssertionError("tokenizer should not run")

        coordinator = CostAwareCoordinator([fake_worker("a")], token_length=fail)
        await coordinator.execute(object(), "p", 1, input_tokens=5)

    async def test_routing_hints_are_not_sent_to_the_executor(self):
        executor = SimpleNamespace(
            execute=AsyncMock(return_value=CompletionResult("a", "id", "stop"))
        )
        coordinator = CostAwareCoordinator([Worker(executor)], token_length=word_count)
        raw_request = object()
        await coordinator.execute(
            raw_request, "p", 12, priority=3, affinity_key=1, input_tokens=1,
        )
        executor.execute.assert_awaited_once_with(
            raw_request=raw_request, prompt="p", max_tokens=12, pin=False, priority=3
        )

    async def test_pinning_is_rejected(self):
        coordinator = CostAwareCoordinator([fake_worker("a")], token_length=word_count)
        with self.assertRaises(NotImplementedError):
            await coordinator.execute(object(), "p", 1, pin=True)

    async def test_unpin_and_abort_are_refused(self):
        coordinator = CostAwareCoordinator([fake_worker("a")], token_length=word_count)
        with self.assertRaisesRegex(NotImplementedError, "does not support unpin"):
            await coordinator.unpin(object(), "id")
        with self.assertRaisesRegex(NotImplementedError, "does not support abort"):
            await coordinator.abort(object(), "id")

    async def test_load_is_released_when_the_worker_fails(self):
        executor = SimpleNamespace(execute=AsyncMock(side_effect=RuntimeError("down")))
        coordinator = CostAwareCoordinator([Worker(executor)], token_length=word_count)
        with self.assertRaises(RuntimeError):
            await coordinator.execute(object(), "p", 1, affinity_key=3)
        self.assertEqual(coordinator.outstanding_cost, [0.0])
        self.assertNotIn(3, coordinator._affinity)


if __name__ == "__main__":
    unittest.main()
