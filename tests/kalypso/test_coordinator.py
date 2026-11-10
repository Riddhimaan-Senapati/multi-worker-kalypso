# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""CPU-only checks: python -m unittest discover -s tests/kalypso."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from vllm.kalypso.context import ExecutionState, SemanticInput, SemContext
from vllm.kalypso.coordinator import SingleWorkerCoordinator
from vllm.kalypso.data import data
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.execution.vllm_executor import VLLMExecutor
from vllm.kalypso.query_processor import QueryProcessor
from vllm.kalypso.sem_ops.filters import SemFilter
from vllm.kalypso.sem_ops.joins import CartesianProduct
from vllm.kalypso.sem_ops.reducers import SemAgg
from vllm.kalypso.worker import Worker


class CoordinatorTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = SimpleNamespace(
            token_length=lambda _: 1,
            apply_chat_template=lambda _: "prompt",
        )
        patcher = patch(
            "vllm.kalypso.budget.KVMemoryManager.get_instance",
            return_value=self.manager,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_single_worker_preserves_executor_calls_and_results(self):
        result = CompletionResult("answer", "request-1", "stop")
        executor = SimpleNamespace(
            execute=AsyncMock(return_value=result), unpin=AsyncMock(), abort=AsyncMock()
        )
        worker = Worker(executor)
        coordinator = SingleWorkerCoordinator(worker)
        raw_request = object()
        prompt = [{"role": "user", "content": "question"}]
        self.assertIs(worker.get_executor(), executor)
        self.assertIs(
            await coordinator.execute(raw_request, prompt, 12, pin=True, priority=7),
            result,
        )
        executor.execute.assert_awaited_once_with(
            raw_request=raw_request, prompt=prompt, max_tokens=12, pin=True, priority=7
        )
        await coordinator.unpin(raw_request, result.request_id)
        await coordinator.abort(raw_request, result.request_id)
        executor.unpin.assert_awaited_once_with(raw_request, result.request_id)
        executor.abort.assert_awaited_once_with(raw_request, result.request_id)

    async def test_startup_keeps_one_local_vllm_executor(self):
        with patch("vllm.kalypso.query_processor.KVMemoryManager.init"):
            processor = QueryProcessor("test-model", 100)
        self.assertIsInstance(processor.coordinator, SingleWorkerCoordinator)
        executor = processor.coordinator.worker.get_executor()
        self.assertIsInstance(executor, VLLMExecutor)
        self.assertEqual(executor.model, "test-model")

    async def test_contexts_filters_joins_and_reducers_use_coordinator(self):
        coordinator = SimpleNamespace(
            execute=AsyncMock(
                side_effect=[
                    CompletionResult("", "filter-pin", "stop"),
                    CompletionResult("true", "filter-result", "stop"),
                    CompletionResult("summary", "reduce-result", "stop"),
                ]
            ),
            unpin=AsyncMock(),
        )
        manager = self.manager
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.csv"
            path.write_text("data\nleft row\n")
            with patch.object(
                data.KVMemoryManager, "get_instance", return_value=manager
            ):
                ctx = list(data._data_source(object(), path, coordinator))[0]
        self.assertIs(ctx.state.coordinator, coordinator)
        self.assertTrue(
            await SemFilter("Keep row", pin=True)._run_single(ctx, priority=7)
        )
        self.assertEqual(ctx.state.pin_req_id, "filter-pin")
        right = SemContext(input=SemanticInput("right row"), state=ExecutionState())
        joined = CartesianProduct([right])(ctx)[0]
        self.assertIs(joined.state.coordinator, coordinator)
        with patch(
            "vllm.kalypso.sem_ops.reducers.KVMemoryManager.get_instance",
            return_value=manager,
        ):
            reduced = await SemAgg("Combine rows")._reduce_chunk([joined])
        self.assertIs(reduced.state.coordinator, coordinator)
        self.assertIn("summary", reduced.input.data[0]["content"])
        self.assertEqual(coordinator.execute.await_count, 3)

    async def test_filter_releases_pin_through_coordinator(self):
        coordinator = SimpleNamespace(
            execute=AsyncMock(return_value=CompletionResult("false", "pin", "stop")),
            unpin=AsyncMock(),
        )
        raw_request = object()
        ctx = SemContext(
            input=SemanticInput("row"),
            state=ExecutionState(raw_request=raw_request, coordinator=coordinator),
        )
        self.assertFalse(await SemFilter("Keep row", pin=True)._run_single(ctx))
        coordinator.unpin.assert_awaited_once_with(raw_request, "pin")
        self.assertIsNone(ctx.state.pin_req_id)


if __name__ == "__main__":
    unittest.main()
