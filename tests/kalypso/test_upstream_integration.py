# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import asyncio
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call, patch

from vllm.kalypso.context import ExecutionState, SemanticInput, SemContext
from vllm.kalypso.controller.stage import Stage
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.execution.pipeline_execution import AsyncPipelineExecutor
from vllm.kalypso.query_processor import QueryProcessor
from vllm.kalypso.sem_ops.filters import SemFilter
from vllm.kalypso.sem_ops.map import SemMap


class UpstreamIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = Mock(bytes_per_token=1)
        self.manager.apply_chat_template.side_effect = str
        self.manager.token_length.side_effect = len
        self.manager.release_stage = AsyncMock()
        patcher = patch(
            "vllm.kalypso.budget.KVMemoryManager.get_instance",
            return_value=self.manager,
        )
        patcher.start()
        self.addCleanup(patcher.stop)

    async def test_pipeline_bypasses_admission_and_still_uses_coordinator(self):
        coordinator = SimpleNamespace(
            execute=AsyncMock(return_value=CompletionResult("true", "result", "stop"))
        )
        ctx = SemContext(
            input=SemanticInput("row"),
            state=ExecutionState(coordinator=coordinator, affinity_key="row-1"),
        )
        stage = Stage(1, [SemFilter("Keep row")])
        executor = AsyncPipelineExecutor()
        executor.MEMORY_ADMISSION_CONTROL = False
        executor.LOG_SCHEDULER = False

        results, _ = await executor.execute_tasks([ctx], [stage])

        self.assertEqual(results, [ctx])
        self.manager.try_allocate_stage.assert_not_called()
        self.manager.force_allocate_stage.assert_not_called()
        coordinator.execute.assert_awaited_once()
        self.assertEqual(coordinator.execute.call_args.kwargs["affinity_key"], "row-1")

    async def test_multi_worker_admission_uses_threads_and_caps_active_tasks(self):
        executor = AsyncPipelineExecutor(multi_worker=True)
        executor.LOG_SCHEDULER = False
        self.manager._stage_min_capacity = {1: 1}
        self.manager.stage_usage.return_value = (0, 1000000)
        self.manager.stage_free.return_value = 1000000
        self.manager.try_allocate_stage = AsyncMock(return_value=True)
        stage = Stage(1, [SemFilter("Keep row")])
        token_threads = set()

        def count_tokens(prompt):
            token_threads.add(threading.get_ident())
            return len(prompt)

        self.manager.token_length.side_effect = count_tokens
        peak = 0

        async def complete(**kwargs):
            nonlocal peak
            peak = max(peak, stage.running_count())
            return CompletionResult("true", "result", "stop")

        coordinator = SimpleNamespace(execute=complete)
        rows = [
            SemContext(SemanticInput(str(i)), state=ExecutionState(coordinator=coordinator))
            for i in range(260)
        ]
        results, _ = await executor.execute_tasks(rows, [stage])

        self.assertTrue(token_threads - {threading.get_ident()})
        self.assertEqual(peak, 250)
        self.assertCountEqual(results, rows)
        self.assertEqual(self.manager.try_allocate_stage.await_count, len(rows))
        self.assertEqual(self.manager.release_stage.await_count, len(rows))

    async def test_query_blocking_default_and_override_keep_coordinator(self):
        with patch("vllm.kalypso.query_processor.KVMemoryManager.init"):
            processor = QueryProcessor("model", 100, blocking=True)
        processor.LOG_QUERY_KV_STATS = False
        processor._cleanup_query_pins = AsyncMock()
        with patch("vllm.kalypso.query_processor.SemanticPlan") as plan_class:
            plan_class.return_value.execute = AsyncMock(return_value=[])
            for override, expected in ((None, True), (False, False), (True, True)):
                with self.subTest(blocking=override):
                    await processor.execute(object(), object(), blocking=override)
                    plan_class.assert_called_with(
                        processor.coordinator, virtual_pinning=True, blocking=expected
                    )

    async def test_cancelled_map_releases_data_pin_and_inherited_pin(self):
        coordinator = SimpleNamespace(
            execute=AsyncMock(side_effect=[
                CompletionResult("", "data-pin", "stop"),
                asyncio.CancelledError(),
            ]),
            unpin=AsyncMock(),
        )
        raw_request = object()
        ctx = SemContext(
            input=SemanticInput("row"),
            state=ExecutionState(
                raw_request=raw_request, coordinator=coordinator, pin_req_id="old-pin"
            ),
        )
        with patch("vllm.kalypso.sem_ops.map.MapRatioEstimator.instance") as estimator:
            estimator.return_value.get_ratio.return_value = 0
            with self.assertRaises(asyncio.CancelledError):
                await SemMap("Extract", pin=True)._run_single(ctx)

        coordinator.unpin.assert_has_awaits([
            call(raw_request, "data-pin"), call(raw_request, "old-pin")
        ], any_order=True)
        self.assertEqual(coordinator.unpin.await_count, 2)
        self.assertIsNone(ctx.state.pin_req_id)


    def test_local_executor_uses_served_model_name(self):
        # Offline (HF_HUB_OFFLINE=1) or local-path runs resolve the model to a
        # snapshot path, but the chat endpoint only answers to the served
        # name; using the path returned 404 and surfaced as KeyError: 'id'.
        path = "/hf/hub/models--Qwen--Qwen2.5-7B-Instruct/snapshots/abc"
        with patch("vllm.kalypso.query_processor.KVMemoryManager.init") as init:
            processor = QueryProcessor(
                path, 100, served_model="Qwen/Qwen2.5-7B-Instruct"
            )
        init.assert_called_once_with(path, 100)
        self.assertEqual(processor.model_name, path)
        self.assertEqual(
            processor.coordinator.worker.get_executor().model,
            "Qwen/Qwen2.5-7B-Instruct",
        )

    def test_local_executor_defaults_to_model_name(self):
        with patch("vllm.kalypso.query_processor.KVMemoryManager.init"):
            processor = QueryProcessor("model", 100)
        self.assertEqual(processor.coordinator.worker.get_executor().model, "model")

    async def test_filter_treats_missing_completion_text_as_empty(self):
        coordinator = SimpleNamespace(
            execute=AsyncMock(return_value=CompletionResult(None, "result", "stop"))
        )
        ctx = SemContext(
            input=SemanticInput("row"),
            state=ExecutionState(coordinator=coordinator, affinity_key="row-1"),
        )

        await SemFilter("Keep row")._run_single(ctx)

        self.assertEqual(list(ctx.output[-1].values()), [""])


if __name__ == "__main__":
    unittest.main()
