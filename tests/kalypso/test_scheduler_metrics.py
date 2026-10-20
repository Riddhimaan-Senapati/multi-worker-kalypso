# SPDX-License-Identifier: Apache-2.0
"""CPU tests for actual scheduler events, independent of model weights."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from prometheus_client import CollectorRegistry

from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.context import RETRY_TASK
from vllm.kalypso.controller.stage import Stage
from vllm.kalypso.execution.pipeline_execution import AsyncPipelineExecutor
from vllm.kalypso.metrics import PipelineMetrics, SchedulerMetrics


class SchedulerMetricsTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.registry = CollectorRegistry()
        self.metrics = SchedulerMetrics(self.registry)
        self.manager = Mock(
            bytes_per_token=1,
            _stage_min_capacity={1: 1},
            stage_usage=Mock(return_value=(0, 100)),
            return_stage_capacity=AsyncMock(return_value=False),
            try_allocate_stage=AsyncMock(return_value=True),
            force_allocate_stage=AsyncMock(),
            release_stage=AsyncMock(),
        )

    def value(self, name):
        return self.registry.get_sample_value(f"kalypso:{name}", {"stage": "1"})

    async def execute(self, op):
        with (
            patch.object(KVMemoryManager, "get_instance", return_value=self.manager),
            patch("vllm.kalypso.metrics.scheduler_metrics", return_value=self.metrics),
        ):
            stage = Stage(1, [op])
            executor = AsyncPipelineExecutor()
            executor.LOG_SCHEDULER = False
            ctx = SimpleNamespace(state=SimpleNamespace(pin_req_id=None))
            return await executor.execute_tasks([ctx], [stage])

    async def test_retry_is_not_counted_as_a_completed_task(self):
        class Op:
            calls = 0

            def estimate_tokens(self, ctx):
                return 1

            async def __call__(self, ctx, **kwargs):
                self.calls += 1
                return RETRY_TASK if self.calls == 1 else True

        out, _ = await self.execute(Op())
        self.assertEqual(len(out), 1)
        self.assertEqual(self.value("tasks_started_total"), 2)
        self.assertEqual(self.value("tasks_completed_total"), 1)
        self.assertEqual(self.value("task_retries_total"), 1)
        self.assertEqual(self.value("tasks_failed_total"), 0)
        self.assertEqual(self.value("task_queue_wait_seconds_count"), 2)
        self.assertEqual(self.value("task_execution_seconds_count"), 2)
        self.assertEqual(self.value("tasks_queued"), 0)
        self.assertEqual(self.value("tasks_running"), 0)

    async def test_forced_admission_is_counted(self):
        self.manager.try_allocate_stage.return_value = False

        class Op:
            estimate_tokens = staticmethod(lambda ctx: 1)

            async def __call__(self, ctx, **kwargs):
                return True

        await self.execute(Op())
        self.assertEqual(self.value("forced_admissions_total"), 1)
        self.assertEqual(self.value("tasks_started_total"), 1)
        self.assertEqual(self.value("tasks_completed_total"), 1)

    async def test_filtered_task_is_completed(self):
        class Filter:
            estimate_tokens = staticmethod(lambda ctx: 1)

            async def __call__(self, ctx, **kwargs):
                return False

        out, _ = await self.execute(Filter())
        self.assertEqual(out, [])
        self.assertEqual(self.value("tasks_completed_total"), 1)

    async def test_failure_clears_gauges_and_counts_failure(self):
        class Failure:
            estimate_tokens = staticmethod(lambda ctx: 1)

            async def __call__(self, ctx, **kwargs):
                raise RuntimeError("operator failed")

        with self.assertRaisesRegex(RuntimeError, "operator failed"):
            await self.execute(Failure())
        self.assertEqual(self.value("tasks_failed_total"), 1)
        self.assertEqual(self.value("tasks_completed_total"), 0)
        self.assertEqual(self.value("tasks_running"), 0)
        self.assertEqual(self.value("tasks_queued"), 0)

    async def test_cancellation_clears_gauges(self):
        entered = asyncio.Event()

        class Slow:
            estimate_tokens = staticmethod(lambda ctx: 1)

            async def __call__(self, ctx, **kwargs):
                entered.set()
                await asyncio.Event().wait()

        task = asyncio.create_task(self.execute(Slow()))
        await asyncio.wait_for(entered.wait(), timeout=2)
        self.assertEqual(self.value("tasks_running"), 1)
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertEqual(self.value("tasks_cancelled_total"), 1)
        self.assertEqual(self.value("tasks_running"), 0)

    def test_overlapping_pipelines_sum_live_gauges_and_cleanup_independently(self):
        stages = [SimpleNamespace(stage_id=1, waiting_tasks=[1, 2], running_tasks={})]
        first = PipelineMetrics(stages, self.metrics)
        second = PipelineMetrics(stages, self.metrics)
        first.update({}, {})
        second.update({}, {})
        self.assertEqual(self.value("tasks_queued"), 4)
        first.close()
        self.assertEqual(self.value("tasks_queued"), 2)
        second.close()
        self.assertEqual(self.value("tasks_queued"), 0)


if __name__ == "__main__":
    unittest.main()
