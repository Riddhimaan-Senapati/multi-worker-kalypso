"""CPU regressions for task lineage and worker placement."""

import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.context import RETRY_TASK, ExecutionState, SemanticInput, SemContext
from vllm.kalypso.controller.stage import Stage, Task
from vllm.kalypso.coordinator import AffinityHashCoordinator
from vllm.kalypso.data import data
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.execution.pipeline_execution import AsyncPipelineExecutor
from vllm.kalypso.sem_ops.joins import CartesianProduct, IndexedCartesianProduct
from vllm.kalypso.worker import Worker


def context(text="row", **state):
    return SemContext(input=SemanticInput(text), state=ExecutionState(**state))


class RootTaskAffinityTests(unittest.IsolatedAsyncioTestCase):
    def test_each_loaded_input_has_its_own_root_including_repeated_queries(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.csv"
            path.write_text("data\nfirst\nsecond\n")
            with patch.object(
                KVMemoryManager,
                "get_instance",
                return_value=SimpleNamespace(token_length=lambda _: 1),
            ):
                request = object()
                first = list(data._data_source(request, path, None))
                repeated = list(data._data_source(request, path, None))
        roots = [ctx.state.root_task_id for ctx in first + repeated]
        self.assertEqual(len(set(roots)), 4)
        self.assertEqual([ctx.state.idx for ctx in first + repeated], [0, 1, 0, 1])

    def test_scheduler_task_replacements_keep_context_root(self):
        ctx = context()
        original = Task(ctx, stage_index=0)
        retry = Task(ctx, stage_index=0, op_index=1)
        downstream = Task(ctx, stage_index=1)
        self.assertEqual(len({t.task_id for t in [original, retry, downstream]}), 3)
        self.assertEqual(
            {t.root_task_id for t in [original, retry, downstream]},
            {ctx.state.root_task_id},
        )

    def test_both_join_paths_inherit_left_root(self):
        left = context("article")
        right = [context("reaction A"), context("reaction B")]
        ordinary = CartesianProduct(right)(left)
        indexed = IndexedCartesianProduct(right_table=right)
        with patch.object(
            indexed,
            "_query_retrieval",
            return_value=[
                {"metadata": [0, "reaction A"], "score": 0.9},
                {"metadata": [1, "reaction B"], "score": 0.91},
            ],
        ):
            retrieved = indexed(left)
        for child in ordinary + retrieved:
            self.assertEqual(child.state.root_task_id, left.state.root_task_id)
            self.assertIsNot(child.state, left.state)

    async def test_pipeline_retries_and_join_children_use_same_worker_per_root(self):
        workers = [
            Worker(
                SimpleNamespace(
                    execute=AsyncMock(
                        return_value=CompletionResult(str(i), str(i), "stop")
                    )
                )
            )
            for i in range(2)
        ]
        coordinator = AffinityHashCoordinator(workers)
        records = []

        class Op:
            def __init__(self, retry=False):
                self.retry = retry
                self.seen = set()

            def estimate_tokens(self, ctx):
                return 1

            async def __call__(self, ctx, **kwargs):
                root = ctx.state.root_task_id
                result = await ctx.state.coordinator.execute(
                    ctx.state.raw_request, "prompt", 1, affinity_key=root
                )
                records.append((root, int(result.text)))
                if self.retry and root not in self.seen:
                    self.seen.add(root)
                    return RETRY_TASK
                return True

        manager = Mock(
            bytes_per_token=1,
            _stage_min_capacity={1: 1, 2: 1},
            stage_usage=Mock(return_value=(0, 100)),
            return_stage_capacity=AsyncMock(return_value=False),
            rebalance_stage_capacity=AsyncMock(return_value=False),
            try_allocate_stage=AsyncMock(return_value=True),
            force_allocate_stage=AsyncMock(),
            release_stage=AsyncMock(),
        )
        roots = [
            context(coordinator=coordinator, raw_request=object()) for _ in range(2)
        ]
        with patch.object(KVMemoryManager, "get_instance", return_value=manager):
            stages = [
                Stage(
                    1,
                    [Op(retry=True)],
                    fanout_op=CartesianProduct([context("A"), context("B")]),
                ),
                Stage(2, [Op()]),
            ]
            executor = AsyncPipelineExecutor()
            executor.LOG_SCHEDULER = False
            output, _ = await executor.execute_tasks(roots, stages)
        self.assertEqual(len(output), 4)
        self.assertEqual(len(records), 8)
        self.assertEqual(
            {ctx.state.root_task_id for ctx in output},
            {ctx.state.root_task_id for ctx in roots},
        )
        for root in roots:
            placements = [
                worker for key, worker in records if key == root.state.root_task_id
            ]
            self.assertEqual(len(placements), 4)
            self.assertEqual(set(placements), {hash(root.state.root_task_id) % 2})


if __name__ == "__main__":
    unittest.main()
