"""Prepared-plan baseline tests without model weights or GPUs."""

import asyncio
import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.context import ExecutionState, SemanticInput, SemContext
from vllm.kalypso.controller.plan import SemanticPlan
from vllm.kalypso.controller.stage import Stage
from vllm.kalypso.distributed.api import router
from vllm.kalypso.distributed.dispatcher import execute_distributed
from vllm.kalypso.distributed.plan_wire import (
    Operator, PlanItem, PreparedPlanRequest, PreparedPlanResponse, Row,
    decode_plan, decode_row, encode_plan, encode_row,
)
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.query_processor import QueryProcessor
from vllm.kalypso.sem_ops import ops


class Tokenizer:
    def encode(self, text, **kwargs):
        return str(text).split()

    def apply_chat_template(self, messages, **kwargs):
        return json.dumps(messages)


class DistributedTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        tokenizer = patch(
            "vllm.kalypso.budget.AutoTokenizer.from_pretrained",
            return_value=Tokenizer(),
        )
        estimator = patch("vllm.kalypso.budget.compute_bytes_per_token", return_value=1)
        tokenizer.start()
        estimator.start()
        self.addCleanup(tokenizer.stop)
        self.addCleanup(estimator.stop)
        self.manager = KVMemoryManager("test-model", 100_000, None)
        singleton = patch.object(KVMemoryManager, "_instance", self.manager)
        singleton.start()
        self.addCleanup(singleton.stop)
        self.executor = SimpleNamespace(
            execute=AsyncMock(return_value=CompletionResult("true", "r1", "stop")),
            unpin=AsyncMock(),
        )
        self.app = FastAPI()
        self.app.state.kalypso_workers = {}
        self.raw = SimpleNamespace(app=self.app)
        self.processor = QueryProcessor.__new__(QueryProcessor)
        self.processor.model_name = "test-model"
        self.processor.executor = self.executor
        self.processor.virtual_pinning = True
        self.processor._execution_lock = asyncio.Lock()
        self.processor._cleanup_query_pins = AsyncMock()

    def rows(self, count):
        return [SemContext(
            input=SemanticInput(data=f"row {i}"),
            state=ExecutionState(idx=i, raw_request=self.raw, executor=self.executor),
        ) for i in range(count)]

    def plan(self):
        return [[Stage(1, [ops.SemFilter("keep", position=0)])]]

    def transport(self, handler):
        client_cls = httpx.AsyncClient
        return patch(
            "vllm.kalypso.distributed.dispatcher.httpx.AsyncClient",
            side_effect=lambda **kwargs: client_cls(
                transport=httpx.MockTransport(handler), **kwargs
            ),
        )

    def test_wire_preserves_plan_rows_and_replicated_join_table(self):
        rows = self.rows(2)
        rows[0].input.right_data = [{"role": "user", "content": "joined"}]
        rows[0].state.helper_score = 0.75
        rows[0].output = [{"map": "prior result"}]
        stage = self.plan()[0][0]
        stage.fanout_op = ops.CartesianProduct(rows, position=1)
        stage.operators[0].pin = True
        wire = encode_plan([[stage]])
        payload = PreparedPlanRequest(
            query_id="q", shard_id=1, model_name="test-model", plan=wire,
            rows=[encode_row(rows[0])],
        )
        payload = PreparedPlanRequest.model_validate_json(payload.model_dump_json())
        rebuilt = decode_plan(payload.plan, self.raw, self.executor)
        row = decode_row(payload.rows[0], self.raw, self.executor)
        self.assertEqual(row.input.right_data, rows[0].input.right_data)
        self.assertEqual(row.output, rows[0].output)
        self.assertEqual(row.state.helper_score, 0.75)
        self.assertIs(row.state.executor, self.executor)
        self.assertIsNone(row.state.pin_req_id)
        self.assertTrue(rebuilt[0][0].operators[0].pin)
        self.assertEqual(len(rebuilt[0][0].fanout_op.right_table), 2)

    def test_planning_and_deserialization_do_not_register_budgets(self):
        planner = SemanticPlan(self.executor)
        plan = planner.build(self.rows(2), [ops.SemFilter("keep")])
        decode_plan(encode_plan(plan), self.raw, self.executor)
        self.assertEqual(self.manager._stage_capacity, {})

    def test_rejects_arbitrary_operator_and_invalid_plan_shape(self):
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            decode_plan([PlanItem(operator=Operator(kind="eval", args={}))],
                        self.raw, self.executor)
        with self.assertRaisesRegex(ValueError, "exactly one"):
            decode_plan([PlanItem()], self.raw, self.executor)

    async def test_prepared_worker_uses_local_scheduler_without_replanning(self):
        payload = PreparedPlanRequest(
            query_id="q", shard_id=1, model_name="test-model",
            plan=encode_plan(self.plan()), rows=[encode_row(r) for r in self.rows(3)],
        )
        with patch.object(SemanticPlan, "parse_ops", side_effect=AssertionError), \
                patch.object(SemanticPlan, "build", side_effect=AssertionError):
            result = await self.processor.execute_prepared(self.raw, payload)
        self.assertEqual(sorted(r.state.idx for r in result), [0, 1, 2])
        self.assertEqual(self.executor.execute.await_count, 3)
        self.assertEqual(self.manager._stage_used[1], 0)
        self.processor._cleanup_query_pins.assert_awaited_once()

    async def test_round_robin_starts_workers_while_leader_waits(self):
        self.app.state.kalypso_workers = {
            "http://w1": {"status": "healthy"},
            "http://w2": {"status": "healthy"},
            "http://dead": {"status": "unhealthy"},
            "http://new": {"status": "registered"},
        }
        remote_started = asyncio.Event()
        assignments = {}

        async def local(request, rows, plan):
            assignments["local"] = [r.state.idx for r in rows]
            await asyncio.wait_for(remote_started.wait(), 1)
            return rows

        async def remote(request):
            self.assertEqual(request.url.path, "/v1/semantic/execute-plan")
            payload = PreparedPlanRequest.model_validate_json(request.content)
            assignments[request.url.host] = [r.idx for r in payload.rows]
            remote_started.set()
            return httpx.Response(200, json=PreparedPlanResponse(
                query_id=payload.query_id, shard_id=payload.shard_id, rows=payload.rows,
            ).model_dump(mode="json"))

        self.processor.run_local_plan = local
        with self.transport(remote):
            result = await execute_distributed(self.processor, self.raw, self.rows(8), self.plan())
        self.assertEqual(assignments, {"local": [0, 3, 6], "w1": [1, 4, 7], "w2": [2, 5]})
        self.assertEqual(sorted(r.state.idx for r in result), list(range(8)))

    async def test_worker_retries_inside_its_local_scheduler(self):
        self.executor.execute.side_effect = [
            CompletionResult("partial", "r1", "length"),
            CompletionResult("complete", "r2", "stop"),
        ]
        plan = [[Stage(1, [ops.SemMap("extract", position=0)])]]
        payload = PreparedPlanRequest(
            query_id="retry", shard_id=1, model_name="test-model",
            plan=encode_plan(plan), rows=[encode_row(self.rows(1)[0])],
        )
        result = await self.processor.execute_prepared(self.raw, payload)
        self.assertEqual(len(result), 1)
        self.assertEqual(self.executor.execute.await_count, 2)
        self.assertEqual(
            self.executor.execute.await_args_list[1].kwargs["max_tokens"], 512
        )
        self.assertEqual(result[0].state.retry_op_position, -1)

    async def test_local_shards_are_serialized(self):
        first_started = asyncio.Event()
        release = asyncio.Event()
        entered = []

        async def run(ctxs, plan):
            entered.append(ctxs[0].state.idx)
            first_started.set()
            await release.wait()
            return ctxs

        with patch.object(SemanticPlan, "run_prepared", side_effect=run):
            rows = self.rows(2)
            first = asyncio.create_task(
                self.processor.run_local_plan(self.raw, rows[:1], [])
            )
            await first_started.wait()
            second = asyncio.create_task(
                self.processor.run_local_plan(self.raw, rows[1:], [])
            )
            await asyncio.sleep(0)
            self.assertEqual(entered, [0])
            release.set()
            await asyncio.gather(first, second)
        self.assertEqual(entered, [0, 1])

    async def test_cancelled_shard_drains_tasks_before_cleanup(self):
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def execute(**kwargs):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.set()

        self.executor.execute.side_effect = execute
        task = asyncio.create_task(
            self.processor.run_local_plan(self.raw, self.rows(1), self.plan())
        )
        await started.wait()
        task.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await task
        self.assertTrue(stopped.is_set())
        self.processor._cleanup_query_pins.assert_awaited_once()
        self.assertFalse(self.processor._execution_lock.locked())

    async def test_global_operator_runs_once_after_all_shards(self):
        self.app.state.kalypso_workers = {"http://w1": {"status": "healthy"}}
        barrier = ops.SemTopK("rank", k=1)
        calls = []

        async def local(request, rows, plan):
            calls.append((plan, [r.state.idx for r in rows]))
            return rows

        async def remote(request):
            payload = PreparedPlanRequest.model_validate_json(request.content)
            return httpx.Response(200, json=PreparedPlanResponse(
                query_id=payload.query_id, shard_id=payload.shard_id, rows=payload.rows,
            ).model_dump(mode="json"))

        self.processor.run_local_plan = local
        with self.transport(remote):
            await execute_distributed(self.processor, self.raw, self.rows(4), self.plan() + [barrier])
        self.assertEqual(calls[-1][0], [barrier])
        self.assertEqual(sorted(calls[-1][1]), [0, 1, 2, 3])

    async def test_worker_failure_waits_for_local_and_fails_whole_query(self):
        self.app.state.kalypso_workers = {"http://w1": {"status": "healthy"}}
        completed = asyncio.Event()

        async def local(request, rows, plan):
            await asyncio.sleep(0.01)
            completed.set()
            return rows

        self.processor.run_local_plan = local
        with self.transport(lambda request: httpx.Response(503)):
            with self.assertRaises(HTTPException) as caught:
                await execute_distributed(self.processor, self.raw, self.rows(4), self.plan())
        self.assertEqual(caught.exception.status_code, 502)
        self.assertTrue(completed.is_set())

    async def test_no_workers_preserves_local_path_and_empty_shards_are_skipped(self):
        self.processor.run_local_plan = AsyncMock(return_value=[])
        await execute_distributed(self.processor, self.raw, self.rows(2), self.plan())
        self.processor.run_local_plan.assert_awaited_once()
        self.app.state.kalypso_workers = {"http://w1": {"status": "healthy"}}
        with self.transport(lambda request: self.fail("Empty shard was dispatched")):
            await execute_distributed(self.processor, self.raw, self.rows(1), self.plan())

    def test_endpoint_rejects_model_mismatch_and_returns_correlation_ids(self):
        self.app.include_router(router)
        self.app.state.query_processor = self.processor
        self.processor.execute_prepared = AsyncMock(return_value=self.rows(1))
        payload = PreparedPlanRequest(
            query_id="q", shard_id=2, model_name="test-model", plan=[], rows=[],
        )
        with TestClient(self.app) as client:
            response = client.post("/v1/semantic/execute-plan", json=payload.model_dump())
            self.assertEqual(response.status_code, 200)
            self.assertEqual(response.json()["shard_id"], 2)
            payload.model_name = "wrong-model"
            response = client.post("/v1/semantic/execute-plan", json=payload.model_dump())
            self.assertEqual(response.status_code, 409)


if __name__ == "__main__":
    unittest.main()
