# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from vllm.kalypso import op_usage
from vllm.kalypso.context import (
    RETRY_TASK,
    ExecutionState,
    SemanticInput,
    SemContext,
)
from vllm.kalypso.controller.map_estimator import MapRatioEstimator
from vllm.kalypso.controller.plan import SemanticPlan
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.sem_ops.map import SemMap


class SemMapOutputLimitTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        manager = SimpleNamespace(
            apply_chat_template=lambda prompt: json.dumps(prompt, sort_keys=True),
            token_length=Mock(side_effect=len),
            bytes_per_token=1,
        )
        self.addCleanup(patch.stopall)
        patch(
            "vllm.kalypso.budget.KVMemoryManager.get_instance",
            return_value=manager,
        ).start()
        # No ratio yet, so the plan is the prompt length: far above the limits
        # these tests set.
        patch.object(
            MapRatioEstimator,
            "instance",
            return_value=SimpleNamespace(get_ratio=lambda _: None, update=Mock()),
        ).start()
        self.coordinator = SimpleNamespace(execute=AsyncMock(), unpin=AsyncMock())
        op_usage.snapshot_and_reset()
        self.addCleanup(op_usage.snapshot_and_reset)

    def context(self):
        return SemContext(
            input=SemanticInput("a long clinical note " * 50),
            state=ExecutionState(
                raw_request=object(), coordinator=self.coordinator, idx=1
            ),
        )

    def respond(self, *finish_reasons):
        self.coordinator.execute.side_effect = [
            CompletionResult("text", f"request-{i}", reason)
            for i, reason in enumerate(finish_reasons)
        ]

    def sent_max_tokens(self):
        return [
            call.kwargs["max_tokens"]
            for call in self.coordinator.execute.call_args_list
        ]

    async def test_length_below_the_limit_retries_up_to_the_limit(self):
        operator = SemMap("extract", position=1, max_output_tokens=4096)
        ctx = self.context()
        planned = operator._planned_max_tokens(ctx)
        self.assertLess(planned, 4096)
        self.respond("length", "stop")

        self.assertIs(await operator._run_single(ctx), RETRY_TASK)
        await operator._run_single(ctx)

        self.assertEqual(self.sent_max_tokens(), [planned, 4096])
        self.assertEqual(op_usage.snapshot_and_reset()["unknown"]["map_retries"], 1)

    async def test_plan_is_clamped_and_truncation_at_the_limit_is_kept(self):
        operator = SemMap("extract", position=1, max_output_tokens=16)
        ctx = self.context()
        self.respond("length")

        result = await operator._run_single(ctx)

        self.assertIs(result, ctx)
        self.assertEqual(self.sent_max_tokens(), [16])
        self.assertEqual(ctx.output[-1], {str(SemMap): "text"})
        counts = op_usage.snapshot_and_reset()["unknown"]
        self.assertEqual(counts["map_cap_hits"], 1)
        self.assertNotIn("map_retries", counts)

    def test_default_limit_is_the_global_cap(self):
        self.assertEqual(SemMap("extract").output_limit, SemMap.MAX_TOKEN_LIMIT)
        self.assertEqual(
            SemMap("extract", max_output_tokens=100_000).output_limit,
            SemMap.MAX_TOKEN_LIMIT,
        )

    def test_rejects_invalid_limits(self):
        for bad in (0, -1, 1.5, "16", True):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                SemMap("extract", max_output_tokens=bad)

    def test_plan_passes_op_max_tokens_to_sem_map(self):
        plan = SemanticPlan(SimpleNamespace(workers=[object()]))
        with patch("builtins.print"):
            ops = plan.parse_ops([
                {"op": "sem_map", "args": {"prompt": "id", "max_tokens": 16}},
                {"op": "sem_map", "args": {"prompt": "fix"}},
            ])
        self.assertEqual(
            [op.output_limit for op in ops], [16, SemMap.MAX_TOKEN_LIMIT]
        )


if __name__ == "__main__":
    unittest.main()
