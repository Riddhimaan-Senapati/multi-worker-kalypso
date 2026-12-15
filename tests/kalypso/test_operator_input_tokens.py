# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from vllm.kalypso.context import ExecutionState, SemanticInput, SemContext
from vllm.kalypso.controller.map_estimator import MapRatioEstimator
from vllm.kalypso.coordinator import CostAwareCoordinator
from vllm.kalypso.execution.executor import CompletionResult
from vllm.kalypso.execution.pipeline_execution import BlockingExecutor
from vllm.kalypso.sem_ops.classify import SemClassify
from vllm.kalypso.sem_ops.filters import CascadeOperator, SemFilter
from vllm.kalypso.sem_ops.map import SemMap
from vllm.kalypso.sem_ops.reducers import SemAgg, SemTopK
from vllm.kalypso.worker import Worker


class OperatorInputTokensTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.manager = SimpleNamespace(
            apply_chat_template=lambda prompt: json.dumps(prompt, sort_keys=True),
            token_length=Mock(side_effect=len),
            bytes_per_token=1,
        )
        self.addCleanup(patch.stopall)
        patch(
            "vllm.kalypso.budget.KVMemoryManager.get_instance",
            return_value=self.manager,
        ).start()
        patch.object(
            MapRatioEstimator,
            "instance",
            return_value=SimpleNamespace(get_ratio=lambda _: 0, update=Mock()),
        ).start()
        self.executor = SimpleNamespace(
            execute=AsyncMock(return_value=CompletionResult("A", "request", "stop"))
        )
        self.coordinator_tokenizer = Mock(
            side_effect=AssertionError("Operator omitted input_tokens")
        )
        self.coordinator = CostAwareCoordinator(
            [Worker(self.executor)], token_length=self.coordinator_tokenizer
        )

    def context(self, text="article"):
        return SemContext(
            input=SemanticInput(text),
            state=ExecutionState(
                raw_request=object(), coordinator=self.coordinator, idx=1
            ),
        )

    async def test_join_reuses_admission_count(self):
        ctx = self.context()
        ctx.input.add_right([{"role": "user", "content": "candidate"}])
        operator = SemFilter("match", position=1)
        expected = operator.estimate_tokens(ctx) - operator.max_tokens
        operator.estimate_tokens(ctx)
        self.assertEqual(self.manager.token_length.call_count, 1)

        await operator._run_single(ctx)

        self.assertEqual(self.manager.token_length.call_count, 1)
        self.assertEqual(self.coordinator._affinity, {})
        self.coordinator_tokenizer.assert_not_called()
        self.assertEqual(ctx.input.prompt_token_cache[1], expected)

    def test_changed_prompt_and_separate_contexts_get_their_own_counts(self):
        operator = SemFilter("match")
        first, second = self.context(), self.context("another article")
        initial = operator.estimate_tokens(first)
        operator.estimate_tokens(second)
        self.assertEqual(operator.estimate_tokens(first), initial)
        self.assertEqual(self.manager.token_length.call_count, 2)

        first.input.data[0]["content"] += " changed"
        self.assertGreater(operator.estimate_tokens(first), initial)
        self.assertEqual(self.manager.token_length.call_count, 3)

    async def test_all_operator_calls_skip_the_coordinator_tokenizer(self):
        await SemMap("extract")._run_single(self.context())
        await SemFilter("match")._run_single(self.context())
        await SemClassify(["A", "B"])(self.context())

        cascade = CascadeOperator("match")
        ctx = self.context()
        _, prompt = cascade._build_prompts(ctx)
        await cascade._fallback_to_main_executor(ctx, prompt, 0)

        aggregate = SemAgg("summarize")
        reducer = aggregate._build_reducer([self.context(), self.context("second")])
        await reducer()

        async def run_tasks(*, seeds, task_builder, **kwargs):
            return [await task_builder(seed)() for seed in seeds]

        topk = SemTopK("rank")
        with patch.object(BlockingExecutor, "execute_tasks", side_effect=run_tasks):
            await topk._partition(self.context(), [self.context("second")])
        await topk._compare(self.context(), self.context("second"))

        self.assertEqual(self.executor.execute.await_count, 8)
        self.coordinator_tokenizer.assert_not_called()


if __name__ == "__main__":
    unittest.main()
