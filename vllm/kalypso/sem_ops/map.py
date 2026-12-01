import asyncio
import math
import os
from typing import Any, List

import requests

from .base import BaseOp, OpBehavior, OpName
from .prompt_utils import (
    add_assistant_prompt,
    get_data_prompt,
    get_prompt,
    get_system_prompt,
)
from vllm.kalypso.context import (
    RETRY_TASK,
    ExecutionState,
    SemContext,
    SemanticInput,
)
from vllm.kalypso import op_usage
from vllm.kalypso.budget import KVMemoryManager
from vllm.kalypso.controller.map_estimator import MapRatioEstimator
from vllm.kalypso.execution.pipeline_execution import BlockingExecutor


class SemMap(BaseOp):
    MAX_TOKEN_LIMIT = 8192
    LOG = False
    LOG_RETRY_TRACE = True
    def __init__(
        self,
        instruction,
        max_tokens=MAX_TOKEN_LIMIT,
        expand=False,
        pin=False,
        unpin=False,
        position=-1,
        predicate=False,
        max_output_tokens=None,
    ):
        super().__init__(
            behavior=OpBehavior.TUPLE_INDEPENDENT,
            position=position,
            predicate=predicate,
        )
        if max_output_tokens is not None and (
            isinstance(max_output_tokens, bool)
            or not isinstance(max_output_tokens, int)
            or max_output_tokens <= 0
        ):
            raise ValueError(
                "sem_map max_tokens must be a positive integer, "
                f"got {max_output_tokens!r}"
            )
        self.instruction = instruction
        self.max_tokens = max_tokens
        # Hard output bound: the estimator's plan never exceeds it, and a
        # length-truncated answer is retried at most up to it.
        self.output_limit = min(
            max_output_tokens or SemMap.MAX_TOKEN_LIMIT, SemMap.MAX_TOKEN_LIMIT
        )
        self.expand = expand
        self.pin = pin
        self.unpin = unpin
        self.instruction_token_len = KVMemoryManager.get_instance().token_length(self.instruction) + max_tokens

    def _planned_max_tokens(self, ctx, prompt_token_len=None) -> int:
        if (
            ctx.state.retry_op_position == self.position
            and ctx.state.retry_max_tokens > 0
        ):
            return ctx.state.retry_max_tokens

        if prompt_token_len is None:
            data_prompt, prompt = self._build_prompt(ctx)
            prompt_token_len = self.input_tokens(ctx, data_prompt)

        ratio = MapRatioEstimator.instance().get_ratio(self.position)
        planned = int(ratio * prompt_token_len) if ratio else int(prompt_token_len)
        return min(planned, self.output_limit)

    def _build_prompt(self, ctx):
        data_prompt = ctx.input.data if 'system' in ctx.input.data[0]['role'] else get_system_prompt() + ctx.input.data
        return data_prompt, get_prompt(self.instruction, ctx.input.data, op=OpName.SEM_MAP)

    def admission_input_tokens(self, ctx):
        data_prompt, _ = self._build_prompt(ctx)
        return self.input_tokens(ctx, data_prompt)

    def estimate_tokens(self, ctx, prompt_token_len=None):
        if prompt_token_len is None:
            prompt_token_len = self.admission_input_tokens(ctx)
        self.max_tokens = self._planned_max_tokens(ctx, prompt_token_len)
        return prompt_token_len + self.max_tokens
    
    
    async def _run_single(self, ctx: SemContext, priority: int = 0):
        coordinator = ctx.state.coordinator
        raw_request = ctx.state.raw_request
        previous_pin_req_id = ctx.state.pin_req_id if self.pin else None

        data_prompt, prompt = self._build_prompt(ctx)
        input_token_len = self.input_tokens(ctx, data_prompt)
        max_tokens = self._planned_max_tokens(ctx, input_token_len)

        data_pin_req_id = None
        try:
            if self.pin:
                data_result = await coordinator.execute(
                    raw_request=raw_request,
                    prompt=data_prompt,
                    max_tokens=1,
                    pin=self.pin,
                    priority=priority,
                    affinity_key=ctx.state.affinity_key,
                    input_tokens=self.input_tokens(ctx, data_prompt),
                )
                data_pin_req_id = data_result.request_id
            output = await coordinator.execute(
                raw_request=raw_request,
                prompt=prompt,
                max_tokens=max_tokens,
                pin=False,
                priority=priority,
                affinity_key=ctx.state.affinity_key,
                input_tokens=self.input_tokens(ctx, prompt),
            )
        
            if output.finish_reason == "length" and max_tokens < self.output_limit:
                op_usage.count("map_retries")
                if self.pin:
                    await coordinator.unpin(raw_request, data_pin_req_id)
                    if (
                        previous_pin_req_id is not None
                        and previous_pin_req_id != data_pin_req_id
                    ):
                        await coordinator.unpin(raw_request, previous_pin_req_id)
                    ctx.state.pin_req_id = None
                ctx.state.retry_op_position = self.position
                ctx.state.retry_max_tokens = self.output_limit
                if self.LOG_RETRY_TRACE:
                    print(
                        "[sem-map] "
                        f"retry-trigger stage={ctx.state.stage_id} "
                        f"position={self.position} "
                        f"request_id={output.request_id} "
                        f"pin_req_id={ctx.state.pin_req_id} "
                        f"from_max_tokens={max_tokens} "
                        f"to_max_tokens={ctx.state.retry_max_tokens} "
                        f"input_tokens={input_token_len}"
                    )
                if self.LOG:
                    print(
                        "[sem-map] "
                        f"retry-requeue stage={ctx.state.stage_id} "
                        f"position={self.position} "
                        f"request_id={output.request_id} "
                        f"from_max_tokens={max_tokens} "
                        f"to_max_tokens={self.output_limit}"
                    )
                return RETRY_TASK

            if output.finish_reason == "length":
                # Truncated at the hard limit: keep the partial answer rather
                # than retry, so one run-on row cannot set the query's latency.
                op_usage.count("map_cap_hits")
                if self.LOG_RETRY_TRACE:
                    print(
                        "[sem-map] "
                        f"cap-hit stage={ctx.state.stage_id} "
                        f"position={self.position} "
                        f"request_id={output.request_id} "
                        f"max_tokens={max_tokens} "
                        f"input_tokens={input_token_len}"
                    )

            if ctx.state.retry_op_position == self.position:
                ctx.state.retry_op_position = -1
                ctx.state.retry_max_tokens = 0

            appended_prompt, appended_prompt_str = add_assistant_prompt(prompt, output.text)
            ctx.input.data = appended_prompt
            # Update ratio
            MapRatioEstimator.instance().update(self.position, input_token_len, KVMemoryManager.get_instance().token_length(appended_prompt_str)-input_token_len)

            ctx.output.append({
                str(self.__class__): output.text
            })

            if self.pin:
                if (
                    previous_pin_req_id is not None
                    and previous_pin_req_id != data_pin_req_id
                ):
                    await coordinator.unpin(raw_request, previous_pin_req_id)
                ctx.state.pin_req_id = data_pin_req_id
            elif self.unpin and ctx.state.pin_req_id:
                if self.LOG:
                    print(
                        "[sem-op] "
                        f"SemMap unpin pin_req_id={ctx.state.pin_req_id}"
                    )
                await coordinator.unpin(raw_request, ctx.state.pin_req_id)
                ctx.state.pin_req_id = None

            return ctx
        except BaseException:
            # Includes cancellation; release every pin acquired or inherited by
            # this map, even if one of the cleanup calls fails.
            pin_ids = {data_pin_req_id, previous_pin_req_id, ctx.state.pin_req_id} - {None}
            await asyncio.gather(
                *(coordinator.unpin(raw_request, request_id) for request_id in pin_ids),
                return_exceptions=True,
            )
            ctx.state.pin_req_id = None
            raise

    async def _run_blocking_single(self, ctx: SemContext) -> SemContext:
        while True:
            result = await self._run_single(ctx)
            if result is not RETRY_TASK:
                return result

    async def _run_blocking(self, ctxs: List[SemContext]) -> List[SemContext]:
        parent = self

        def build_task(ctx: SemContext):
            class MapTask:
                def __init__(self):
                    self.ctx = ctx
                    self.budget = (
                        parent.estimate_tokens(ctx)
                        * KVMemoryManager.get_instance().bytes_per_token
                    )

                async def __call__(self):
                    return await parent._run_blocking_single(self.ctx)

            return MapTask()

        return await BlockingExecutor.execute_tasks(
            seeds=ctxs,
            task_builder=build_task,
        )

    async def __call__(self, ctx: SemContext | List[SemContext], priority: int = 0):
        if isinstance(ctx, list):
            return await self._run_blocking(ctx)
        result = await self._run_single(ctx, priority=priority)
        if result is RETRY_TASK:
            return RETRY_TASK

        return await self.handle_output(
            result,
            result.output[-1].get(str(self.__class__), ""),
        )
