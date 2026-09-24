"""Round-robin placement before any node's memory admission."""

import asyncio
import uuid

import httpx
from fastapi import HTTPException

from vllm.kalypso.sem_ops import OpBehavior
from vllm.logger import init_logger

from .plan_wire import (
    PreparedPlanRequest, PreparedPlanResponse, decode_row, encode_plan, encode_row,
)

logger = init_logger(__name__)


async def execute_distributed(processor, raw_request, ctxs, plan):
    workers = getattr(raw_request.app.state, "kalypso_workers", {})
    # Freeze membership for this query. Recovery/new workers join the next query.
    targets = [None] + [
        url for url, worker in workers.items() if worker["status"] == "healthy"
    ]
    boundary = next((
        i for i, item in enumerate(plan)
        if not isinstance(item, list) and item.behavior == OpBehavior.BLOCKING
    ), len(plan))
    if len(targets) == 1 or not ctxs or boundary == 0:
        return await processor.run_local_plan(raw_request, ctxs, plan)

    # Aggregation and top-k need the full relation. Distribute only the prefix;
    # run the first global operator and the rest of the plan once on the leader.
    prefix, remainder = plan[:boundary], plan[boundary:]
    wire_plan = encode_plan(prefix)
    shards = [ctxs[i::len(targets)] for i in range(len(targets))]
    query_id = uuid.uuid4().hex
    logger.info(
        "[Kalypso leader] Query %s: round-robin partition of %d rows across %d nodes",
        query_id, len(ctxs), len(targets),
    )

    # Generation may take much longer than the 3s worker health-check timeout.
    # No read deadline: this baseline waits for every shard to finish.
    async with httpx.AsyncClient(
        timeout=httpx.Timeout(None, connect=5.0, pool=5.0), trust_env=False,
    ) as client:
        async def run_shard(index, target, rows):
            logger.info(
                "[Kalypso leader] Query %s shard %d -> %s (%d rows)",
                query_id, index, target or "local", len(rows),
            )
            if target is None:
                return await processor.run_local_plan(raw_request, rows, prefix)
            payload = PreparedPlanRequest(
                query_id=query_id, shard_id=index, model_name=processor.model_name,
                plan=wire_plan, rows=[encode_row(row) for row in rows],
            )
            try:
                response = await client.post(
                    f"{target}/v1/semantic/execute-plan",
                    json=payload.model_dump(mode="json"),
                )
                response.raise_for_status()
                result = PreparedPlanResponse.model_validate(response.json())
                if result.query_id != query_id or result.shard_id != index:
                    raise ValueError("Worker returned a different query/shard ID")
            except (httpx.HTTPError, ValueError) as exc:
                logger.error("[Kalypso leader] Shard %d on %s failed: %s", index, target, exc)
                raise HTTPException(
                    502, f"Kalypso shard {index} on {target} failed"
                ) from exc
            return [decode_row(row, raw_request, processor.executor) for row in result.rows]

        tasks = [
            asyncio.create_task(run_shard(i, target, rows))
            for i, (target, rows) in enumerate(zip(targets, shards)) if rows
        ]
        try:
            # Finish all shards even if one fails; never return a partial success.
            results = await asyncio.gather(*tasks, return_exceptions=True)
        finally:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)

    for result in results:
        if isinstance(result, BaseException):
            raise result
    out = [row for result in results for row in result]
    logger.info(
        "[Kalypso leader] Query %s: all %d shards finished (%d output rows)",
        query_id, len(tasks), len(out),
    )
    if remainder:
        logger.info("[Kalypso leader] Running global operator and remaining plan locally")
        out = await processor.run_local_plan(raw_request, out, remainder)
    return out
