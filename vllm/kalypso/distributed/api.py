"""Workers execute already-planned shards without recursively dispatching."""

from fastapi import APIRouter, HTTPException, Request

from vllm.entrypoints.utils import with_cancellation
from vllm.logger import init_logger

from .plan_wire import PreparedPlanRequest, PreparedPlanResponse, encode_row

router = APIRouter()
logger = init_logger(__name__)


@router.post("/v1/semantic/execute-plan", response_model=PreparedPlanResponse)
@with_cancellation
async def execute_plan(body: PreparedPlanRequest, raw_request: Request):
    processor = raw_request.app.state.query_processor
    if body.model_name != processor.model_name:
        raise HTTPException(409, "Leader and worker must serve the same model")
    logger.info(
        "[Kalypso worker] Received prepared query %s shard %d (%d rows)",
        body.query_id, body.shard_id, len(body.rows),
    )
    rows = await processor.execute_prepared(raw_request, body)
    logger.info(
        "[Kalypso worker] Finished query %s shard %d (%d output rows)",
        body.query_id, body.shard_id, len(rows),
    )
    return PreparedPlanResponse(
        query_id=body.query_id, shard_id=body.shard_id,
        rows=[encode_row(row) for row in rows],
    )
