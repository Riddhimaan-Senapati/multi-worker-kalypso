"""Versioned JSON for prepared plans; never serialize Python objects/code."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, JsonValue

from vllm.kalypso.context import ExecutionState, SemanticInput, SemContext
from vllm.kalypso.controller.stage import Stage
from vllm.kalypso.sem_ops import OpBehavior, ops


class WireModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Row(WireModel):
    data: str | list[dict[str, JsonValue]]
    right_data: list[dict[str, JsonValue]] = Field(default_factory=list)
    output: list[dict[str, JsonValue]] = Field(default_factory=list)
    idx: int = -1
    predicate: bool = True
    helper_score: float | None = None


class Operator(WireModel):
    kind: str
    args: dict[str, JsonValue]
    right_rows: list[Row] | None = None
    pin: bool = False
    unpin: bool = False


class PlanStage(WireModel):
    stage_id: int = Field(ge=1)
    priority_offset: int = 0
    operators: list[Operator] = Field(min_length=1)
    fanout: Operator | None = None


class PlanItem(WireModel):
    stages: list[PlanStage] | None = None
    operator: Operator | None = None


class PreparedPlanRequest(WireModel):
    version: Literal[1] = 1
    query_id: str
    shard_id: int = Field(ge=0)
    model_name: str
    plan: list[PlanItem]
    rows: list[Row]


class PreparedPlanResponse(WireModel):
    version: Literal[1] = 1
    query_id: str
    shard_id: int
    rows: list[Row]


# Only constructors and parameters explicitly supported by Kalypso are accepted.
_FIELDS = {
    "SemFilter": "instruction negate max_tokens position predicate",
    "SemMap": "instruction max_tokens expand position predicate",
    "SemClassify": "classes position predicate",
    "ICPFilter": "instruction low_threshold high_threshold max_tokens position predicate",
    "CascadeOperator": (
        "instruction negate model_name api_base max_tokens temperature seed "
        "low_threshold high_threshold position predicate"
    ),
    "CartesianProduct": "position",
    "IndexedCartesianProduct": (
        "service_address service_port top_k low_threshold high_threshold cp_id position"
    ),
    "IndexedSearch": (
        "service_address service_port top_k low_threshold high_threshold cp_id position"
    ),
}
_CLASSES = {name: getattr(ops, name) for name in _FIELDS}


def encode_row(ctx):
    return Row(
        data=ctx.input.data, right_data=ctx.input.right_data, output=ctx.output,
        idx=ctx.state.idx, predicate=ctx.state.predicate,
        helper_score=ctx.state.helper_score,
    )


def decode_row(row, raw_request, executor):
    # right_data is already flattened; SemanticInput's constructor expects
    # nested lists, so assign the flattened value explicitly.
    value = SemanticInput(data=row.data)
    value.right_data = row.right_data
    return SemContext(
        input=value, output=row.output,
        state=ExecutionState(
            raw_request=raw_request, executor=executor, idx=row.idx,
            predicate=row.predicate, helper_score=row.helper_score,
        ),
    )


def encode_operator(op):
    name = type(op).__name__
    if name not in _CLASSES or type(op) is not _CLASSES[name]:
        raise ValueError(f"Unsupported distributed operator: {name}")
    return Operator(
        kind=name,
        args={key: getattr(op, key) for key in _FIELDS[name].split()},
        right_rows=(
            [encode_row(ctx) for ctx in op.right_table]
            if hasattr(op, "right_table") else None
        ),
        pin=getattr(op, "pin", False), unpin=getattr(op, "unpin", False),
    )


def decode_operator(spec, raw_request, executor):
    if spec.kind not in _CLASSES:
        raise ValueError(f"Unsupported distributed operator: {spec.kind}")
    if set(spec.args) != set(_FIELDS[spec.kind].split()):
        raise ValueError(f"Invalid arguments for {spec.kind}")
    args = dict(spec.args)
    needs_right = spec.kind in (
        "CartesianProduct", "IndexedCartesianProduct", "IndexedSearch"
    )
    if needs_right != (spec.right_rows is not None):
        raise ValueError(f"Invalid right table for {spec.kind}")
    if needs_right:
        args["right_table"] = [
            decode_row(row, raw_request, executor) for row in spec.right_rows
        ]
    op = _CLASSES[spec.kind](**args)
    op.pin, op.unpin = spec.pin, spec.unpin
    return op


def encode_plan(plan):
    result = []
    for item in plan:
        if isinstance(item, list):
            result.append(PlanItem(stages=[
                PlanStage(
                    stage_id=stage.stage_id, priority_offset=stage.priority_offset,
                    operators=[encode_operator(op) for op in stage.operators],
                    fanout=(encode_operator(stage.fanout_op)
                            if stage.fanout_op is not None else None),
                ) for stage in item
            ]))
        else:
            result.append(PlanItem(operator=encode_operator(item)))
    return result


def decode_plan(items, raw_request, executor):
    result = []
    stage_ids = set()
    for item in items:
        if (item.stages is None) == (item.operator is None):
            raise ValueError("Plan item requires exactly one of stages or operator")
        if item.stages is not None:
            if not item.stages:
                raise ValueError("Empty pipeline")
            stages = []
            for spec in item.stages:
                if spec.stage_id in stage_ids:
                    raise ValueError("Duplicate stage ID")
                stage_ids.add(spec.stage_id)
                operators = [
                    decode_operator(op, raw_request, executor) for op in spec.operators
                ]
                if any(op.behavior != OpBehavior.TUPLE_INDEPENDENT for op in operators):
                    raise ValueError("Stage operators must be tuple-independent")
                fanout = (decode_operator(spec.fanout, raw_request, executor)
                          if spec.fanout is not None else None)
                if fanout is not None and fanout.behavior != OpBehavior.JOIN:
                    raise ValueError("Stage fanout must be a join")
                stages.append(Stage(
                    spec.stage_id, operators, fanout_op=fanout,
                    priority_offset=spec.priority_offset,
                ))
            result.append(stages)
        else:
            op = decode_operator(item.operator, raw_request, executor)
            if op.behavior != OpBehavior.JOIN:
                raise ValueError("Standalone distributed operators must be joins")
            result.append(op)
    return result
