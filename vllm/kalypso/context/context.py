
from typing import Any, Dict, List
from dataclasses import dataclass, field, replace
from itertools import count
from vllm.kalypso.coordinator import Coordinator
from vllm.kalypso.sem_ops.prompt_utils import get_data_prompt

 
class SemanticInput:
    def __init__(self, data=None, token_len=-1, right_data=[]):
        if type(data) is str:
            data = get_data_prompt(data)
        self.data = data
        self.token_len = token_len
        self.right_data = []
        for i in range(len(right_data)):
            self.right_data += right_data[i]

    def add_right(self, value):
        self.right_data += value
        return self


class _RetrySignal:
    pass


RETRY_TASK = _RetrySignal()

# Lineage IDs are independent of scheduler task IDs: planning, retries and
# stage transitions may create new Task objects without creating a new root.
_ROOT_TASK_IDS = count()


@dataclass
class RetryTaskResult:
    ctx: Any
    op_index: int
    retain_budget: bool = False


@dataclass
class ExecutionState:
    raw_request: Any = None
    pin_req_id: Any = None
    coordinator: Coordinator = None
    predicate: bool = True
    helper_score: float | None = None
    idx: int = -1
    stage_id: int = -1
    retry_op_position: int = -1
    retry_max_tokens: int = 0
    # One input task and its descendants share a routing identity. New queries
    # create new roots; this is not a persistent identity for cached content.
    root_task_id: int = field(default_factory=lambda: next(_ROOT_TASK_IDS))


@dataclass
class SemContext:
    input: SemanticInput = None
    output: List[Dict[str, Any]] = field(default_factory=list)
    state: ExecutionState = None
