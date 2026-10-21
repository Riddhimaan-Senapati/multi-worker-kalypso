# Kalypso worker coordination

Select a multi-worker policy with `--kalypso-coordinator` and `--workers`:

```bash
--workers http://localhost:8001 http://localhost:8002 \
--kalypso-coordinator affinity_hash
```

`affinity_hash` routes each supplied key to `hash(affinity_key) % worker_count`.
Equal keys always select the same worker within the coordinator's process,
including concurrent requests and retries. Keys must be hashable. Requests
without a key use round robin; keyed requests do not advance that rotation.
Semantic operators pass `ExecutionState.root_task_id` as the affinity key.
Each input context receives a unique integer root ID. Operations, retries,
stage transitions and join children retain it, so a root task's inference calls
reuse its worker. Scheduler `Task.task_id` remains a separate ID for each task
instance; `Task.root_task_id` exposes its context's lineage. Join children inherit
the left input's root; a reduction combining inputs creates a new root context.
Root IDs are process-local and new queries create new roots, even for identical
data. They do not guarantee cache placement across separate queries.

The policy stores no per-key assignments or request history: auxiliary routing
space is O(1). The base coordinator still stores O(worker_count) worker references.
Hashing time depends on the key type and size. Python hashes can change after a
restart, and changing the worker count or order can change assignments. Hot keys
remain on their assigned worker regardless of load. Multi-worker execution
requires virtual pinning.

The default `round_robin` policy cycles through workers for every request.
`cost_aware` tracks outstanding work and previous affinity assignments to balance
estimated cost, and can move an affinity key to another worker under load.

`anti_affinity` starts each root on `hash(root_task_id) % worker_count`, just
like affinity hashing, then sends its next inference submission to the next
worker. With two GPUs this alternates 0 -> 1 -> 0. Each root advances
independently; operations, retries and join children all count. State updates
before dispatch, so concurrent submissions alternate even when completions
arrive out of order. Failed attempts still advance the rotation. One worker
receives all calls when it is the only worker. Keyless calls use independent
round robin. The coordinator stores only the last worker per root and releases
query state on completion, failure or cancellation.

This policy tests the effect of breaking consecutive placement locality. It
keeps prefix caching enabled; returning to a GPU can reuse an earlier prefix,
so a lower cache-hit rate is an experimental outcome, not a guarantee.

The benchmark defaults include all five policies. To run MedEC with two GPUs:

```bash
./run_modal.sh --gpu L40S:2 --runs 3 --benchmark medec
```

To compare only affinity and anti-affinity:

```bash
./run_modal.sh --gpu L40S:2 --runs 3 --benchmark medec \
    --coordinators affinity_hash,anti_affinity
```

In benchmark results, `cache_hit_rate.png` measures actual prefix reuse (higher
is better). `latency.png` measures server query latency and
`runtime_comparison.png` includes client startup (lower is better for both).
`engine_load.png` helps check workload balance. A root ID alone does not promise
better performance: the previous query-scoped row key also grouped descendants.
Strict same-worker placement is provided by `affinity_hash`; `cost_aware` may
migrate roots and `round_robin` ignores affinity. Current reports do not directly
measure per-root placement consistency.
