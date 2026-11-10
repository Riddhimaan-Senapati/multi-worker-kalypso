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
Semantic operators already pass the query-scoped row affinity key, so successive
operations on a row reuse its worker.

The policy stores no per-key assignments or request history: auxiliary routing
space is O(1). The base coordinator still stores O(worker_count) worker references.
Hashing time depends on the key type and size. Python hashes can change after a
restart, and changing the worker count or order can change assignments. Hot keys
remain on their assigned worker regardless of load. Multi-worker execution
requires virtual pinning.

The default `round_robin` policy cycles through workers for every request.
`cost_aware` tracks outstanding work and previous affinity assignments to balance
estimated cost, and can move an affinity key to another worker under load.
`lmetric` follows LMetric (OSDI '26): it sends each request to the worker with
the least P-token x (batch size + 1), where P-token is the request's uncached
input tokens on that worker plus the worker's queued prefill tokens, and batch
size is the coordinator's in-flight count there. Both signals are tracked inside
the coordinator. It uses the same affinity map as `cost_aware`. An optional
`hotspot_ratio` (constructor only) leaves out workers whose batch exceeds
`hotspot_ratio * (smallest batch + 1)`.
