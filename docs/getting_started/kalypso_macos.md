# Kalypso development on Apple Silicon

This checkout can run Qwen/Qwen2.5-0.5B-Instruct on the Mac CPU, including
Kalypso semantic queries. Tested with macOS 26.5.1, 8 GiB RAM, Python 3.12,
and the Xcode Command Line Tools. This is a local development configuration;
it does not reproduce NVIDIA GPU performance or exercise CUDA kernels.

## One-time setup

One tim setup:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements/cpu-build.txt -r requirements/cpu.txt \
    'torchvision==0.24.1' 'torchaudio==2.9.1'
VLLM_TARGET_DEVICE=cpu MAX_JOBS=2 python -m pip install -e . --no-build-isolation
python -m pip check
```

Use `cpu-build.txt`, which matches the CPU runtime's PyTorch 2.9.1 requirement.
PyTorch and other dependencies use native Mac wheels. The small vLLM CPU
extension still needs compilation; the successful build on this machine took
about a minute. Linux CUDA wheels and this repository's NVIDIA container cannot
provide native Mac extensions. Keep pip's download cache enabled for reinstalls.

This checkout includes fixes for two C++ chained comparisons rejected by Apple
Clang and a circular import between the API server and Kalypso's executor.

## Start and develop

To customize the port or model:

```bash
PORT=8000 bash tools/serve_macos.sh
# Other models are not covered by the validation below:
MODEL=Qwen/Qwen3-0.6B bash tools/serve_macos.sh
```

## Leader and worker on the same Mac

Start a leader on port 8000, wait for its model to be ready, then start a worker
on port 8001 and register it with the leader:

```bash
bash tools/serve_macos_cluster.sh
# Optional overrides (MODEL and other serve_macos.sh settings also apply):
LEADER_PORT=8100 WORKER_PORT=8101 bash tools/serve_macos_cluster.sh
```

The launcher leaves `tools/serve_macos.sh` unchanged. It runs both servers in
the foreground as a group, prints both logs, and stops both when you press
Ctrl-C or either server exits. The log directory is printed on startup;
set `LOG_DIR` to choose it. `STARTUP_TIMEOUT` defaults to 300 seconds per server.
Each process defaults to two CPU threads and 1 GiB of KV cache in this
launcher, since two model copies must fit in memory.

To start the processes manually in separate terminals:

```bash
PORT=8000 bash tools/serve_macos.sh
PORT=8001 bash tools/serve_macos.sh --leader-url http://127.0.0.1:8000
```

`--leader-url` makes `POST /register-worker` a required startup call: an
unreachable leader, rejected request, or invalid acknowledgment fails worker
startup. Registration records the worker URL in the leader's in-memory
`app.state.kalypso_workers` dictionary. Every five seconds the leader calls
`GET /check-worker`, which checks the worker's inference engine. Both sides
log each check. Failed workers are marked unhealthy and keep being polled so
they can recover.
The registry is not persisted; after restarting the leader, restart workers
or register them again.

For separate machines, use an address reachable from the leader. When binding
to `0.0.0.0` or `::`, the leader uses the registration connection's source IP
and worker's listening port. Set `--worker-url http://worker-host:8001` to
override this behind NAT or a proxy. These routes are intended for a trusted
cluster network. This integration targets the source checkout used by the Mac
scripts; the separate version-specific container overlay is unchanged.

```bash
curl --fail http://127.0.0.1:8001/check-worker
python -m unittest discover -s tests/kalypso
```

## Distributed prepared-plan baseline

Submit the normal `/v1/semantic/query` request to the leader. After constructing
the physical plan, the leader snapshots the healthy workers and distributes
input rows round-robin across itself and those workers. With one worker,
rows 0, 2, 4 go to the leader and rows 1, 3, 5 go to the worker. Wait for the
first successful worker health check before submitting a distributed query.

The worker receives `POST /v1/semantic/execute-plan`: a versioned JSON physical
plan (operators, stage boundaries, priorities and pin flags) and already-loaded
rows. It reconstructs those stages and executes them in its local scheduler;
it does not parse a logical query, read the leader's input files, or dispatch
the shard again. Join right-hand tables are copied into the prepared plan.
Both nodes must run the same code and model; external ICP/cascade service
addresses embedded in a plan must be reachable from each node.

Each node configures its own memory budgets only after placement. Dependent
operators in the distributed prefix stay on the same node. The first global
aggregation or top-k is a collection barrier: the leader gathers all prefix
results and executes that operator and the remaining plan locally. The leader
replies only after every shard has finished; a failed shard fails the query
rather than returning partial success. Retries for token estimates remain
inside the worker's existing scheduler. There is no automatic retry on a
different server, migration, or balancing based on load.

Each node executes one prepared shard at a time because memory accounting and
operator statistics are currently process-global. Nodes run concurrently;
the leader's admission budget does not gate remote dispatch. The client waits
without a read deadline for the slowest shard. Result order is not guaranteed;
original row indices are preserved for row-wise operators.

Example after launching the two-server script on ports 18100/18101:

```bash
curl --fail-with-body http://127.0.0.1:18100/v1/semantic/query \
  -H 'Content-Type: application/json' \
  -d '{"records":["Alice lives in Paris.","Bob lives in London.","Carol lives in Rome.","Dan lives in Lima."],"ops":[{"op":"sem_map","args":{"prompt":"Extract the city. Reply with only the city name."}}]}'
```

Look for `shard 0 -> local`, `shard 1 -> http://...`, `Received prepared query`,
and `all 2 shards finished` in the logs. With no healthy workers, queries run
entirely on the local scheduler.

## Smoke checks

### Ten concurrent fixture requests

Run the complete local test with:

```bash
bash tools/test_macos_cluster.sh
```

It starts the leader on port 18100, waits for readiness, starts the worker on
18101, and waits until the leader confirms a successful worker health check.
Then it submits all ten different JSON requests from
`tests/kalypso/fixtures/cluster_requests/` concurrently. Each fixture contains
four rows so both servers get work. Requests are concurrent; each server still
executes its queued shards one at a time in this baseline.

The script prints startup, file locations, and per-request progress. Every run
gets its own directory:

```text
/tmp/run_YYYYMMDD_HHMMSS_microseconds/
  a.txt                 # full leader log
  b.txt                 # full worker log
  requests/             # exact fixture snapshots used in this run
    request1.json
    ... request10.json
  response1.json         # actual response to request1.json
  ... response10.json
  summary.json          # status, timings, validation errors, dispatch counts
```

The test requires ten successful responses, all expected row indices and
nonempty operator outputs, ten completed worker shards, and zero remaining
pins. It checks distributed execution and response completeness, not whether
the model's extracted text is semantically correct. HTTP errors are saved too.
The script stops its own servers automatically and preserves all run artifacts;
it exits nonzero on failure. Ctrl-C also stops its servers and preserves logs.

To follow detailed logs during the test, copy the printed run directory:

```bash
tail -f /tmp/run_<printed_timestamp>/a.txt /tmp/run_<printed_timestamp>/b.txt
```

Optional overrides:

```bash
bash tools/test_macos_cluster.sh --leader-port 18200 --worker-port 18201
bash tools/test_macos_cluster.sh --startup-timeout 600 --request-timeout 900
```

### Individual endpoint checks

```bash
curl --fail http://127.0.0.1:8000/health
curl --fail http://127.0.0.1:8000/v1/semantic/healthz
curl --fail http://127.0.0.1:8000/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"Qwen/Qwen2.5-0.5B-Instruct","messages":[{"role":"user","content":"What is 2 + 2? Answer with only the number."}],"max_tokens":16,"temperature":0}'
curl --fail http://127.0.0.1:8000/v1/semantic/query \
    -H 'Content-Type: application/json' \
    -d '{"records":["Alice lives in Paris.","Bob lives in London."],"ops":[{"op":"sem_map","args":{"prompt":"Extract the city name. Return only the city name."}}]}'
curl --fail http://127.0.0.1:8000/v1/semantic/pinned
curl --fail-with-body http://127.0.0.1:8000/v1/semantic/query \
    -H 'Content-Type: application/json' \
    -d '{
      "records": [
        "Alice lives in Paris.",
        "I enjoy listening to music.",
        "Bob is visiting London.",
        "The battery needs charging."
      ],
      "ops": [
        {
          "op": "sem_filter",
          "args": {
            "prompt": "The person lives in or is visiting a named city.",
            "max_tokens": 8
          }
        },
        {
          "op": "sem_map",
          "args": {
            "prompt": "Extract the city name from the message. Return only the city name."
          }
        }
      ]
    }'
```
