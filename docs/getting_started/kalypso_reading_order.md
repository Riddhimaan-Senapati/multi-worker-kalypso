# Kalypso reading order

Open this file in your editor's Markdown preview and click a link to jump to that file and line.
The steps follow the two-hour explainer. Each section names its explainer module when it has one.
Files under *Safe to skip* are old or unused.

## Orient

*Before Module 0.* How to run it and what the project claims.

1. **[README.md](../../README.md#L4)** (149 lines). Install steps, the 70B serve command, ICP and cascade services, and the paper citation.
   Look for: The two vllm serve commands. Note --enable-prefix-caching, which Kalypso depends on.

2. **[docs/getting_started/kalypso_cpu.md](../../docs/getting_started/kalypso_cpu.md#L1)** (210 lines). CPU-only setup covering macOS and WSL2, with a .venv build, CPU requirements, and smoke-test curl commands.
   Look for: The curl block near the end. The last command is a semantic query you can run in Module 6.

3. **[tools/serve_cpu.sh](../../tools/serve_cpu.sh#L1)** (29 lines). Starts vLLM on the CPU with Qwen2.5-0.5B, prefix caching on, and small limits for an 8 GiB machine.
   Look for: The comment about --max-model-len 8192 for the benchmark clients.

## Request entry

*Module 1.* Where a query enters the server and gets handed to Kalypso.

4. **[vllm/kalypso/interface.py](../../vllm/kalypso/interface.py#L1)** (19 lines). SemanticQueryRequest, the pydantic body of POST /v1/semantic/query.
   Look for: Exactly one of data\_path or records must be set.

5. **[vllm/kalypso/query.py](../../vllm/kalypso/query.py#L1)** (6 lines). Query, a plain holder for the op list and the data path.
   Look for: Nothing else is in it. Read it in ten seconds and move on.

6. **[vllm/entrypoints/openai/api_server.py](../../vllm/entrypoints/openai/api_server.py#L682)** (1764 lines). vLLM's OpenAI server with Kalypso's semantic routes added. Read only the lines listed.
   Look for: How the route builds a Query, calls the processor, and shapes the response. Then the 0.5 budget at startup.
   - [L531](../../vllm/entrypoints/openai/api_server.py#L531) /v1/semantic/\* debug routes (healthz, pinned, scheduler\_state, unpin)
   - [L620](../../vllm/entrypoints/openai/api_server.py#L620) \_materialize\_records\_to\_csv
   - [L683](../../vllm/entrypoints/openai/api_server.py#L683) semantic\_query, the main route
   - [L1594](../../vllm/entrypoints/openai/api_server.py#L1594) startup builds the workers and creates the QueryProcessor with the coordinator flag

7. **[vllm/kalypso/query_processor.py](../../vllm/kalypso/query_processor.py#L12)** (215 lines). One QueryProcessor per server. Runs each query through a fresh SemanticPlan, cleans up pins after it, and runs the deadlock monitor.
   Look for: execute is five lines. The rest of the file is the monitor, which you can read later in Module 5.
   - [L24](../../vllm/kalypso/query_processor.py#L24) \_\_init\_\_, which initializes KVMemoryManager
   - [L74](../../vllm/kalypso/query_processor.py#L74) execute
   - [L88](../../vllm/kalypso/query_processor.py#L88) \_monitor\_stuck\_scheduler
   - [L188](../../vllm/kalypso/query_processor.py#L188) \_cleanup\_query\_pins

## Tuples and budget helpers

*Modules 1 and 2.* The object each row becomes, and the tokenizer and memory helpers every other file calls.

8. **[vllm/kalypso/context/context.py](../../vllm/kalypso/context/context.py#L1)** (56 lines). SemanticInput, ExecutionState and SemContext, the tuple as it moves through the pipeline. Also RETRY\_TASK.
   Look for: input.data is a list of chat messages that grows. state holds pin, retry and join bookkeeping.

9. **[vllm/kalypso/data/data.py](../../vllm/kalypso/data/data.py#L9)** (125 lines). Turns a folder of numbered .txt files, a JSON file, or a CSV into SemContexts.
   Look for: The CSV column order: data, then Text with Sentences, then Text, then every column joined.
   - [L15](../../vllm/kalypso/data/data.py#L15) \_data\_source
   - [L49](../../vllm/kalypso/data/data.py#L49) \_csv\_reader

10. **[vllm/kalypso/budget.py](../../vllm/kalypso/budget.py#L9)** (332 lines). compute\_bytes\_per\_token and the KVMemoryManager singleton that tracks each stage's used and capacity bytes.
   Look for: Read compute\_bytes\_per\_token and token\_length now. Come back for the stage API in Module 4.
   - [L9](../../vllm/kalypso/budget.py#L9) compute\_bytes\_per\_token
   - [L77](../../vllm/kalypso/budget.py#L77) register\_stage
   - [L117](../../vllm/kalypso/budget.py#L117) rebalance\_stage\_capacity (borrow)
   - [L167](../../vllm/kalypso/budget.py#L167) return\_stage\_capacity
   - [L212](../../vllm/kalypso/budget.py#L212) try\_allocate\_stage
   - [L259](../../vllm/kalypso/budget.py#L259) release\_stage
   - [L308](../../vllm/kalypso/budget.py#L308) token\_length

## Operators

*Module 2.* The semantic operators and the prompts they build.

11. **[vllm/kalypso/sem_ops/base.py](../../vllm/kalypso/sem_ops/base.py#L1)** (67 lines). OpName strings, the OpBehavior enum, and BaseOp.handle\_output.
   Look for: The three behaviors. handle\_output unpins when a predicate fails.

12. **[vllm/kalypso/sem_ops/prompt_utils.py](../../vllm/kalypso/sem_ops/prompt_utils.py#L111)** (123 lines). Prompt templates for each operator, and get\_prompt, which orders system, data, then task.
   Look for: get\_prompt and add\_assistant\_prompt. The order of messages is what makes prefix reuse work.
   - [L12](../../vllm/kalypso/sem_ops/prompt_utils.py#L12) \_build\_operation\_prompt
   - [L68](../../vllm/kalypso/sem_ops/prompt_utils.py#L68) get\_data\_prompt
   - [L111](../../vllm/kalypso/sem_ops/prompt_utils.py#L111) get\_prompt
   - [L117](../../vllm/kalypso/sem_ops/prompt_utils.py#L117) add\_assistant\_prompt

13. **[vllm/kalypso/sem_ops/ops.py](../../vllm/kalypso/sem_ops/ops.py#L1)** (22 lines). Re-exports every operator class so other files can write ops.SemFilter.
   Look for: Only the list of names.

14. **[vllm/kalypso/sem_ops/filters.py](../../vllm/kalypso/sem_ops/filters.py#L26)** (520 lines). SemFilter, ICPFilter, and CascadeOperator (small proxy model first, main model if unsure).
   Look for: SemFilter.\_run\_single first. It sets ctx.input.data = prompt[:-1], so it adds nothing to the prefix.
   - [L26](../../vllm/kalypso/sem_ops/filters.py#L26) SemFilter
   - [L72](../../vllm/kalypso/sem_ops/filters.py#L72) SemFilter.\_run\_single
   - [L137](../../vllm/kalypso/sem_ops/filters.py#L137) ICPFilter
   - [L247](../../vllm/kalypso/sem_ops/filters.py#L247) CascadeOperator
   - [L476](../../vllm/kalypso/sem_ops/filters.py#L476) CascadeOperator.\_\_call\_\_

15. **[vllm/kalypso/sem_ops/map.py](../../vllm/kalypso/sem_ops/map.py#L26)** (203 lines). SemMap. Estimates its output length, calls the LLM, keeps the answer in the prompt, and asks for a retry when it runs out of tokens.
   Look for: The finish\_reason == "length" branch and the MapRatioEstimator.update call.
   - [L52](../../vllm/kalypso/sem_ops/map.py#L52) \_planned\_max\_tokens
   - [L71](../../vllm/kalypso/sem_ops/map.py#L71) estimate\_tokens
   - [L79](../../vllm/kalypso/sem_ops/map.py#L79) \_run\_single

16. **[vllm/kalypso/sem_ops/classify.py](../../vllm/kalypso/sem_ops/classify.py#L26)** (107 lines). SemClassify. Picks one label from a list.
   Look for: It sends two requests, a one-token request on the data alone and then the full prompt.

17. **[vllm/kalypso/sem_ops/joins.py](../../vllm/kalypso/sem_ops/joins.py#L26)** (282 lines). CartesianProduct, IndexedCartesianProduct (vector-index top-k) and IndexedSearch (adds retrieved docs to one tuple).
   Look for: Each join returns a list of new SemContexts. That list is the fanout.
   - [L26](../../vllm/kalypso/sem_ops/joins.py#L26) CartesianProduct
   - [L54](../../vllm/kalypso/sem_ops/joins.py#L54) IndexedCartesianProduct
   - [L171](../../vllm/kalypso/sem_ops/joins.py#L171) IndexedSearch

18. **[vllm/kalypso/sem_ops/reducers.py](../../vllm/kalypso/sem_ops/reducers.py#L26)** (320 lines). The blocking operators. SemAgg reduces chunks in rounds, and SemTopK uses pairwise LLM comparisons with quickselect.
   Look for: Skim only. No paper workload uses them.
   - [L26](../../vllm/kalypso/sem_ops/reducers.py#L26) SemAgg
   - [L161](../../vllm/kalypso/sem_ops/reducers.py#L161) SemTopK

## Planning

*Module 3.* How a list of operators becomes stages and pipelines.

19. **[vllm/kalypso/controller/plan.py](../../vllm/kalypso/controller/plan.py#L20)** (513 lines). SemanticPlan. parse\_ops turns JSON into operators, build groups them into stages and sets initial budgets, and execute runs everything.
   Look for: Read execute first (line 494), then build, then parse\_ops. Try the plan builder on this page as you read build.
   - [L494](../../vllm/kalypso/controller/plan.py#L494) execute, the top-level flow
   - [L20](../../vllm/kalypso/controller/plan.py#L20) build
   - [L123](../../vllm/kalypso/controller/plan.py#L123) initial budgets: minimum for early stages, the rest to the last
   - [L151](../../vllm/kalypso/controller/plan.py#L151) the grouping loop
   - [L205](../../vllm/kalypso/controller/plan.py#L205) parse\_ops
   - [L207](../../vllm/kalypso/controller/plan.py#L207) apply\_pin\_unpin, a no-op under virtual pinning

20. **[vllm/kalypso/controller/stage.py](../../vllm/kalypso/controller/stage.py#L25)** (197 lines). Task and Stage. A stage owns a priority-sorted waiting queue, its running tasks, its thresholds and its budget estimate.
   Look for: enqueue ordering, tune\_thresholds, estimate\_budget and run\_task.
   - [L15](../../vllm/kalypso/controller/stage.py#L15) Task
   - [L53](../../vllm/kalypso/controller/stage.py#L53) enqueue
   - [L88](../../vllm/kalypso/controller/stage.py#L88) tune\_thresholds
   - [L109](../../vllm/kalypso/controller/stage.py#L109) estimate\_budget
   - [L125](../../vllm/kalypso/controller/stage.py#L125) accept
   - [L164](../../vllm/kalypso/controller/stage.py#L164) run\_task

21. **[vllm/kalypso/controller/map_estimator.py](../../vllm/kalypso/controller/map_estimator.py#L1)** (30 lines). MapRatioEstimator. Records output-to-input token ratios per map and returns the 95th percentile × 1.1.
   Look for: The whole file. It is short.

## Scheduling and execution

*Module 4.* The scheduler loop and the bridge to vLLM.

22. **[vllm/kalypso/execution/pipeline_execution.py](../../vllm/kalypso/execution/pipeline_execution.py#L115)** (571 lines). PlanExecutor walks the plan. AsyncPipelineExecutor.execute\_tasks is the scheduler from Algorithm 1. JoinTracker holds a pinned parent until its children finish.
   Look for: Start at the main loop (line 365), then launch\_ready\_tasks, then the completion handling, then rebalance\_stage\_capacity.
   - [L12](../../vllm/kalypso/execution/pipeline_execution.py#L12) PlanExecutor
   - [L44](../../vllm/kalypso/execution/pipeline_execution.py#L44) JoinTracker
   - [L115](../../vllm/kalypso/execution/pipeline_execution.py#L115) execute\_tasks
   - [L207](../../vllm/kalypso/execution/pipeline_execution.py#L207) rebalance\_stage\_capacity
   - [L313](../../vllm/kalypso/execution/pipeline_execution.py#L313) launch\_ready\_tasks
   - [L337](../../vllm/kalypso/execution/pipeline_execution.py#L337) force\_launch\_blocked\_tasks
   - [L365](../../vllm/kalypso/execution/pipeline_execution.py#L365) main loop
   - [L397](../../vllm/kalypso/execution/pipeline_execution.py#L397) retry handling
   - [L438](../../vllm/kalypso/execution/pipeline_execution.py#L438) fanout handling
   - [L525](../../vllm/kalypso/execution/pipeline_execution.py#L525) BlockingExecutor

23. **[vllm/kalypso/execution/executor.py](../../vllm/kalypso/execution/executor.py#L1)** (41 lines). LLMExecutor, the abstract interface, and CompletionResult.
   Look for: The method list: execute, chatcomplete, unpin, abort.

24. **[vllm/kalypso/execution/vllm_executor.py](../../vllm/kalypso/execution/vllm_executor.py#L27)** (198 lines). VLLMExecutor. Builds a vLLM request with priority and the pinned flag, calls the chat handler in the same process, and records pins.
   Look for: \_build\_chat\_request and chatcomplete. Note the import inside the method.
   - [L27](../../vllm/kalypso/execution/vllm_executor.py#L27) \_build\_chat\_request
   - [L75](../../vllm/kalypso/execution/vllm_executor.py#L75) chatcomplete
   - [L186](../../vllm/kalypso/execution/vllm_executor.py#L186) unpin

## Multi-worker serving

*Not in the explainer modules.* The routing layer the operators call.

25. **[vllm/kalypso/worker/worker.py](../../vllm/kalypso/worker/worker.py#L7)** (15 lines). A thin wrapper around one executor, local or remote.
   Look for: get\_executor. Nothing else lives here.

26. **[vllm/kalypso/coordinator/coordinator.py](../../vllm/kalypso/coordinator/coordinator.py#L11)** (49 lines). The Coordinator interface every routing policy implements, plus the shared worker validation.
   Look for: The execute docstring. Routing hints never reach vLLM.

27. **[vllm/kalypso/coordinator/cost_aware_coordinator.py](../../vllm/kalypso/coordinator/cost_aware_coordinator.py#L16)** (103 lines). The Milestone 2 policy: pick the worker with the lowest total predicted cost.
   Look for: choose() and the affinity dict, the finally that releases outstanding cost, and the comment about the event loop.

28. **[vllm/kalypso/coordinator/round_robin_coordinator.py](../../vllm/kalypso/coordinator/round_robin_coordinator.py#L14)** (39 lines). The Milestone 1 policy: cycle workers per request.
   Look for: How short it is. The pin refusals live in the base class.

29. **[vllm/kalypso/coordinator/single_worker_coordinator.py](../../vllm/kalypso/coordinator/single_worker_coordinator.py#L12)** (38 lines). Single-engine mode; forwards real pin, unpin, and abort.

30. **[vllm/kalypso/execution/remote_executor.py](../../vllm/kalypso/execution/remote_executor.py#L1)** (114 lines). A worker's executor side over HTTP.
   Look for: The JSON parse near line 73. It still drops the usage block; Milestone 3 keeps it.

31. **[tests/kalypso/test_cost_aware_coordinator.py](../../tests/kalypso/test_cost_aware_coordinator.py#L1)** (117 lines). Unit tests for the cost-aware routing decisions; the whole suite runs in under a second.

## vLLM changes for pinning

*Module 5.* The small edits inside vLLM that make explicit pinning and deadlock checks possible.

32. **[vllm/kalypso/pin_registry.py](../../vllm/kalypso/pin_registry.py#L1)** (64 lines). PinnedRequestRegistry, a thread-safe singleton of pinned request ids and the query that owns each one.
   Look for: owner\_key is the id of the HTTP request, so cleanup can unpin one query's pins.

33. **[vllm/v1/request.py](../../vllm/v1/request.py#L164)** (292 lines). Reads the pinned flag from sampling\_params.extra\_args onto the Request.
   Look for: Lines 164 to 168 only.

34. **[vllm/v1/core/kv_cache_utils.py](../../vllm/v1/core/kv_cache_utils.py#L115)** (1477 lines). Adds a pinned field to KVCacheBlock.
   Look for: One line.

35. **[vllm/v1/core/kv_cache_manager.py](../../vllm/v1/core/kv_cache_manager.py#L342)** (493 lines). Pins a request's blocks after allocation, and adds pin\_request, unpin\_request and get\_pinned\_requests.
   Look for: unpin\_request also frees the request's blocks.
   - [L342](../../vllm/v1/core/kv_cache_manager.py#L342) pin on allocate
   - [L348](../../vllm/v1/core/kv_cache_manager.py#L348) pin\_request
   - [L358](../../vllm/v1/core/kv_cache_manager.py#L358) unpin\_request
   - [L366](../../vllm/v1/core/kv_cache_manager.py#L366) get\_pinned\_requests

36. **[vllm/v1/core/block_pool.py](../../vllm/v1/core/block_pool.py#L398)** (494 lines). Keeps pinned blocks out of the free list and away from eviction. The edits are marked # Hojae.
   Look for: The three not block.pinned checks.
   - [L313](../../vllm/v1/core/block_pool.py#L313) skip eviction when allocating
   - [L379](../../vllm/v1/core/block_pool.py#L379) touch
   - [L398](../../vllm/v1/core/block_pool.py#L398) free\_blocks

37. **[vllm/v1/core/sched/scheduler.py](../../vllm/v1/core/sched/scheduler.py#L1407)** (1826 lines). \_free\_request skips freeing a finished request if it is pinned.
   Look for: One condition.

38. **[vllm/v1/engine/core.py](../../vllm/v1/engine/core.py#L310)** (1485 lines). Engine utility calls that Kalypso invokes: pin, unpin, list pins, get\_scheduler\_state, get\_kv\_cache\_budget.
   Look for: The is\_stuck rule in get\_scheduler\_state.
   - [L310](../../vllm/v1/engine/core.py#L310) pin\_request and unpin\_request
   - [L324](../../vllm/v1/engine/core.py#L324) get\_scheduler\_state
   - [L337](../../vllm/v1/engine/core.py#L337) get\_kv\_cache\_budget

## Services and benchmarks

*Module 6.* The vector service and the four paper workloads.

39. **[vllm/kalypso/icp/vector_service.py](../../vllm/kalypso/icp/vector_service.py#L356)** (467 lines). A separate FastAPI service. Builds a FAISS (or ColBERT) index of the right table and answers top-k or threshold queries for indexed joins.
   Look for: The /build\_index and /query routes. Only BioDEX and FEVER need it.
   - [L95](../../vllm/kalypso/icp/vector_service.py#L95) FaissVS
   - [L166](../../vllm/kalypso/icp/vector_service.py#L166) VectorDBService
   - [L356](../../vllm/kalypso/icp/vector_service.py#L356) create\_app

40. **[vllm/kalypso/benchmark/cli_utils.py](../../vllm/kalypso/benchmark/cli_utils.py#L1)** (59 lines). Shared --model-name, --port and --endpoint flags. The defaults target the 70B server on port 8003.
   Look for: Pass --port 8000 and --model-name Qwen/Qwen2.5-0.5B-Instruct on your Mac.

41. **[vllm/kalypso/benchmark/scenarios.py](../../vllm/kalypso/benchmark/scenarios.py#L1)** (140 lines). The prompt text for every workload.
   Look for: Skim to see what the operators are asked.

42. **[vllm/kalypso/benchmark/client_medec_filter_map_map.py](../../vllm/kalypso/benchmark/client_medec_filter_map_map.py#L158)** (175 lines). MEDEC. filter, map, map on one stage. The simplest client, so read it first.
   Look for: SemanticQueryBuilder produces the JSON that the server's parse\_ops reads.

43. **[vllm/kalypso/benchmark/client_contract_nli_filter_join_map.py](../../vllm/kalypso/benchmark/client_contract_nli_filter_join_map.py#L1)** (146 lines). ContractNLI. filter, join with hypotheses, map. Two stages with a fanout.
   Look for: The join args. parse\_ops expands a join into a product and a filter.

44. **[vllm/kalypso/benchmark/client_biodex_map_icp.py](../../vllm/kalypso/benchmark/client_biodex_map_icp.py#L1)** (192 lines). BioDEX. map, then an indexed product against reactions. Needs the vector service.
   Look for: The icp and threshold options on cartesian\_product.

45. **[vllm/kalypso/benchmark/client_fever_factool_map_search_filter_op.py](../../vllm/kalypso/benchmark/client_fever_factool_map_search_filter_op.py#L1)** (257 lines). FEVER. map (search queries), indexed search, cascade filter. Needs the vector service and a second 8B model server.
   Look for: The cascade thresholds.

## vLLM 0.29 container port

*After the two hours.* A separate port of Kalypso onto upstream vLLM 0.29. Read it when you need to deploy or change the fork.

46. **[docker/kalypso/README.md](../../docker/kalypso/README.md#L1)** (169 lines). How the vLLM 0.29 container port works, how to build and run it, and what it rejects.
   Look for: The limits section. It says data parallelism and multiple API processes are rejected.

47. **[docker/kalypso/init_api.py](../../docker/kalypso/init_api.py#L1)** (45 lines). Startup for the 0.29 port. Refuses unsupported configurations and creates the QueryProcessor.
   Look for: This port passes the full per-GPU budget × tp, without the 0.5 factor used in the fork.

48. **[docker/kalypso/prepare.py](../../docker/kalypso/prepare.py#L1)** (117 lines). Patches an installed vLLM 0.29 in place, failing if any patch location is not found exactly once.
   Look for: replace\_once.

49. **[docker/kalypso/engine.py](../../docker/kalypso/engine.py#L1)** (30 lines). Pin ownership for 0.29. Keeps block references on finished pinned requests instead of a pinned flag on blocks.
   Look for: Compare with the fork's block\_pool.py edits.

50. **[docker/Dockerfile.kalypso](../../docker/Dockerfile.kalypso#L1)** (23 lines). Builds the image on vllm/vllm-openai:v0.29.0 and runs prepare.py. kalypso.def is the Apptainer version for the cluster.
   Look for: The version assert.

51. **[.github/workflows/build-kalypso.yml](../../.github/workflows/build-kalypso.yml#L1)** (59 lines). Builds and pushes the image to GHCR on main pushes that touch the port files.
   Look for: The paths filter, the native arm64 runner, and the disk cleanup step.

## Safe to skip

*Never, unless you are deleting them.* Leftover or unused code.

- **[vllm/kalypso/controller/pipeline.py](../../vllm/kalypso/controller/pipeline.py#L1)** (62 lines). An older SemanticPipeline class. Stage replaced it.

- **[vllm/kalypso/sem_ops/endpoint.py](../../vllm/kalypso/sem_ops/endpoint.py#L1)** (58 lines). An old request builder with a hard-coded 8B model name.

- **[vllm/kalypso/test.py](../../vllm/kalypso/test.py#L1)** (301 lines). A standalone script that checks pin and unpin rules on mock operators. It does not import Kalypso.

- **[kalypso-guide.html](../../kalypso-guide.html#L1)** (182 lines). An earlier stand-alone HTML guide that came in with the Kalypso source.
