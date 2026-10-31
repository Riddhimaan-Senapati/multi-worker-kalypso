async def init_kalypso(engine_client, state, args):
    from vllm.kalypso import query_processor
    from vllm.kalypso.coordinator import SingleWorkerCoordinator
    from vllm.kalypso.execution.remote_executor import RemoteExecutor
    from vllm.kalypso.execution.vllm_executor import VLLMExecutor
    from vllm.kalypso.startup import parse_worker_urls
    from vllm.kalypso.worker import Worker

    worker_urls = parse_worker_urls(getattr(args, "workers", None))
    config = engine_client.vllm_config
    if config.parallel_config.data_parallel_size != 1:
        raise ValueError("Kalypso currently requires data_parallel_size=1")
    if getattr(args, "api_server_count", 1) not in (None, 1):
        raise ValueError("Kalypso currently requires one API server process")
    if config.kv_transfer_config is not None:
        raise ValueError("Kalypso does not yet support KV transfer connectors")
    if config.scheduler_config.async_scheduling:
        raise ValueError("Kalypso currently requires --no-async-scheduling")
    if config.speculative_config is not None:
        raise ValueError("Kalypso speculative decoding has not been validated")
    if not config.cache_config.enable_prefix_caching:
        raise ValueError("Kalypso requires --enable-prefix-caching")
    per_gpu = await engine_client.engine_core.call_utility_async("get_kv_cache_budget")
    if per_gpu <= 0:
        raise ValueError("Kalypso requires a positive GPU KV-cache budget")
    # Tokenization uses the model path; API requests use its public alias.
    aliases = config.model_config.served_model_name
    model = aliases[0] if isinstance(aliases, list) else aliases
    model = model or config.model_config.model
    workers = None
    if worker_urls is not None:
        workers = [Worker(VLLMExecutor(model=model))] + [
            Worker(RemoteExecutor(model=model, url=url)) for url in worker_urls
        ]
    worker_count = len(worker_urls) + 1 if worker_urls is not None else 1
    state.query_processor = query_processor.QueryProcessor(
        model_name=config.model_config.model,
        budget=(
            per_gpu
            * config.parallel_config.tensor_parallel_size
            * config.parallel_config.pipeline_parallel_size
            * worker_count
        ),
        workers=workers,
        coordinator=getattr(args, "kalypso_coordinator", "round_robin"),
    )
    if workers is None:
        state.query_processor.coordinator = SingleWorkerCoordinator(
            Worker(VLLMExecutor(model))
        )
    state.query_processor.start_stuck_monitor(engine_client)
