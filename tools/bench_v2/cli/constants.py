"""Benchmark choices, default settings, and saved configuration documentation."""

from pathlib import Path

COORDINATORS = [
    "round_robin",
    "affinity_hash",
    "anti_affinity",
    "cost_aware",
    "single_worker",
]


LAST_RUN_PATH = Path(__file__).with_name("run_cli_last_run.yaml")


RUNS = 5


BENCHMARKS = {
    "biodex": {"label": "BioDEX", "client": "client_biodex_map_icp.py", "icp": True},
    "medec": {
        "label": "MedEC",
        "client": "client_medec_filter_map_map.py",
        "icp": False,
    },
}


DEFAULT_MODEL = "Qwen/Qwen2.5-7B-Instruct"


DEFAULT_MODEL_ARGS = {
    "max_model_len": 32768,
    "max_num_seqs": 128,
    "max_num_batched_tokens": 16384,
    "gpu_memory_utilization": 0.95,
    "dtype": "float16",
    "quantization": None,
    "attention_backend": None,
}


SETTING_COMMENTS = {
    "provider": "Execution provider: modal or local.",
    "benchmark": "Benchmark: biodex or medec.",
    "gpu": (
        "Modal GPU allocation: TYPE:COUNT, e.g. T4:2, L40S:2, H100:2.\n"
        "IDs: T4, L4, A10, L40S, A100, A100-40GB, A100-80GB,\n"
        "RTX-PRO-6000, H100, H100!, H200, B200, B200+, B300.\n"
        "Choose GPUs compatible with the image; B300 requires CUDA 13.1+.\n"
        'Use "" for the provider default. single_worker requests one GPU.\n'
        "See https://modal.com/docs/guide/gpu"
    ),
    "runs": "Positive number of repeats per coordinator.",
    "coordinators": (
        'Comma-separated coordinator names; use "" to run all.\n'
        "Available: " + ", ".join(COORDINATORS)
    ),
    "model": (
        "Hugging Face model ID, e.g. Qwen/Qwen2.5-7B-Instruct-AWQ,\n"
        "Qwen/Qwen2.5-7B-Instruct, or Qwen/Qwen2.5-0.5B-Instruct."
    ),
    "model_args": (
        "vLLM server options (names use underscores).\n"
        "max_model_len: total context tokens, including input and output.\n"
        "max_num_seqs: maximum concurrent sequences per engine.\n"
        "max_num_batched_tokens: maximum tokens per scheduler iteration.\n"
        "gpu_memory_utilization: fraction of GPU memory per engine.\n"
        "Lower batch sizes and memory fractions leave room for temporary tensors.\n"
        "dtype: model activation type, e.g. float16 or bfloat16.\n"
        "quantization: awq for the AWQ model; null for unquantized models.\n"
        "attention_backend: TRITON_ATTN for the T4 AWQ setup; null for auto."
    ),
    "dataset_percentage": (
        "Fraction of the full dataset: 0.1 = 10%, 0.2 = 20%, 1 = all.\n"
        "Any value greater than 0 and at most 1; record counts round up.\n"
        "Uses the first records in dataset order for repeatable comparisons.\n"
        "BioDEX scales articles and keeps all reaction reference entries."
    ),
    "timeout_hours": "Trial timeout in hours; Modal accepts 1 through 24.",
    "enforce_eager": "Always true: skip compilation and CUDA graph capture.",
}
