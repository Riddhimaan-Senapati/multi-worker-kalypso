# Local benchmark CLI

Install the fork of vLLM for your machine, then install the runner dependencies:

```bash
python -m pip install -r requirements/kalypso-bench.txt
```

Edit `tools/bench_v2/config.yaml` and run from the repository root:

```bash
python -m tools.bench_v2.run_cli
```

YAML is the only user configuration. Supported benchmarks are `biodex`, `medec`,
and `contract_nli`. The existing FEVER client can save responses, but adding it
to the CLI is deferred: it needs an external ColBERT index and cascade endpoint.
Benchmark-specific details live in `benchmarks.py`, outside providers.

## Execution flow

1. Validate YAML with Pydantic.
2. Reserve `results/local/run001-{benchmark}/`, using the highest existing local
   run directory ID plus one. IDs increase across benchmarks; unrelated files
   and directories are ignored.
3. Select `dataset_percentage` from the full vendored dataset, rounding up.
   BioDEX selects articles; Contract-NLI selects contracts; both retain their
   complete reference tables. MedEC selects CSV rows and retains the header.
4. Save `config.yaml` with exact total/selected counts, `project.zip`,
   `project.sha256`, and `run.json` with the expected trial list.
5. Run every coordinator/repeat sequentially through the local provider.
6. After runner processes and services stop, generate reports from saved files.

The ZIP includes current sources (including nonignored uncommitted/untracked
files), the effective YAML, and exactly one selected dataset ZIP. It excludes
results, environments, Git metadata, caches, `.env` files, and native libraries.
The runner extracts a fresh project per trial and executes the archived Python.
Installed native vLLM libraries are linked into that checkout; the archive is a
source/data snapshot, not a Python environment. Inputs are not sampled again.

## Provider and runner boundary

`providers/base.py` defines `Provider.run(prepared)`. An implementation supplies
`execute(prepared)`: execute jobs, clean up its resources, and collect raw results
before returning or raising. The base lifecycle calls `generate_reports` after
execution cleanup, including when execution fails.

`LocalProvider` launches one runner process at a time. Future local Docker,
Modal, and RunPod providers can launch the same runner in other environments
and control concurrency without changing the runner or graph modules. This
branch contains only the local implementation.

The portable entry point is:

```bash
python -m tools.bench_v2.runner
```

It requires five environment variables:

| Variable | Meaning |
| --- | --- |
| `KALYPSO_PROJECT_ZIP` | Absolute path to the prepared source/data ZIP. |
| `KALYPSO_OUTPUT_DIR` | Absolute path to this trial's writable result folder. |
| `KALYPSO_COORDINATOR` | Coordinator name, including `single_worker`. |
| `KALYPSO_REPEAT` | Positive repeat number. |
| `START_ICP` | `1` to start ICP, `0` to skip it. |

The runner extracts the ZIP and reads its saved config, starts required services
before waiting for `/health`, collects existing metrics, runs the client, and
stops its processes on completion, failure, timeout, or interruption. No reports
or provider code are imported by the runner.

BioDEX requires ICP. MedEC and the current Contract-NLI client do not:
Contract-NLI uses a regular join, not an ICP join. This requirement is explicit
in `benchmarks.py`. The leader uses port 8002, worker 8001, and ICP 8000.
`single_worker` starts only the leader, plus ICP when needed. Every other
coordinator starts a leader and one worker. Services restart for every trial.

CUDA is detected from the active environment. With two visible GPUs, the leader
uses the first and the worker the second. With one GPU, both share it, each
capped at 45% GPU memory. Otherwise CPU settings are used. Prefix caching and
eager execution are enabled. Occupied ports and service exits fail the trial.

## Result contract and reports

See [RESULT_FORMAT.md](RESULT_FORMAT.md) for files, fields, units, and failure
semantics. Each trial is stored under `<coordinator>/run_<repeat>/`. The runner
writes data only; the provider generates `reports/` after all jobs finish.

Regenerate reports for a run, or for an individual trial folder, without
starting services:

```python
from tools.bench_v2.reports import generate_reports

generate_reports("results/local/run001-medec")
```

The current graph modules are `runtime.py`, `throughput.py`, `cache_hits.py`,
`engine_work.py`, `preemptions.py`, `engine_activity.py`, and `gpu_usage.py`.
Each has `generate(data)` and reads only documented result files. Add a module
and register it in `reports/generator.py` to add a graph. For a new resource
such as CPU usage, first add a runner sampler and document its raw file format,
then add the graph. Providers remain unchanged.
