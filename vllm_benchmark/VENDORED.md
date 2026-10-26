# Vendored vllm-benchmark

This is a vendored copy of
[`viniciusCSreis/vllm_benchmark`](https://github.com/viniciusCSreis/vllm_benchmark)
at upstream commit `9d6fed8`, plus the `modal.volumes` extension from commit
`a4478d0`.

It lives here so the CLI extension is part of the `feat/fever-modal-upload`
branch instead of a separate fork. The upstream patch remains at
`docs/patches/vllm-benchmark-extra-volumes.patch` for a future upstream PR.

Local changes after `a4478d0`:

- `metrics.py` keeps `kalypso:*` as well as `vllm:*`, and the report maps carry
  the Kalypso scheduler counters and histograms. Upstream drops every series it
  does not recognise, so a Kalypso run reported no task counts, retries, forced
  admissions, or per-task queue wait. The leader exposes `kalypso:*`; the worker
  exposes only `vllm:*`, so those columns are empty for worker rows.

Install it editable from the repository root:

```bash
python -m pip install -e 'vllm_benchmark[modal]'
```

Run its tests:

```bash
cd vllm_benchmark
python -m unittest discover -s tests
```

The published `vllm-benchmark 0.1.1` package does not include `modal.volumes`.
