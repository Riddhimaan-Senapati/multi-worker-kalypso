# Full FEVER, single GPU

| Run | Config | Status |
| --- | --- | --- |
| run001 | full_fever_single, max_model_len 4096 | failed: 4,278-token prompt exceeded 4096 |
| run002 | full_fever_single, max_model_len 8192, one sequence | running under LaunchAgent |

Logs for run002: `results/full-fever-single.out` and `.err`.
run001 keeps `launch.log` and `launch.err` beside its failed result.
