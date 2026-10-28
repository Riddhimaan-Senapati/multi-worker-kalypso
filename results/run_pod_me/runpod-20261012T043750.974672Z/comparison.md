# Single GPU vs leader + worker

Ratio = single GPU seconds / cluster seconds. Greater than 1 means faster cluster.
Compare output counts too: different outputs can mean different amounts of work.

| Benchmark | Repeat | Single seconds | Cluster seconds | Ratio | Outputs single / cluster | Same output count? |
| --- | --- | --- | --- | --- | --- | --- |
| medec | 1 | 123.44 | 89.169 | 1.384 | 395 / 397 | NO |
| medec | 2 | 116.768 | 53.972 | 2.163 | 397 / 397 | yes |
| medec | 3 | 124.961 | 61.704 | 2.025 | 395 / 398 | NO |
