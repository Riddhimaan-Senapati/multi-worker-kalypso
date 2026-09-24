# Concurrent cluster request fixtures

These ten files are the exact request bodies submitted to the leader's
`/v1/semantic/query` endpoint by `tools/test_macos_cluster.sh`.
Each request has four rows, so both the leader and worker receive two rows.

| Fixture | Extraction task |
| --- | --- |
| request1.json | cities |
| request2.json | colors |
| request3.json | animals |
| request4.json | fruits |
| request5.json | languages |
| request6.json | products |
| request7.json | weekdays |
| request8.json | professions |
| request9.json | countries |
| request10.json | sports |

The runner checks successful responses, all four unique row indices, a nonempty
operator output per row, completion of all ten worker shards, and zero remaining
pins. It does not assert exact language-model answers or measure scaling speedup.
Each run snapshots these fixtures under `/tmp/run_{datetime}/requests/`.
