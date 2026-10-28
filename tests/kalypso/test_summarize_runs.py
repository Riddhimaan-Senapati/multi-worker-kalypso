# SPDX-License-Identifier: Apache-2.0

"""Checks for the full-FEVER summariser: python -m unittest discover -s tests/kalypso."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

MODULE = Path(__file__).parents[2] / "modal_fever" / "summarize_runs.py"
SPEC = importlib.util.spec_from_file_location("summarize_runs", MODULE)
summarize_runs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summarize_runs)


class SummarizeRunsTests(unittest.TestCase):
    def test_mean_std_handles_one_value_and_none(self):
        self.assertEqual(summarize_runs.mean_std([4.0]), (4.0, 0.0))
        self.assertEqual(summarize_runs.mean_std([]), (None, None))

    def test_fmt_prints_unit_and_only_shows_spread_when_there_is_one(self):
        self.assertEqual(summarize_runs.fmt((162.14, 2.0)), "162.1 ± 2.0")
        self.assertEqual(summarize_runs.fmt((6.0, 0.0), 1, " %"), "6.0 %")
        self.assertEqual(summarize_runs.fmt(None), "n/a")

    def test_engine_samples_takes_the_peak_and_total_across_devices(self):
        with tempfile.TemporaryDirectory() as temporary:
            service = Path(temporary)
            lines = [
                {"devices": [{"memory_used_mib": 4.0, "memory_total_mib": 40960.0}]},
                {"devices": [{"memory_used_mib": 37049.0, "memory_total_mib": 40960.0}]},
            ]
            (service / "gpu_samples.jsonl").write_text(
                "\n".join(json.dumps(line) for line in lines)
            )
            self.assertEqual(summarize_runs.engine_samples(service), (37049.0, 40960.0))

    def test_peak_kv_reads_the_leader_gauge_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "metrics_samples.jsonl"
            path.write_text(
                "\n".join(
                    [
                        json.dumps(
                            {"engines": {"leader-1": {"values": {"vllm:kv_cache_usage_perc": 0.01}}}}
                        ),
                        json.dumps(
                            {"engines": {"leader-1": {"values": {"vllm:kv_cache_usage_perc": 0.06}}}}
                        ),
                        json.dumps(
                            {"engines": {"worker-1": {"values": {"vllm:kv_cache_usage_perc": 0.9}}}}
                        ),
                    ]
                )
            )
            self.assertAlmostEqual(summarize_runs.peak_kv(path), 0.06)

    def test_the_paper_batch_loads_every_cell(self):
        trials = summarize_runs.load()
        self.assertTrue(trials, "no trials loaded; run from the repository root")
        layouts = {t["layout"] for t in trials}
        self.assertEqual(layouts, {"1 GPU shared", "2 GPU", "3 GPU"})
        self.assertTrue(all(t["status"] in {"ok", "failed"} for t in trials))


if __name__ == "__main__":
    unittest.main()
