# SPDX-License-Identifier: Apache-2.0

"""Checks for the full-FEVER paper table aggregation: python -m unittest discover -s tests/kalypso."""

import importlib.util
import unittest
from pathlib import Path

MODULE = Path(__file__).parents[2] / "modal_fever" / "paper_table.py"
SPEC = importlib.util.spec_from_file_location("paper_table", MODULE)
paper_table = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(paper_table)


def trial(repeat, status="ok", latency=100.0, rows=51, queue=10.0, hit=0.1):
    return {
        "scenario": "baseline",
        "repeat": repeat,
        "status": status,
        "rows": rows,
        "latency_sec": latency,
        "prompt_tokens_per_sec": 2000.0,
        "generation_tokens_per_sec": 100.0,
        "cache_hit_rate": hit,
        "kalypso_task_queue_wait_mean_sec": queue,
    }


class PaperTableTests(unittest.TestCase):
    def test_mean_and_spread_use_every_passed_repeat(self):
        summary = paper_table.summarise(
            [trial(1, latency=90.0), trial(2, latency=100.0), trial(3, latency=110.0)]
        )
        self.assertEqual(summary["n"], 3)
        self.assertAlmostEqual(summary["latency"][0], 100.0)
        self.assertAlmostEqual(summary["latency"][1], 10.0)
        self.assertEqual(paper_table.pair(summary["latency"]), "100.0 ± 10.0")

    def test_failed_trials_are_counted_but_excluded_from_the_mean(self):
        summary = paper_table.summarise(
            [trial(1, latency=90.0), trial(2, status="failed", latency=None)]
        )
        self.assertEqual(summary["n"], 1)
        self.assertEqual(summary["attempted"], 2)
        self.assertAlmostEqual(summary["latency"][0], 90.0)

    def test_missing_metric_reads_as_not_available(self):
        summary = paper_table.summarise([trial(1, queue=None)])
        self.assertIsNone(summary["kalypso queue wait"])
        self.assertEqual(paper_table.pair(None), "n/a")

    def test_rows_report_mean_and_range(self):
        summary = paper_table.summarise([trial(1, rows=50), trial(2, rows=52)])
        self.assertEqual(summary["rows"], (51.0, 50, 52))

    def test_a_passing_trial_beats_a_failed_one_for_the_same_repeat(self):
        merged = paper_table.merge_trials(
            [
                [trial(1, status="failed", latency=None)],
                [trial(1, latency=120.0)],
            ]
        )
        self.assertEqual([t["status"] for t in merged], ["ok"])
        self.assertAlmostEqual(merged[0]["latency_sec"], 120.0)

    def test_the_newest_passing_trial_wins_and_failures_never_replace_it(self):
        merged = paper_table.merge_trials(
            [
                [trial(1, latency=100.0)],
                [trial(1, latency=200.0)],
                [trial(1, status="failed", latency=None)],
            ]
        )
        self.assertEqual(len(merged), 1)
        self.assertAlmostEqual(merged[0]["latency_sec"], 200.0)

    def test_repeats_from_several_runs_are_combined(self):
        merged = paper_table.merge_trials(
            [[trial(1)], [trial(2)], [trial(3)]]
        )
        self.assertEqual([t["repeat"] for t in merged], [1, 2, 3])

    def test_results_directory_swaps_the_provider_separator(self):
        directory = paper_table.results_directory(Path("results"), "modal_full_fever_l40s")
        self.assertEqual(directory, Path("results/modal-full_fever_l40s"))


if __name__ == "__main__":
    unittest.main()
