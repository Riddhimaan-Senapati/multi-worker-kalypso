# SPDX-License-Identifier: Apache-2.0
"""FEVER run metadata records Kalypso and vLLM counters per repeat."""

import unittest

from runpod import metric_deltas, parse_metrics


class RunpodMetricsTests(unittest.TestCase):
    def test_parse_sums_label_sets_and_skips_noise(self):
        text = "\n".join(
            [
                "# HELP kalypso:tasks_started_total Task attempts.",
                '# TYPE kalypso:tasks_started_total counter',
                'kalypso:tasks_started_total{stage="1"} 2.0',
                'kalypso:tasks_started_total{stage="2"} 3.0',
                'vllm:prompt_tokens_total{model="qwen"} 90',
                "not a sample",
            ]
        )
        values = parse_metrics(text)
        self.assertEqual(values["kalypso:tasks_started_total"], 5.0)
        self.assertEqual(values["vllm:prompt_tokens_total"], 90.0)
        self.assertNotIn("not", values)

    def test_delta_keeps_pipeline_and_engine_counters(self):
        before = {
            "8000": {
                "kalypso:tasks_started_total": 1.0,
                "vllm:prompt_tokens_total": 10.0,
                "process_start_time_seconds": 5.0,
            }
        }
        after = {
            "8000": {
                "kalypso:tasks_started_total": 4.0,
                "vllm:prompt_tokens_total": 15.0,
                "process_start_time_seconds": 5.0,
            }
        }
        self.assertEqual(
            metric_deltas(before, after),
            {
                "8000": {
                    "kalypso:tasks_started_total": 3.0,
                    "vllm:prompt_tokens_total": 5.0,
                }
            },
        )

    def test_unreachable_engine_keeps_its_error(self):
        self.assertEqual(
            metric_deltas(
                {"8001": {"error": "connection refused"}},
                {"8001": {"error": "connection refused"}},
            ),
            {"8001": {"error": "connection refused"}},
        )


if __name__ == "__main__":
    unittest.main()
