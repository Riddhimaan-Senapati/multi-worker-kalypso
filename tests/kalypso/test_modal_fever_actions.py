# SPDX-License-Identifier: Apache-2.0
"""The Modal launcher passes action arguments to run_action.py as argv."""

import unittest

from modal_fever.run_action import parse_args


class ModalFeverActionTests(unittest.TestCase):
    def test_probe_and_build_need_no_extra_arguments(self):
        self.assertEqual(parse_args(["probe"]).action, "probe")
        self.assertEqual(parse_args(["build"]).action, "build")

    def test_sample_keeps_runpod_scenarios_space_separated(self):
        args = parse_args(
            [
                "benchmark",
                "--sample",
                "--scenarios",
                "single_gpu",
                "cluster_1w",
                "--repeats",
                "2",
            ]
        )
        self.assertTrue(args.sample)
        self.assertEqual(args.scenarios, ["single_gpu", "cluster_1w"])
        self.assertEqual(args.repeats, 2)

    def test_unknown_scenario_and_zero_repeats_are_rejected(self):
        with self.assertRaises(SystemExit):
            parse_args(["benchmark", "--scenarios", "cluster_2w"])
        with self.assertRaises(SystemExit):
            parse_args(["benchmark", "--repeats", "0"])


if __name__ == "__main__":
    unittest.main()
