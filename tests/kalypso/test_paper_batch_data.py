# SPDX-License-Identifier: Apache-2.0

"""The committed run data must load: python -m unittest discover -s tests/kalypso.

Lives with the data rather than with the summariser, because the layer that holds
the code has no results to read.
"""

import importlib.util
import unittest
from pathlib import Path

MODULE = Path(__file__).parents[2] / "modal_fever" / "summarize_runs.py"
SPEC = importlib.util.spec_from_file_location("summarize_runs", MODULE)
summarize_runs = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summarize_runs)


class PaperBatchDataTests(unittest.TestCase):
    def test_the_paper_batch_loads_every_cell(self):
        trials = summarize_runs.load()
        self.assertTrue(trials, "no trials loaded; run from the repository root")
        self.assertEqual(
            {t["layout"] for t in trials}, {"1 GPU shared", "2 GPU", "3 GPU"}
        )
        self.assertTrue(all(t["status"] in {"ok", "failed"} for t in trials))


if __name__ == "__main__":
    unittest.main()
