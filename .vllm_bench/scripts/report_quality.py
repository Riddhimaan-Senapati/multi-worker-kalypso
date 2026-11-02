"""Chart benchmark accuracy beside the vllm_bench reports of a saved run.

Run after ``vllm_bench report``; reads each trial's scores.json and writes
<benchmark>_quality.csv and .png into the run's reports/ folder:

    python .vllm_bench/scripts/report_quality.py results/<provider>-<name>/runNNN
"""

import argparse
import json

from vllm_bench.reports.charts import comparison
from vllm_bench.reports.data import ReportData, load_data
from vllm_bench.reports.generator import write_csv

PANELS = {
    "medec": {
        "Error detection F1": ("detection", "f1"),
        "Error detection accuracy": ("detection", "accuracy"),
        "Filter pass rate": ("detection", "pass_rate"),
        "Sentence ID accuracy (end to end)": ("sentence_id", "end_to_end_accuracy"),
    },
}


def load_scores(data, record):
    path = data.directory(record) / "scores.json"
    return json.loads(path.read_text()) if path.exists() else None


def score_value(scores, keys):
    for key in keys:
        if not isinstance(scores, dict) or key not in scores:
            return None
        scores = scores[key]
    return scores


def generate(result_dir):
    data = load_data(result_dir)
    scores = {id(record): load_scores(data, record) for record in data.records}
    for benchmark, panels in PANELS.items():
        records = [r for r in data.records if r["benchmark"] == benchmark]
        if not any(scores[id(r)] for r in records):
            continue
        rows = [
            {
                "benchmark": r["benchmark"],
                "scenario": r["scenario"],
                "repeat": r["repeat"],
                "status": r["status"],
                **{
                    title: score_value(scores[id(r)], keys)
                    for title, keys in panels.items()
                },
            }
            for r in records
        ]
        write_csv(data.output / f"{benchmark}_quality.csv", rows)
        comparison(
            ReportData(data.root, data.output, records),
            f"{benchmark}_quality.png",
            {
                title: lambda r, keys=keys: score_value(scores[id(r)], keys)
                for title, keys in panels.items()
            },
        )
    print(f"Quality reports: {data.output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_dir")
    generate(parser.parse_args().result_dir)
