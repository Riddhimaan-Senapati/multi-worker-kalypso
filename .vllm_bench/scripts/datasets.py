"""Select the requested records without changing the vendored source archives."""

import csv
import io
import json
import math
import zipfile

from vllm_bench import bench_util


def prepare_dataset(name):
    fraction = bench_util.get_benchmark_arg("dataset_percentage", 1.0)
    if not 0 < fraction <= 1:
        raise ValueError("dataset_percentage must be greater than zero and at most one")
    folder = bench_util.get_output_dir() / "inputs"
    archive = bench_util.get_project_dir() / "data/full" / f"{name}.zip"
    with zipfile.ZipFile(archive) as bundle:
        if name in {"medec", "fever"}:
            csv_name = (
                "medec/MEDEC-TrainingSet-1000.csv"
                if name == "medec"
                else "fever/fever_claims_sample_1000_data.csv"
            )
            rows = list(csv.reader(io.StringIO(bundle.read(csv_name).decode("utf-8"))))
            total = len(rows) - 1
            selected = math.ceil(total * fraction)
            path = folder / csv_name
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("w", newline="") as stream:
                csv.writer(stream).writerows(rows[: selected + 1])
        else:
            prefix = (
                "biodex/articles_500/"
                if name == "biodex"
                else "contract-nli/contracts/"
            )
            records = sorted(
                (
                    item
                    for item in bundle.namelist()
                    if item.startswith(prefix) and item.endswith(".txt")
                ),
                key=lambda item: int(item.rsplit("/", 1)[1].removesuffix(".txt")),
            )
            total = len(records)
            selected = math.ceil(total * fraction)
            excluded = set(records[selected:])
            for item in bundle.infolist():
                if item.filename not in excluded:
                    bundle.extract(item, folder)
    if not total:
        raise ValueError(f"No records in {archive}")
    (bench_util.get_output_dir() / "dataset.json").write_text(
        json.dumps(
            {
                "dataset_percentage": fraction,
                "total_records": total,
                "selected_records": selected,
            },
            indent=2,
        )
    )
    return folder / name
