"""CPU-only checks for run inputs and existing vLLM metric accounting."""

import csv
import io
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

import yaml

from tools.bench_v2.measurements import deltas, parse_metrics
from tools.bench_v2.project import create_project, select_dataset
from tools.bench_v2.providers import Provider, get_provider, reserve_run


class BenchmarkInputTests(unittest.TestCase):
    def test_result_ids_follow_highest_directory_and_are_per_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            first = reserve_run(root, "local", "medec")
            second = reserve_run(root, "local", "biodex")
            self.assertEqual(
                first.relative_to(root).as_posix(), "results/local/run001-medec"
            )
            self.assertEqual(second.name, "run002-biodex")
            (first.parent / "run009-medec").mkdir()
            (first.parent / "unrelated").mkdir()
            (first.parent / "run999-medec").write_text("not a directory")
            self.assertEqual(reserve_run(root, "local", "medec").name, "run010-medec")
            self.assertEqual(reserve_run(root, "modal", "medec").name, "run001-medec")
        self.assertIsInstance(get_provider("local"), Provider)
        with self.assertRaisesRegex(ValueError, "Unknown provider"):
            get_provider("missing")

    def test_biodex_fraction_rounds_up_and_keeps_reaction_references(self):
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "biodex.zip"
            with zipfile.ZipFile(source, "w") as archive:
                for number in [10, 2, 1, 3]:
                    archive.writestr(f"biodex/articles_500/{number}.txt", str(number))
                archive.writestr("biodex/reactions/1.txt", "reference")
            content, counts = select_dataset(source, 0.26)
            self.assertEqual(counts, {"total_records": 4, "selected_records": 2})
            with zipfile.ZipFile(io.BytesIO(content)) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {
                        "biodex/articles_500/1.txt",
                        "biodex/articles_500/2.txt",
                        "biodex/reactions/1.txt",
                    },
                )

    def test_project_snapshot_and_execution_use_same_medec_subset_and_config(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "repo"
            root.mkdir()
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "data/full").mkdir(parents=True)
            (root / "tools/bench_v2").mkdir(parents=True)
            (root / "source.py").write_text("# uncommitted source\n")
            (root / ".env").write_text("secret")
            (root / "results").mkdir()
            (root / "results/previous.txt").write_text("old results")
            with zipfile.ZipFile(root / "data/full/medec.zip", "w") as archive:
                archive.writestr(
                    "medec/MEDEC-TrainingSet-1000.csv",
                    'id,text\n1,"first, record"\n2,second\n3,third\n',
                )
            config = {"benchmark": "medec", "dataset_percentage": 0.5}
            output = Path(directory) / "output"
            output.mkdir()
            project = create_project(root, output, config)
            saved = yaml.safe_load((output / "config.yaml").read_text())
            self.assertEqual(
                saved["dataset"], {"total_records": 3, "selected_records": 2}
            )
            with zipfile.ZipFile(output / "project.zip") as archive:
                self.assertNotIn(".env", archive.namelist())
                self.assertNotIn("results/previous.txt", archive.namelist())
                self.assertEqual(archive.read("source.py"), b"# uncommitted source\n")
                self.assertEqual(
                    yaml.safe_load(archive.read("tools/bench_v2/config.yaml")), saved
                )
                self.assertEqual(
                    archive.read("data/full/medec.zip"),
                    (project / "data/full/medec.zip").read_bytes(),
                )
            with (
                project / "data/full/medec/MEDEC-TrainingSet-1000.csv"
            ).open() as stream:
                self.assertEqual(
                    list(csv.reader(stream)),
                    [["id", "text"], ["1", "first, record"], ["2", "second"]],
                )

    def test_metric_labels_and_failed_scrapes_do_not_create_false_zeroes(self):
        values = parse_metrics("""# TYPE vllm:request_success counter
vllm:request_success_total{model_name="a model",finished_reason="stop"} 3
vllm:request_success_total{model_name="a model",finished_reason="length"} 2
""")
        self.assertEqual(values["vllm:request_success_total"], 5)
        before = {"leader": {"values": {}}}
        after = {"leader": {"values": values}}
        row = deltas(before, after, 2)[0]
        self.assertEqual(row["requests"], 5)
        self.assertEqual(row["requests_per_sec"], 2.5)
        self.assertIsNone(row["cache_hit_rate"])
        after["leader"]["error"] = "unavailable"
        self.assertIsNone(deltas(before, after, 2)[0]["requests"])


if __name__ == "__main__":
    unittest.main()
