"""CPU checks for configuration, portable inputs, artifacts, and provider order."""

import csv
import io
import json
import os
import subprocess
import tempfile
import unittest
import zipfile
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import yaml
from pydantic import ValidationError

from tools.bench_v2.artifacts import PreparedRun, prepare_run, reserve_run
from tools.bench_v2.config_validation import validate_config
from tools.bench_v2.configuration import load_config
from tools.bench_v2.contracts import RunnerEnvironment, Trial, TrialResult
from tools.bench_v2.project import extract_project, select_dataset
from tools.bench_v2.providers.local import LocalProvider
from tools.bench_v2.reports import generate_reports
from tools.bench_v2.runner.metrics import deltas, parse_metrics
from tools.bench_v2.runner.services import specifications


class BenchmarkCliTests(unittest.TestCase):
    def test_schema_rejects_invalid_coordinators_types_and_limits(self):
        valid = load_config().model_dump(exclude_none=True)
        for update in [
            {"coordinators": []},
            {"coordinators": "round_robin"},
            {"coordinators": [1]},
            {"coordinators": ["missing"]},
            {"coordinators": ["round_robin", "round_robin"]},
            {"runs": True},
            {"runs": "2"},
            {"runs": 0},
            {"dataset_percentage": 0},
            {"dataset_percentage": 1.1},
            {"startup_timeout": float("inf")},
            {"provider": "modal"},
        ]:
            with self.subTest(update=update), self.assertRaises(ValidationError):
                validate_config({**valid, **update})

    def test_numbering_is_shared_across_benchmarks_and_ignores_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(reserve_run(root, "local", "medec").name, "run001-medec")
            second = reserve_run(root, "local", "biodex")
            self.assertEqual(second.name, "run002-biodex")
            (second.parent / "run009-contract_nli").mkdir()
            (second.parent / "run999-medec").write_text("not a directory")
            (second.parent / "unrelated").mkdir()
            self.assertEqual(reserve_run(root, "local", "medec").name, "run010-medec")

    def test_text_subsets_round_up_and_preserve_reference_tables(self):
        with tempfile.TemporaryDirectory() as directory:
            for name, inputs, references in [
                ("biodex", "articles_500", "reactions"),
                ("contract-nli", "contracts", "hypotheses"),
            ]:
                source = Path(directory) / f"{name}.zip"
                with zipfile.ZipFile(source, "w") as archive:
                    for number in [10, 2, 1, 3]:
                        archive.writestr(f"{name}/{inputs}/{number}.txt", str(number))
                    archive.writestr(f"{name}/{references}/1.txt", "reference")
                content, counts = select_dataset(source, 0.26)
                self.assertEqual(counts, {"total_records": 4, "selected_records": 2})
                with zipfile.ZipFile(io.BytesIO(content)) as archive:
                    self.assertEqual(
                        set(archive.namelist()),
                        {
                            f"{name}/{inputs}/1.txt",
                            f"{name}/{inputs}/2.txt",
                            f"{name}/{references}/1.txt",
                        },
                    )

    def test_prepared_zip_and_runner_use_exact_same_csv_subset_and_yaml(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            (root / "data/full").mkdir(parents=True)
            (root / "source.py").write_text("# uncommitted source\n")
            (root / ".env").write_text("secret")
            with zipfile.ZipFile(root / "data/full/medec.zip", "w") as archive:
                archive.writestr(
                    "medec/MEDEC-TrainingSet-1000.csv",
                    'id,text\n1,"first, record"\n2,second\n3,third\n',
                )
            config = load_config().model_copy(
                update={"benchmark": "medec", "dataset_percentage": 0.5}
            )
            prepared = prepare_run(config, root)
            saved = yaml.safe_load((prepared.output / "config.yaml").read_text())
            self.assertEqual(
                saved["dataset"], {"total_records": 3, "selected_records": 2}
            )
            self.assertEqual(prepared.config.dataset, saved["dataset"])
            with zipfile.ZipFile(prepared.archive) as archive:
                self.assertNotIn(".env", archive.namelist())
                self.assertFalse(
                    any(name.startswith("results/") for name in archive.namelist())
                )
                self.assertEqual(archive.read("source.py"), b"# uncommitted source\n")
                self.assertEqual(
                    yaml.safe_load(archive.read("tools/bench_v2/config.yaml")), saved
                )
            project = extract_project(prepared.archive, root / "extracted", root)
            with (
                project / "data/full/medec/MEDEC-TrainingSet-1000.csv"
            ).open() as stream:
                self.assertEqual(
                    list(csv.reader(stream)),
                    [["id", "text"], ["1", "first, record"], ["2", "second"]],
                )

    def test_environment_and_service_contract(self):
        inputs = RunnerEnvironment(
            project_zip="/tmp/project.zip",
            output_dir="/tmp/output",
            coordinator="single_worker",
            repeat=3,
            start_icp=False,
        )
        with patch.dict(os.environ, inputs.as_env()):
            self.assertEqual(RunnerEnvironment.read(), inputs)
        config = load_config()
        specs, ports, _ = specifications(config, inputs, ["0", "1"])
        self.assertEqual([item[0] for item in specs], ["leader"])
        self.assertEqual(specs[0][3]["CUDA_VISIBLE_DEVICES"], "0")
        inputs = inputs.model_copy(
            update={"coordinator": "round_robin", "start_icp": True}
        )
        specs, ports, _ = specifications(config, inputs, ["0", "1"])
        self.assertEqual([item[0] for item in specs], ["leader", "worker", "icp"])
        self.assertEqual(specs[1][3]["CUDA_VISIBLE_DEVICES"], "1")

    def test_provider_runs_sequentially_and_reports_after_process_cleanup(self):
        events = []
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prepared = PreparedRun(
                load_config(),
                root,
                root,
                root / "project.zip",
                [
                    Trial(coordinator="single_worker", repeat=1),
                    Trial(coordinator="round_robin", repeat=1),
                ],
            )

            @contextmanager
            def process(command, log, cwd, environment, **kwargs):
                name = environment["KALYPSO_COORDINATOR"]
                events.append(f"start:{name}")
                child = Mock()
                child.wait.side_effect = lambda: (
                    events.append(f"wait:{name}")
                    or (1 if name == "single_worker" else 0)
                )
                try:
                    yield child
                finally:
                    events.append(f"stop:{name}")

            with (
                patch(
                    "tools.bench_v2.providers.local.logged_process", side_effect=process
                ),
                patch(
                    "tools.bench_v2.providers.base.generate_reports",
                    side_effect=lambda _: events.append("report"),
                ),
            ):
                self.assertEqual(LocalProvider().run(prepared), 1)
        self.assertEqual(
            events,
            [
                "start:single_worker",
                "wait:single_worker",
                "stop:single_worker",
                "start:round_robin",
                "wait:round_robin",
                "stop:round_robin",
                "report",
            ],
        )

    def test_metrics_and_report_generation_preserve_missing_measurements(self):
        values = parse_metrics("""# TYPE vllm:request_success counter
vllm:request_success_total{model_name="a model",finished_reason="stop"} 3
vllm:request_success_total{model_name="a model",finished_reason="length"} 2
""")
        engines = deltas({"leader": {"values": {}}}, {"leader": {"values": values}}, 2)
        self.assertEqual(engines[0]["requests_per_sec"], 2.5)
        self.assertIsNone(engines[0]["cache_hit_rate"])
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            TrialResult(
                benchmark="medec",
                coordinator="single_worker",
                repeat=1,
                status="ok",
                runtime_sec=2,
                engines=engines,
            ).save(root)
            with patch(
                "subprocess.Popen",
                side_effect=AssertionError("Reports must read files only"),
            ):
                reports = generate_reports(root)
                generate_reports(root)
            self.assertTrue((reports / "runtime.png").exists())
            self.assertFalse((reports / "gpu_usage.png").exists())
            saved = json.loads((reports / "summary.json").read_text())
            self.assertIsNone(saved[0]["engines"][0]["cache_hit_rate"])


if __name__ == "__main__":
    unittest.main()
