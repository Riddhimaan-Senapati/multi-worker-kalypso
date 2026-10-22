"""Modal orchestration checks without uploading sources or allocating GPUs."""

import importlib.util
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from tools.bench_v2 import runner
from tools.bench_v2.configuration import load_config
from tools.bench_v2.providers import get_provider
from tools.modal import provider


@unittest.skipUnless(importlib.util.find_spec("modal"), "Modal SDK not installed")
class ModalBenchmarkTests(unittest.TestCase):
    def test_modal_provider_uses_interface_for_execution_and_recovery(self):
        config = load_config()
        config["provider"] = "modal"
        execution = get_provider("modal")
        self.assertIsInstance(execution, provider.ModalProvider)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "results/modal/run001-medec"
            with (
                patch.object(
                    provider, "prepare_run", return_value=(output, output / "project")
                ) as prepare,
                patch.object(provider, "run", return_value=0) as run,
            ):
                self.assertEqual(execution.run(config, root), 0)
                prepare.assert_called_once_with(config, root)
                run.assert_called_once_with(config, output)
            config["modal"]["download_run"] = "run001-medec"
            with (
                patch.object(provider, "prepare_run") as prepare,
                patch.object(provider, "download", return_value=0) as download,
            ):
                self.assertEqual(execution.run(config, root), 0)
                prepare.assert_not_called()
                download.assert_called_once_with(config, "run001-medec", root)

    def test_recovery_numbers_folder_using_saved_benchmark(self):
        config = load_config()
        volume = MagicMock()
        volume.read_file.return_value = [b"benchmark: biodex\n"]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)

            def download_files(volume, run_id, output):
                self.assertEqual(
                    output.relative_to(root).as_posix(), "results/modal/run001-biodex"
                )
                (output / "modal_run.json").write_text(json.dumps({"trials": []}))

            with (
                patch("modal.Volume.from_name", return_value=volume),
                patch.object(provider, "download_files", side_effect=download_files),
                patch.object(provider, "report"),
            ):
                self.assertEqual(provider.download(config, "remote-run", root), 0)

    def test_spawns_entire_matrix_before_waiting_and_isolates_failed_trials(self):
        config = load_config()
        config.update(
            provider="modal", coordinators=["single_worker", "round_robin"], runs=2
        )
        volume = MagicMock()
        app = SimpleNamespace(app_id="ap-test", run=lambda **_: nullcontext())
        function = MagicMock()
        calls = []
        allocations = []

        def with_options(**options):
            allocations.append(options["gpu"])
            return function

        def spawn(*args):
            call = MagicMock(object_id=f"fc-{len(calls)}")
            fail = not calls

            def get(**kwargs):
                self.assertEqual(len(calls), 4, "waiting must not serialize submission")
                if fail:
                    raise RuntimeError("one trial failed")
                return {"status": "ok"}

            call.get.side_effect = get
            calls.append(call)
            return call

        function.with_options.side_effect = with_options
        function.spawn.side_effect = spawn
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            with (
                patch.object(
                    provider, "create_app", return_value=(app, function, volume)
                ),
                patch("modal.enable_output", return_value=nullcontext()),
                patch.object(provider, "download_files"),
                patch.object(provider, "report", return_value=[{"status": "failed"}]),
            ):
                self.assertEqual(provider.run(config, output), 1)
            manifest = json.loads((output / "modal_run.json").read_text())
        self.assertEqual(
            [t["status"] for t in manifest["trials"]], ["failed", "ok", "ok", "ok"]
        )
        self.assertEqual(allocations, ["L40S:1", "L40S:2"])
        for call in calls:
            call.cancel.assert_not_called()

    def test_cancellation_waits_for_committed_cleanup_marker(self):
        item = {"coordinator": "round_robin", "repeat": 1}
        call = MagicMock()
        volume = MagicMock()
        volume.listdir.side_effect = [
            [],
            [SimpleNamespace(path="run/round_robin/run_1/completion.json")],
        ]
        with patch.object(provider.time, "sleep") as sleep:
            provider.cancel_pending([(item, call)], volume, "run")
        call.cancel.assert_called_once_with()
        self.assertEqual(item["status"], "cancelled")
        sleep.assert_called_once_with(1)

    def test_remote_trial_keeps_repeat_id_and_ignores_other_writers(self):
        config = load_config()
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            other = output / "single_worker/run_1/result.json"
            other.parent.mkdir(parents=True)
            other.write_text("{")  # Another container may still be writing this.

            def trial(config, output, coordinator, repeat, devices):
                path = output / coordinator / f"run_{repeat}/result.json"
                path.parent.mkdir(parents=True)
                path.write_text(
                    json.dumps(
                        {"coordinator": coordinator, "repeat": repeat, "status": "ok"}
                    )
                )

            with (
                patch.object(runner, "load_config", return_value=config),
                patch.object(runner, "runtime", return_value=[]),
                patch.object(runner, "trial", side_effect=trial) as execute,
                patch.object(runner, "generate") as generate,
                patch.dict(
                    "os.environ",
                    KALYPSO_RESULTS_DIR=str(output),
                    KALYPSO_TRIAL="1",
                    KALYPSO_COORDINATOR="round_robin",
                    KALYPSO_REPEAT="3",
                ),
            ):
                self.assertEqual(runner.run(), 0)
                execute.assert_called_once_with(config, output, "round_robin", 3, [])
                generate.assert_not_called()

    def test_missing_trial_results_remain_visible_in_combined_report(self):
        manifest = {
            "trials": [
                {
                    "coordinator": "round_robin",
                    "repeat": 3,
                    "status": "failed",
                    "error": "startup failed",
                },
            ]
        }
        with (
            tempfile.TemporaryDirectory() as directory,
            patch.object(provider, "generate"),
        ):
            records = provider.report(Path(directory), manifest)
        self.assertEqual(records[0]["repeat"], 3)
        self.assertEqual(records[0]["status"], "failed")
        self.assertEqual(records[0]["error"], "startup failed")


if __name__ == "__main__":
    unittest.main()
