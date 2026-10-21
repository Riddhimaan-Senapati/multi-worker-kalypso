# SPDX-License-Identifier: Apache-2.0
"""Offline checks for resumable result downloads and detached launch commands."""

import io
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

from modal.types import FileEntryType

from tools import manage_modal_run as manager

RUN_ID = "20261020T165149Z-4a04f752"


class ModalRunManagerTests(unittest.TestCase):
    def setUp(self):
        archive = patch.object(manager, "create_archive", return_value="source-digest")
        self.archive = archive.start()
        self.addCleanup(archive.stop)
        patcher = patch.object(manager, "completion_status", return_value=None)
        self.completion = patcher.start()
        self.addCleanup(patcher.stop)

    def volume(self, content=b"old", mtime=1):
        entry = SimpleNamespace(
            path=f"{RUN_ID}/console.log",
            type=FileEntryType.FILE,
            mtime=mtime,
            size=len(content),
        )
        volume = Mock()
        volume.listdir.return_value = [entry]
        volume.read_file_into_fileobj.side_effect = lambda path, file: file.write(
            content
        )
        return volume

    def test_download_updates_same_run_folder_and_skips_unchanged_files(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(manager, "ROOT", Path(temp)),
        ):
            volume = self.volume()
            destination = manager.download_run(RUN_ID, volume)
            self.assertEqual(destination, Path(temp) / "results/modal" / RUN_ID)
            manager.download_run(RUN_ID, volume)
            self.assertEqual(volume.read_file_into_fileobj.call_count, 1)
            volume = self.volume(b"new data", mtime=2)
            manager.download_run(RUN_ID, volume)
            self.assertEqual((destination / "console.log").read_bytes(), b"new data")

    def test_interrupted_transfer_preserves_previous_file_and_download_state(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(manager, "ROOT", Path(temp)),
        ):
            destination = manager.download_run(RUN_ID, self.volume())
            state = (destination / ".download-state.json").read_bytes()
            volume = self.volume(b"updated", mtime=2)

            def fail(path, file):
                file.write(b"partial")
                raise ConnectionError("offline")

            volume.read_file_into_fileobj.side_effect = fail
            with self.assertRaises(ConnectionError):
                manager.download_run(RUN_ID, volume)
            self.assertEqual((destination / "console.log").read_bytes(), b"old")
            self.assertEqual((destination / ".download-state.json").read_bytes(), state)
            self.assertEqual(
                [
                    p
                    for p in destination.glob(".download-*")
                    if p.name != ".download-state.json"
                ],
                [],
            )

    def test_resolve_app_link_from_logs(self):
        with patch.object(
            manager, "cli", return_value=f"Results volume: {manager.VOLUME}/{RUN_ID}"
        ):
            self.assertEqual(
                manager.resolve_run(
                    "https://modal.com/apps/user/main/ap-ABC?live=true"
                ),
                (RUN_ID, "ap-ABC"),
            )
        self.assertEqual(manager.resolve_run(RUN_ID), (RUN_ID, None))
        with self.assertRaises(ValueError):
            manager.resolve_run("../../outside")

    def test_watch_retries_download_failure_without_launching_another_job(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(manager, "ROOT", Path(temp)),
        ):
            destination = Path(temp) / "results/modal" / RUN_ID
            destination.mkdir(parents=True)
            (destination / "run.json").write_text('{"status":"completed"}')
            with (
                patch.object(manager, "resolve_run", return_value=(RUN_ID, "ap-ABC")),
                patch.object(
                    manager,
                    "download_run",
                    side_effect=[ConnectionError("offline"), destination],
                ) as download,
                patch.object(manager, "app_state", return_value="ephemeral (detached)"),
                patch.object(manager, "recover_summary"),
                patch.object(manager, "completion_status", return_value="completed"),
                patch.object(manager, "stop_app") as stop,
                patch.object(manager, "launch") as launch,
                patch.object(manager.threading, "Event", return_value=Mock()),
            ):
                self.assertEqual(manager.main(["--watch", RUN_ID]), 0)
            self.assertEqual(download.call_count, 2)
            launch.assert_not_called()
            self.archive.assert_not_called()
            stop.assert_called_once_with("ap-ABC")

    def test_stopped_app_without_results_exits_instead_of_retrying_forever(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(manager, "ROOT", Path(temp)),
        ):
            with (
                patch.object(manager, "resolve_run", return_value=(RUN_ID, "ap-ABC")),
                patch.object(manager, "download_run", side_effect=FileNotFoundError()),
                patch.object(manager, "app_state", return_value="stopped"),
                patch.object(manager.threading, "Event", return_value=Mock()) as event,
            ):
                self.assertEqual(manager.main(["--watch", RUN_ID]), 1)
            event.return_value.wait.assert_not_called()

    def test_stop_app_requests_shutdown_and_confirms_stopped(self):
        with (
            patch.object(
                manager, "app_state", side_effect=["ephemeral (detached)", "stopped"]
            ),
            patch.object(manager, "cli") as cli,
        ):
            manager.stop_app("ap-ABC")
        cli.assert_called_once_with("app", "stop", "--yes", "ap-ABC")

    def test_waits_for_commit_marker_before_stopping_watch(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(manager, "ROOT", Path(temp)),
        ):
            destination = Path(temp) / "results/modal" / RUN_ID
            destination.mkdir(parents=True)
            (destination / "run.json").write_text('{"status":"completed"}')
            with (
                patch.object(manager, "resolve_run", return_value=(RUN_ID, "ap-ABC")),
                patch.object(
                    manager, "download_run", return_value=destination
                ) as download,
                patch.object(manager, "app_state", return_value="ephemeral (detached)"),
                patch.object(
                    manager, "completion_status", side_effect=[None, "completed"]
                ) as completion,
                patch.object(manager, "stop_app") as stop,
                patch.object(manager, "recover_summary"),
                patch.object(manager.threading, "Event", return_value=Mock()),
            ):
                self.assertEqual(manager.main(["--watch", RUN_ID]), 0)
            self.assertEqual(completion.call_count, 2)
            self.assertEqual(download.call_count, 2)
            stop.assert_called_once_with("ap-ABC")

    def test_completed_marker_stops_app_while_local_cli_still_waits(self):
        process = Mock(poll=Mock(return_value=None))

        def launch(run_id, arguments, destination, wake, metadata):
            metadata["app_id"] = "ap-ABC"
            return process, Mock()

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(manager, "ROOT", Path(temp)),
        ):
            with (
                patch.object(manager, "launch", side_effect=launch),
                patch.object(manager, "download_run"),
                patch.object(manager, "completion_status", return_value="completed"),
                patch.object(manager, "stop_app") as stop,
                patch.object(manager, "recover_summary"),
            ):
                self.assertEqual(manager.main(["--smoke-test"]), 0)
            stop.assert_called_once_with("ap-ABC")
            process.terminate.assert_called_once()

    def test_keyboard_interrupt_does_not_stop_running_remote_app(self):
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(manager, "ROOT", Path(temp)),
        ):
            with (
                patch.object(manager, "resolve_run", return_value=(RUN_ID, "ap-ABC")),
                patch.object(manager, "download_run"),
                patch.object(manager, "app_state", return_value="ephemeral (detached)"),
                patch.object(manager, "stop_app") as stop,
                patch.object(
                    manager.threading,
                    "Event",
                    return_value=Mock(wait=Mock(side_effect=KeyboardInterrupt)),
                ),
            ):
                self.assertEqual(manager.main(["--watch", RUN_ID]), 130)
            stop.assert_not_called()

    def test_launch_always_detaches_and_forwards_benchmark_flags(self):
        process = Mock(stdout=iter(["https://modal.com/apps/user/main/ap-ABC\n"]))
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp)
            metadata = {"image": "repo@sha256:" + "a" * 64}
            wake = threading.Event()
            with patch.object(
                manager.subprocess, "Popen", return_value=process
            ) as popen:
                # A real StringIO implements the context manager used by the log thread.

                process.stdout = io.StringIO(
                    "https://modal.com/apps/user/main/ap-ABC\n"
                )
                _, thread = manager.launch(
                    RUN_ID, ["--sample", "--runs", "1"], destination, wake, metadata
                )
                thread.join(timeout=2)
            command = popen.call_args.args[0]
            self.assertIn("--detach", command)
            self.assertIn("--no-download", command)
            self.assertEqual(command[command.index("--run-id") + 1], RUN_ID)
            self.assertIn("--sample", command)
            self.assertEqual(
                popen.call_args.kwargs["env"]["KALYPSO_PROJECT_ARCHIVE"],
                str(destination / "project.tar.gz"),
            )
            self.assertEqual(
                popen.call_args.kwargs["env"]["KALYPSO_MODAL_IMAGE"], metadata["image"]
            )
            self.assertEqual(
                json.loads((destination / ".local-run.json").read_text())["app_id"],
                "ap-ABC",
            )
            self.assertTrue(wake.is_set())

    def test_archive_failure_prevents_modal_launch(self):
        self.archive.side_effect = RuntimeError("pack failed")
        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(manager, "ROOT", Path(temp)),
            patch.object(manager, "launch") as launch,
        ):
            with self.assertRaisesRegex(RuntimeError, "pack failed"):
                manager.main(["--smoke-test"])
            launch.assert_not_called()


if __name__ == "__main__":
    unittest.main()
