"""Exercise the archive and HTTP execution path without CUDA or Modal calls."""

import importlib.util
import io
import json
import os
import subprocess
import tarfile
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from tools.upload_project import create_archive
from tools.upload_project import main as upload

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "kalypso_upload_server", ROOT / "docker/upload/server.py"
)
server_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_module)


class HttpUploadTests(unittest.TestCase):
    def test_snapshot_preserves_edits_and_ignored_inputs_and_is_reproducible(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            files = {
                ".gitignore": "*.csv\n.cache/\n",
                "container_startup.sh": "#!/bin/bash\necho current\n",
                "local-edit.py": "# uncommitted code\n",
                ".env": "SECRET=private",
                "nested/.env.local": "SECRET=private",
                ".venv/lib/package.py": "host environment",
                "results/old.log": "old result",
                "vllm/host.so": "host extension",
                "ignored.csv": "not an input",
                "data/full/input.zip": "dataset archive",
                "vllm/kalypso/benchmark/sample_data/input.csv": "sample",
            }
            for name, content in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
            (root / "container_startup.sh").chmod(0o755)
            (root / "outside").symlink_to("/etc/hosts")
            archive = root / ".cache/project.tar.gz"
            archive.parent.mkdir()
            digest = create_archive(root, archive)
            os.utime(root / "local-edit.py", (1, 1))
            self.assertEqual(create_archive(root, archive), digest)
            with tarfile.open(archive, "r:gz") as bundle:
                names = set(bundle.getnames())
                self.assertIn("local-edit.py", names)
                self.assertIn("data/full/input.zip", names)
                self.assertIn("vllm/kalypso/benchmark/sample_data/input.csv", names)
                for excluded in (
                    ".env",
                    "nested/.env.local",
                    ".venv/lib/package.py",
                    "results/old.log",
                    "vllm/host.so",
                    "ignored.csv",
                    "outside",
                ):
                    self.assertNotIn(excluded, names)
                self.assertEqual(bundle.getmember("container_startup.sh").mode, 0o755)

    def test_http_upload_runs_startup_with_arguments_and_propagates_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            project = root / "project"
            project.mkdir()
            (project / "container_startup.sh").write_text(
                "#!/bin/bash\nset -eu\n"
                'mkdir -p "$KALYPSO_RESULTS_DIR"\n'
                'printf "%s\\n" "$@" > "$KALYPSO_RESULTS_DIR/args.txt"\n'
                "echo stdout-message\necho stderr-message >&2\n"
                'exit "$TEST_EXIT_CODE"\n'
            )
            runs = root / "runs"
            runs.mkdir()
            server = server_module.ThreadingHTTPServer(
                ("127.0.0.1", 0), server_module.Handler
            )
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_port}"
            archive = root / "project.tar.gz"
            create_archive(project, archive)
            try:
                with (
                    patch.object(server_module, "RUNS_ROOT", runs),
                    patch.dict(
                        os.environ,
                        {
                            "KALYPSO_UPLOAD_TOKEN": "test-token",
                            "KALYPSO_STARTUP_ARGS": json.dumps(
                                ["--benchmark", "medec", "--runs", "1"]
                            ),
                            "KALYPSO_RESULTS_DIR": str(root / "results"),
                        },
                    ),
                ):
                    # Both normal uploads and the prebuilt archive used by Modal.
                    for code, arguments in (
                        (0, ["--project", str(project)]),
                        (7, ["--archive", str(archive)]),
                    ):
                        output = io.StringIO()
                        with (
                            patch.dict(os.environ, {"TEST_EXIT_CODE": str(code)}),
                            redirect_stdout(output),
                        ):
                            self.assertEqual(upload([url, *arguments]), code)
                        self.assertIn("stdout-message", output.getvalue())
                        self.assertIn("stderr-message", output.getvalue())
                    self.assertEqual(
                        (root / "results/args.txt").read_text(),
                        "--benchmark\nmedec\n--runs\n1\n",
                    )
                    self.assertEqual(len(list(runs.glob("*/container_startup.log"))), 2)
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=5)


if __name__ == "__main__":
    unittest.main()
