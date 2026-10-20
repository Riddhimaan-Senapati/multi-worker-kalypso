"""Verify source snapshots and extraction around the image's native extensions."""

import os
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

from tools.modal_project import create_archive, extract_project


class ModalProjectTests(unittest.TestCase):
    def test_archive_has_local_edits_and_inputs_but_no_host_outputs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            subprocess.run(["git", "init", "-q", str(root)], check=True)
            files = {
                ".gitignore": "*.csv\n.cache/\n",
                "vllm/new.py": "current local code",
                "tools/run.sh": "#!/bin/sh\n",
                "vllm/host.so": "mac binary",
                ".env": "secret",
                "tools/.env.local": "secret",
                "results/old.log": "old result",
                ".venv/lib/a.py": "host package",
                "data/full/input.zip": "dataset",
                "vllm/kalypso/benchmark/sample_data/input.csv": "sample",
            }
            for name, value in files.items():
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(value)
            (root / "tools/run.sh").chmod(0o755)
            (root / "outside-link").symlink_to("/etc/hosts")
            archive = root / ".cache/project.zip"
            archive.parent.mkdir()
            first = create_archive(root, archive)
            self.assertEqual(first, create_archive(root, archive))
            with zipfile.ZipFile(archive) as stream:
                names = set(stream.namelist())
                self.assertIn("vllm/new.py", names)
                self.assertIn("data/full/input.zip", names)
                self.assertIn("vllm/kalypso/benchmark/sample_data/input.csv", names)
                for name in [
                    ".env",
                    "tools/.env.local",
                    "results/old.log",
                    "vllm/host.so",
                    ".venv/lib/a.py",
                    "outside-link",
                ]:
                    self.assertNotIn(name, names)
            target = root / "container"
            base = root / "base"
            (base / "vllm").mkdir(parents=True)
            (target / "vllm").mkdir(parents=True)
            (base / "vllm/_C.so").write_bytes(b"compiled CUDA")
            (base / "vllm/_version.py").write_text("version='GPU'")
            (target / "vllm/deleted.py").write_text("stale")
            for _ in range(2):
                extract_project(archive, target, base)
                self.assertFalse((target / "vllm/deleted.py").exists())
                self.assertEqual((target / "vllm/_C.so").read_bytes(), b"compiled CUDA")
                self.assertTrue((target / "vllm/_C.so").is_symlink())
                self.assertEqual(
                    (target / "vllm/new.py").read_text(), "current local code"
                )
                self.assertTrue(os.access(target / "tools/run.sh", os.X_OK))
                self.assertIn("GPU", (target / "vllm/_version.py").read_text())

    def test_invalid_archive_does_not_change_existing_checkout(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            checkout = root / "checkout"
            checkout.mkdir()
            (checkout / "keep").write_text("original")
            archive = root / "project.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("../escape", "bad")
            with self.assertRaises(ValueError):
                extract_project(archive, checkout)
            self.assertEqual((checkout / "keep").read_text(), "original")
            self.assertFalse((root / "escape").exists())

    def test_restores_wheel_python_packages_without_stale_project_sources(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            base = root / "base"
            files = {
                "vllm/vllm_flash_attn/__init__.py": (
                    "from .interface import flash_attn_varlen_func\n"
                ),
                "vllm/vllm_flash_attn/interface.py": (
                    "def flash_attn_varlen_func(): return 'wheel'\n"
                ),
                "vllm/vllm_flash_attn/_vllm_fa2_C.abi3.so": "compiled",
                "vllm/third_party/triton_kernels/__init__.py": "# wheel package\n",
                "vllm/third_party/triton_kernels/nested/kernel.py": "# wheel kernel\n",
                "vllm/kalypso/deleted.py": "# stale code\n",
            }
            for name, content in files.items():
                path = base / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(content)
            archive = root / "project.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("vllm/__init__.py", "")
                stream.writestr(
                    "vllm/third_party/triton_kernels/__init__.py", "# local edit\n"
                )
            target = root / "checkout"
            for _ in range(2):
                extract_project(archive, target, base)
                self.assertFalse((target / "vllm/kalypso/deleted.py").exists())
                self.assertEqual(
                    (
                        target / "vllm/third_party/triton_kernels/__init__.py"
                    ).read_text(),
                    "# local edit\n",
                )
                self.assertTrue(
                    (
                        target / "vllm/third_party/triton_kernels/nested/kernel.py"
                    ).is_file()
                )
                subprocess.run(
                    [
                        os.sys.executable,
                        "-c",
                        "from vllm.vllm_flash_attn import flash_attn_varlen_func; "
                        "assert flash_attn_varlen_func() == 'wheel'",
                    ],
                    cwd=target,
                    check=True,
                    env={**os.environ, "PYTHONPATH": str(target)},
                )


if __name__ == "__main__":
    unittest.main()
