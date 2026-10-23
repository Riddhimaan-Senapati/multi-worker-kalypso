"""The container must use its Linux libraries even with a macOS project mounted."""

import runpy
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class BenchmarkStartupTests(unittest.TestCase):
    def test_overlay_precedes_mounted_project_and_excludes_host_native_libraries(self):
        root = Path(__file__).resolve().parents[2]
        startup = runpy.run_path(str(root / ".vllm_bench/scripts/startup.py"))
        with tempfile.TemporaryDirectory() as directory:
            temporary = Path(directory)
            project = temporary / "project"
            source = project / "vllm"
            native = temporary / "image/vllm"
            source.mkdir(parents=True)
            native.mkdir(parents=True)
            source.joinpath("__init__.py").write_text(
                "from pathlib import Path\n"
                'binary = Path(__file__).parent / "_C.abi3.so"\n'
                "header = binary.read_bytes()[:4].hex()\n"
            )
            source.joinpath("_C.abi3.so").write_bytes(bytes.fromhex("cffaedfe"))
            native.joinpath("_C.abi3.so").write_bytes(b"\x7fELF")
            native.joinpath("__init__.py").write_text("")
            # This package is only a placeholder in the checkout, but the wheel
            # supplies both Python wrappers and compiled FlashAttention kernels.
            source.joinpath("vllm_flash_attn").mkdir()
            source.joinpath("vllm_flash_attn/.gitkeep").touch()
            native.joinpath("vllm_flash_attn").mkdir()
            native.joinpath("vllm_flash_attn/__init__.py").write_text(
                "from .flash_attn_interface import flash_attn_varlen_func\n"
            )
            native.joinpath("vllm_flash_attn/flash_attn_interface.py").write_text(
                "def flash_attn_varlen_func():\n    return 'wheel'\n"
            )
            with (
                patch("vllm_bench.bench_util.get_project_dir", return_value=project),
                patch(
                    "importlib.util.find_spec",
                    return_value=SimpleNamespace(origin=str(native / "__init__.py")),
                ),
                patch("tempfile.mkdtemp", return_value=str(temporary / "overlay")),
            ):
                environment = startup["source_environment"]()
            result = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    "import vllm; "
                    "from vllm.vllm_flash_attn import flash_attn_varlen_func; "
                    "print(vllm.header); print(flash_attn_varlen_func())",
                ],
                cwd=project,
                env=environment,
                text=True,
                capture_output=True,
                check=True,
            )
            self.assertEqual(result.stdout.splitlines(), ["7f454c46", "wheel"])
            self.assertEqual(
                source.joinpath("_C.abi3.so").read_bytes(), bytes.fromhex("cffaedfe")
            )
