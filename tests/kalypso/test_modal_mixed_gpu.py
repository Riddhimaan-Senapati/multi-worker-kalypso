# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Checks for tools/modal_mixed_gpu.py, against a fake Modal SDK.

The planning helpers need nothing installed. The provider tests need
vllm_bench 0.1.4 (not Modal) and skip without it.
"""

import importlib.util
import json
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location(
    "modal_mixed_gpu", ROOT / "tools" / "modal_mixed_gpu.py"
)
mixed = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mixed)

try:
    import vllm_bench  # noqa: F401

    HAVE_VLLM_BENCH = True
except ImportError:
    HAVE_VLLM_BENCH = False


def instance(name, group, role, replica, port):
    return {
        "name": name,
        "group": group,
        "role": role,
        "replica": replica,
        "url": f"http://127.0.0.1:{port}",
    }


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.instances = {
            "leader-1": instance("leader-1", "leader", "leader", 1, 8000),
            "worker-1": instance("worker-1", "worker", "worker", 1, 8001),
            "worker-2": instance("worker-2", "worker", "worker", 2, 8002),
        }

    def test_one_gpu_string_moves_every_replica(self):
        main, satellites = mixed.plan_sandboxes(
            self.instances, {"worker": {"modal_gpu": "A100-40GB"}}
        )
        self.assertEqual(list(main), ["leader-1"])
        self.assertEqual(
            satellites["worker-2"],
            {"gpu": "A100-40GB", "cpu": mixed.DEFAULT_CPU,
             "memory": mixed.DEFAULT_MEMORY},
        )

    def test_a_list_places_replicas_and_null_keeps_one_home(self):
        main, satellites = mixed.plan_sandboxes(
            self.instances,
            {"worker": {"modal_gpu": [None, "H100"], "modal_cpu": 2,
                        "modal_memory": 8192}},
        )
        self.assertEqual(list(main), ["leader-1", "worker-1"])
        self.assertEqual(
            satellites, {"worker-2": {"gpu": "H100", "cpu": 2.0, "memory": 8192}}
        )

    def test_no_modal_gpu_keeps_everything_in_the_main_sandbox(self):
        main, satellites = mixed.plan_sandboxes(self.instances, {})
        self.assertEqual(list(main), list(self.instances))
        self.assertEqual(satellites, {})

    def test_rejects_a_short_list_a_bad_entry_and_a_satellite_leader(self):
        for args in (
            {"worker": {"modal_gpu": ["L40S"]}},
            {"worker": {"modal_gpu": ""}},
            {"worker": {"modal_gpu": 3}},
            {"leader": {"modal_gpu": "L40S"}},
        ):
            with self.subTest(args=args), self.assertRaises(ValueError):
                mixed.plan_sandboxes(self.instances, args)

    def test_each_sandbox_sees_its_own_services_on_localhost(self):
        tunnels = {name: f"https://{name}.modal.host" for name in self.instances}
        view = {
            item["name"]: item["url"]
            for item in mixed.sandbox_view(self.instances, {"leader-1"}, tunnels)
        }
        self.assertEqual(view["leader-1"], "http://127.0.0.1:8000")
        self.assertEqual(view["worker-1"], "https://worker-1.modal.host")


class FakeProcess:
    returncode = 0

    def __init__(self):
        self.stdout = SimpleNamespace(read=lambda: "")
        self.stderr = SimpleNamespace(read=lambda: "")

    def wait(self):
        return 0


class FakeSandbox:
    def __init__(self, number, kwargs):
        self.object_id = f"sb-{number}"
        self.kwargs = kwargs
        self.files = {}
        self.filesystem = SimpleNamespace(
            copy_from_local=lambda source, destination: self.files.__setitem__(
                destination, "<upload>"
            ),
            write_text=lambda text, path: self.files.__setitem__(path, text),
        )

    def exec(self, *command):
        return FakeProcess()

    def tunnels(self, timeout):
        return {
            port: SimpleNamespace(url=f"https://{self.object_id}-{port}.modal.host")
            for port in self.kwargs["encrypted_ports"]
        }


class FakeModal:
    def __init__(self):
        self.sandboxes = []
        image = SimpleNamespace()
        image.entrypoint = lambda _: image
        image.add_local_dir = lambda *args, **kwargs: image
        self.Image = SimpleNamespace(from_registry=lambda _: image)
        self.Volume = SimpleNamespace(
            from_name=lambda name, create_if_missing: f"volume:{name}"
        )
        self.App = SimpleNamespace(lookup=lambda *args, **kwargs: "app")
        self.Sandbox = SimpleNamespace(create=self.create)

    def enable_output(self):
        return nullcontext()

    def create(self, *command, **kwargs):
        sandbox = FakeSandbox(len(self.sandboxes), kwargs)
        self.sandboxes.append(sandbox)
        return sandbox


@unittest.skipUnless(HAVE_VLLM_BENCH, "needs vllm_bench")
class ProviderTests(unittest.TestCase):
    def start(self, config_name, scenario):
        from vllm_bench.config import load_config
        from vllm_bench.contracts import Trial
        from vllm_bench.providers import modal as base

        config = load_config(ROOT / ".vllm_bench/configs" / f"{config_name}.yaml")
        temp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: __import__("shutil").rmtree(temp, True))
        (temp / ".vllm_bench").mkdir()
        run = temp / "results" / "run001"
        run.mkdir(parents=True)
        (run / "project.zip").write_bytes(b"")
        directory = run / "data" / "medec" / scenario / "run_1"
        directory.mkdir(parents=True)
        fake = FakeModal()
        self.enterContext(mock.patch.object(base, "modal_sdk", lambda: fake))
        provider = mixed.provider_class()(config, temp)
        trial = Trial(benchmark="medec", scenario=scenario, repeat=1)
        client, reachable = provider.start(trial, directory)
        return provider, fake, json.loads(Path(client).read_text()), reachable

    def launch(self, sandbox):
        return json.loads(sandbox.files["/run/vllm-bench/trial/.provider/launch.json"])

    def context(self, sandbox, name):
        return json.loads(
            sandbox.files[f"/run/vllm-bench/trial/.provider/{name}.json"]
        )

    def test_puts_the_worker_in_its_own_sandbox_of_its_gpu_type(self):
        provider, fake, client, reachable = self.start(
            "modal_mixed_l40s_a100", "round_robin"
        )
        main, satellite = fake.sandboxes
        self.assertEqual(main.kwargs["gpu"], "L40S:1")
        self.assertEqual(main.kwargs["encrypted_ports"], [8000])
        self.assertEqual(satellite.kwargs["gpu"], "A100-40GB")
        self.assertEqual(satellite.kwargs["encrypted_ports"], [8001])
        self.assertEqual(satellite.kwargs["memory"], 32768)
        # The worker gets the model cache only, not the main sandbox's volumes.
        self.assertEqual(list(satellite.kwargs["volumes"]), ["/mnt/vllm-bench-cache"])
        self.assertIn("/tmp/vllm-bench-project.zip", satellite.files)

        self.assertEqual([item["name"] for item in self.launch(main)], ["leader-1"])
        [worker_launch] = self.launch(satellite)
        self.assertEqual(worker_launch["name"], "worker-1")
        self.assertEqual(
            worker_launch["environment"][mixed.SATELLITE_ENV], "A100-40GB"
        )
        self.assertNotIn(
            mixed.SATELLITE_ENV, self.launch(main)[0]["environment"]
        )

        # The leader reaches the worker by tunnel; the worker binds locally.
        leader_view = {
            s["name"]: s["url"] for s in self.context(main, "leader-1")["services"]
        }
        self.assertEqual(leader_view["leader-1"], "http://127.0.0.1:8000")
        self.assertEqual(leader_view["worker-1"], "https://sb-1-8001.modal.host")
        worker_context = self.context(satellite, "worker-1")
        self.assertEqual(worker_context["service"]["url"], "http://127.0.0.1:8001")

        self.assertEqual(
            {item["name"]: item["url"] for item in reachable},
            {"leader-1": "https://sb-0-8000.modal.host",
             "worker-1": "https://sb-1-8001.modal.host"},
        )
        self.assertEqual(client["modal_sandbox_id"], "sb-0")

        state = json.loads(provider.state_path.read_text())
        self.assertEqual(state["sandbox_id"], "sb-0")
        satellite_state = json.loads(Path(state["satellites"]["worker-1"]).read_text())
        self.assertEqual(satellite_state["sandbox_id"], "sb-1")

    def test_stop_stops_satellites_then_the_main_sandbox(self):
        from vllm_bench.providers import modal as base

        provider, *_ = self.start("modal_mixed_l40s_a100", "cost_aware")
        stopped = []
        with mock.patch.object(
            base, "stop_saved", lambda path: stopped.append(Path(path).name)
        ):
            provider.stop()
        self.assertEqual(stopped, ["state.worker-1.json", "state.json"])

    def test_baseline_and_the_local_control_use_one_sandbox(self):
        for config, scenario, gpu in (
            ("modal_mixed_l40s_a100", "baseline", "L40S:1"),
            ("modal_mixed_l40s_local", "round_robin", "L40S:2"),
        ):
            with self.subTest(config=config, scenario=scenario):
                _, fake, _, reachable = self.start(config, scenario)
                [sandbox] = fake.sandboxes
                self.assertEqual(sandbox.kwargs["gpu"], gpu)
                self.assertTrue(
                    all("sb-0" in item["url"] for item in reachable)
                )


if __name__ == "__main__":
    unittest.main()
