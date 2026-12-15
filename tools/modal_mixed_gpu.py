#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Run vllm_bench on Modal with engines on other GPU types than the leader.

vllm_bench starts every service of a trial in one Modal sandbox, and a Modal
container has a single GPU type, so all engines share one. This wrapper keeps
that sandbox for the leader and everything else, and moves each replica of a
service whose ``service_args.modal_gpu`` names a GPU into a sandbox of its
own ("satellite"):

    services:
      worker:
        replicas: 2
        service_args:
          modal_gpu: [A100-40GB, L40S]   # or one string for every replica
          modal_cpu: 4                   # optional, per satellite
          modal_memory: 32768            # optional, MiB, per satellite

A ``null`` entry keeps that replica in the main sandbox. The leader cannot be
a satellite; set ``modal.gpu`` for it. A satellite is reached at its Modal
tunnel (HTTPS through Modal's edge), not over localhost: the leader gets that
URL in ``--workers``, and the client health-checks and scrapes it there. Each
satellite gets the project snapshot and the model-cache volume, but not the
config's extra volumes.

Every vllm_bench command works through this wrapper, with the same flags:

    python tools/modal_mixed_gpu.py run_scenarios --config modal_mixed_l40s_a100 \\
        --benchmark medec --scenario round_robin

``down`` also stops the satellites. Plain ``vllm_bench down`` does not know
about them; they then run until ``modal.timeout``, so always stop through
this wrapper. Written against vllm_bench 0.1.4, whose ModalProvider internals
it reuses.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

DEFAULT_CPU = 4.0
DEFAULT_MEMORY = 32768  # MiB; a 7B fp16 engine maps ~15 GiB of weights.
# Set in a satellite's launch environment to the GPU its sandbox asked for.
SATELLITE_ENV = "KALYPSO_SATELLITE_GPU"


def satellite_gpu(service: str, service_args: dict, replica: int) -> str | None:
    """Return the GPU a replica's own sandbox asks for, or None to stay."""
    gpu = service_args.get("modal_gpu")
    if isinstance(gpu, list):
        if len(gpu) < replica:
            raise ValueError(
                f"{service}: modal_gpu needs an entry for replica {replica}, "
                f"got {gpu!r}"
            )
        gpu = gpu[replica - 1]
    if gpu is None:
        return None
    if not isinstance(gpu, str) or not gpu.strip():
        raise ValueError(f"{service}: invalid modal_gpu entry {gpu!r}")
    return gpu.strip()


def plan_sandboxes(
    instances: dict[str, dict], service_args: dict[str, dict]
) -> tuple[dict[str, dict], dict[str, dict]]:
    """Split service instances into the main sandbox's and the satellites'.

    Returns the main sandbox's instances and, per satellite instance, the
    resources its sandbox asks for.
    """
    main, satellites = {}, {}
    for name, instance in instances.items():
        group = instance["group"]
        args = service_args.get(group) or {}
        gpu = satellite_gpu(group, args, instance["replica"])
        if gpu is None:
            main[name] = instance
            continue
        if instance["role"] == "leader":
            raise ValueError(
                f"{group}: the leader runs in the main sandbox; set modal.gpu "
                "for it instead of modal_gpu"
            )
        satellites[name] = {
            "gpu": gpu,
            "cpu": float(args.get("modal_cpu", DEFAULT_CPU)),
            "memory": int(args.get("modal_memory", DEFAULT_MEMORY)),
        }
    return main, satellites


def sandbox_view(
    instances: dict[str, dict], local: set[str], tunnels: dict[str, str]
) -> list[dict]:
    """The service list one sandbox sees: its own on localhost, others by tunnel."""
    return [
        instance if name in local else {**instance, "url": tunnels[name]}
        for name, instance in instances.items()
    ]


def satellite_state_path(state_path: Path, name: str) -> Path:
    return state_path.with_name(f"{state_path.stem}.{name}.json")


def posix_container_paths() -> None:
    """Make vllm_bench's container paths POSIX when the client runs on Windows.

    vllm_bench 0.1.4 keeps them as pathlib.Path, so on Windows str() gives
    backslashes: the sandbox stop file, status.json reads, the cache mount and
    HF_HOME, and the contexts' trial_dir all point at paths Linux never sees.
    The functions read these module globals at call time, so replacing them
    fixes the inherited stop and status checks too.
    """
    from vllm_bench.providers import context, modal, paths

    def posix(path):
        return PurePosixPath(Path(path).as_posix())

    paths.CONTAINER_TRIAL = posix(paths.CONTAINER_TRIAL)
    paths.CONTAINER_PROJECT = posix(paths.CONTAINER_PROJECT)
    context.CONTAINER_TRIAL = paths.CONTAINER_TRIAL
    modal.CONTAINER_TRIAL = paths.CONTAINER_TRIAL
    modal.CONTAINER_PROJECT = paths.CONTAINER_PROJECT
    modal.CONTROL = paths.CONTAINER_TRIAL / ".provider"
    modal.CACHE = posix(modal.CACHE)
    if "vllm_bench.cli" in sys.modules:
        sys.modules["vllm_bench.cli"].CONTAINER_PROJECT = paths.CONTAINER_PROJECT


def provider_class():
    """Build the provider lazily, so the planning helpers import without Modal."""
    posix_container_paths()
    from vllm_bench.artifacts import write_json
    from vllm_bench.progress import log
    from vllm_bench.providers import modal as base
    from vllm_bench.providers.context import script_context, service_instances
    from vllm_bench.providers.paths import CONTAINER_PROJECT

    class MixedGPUModalProvider(base.ModalProvider):
        """ModalProvider that puts ``modal_gpu`` replicas in sandboxes of their own."""

        def start(self, trial, directory):
            if self.state_path.exists():
                raise RuntimeError(
                    "An environment is already active; run "
                    "tools/modal_mixed_gpu.py down"
                )
            modal = base.modal_sdk()
            settings = self.config.modal
            instances = service_instances(self.config, trial, shared_network=True)
            scenario = self.config.get_scenario(trial.benchmark, trial.scenario)
            main, satellites = plan_sandboxes(
                instances,
                {
                    group: self.config.services[group].service_args
                    for group in scenario.services
                },
            )
            project = (
                PurePosixPath(self.config.image_workdir)
                if self.config.skip_volume_mount
                else CONTAINER_PROJECT
            )
            context = script_context(self.config, trial, project, instances)
            image = (
                modal.Image.from_registry(self.config.base_image)
                .entrypoint([])
                .add_local_dir(
                    Path(base.__file__).parents[1],
                    "/opt/vllm-bench-lib/vllm_bench",
                    copy=True,
                    ignore=["**/__pycache__/**"],
                )
            )
            environment = {
                "PYTHONUNBUFFERED": "1",
                "PYTHONDONTWRITEBYTECODE": "1",
                "PYTHONPATH": "/opt/vllm-bench-lib:" + self.config.image_workdir,
                "HF_HOME": str(base.CACHE / "huggingface"),
                "VLLM_CACHE_ROOT": str(base.CACHE / "vllm"),
                "XDG_CACHE_HOME": str(base.CACHE),
                "NO_PROXY": "*",
            }
            cache = {
                str(base.CACHE): modal.Volume.from_name(
                    settings.cache_volume, create_if_missing=True
                )
            }
            volumes = dict(cache)
            for path, name in settings.volumes.items():
                root = str(base.CACHE)
                if (
                    path == root
                    or path.startswith(root + "/")
                    or root.startswith(path.rstrip("/") + "/")
                ):
                    raise ValueError(f"Volume mount {path} overlaps the model cache")
                volumes[path] = modal.Volume.from_name(name, create_if_missing=False)
            app = (
                self.app
                if self.app is not None
                else modal.App.lookup(settings.app, create_if_missing=True)
            )

            def create(gpu, cpu, memory, names, sandbox_volumes):
                with modal.enable_output():
                    return modal.Sandbox.create(
                        "python3",
                        "-m",
                        "vllm_bench.providers.modal_runtime",
                        app=app,
                        image=image,
                        env=environment,
                        gpu=gpu,
                        cpu=cpu,
                        memory=memory,
                        timeout=settings.timeout,
                        encrypted_ports=[
                            urlsplit(instances[name]["url"]).port for name in names
                        ],
                        volumes=sandbox_volumes,
                    )

            log(f"Starting Modal with image: {self.config.base_image}")
            log(
                f"Main sandbox: {settings.cpu:g} CPUs, {settings.memory} MiB RAM, "
                f"GPU: {settings.gpu or 'none'} ({', '.join(main)})"
            )
            sandbox = create(settings.gpu, settings.cpu, settings.memory, main, volumes)
            # Save state before anything else can fail, so stop() cleans up.
            self.state = {
                "provider": "modal",
                "image": self.config.base_image,
                "sandbox_id": sandbox.object_id,
                "directory": str(directory),
                "services": list(main),
                "satellites": {},
            }
            self._save_state(directory)
            sandboxes = {name: sandbox for name in main}
            for name, resources in satellites.items():
                log(
                    f"Satellite sandbox for {name}: {resources['cpu']:g} CPUs, "
                    f"{resources['memory']} MiB RAM, GPU: {resources['gpu']}"
                )
                satellite = create(
                    resources["gpu"],
                    resources["cpu"],
                    resources["memory"],
                    [name],
                    cache,
                )
                state_path = satellite_state_path(self.state_path, name)
                write_json(
                    state_path,
                    {
                        "provider": "modal",
                        "image": self.config.base_image,
                        "sandbox_id": satellite.object_id,
                        "directory": str(directory),
                        "services": [name],
                        "gpu": resources["gpu"],
                    },
                )
                self.state["satellites"][name] = str(state_path)
                self._save_state(directory)
                sandboxes[name] = satellite

            groups = {}
            for name, owner in sandboxes.items():
                groups.setdefault(owner.object_id, (owner, []))[1].append(name)
            if not self.config.skip_volume_mount:
                archive = next(
                    parent / "project.zip"
                    for parent in directory.parents
                    if (parent / "project.zip").is_file()
                )
                for owner, names in groups.values():
                    log(f"Uploading project snapshot for {', '.join(names)}...")
                    owner.filesystem.copy_from_local(
                        archive, "/tmp/vllm-bench-project.zip"
                    )
                    base.remote_command(
                        owner,
                        "python3",
                        "-c",
                        "import zipfile; zipfile.ZipFile("
                        "'/tmp/vllm-bench-project.zip').extractall('/workspace/project')",
                    )

            # Every sandbox's tunnels exist once it runs, before services listen.
            tunnels = {}
            for owner, names in groups.values():
                by_port = owner.tunnels(timeout=int(self.config.startup_timeout))
                for name in names:
                    tunnels[name] = by_port[urlsplit(instances[name]["url"]).port].url
            for owner, names in groups.values():
                view = sandbox_view(instances, set(names), tunnels)
                launch = []
                for name in names:
                    instance = instances[name]
                    service = self.config.services[instance["group"]]
                    output = base.CONTAINER_TRIAL / "services" / name
                    base.remote_command(owner, "mkdir", "-p", str(output))
                    service_context = {
                        **context,
                        "services": view,
                        "internal_services": view,
                        "service": instance,
                        "output_dir": str(output),
                    }
                    remote_context = base.CONTROL / f"{name}.json"
                    write_json(
                        directory / ".provider" / f"{name}.json", service_context
                    )
                    owner.filesystem.write_text(
                        json.dumps(service_context), str(remote_context)
                    )
                    launch.append(
                        {
                            "name": name,
                            "script": service.startup_script,
                            "project": str(project),
                            "environment": {
                                **environment,
                                **service.environment,
                                "VLLM_BENCH_CONTEXT": str(remote_context),
                                # start_engine.py refuses a modal_gpu replica
                                # without this, i.e. outside this wrapper.
                                **(
                                    {SATELLITE_ENV: satellites[name]["gpu"]}
                                    if name in satellites
                                    else {}
                                ),
                            },
                        }
                    )
                owner.filesystem.write_text(
                    json.dumps(launch), str(base.CONTROL / "launch.json")
                )

            reachable = [
                {**instance, "url": tunnels[name]}
                for name, instance in instances.items()
            ]
            client = directory / ".provider/client.json"
            write_json(
                client,
                {
                    **context,
                    # Server-side addresses (ICP, cascade) as the main sandbox
                    # sees them; satellites by tunnel.
                    "internal_services": sandbox_view(instances, set(main), tunnels),
                    "modal_sandbox_id": sandbox.object_id,
                    "services": reachable,
                    "project_dir": str(self.root),
                    "trial_dir": str(directory),
                    "output_dir": str(directory),
                },
            )
            write_json(directory / "endpoints.json", reachable)
            write_json(
                directory / ".provider/sandboxes.json",
                {
                    name: {
                        "sandbox_id": owner.object_id,
                        "gpu": satellites[name]["gpu"]
                        if name in satellites
                        else settings.gpu,
                        "url": tunnels[name],
                    }
                    for name, owner in sandboxes.items()
                },
            )
            log(
                f"Started {len(instances)} services on Modal in {len(groups)} "
                "sandbox(es)."
            )
            return client, reachable

        def _save_state(self, directory):
            write_json(self.state_path, self.state)
            write_json(directory / ".provider/provider.json", self.state)

        def check_running(self):
            super().check_running()
            for name, state_path in (self.state or {}).get("satellites", {}).items():
                state = json.loads(Path(state_path).read_text())
                satellite = base.modal_sdk().Sandbox.from_id(state["sandbox_id"])
                if satellite.poll() is not None:
                    raise RuntimeError(f"Modal satellite sandbox for {name} stopped")
                try:
                    status = json.loads(
                        satellite.filesystem.read_text(
                            str(base.CONTROL / "status.json")
                        )
                    )
                except (
                    FileNotFoundError,
                    base.modal_sdk().exception.SandboxFilesystemNotFoundError,
                ):
                    continue
                stopped = [n for n, code in status.items() if code is not None]
                if stopped:
                    raise RuntimeError(
                        f"Services stopped: {', '.join(stopped)}; see container logs"
                    )

        def stop(self):
            if self.state is None:
                return
            try:
                stop_satellites(self.state)
            finally:
                super().stop()

    return MixedGPUModalProvider


def stop_satellites(state: dict) -> None:
    """Stop every satellite in a saved state, collecting output; raise after all."""
    from vllm_bench.progress import log
    from vllm_bench.providers import modal as base

    errors = []
    for name, state_path in state.get("satellites", {}).items():
        path = Path(state_path)
        if not path.exists():
            continue
        try:
            base.stop_saved(path)
        except Exception as exc:  # keep stopping the others
            log(f"Stopping satellite {name} failed: {exc}")
            errors.append(f"{name}: {exc}")
            path.unlink(missing_ok=True)
    if errors:
        raise RuntimeError("Satellite cleanup failed: " + "; ".join(errors))


LAUNCH_COMMANDS = {"up", "run_scenarios", "run_only"}


def main() -> int:
    if sys.platform == "win32" and LAUNCH_COMMANDS & set(sys.argv[1:]):
        # vllm_bench's benchmark client (a separate process this wrapper does
        # not patch) joins server-side dataset paths with pathlib on the
        # client, so on Windows the leader is sent \run\vllm-bench\... paths.
        print(
            "Error: launch trials from WSL, Linux or macOS. On Windows, "
            "vllm_bench sends the servers dataset paths with backslashes. "
            "'down' and 'report' work here.",
            file=sys.stderr,
        )
        return 2
    from vllm_bench import cli
    from vllm_bench.providers import get_provider, stop_saved

    provider = provider_class()

    def mixed_get_provider(config, root):
        if config.provider == "modal":
            return provider(config, root)
        return get_provider(config, root)

    def mixed_stop_saved(state_path):
        state_path = Path(state_path)
        if not state_path.exists():
            return
        state = json.loads(state_path.read_text())
        try:
            stop_satellites(state)
        finally:
            stop_saved(state_path)

    cli.get_provider = mixed_get_provider
    cli.stop_saved = mixed_stop_saved
    return cli.main()


if __name__ == "__main__":
    sys.exit(main())
