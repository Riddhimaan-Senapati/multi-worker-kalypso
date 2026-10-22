# Modal dependency image

From the repository root, run:

```bash
bash tools/modal/docker/build_modal_docker.sh
```

The script builds for `linux/amd64` and pushes
`viniciuscsreis/kalypso-runpod:latest`. It uses CUDA 12.9, Python 3.12,
Torch 2.9, the matching precompiled vLLM wheel, ICP dependencies, and the
local runner's YAML, metrics, and plotting dependencies.

The fork is installed with precompiled native extensions. The runtime can
overlay a run's archived Python sources without rebuilding dependencies.
`container_startup.sh` runs the local benchmark runner directly; set
`KALYPSO_RESULTS_DIR` to the output directory. The project snapshot must already
be extracted and its selected dataset unpacked. Modal orchestration is added
in the next branch.

Rebuild and publish when dependencies or native code change. Python and dataset
changes are carried by each run's `project.zip`.
