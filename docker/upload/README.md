# Kalypso HTTP upload server

The image uses `nvidia/cuda:12.9.1-runtime-ubuntu24.04`, Python 3.12,
Torch cu129, and the vLLM 0.13.0rc4 wheel. Only dependency manifests and
the HTTP server are copied into the image. Project source arrives with
each upload. Dependency changes require rebuilding the image.

From the repository root:

```bash
docker build --platform linux/amd64 \
  -f docker/Dockerfile.waiting_http_server -t kalypso-upload:cu129 .

export KALYPSO_UPLOAD_TOKEN="$(openssl rand -hex 32)"
docker run --rm --gpus all --ipc=host \
  -p 127.0.0.1:8080:8080 \
  -v kalypso-workspace:/workspace \
  -e KALYPSO_UPLOAD_TOKEN \
  kalypso-upload:cu129
```

In another terminal, set the same `KALYPSO_UPLOAD_TOKEN` and run:

```bash
python3 tools/upload_project.py http://localhost:8080
```

On RunPod, expose HTTP port 8080, configure `KALYPSO_UPLOAD_TOKEN` in the
container, and pass the proxy's HTTPS URL to the client. This endpoint
executes uploaded code: use a token and HTTPS when exposing it over a network.

The client uses only the Python standard library. It creates a `.tar.gz`
containing local files, including uncommitted changes, and sends `POST /run`.
The archive must contain `container_startup.sh` at its root.
Repository ignore rules apply; benchmark archives and sample data are explicitly included.
Symbolic links, `.git`, virtual environments, caches, `results`, builds,
`.env`/`.env.*` files, and local compiled extensions are excluded.
Other files, including local datasets, are included; review the project
directory before uploading it.

Each execution gets a new `/workspace/runs/run-*` directory. The server runs
`bash container_startup.sh` there and streams stdout/stderr as NDJSON.
The client displays the logs and returns the script's exit code.
The default startup script installs the uploaded fork using the wheel
already present in the image, validates GPU access, and executes
`tools/run_and_report_benchmarks.py`. Edit `container_startup.sh` to change
the command or its arguments. No separate RunPod setup script is needed.

The server accepts one execution at a time (`409` while busy), because
all executions share the Python environment. Closing the client stops the
remote process once the server detects the disconnection while streaming logs.
Projects, `container_startup.log`, and results remain on the workspace
volume. Retrieve them using `docker cp` or the RunPod volume. Delete old
execution directories when they are no longer needed.

`GET /health` returns the server status. Default limits are 2 GiB per upload
and 8 GiB of extracted files, configurable with `KALYPSO_MAX_UPLOAD_BYTES`
and `KALYPSO_MAX_EXTRACTED_BYTES`. Upload reads have a 120-second inactivity
timeout; execution has no time limit. Without `KALYPSO_UPLOAD_TOKEN`, the
endpoint accepts unauthenticated requests.

## Modal

Run `./build_modal_docker.sh` to build this image locally, execute the printed
`docker push` command to publish it, then run
`./run_modal.sh --sample --model-fast --runs 1`. The launcher uses the same
Python packer and HTTP client. Modal mounts `project.tar.gz` and the client,
starts the image's HTTP server, and submits the archive locally on port 8080.
This keeps detached runs independent of a public endpoint or your laptop's
connection. Benchmark flags are passed through `KALYPSO_STARTUP_ARGS` (a JSON
array). `KALYPSO_RESULTS_DIR` selects the persistent benchmark output directory;
`KALYPSO_SMOKE_TEST=1` validates GPU imports and operations without benchmarks.

To submit a prebuilt archive manually:

```bash
python3 tools/upload_project.py http://localhost:8080 --archive project.tar.gz
```
