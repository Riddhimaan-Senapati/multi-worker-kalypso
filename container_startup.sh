#!/usr/bin/env bash
# Entry point expected by docker/upload/server.py. FEVER actions live in
# modal_fever/ so the BioDEX startup script can keep this root path.
set -euo pipefail

exec bash modal_fever/container_startup.sh "$@"
