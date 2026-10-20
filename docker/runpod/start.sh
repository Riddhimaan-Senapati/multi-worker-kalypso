#!/usr/bin/env bash
set -euo pipefail

# RunPod supplies PUBLIC_KEY; SSH_PUBLIC_KEY is also accepted for local runs.
public_key="${SSH_PUBLIC_KEY:-${PUBLIC_KEY:-}}"
if [[ -n "$public_key" ]]; then
    mkdir -p /root/.ssh
    chmod 700 /root/.ssh
    touch /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
    if ! grep -qxF -- "$public_key" /root/.ssh/authorized_keys; then
        printf '%s\n' "$public_key" >> /root/.ssh/authorized_keys
    fi
fi

# Host keys belong to each container, never the shared image.
mkdir -p /run/sshd
ssh-keygen -A
/usr/sbin/sshd -t -f /etc/ssh/kalypso_sshd_config
/usr/sbin/sshd -f /etc/ssh/kalypso_sshd_config

cd /workspace/multi-worker-kalypso
mkdir -p results
if [[ $# -eq 0 || "$1" == -* ]]; then
    set -- python tools/run_and_report_benchmarks.py "$@"
fi
exec "$@"
