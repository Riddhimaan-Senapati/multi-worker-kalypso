#!/usr/bin/env bash
set -euo pipefail

mkdir -p "$HF_HOME" "$VLLM_CACHE_ROOT" "$XDG_CACHE_HOME" /run/sshd

# SSH_PUBLIC_KEY is a per-Pod override; PUBLIC_KEY is used by RunPod's
# documented full-SSH startup recipe. Preserve keys already mounted on disk.
install -d -m 700 /root/.ssh
public_key="${SSH_PUBLIC_KEY:-${PUBLIC_KEY:-}}"
if [[ -n "$public_key" ]]; then
    touch /root/.ssh/authorized_keys
    while IFS= read -r key || [[ -n "$key" ]]; do
        key="${key%$'\r'}"
        [[ -z "$key" ]] && continue
        if ! grep -qxF -- "$key" /root/.ssh/authorized_keys; then
            printf '%s\n' "$key" >> /root/.ssh/authorized_keys
        fi
    done <<< "$public_key"
fi
if [[ -f /root/.ssh/authorized_keys ]]; then
    chmod 600 /root/.ssh/authorized_keys
fi

# Start even without an injected key: TCP SSH must listen, and a key can be
# supplied later through the web terminal or a mounted authorized_keys file.
ssh-keygen -A
if [[ -f /etc/ssh/kalypso_sshd_config ]]; then
    sshd_config=/etc/ssh/kalypso_sshd_config
else
    sshd_config=/etc/ssh/sshd_config
fi
/usr/sbin/sshd -t -f "$sshd_config"
/usr/sbin/sshd -f "$sshd_config" -E /var/log/sshd.log
echo 'SSH server listening on 0.0.0.0:22; logs: /var/log/sshd.log'
if [[ ! -s /root/.ssh/authorized_keys ]]; then
    echo 'SSH authentication needs PUBLIC_KEY, SSH_PUBLIC_KEY or /root/.ssh/authorized_keys.' >&2
fi

if [[ $# -eq 0 ]]; then
    set -- sleep infinity
fi
exec "$@"
