#!/usr/bin/env bash
# Undo scripts/gpu_power/install.sh (run with sudo).
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
systemctl disable --now gpu-nocap-watchdog.service 2>/dev/null || true
rm -f /etc/systemd/system/gpu-nocap-watchdog.service /usr/local/bin/gpu-nocap-watchdog
systemctl daemon-reload
nvidia-smi -pm 0
systemctl enable --now nvidia-powerd.service
echo "restored: nvidia-powerd enabled, persistence off, watchdog removed"
