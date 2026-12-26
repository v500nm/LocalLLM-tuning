#!/usr/bin/env bash
# Keep long unattended runs alive on AC power (run once with sudo):
#   closing the lid on AC no longer suspends (battery behaviour is unchanged).
# Undo: sudo rm /etc/systemd/logind.conf.d/90-stay-awake-on-ac.conf && sudo systemctl kill -s HUP systemd-logind
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }
mkdir -p /etc/systemd/logind.conf.d
cat > /etc/systemd/logind.conf.d/90-stay-awake-on-ac.conf <<'CONF'
[Login]
HandleLidSwitchExternalPower=ignore
HandleLidSwitchDocked=ignore
CONF
systemctl kill -s HUP systemd-logind
sleep 1
busctl get-property org.freedesktop.login1 /org/freedesktop/login1 org.freedesktop.login1.Manager HandleLidSwitchExternalPower
