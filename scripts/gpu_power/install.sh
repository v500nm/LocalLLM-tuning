#!/usr/bin/env bash
# Keep the laptop GPU at full speed during long night runs (run once with sudo).
#
# What happened on 2026-12-24: at 23:35 the GPU dropped to P5 with "SW Power Cap: Active",
# memory clock 780 MHz instead of 7001 MHz, and stayed there for 8 hours, so llama-server fell
# from ~23 to ~3.6 tokens/s.
#
# This script:
#   1. turns on persistence mode, so the driver stays loaded and keeps its settings;
#   2. stops and disables nvidia-powerd (Dynamic Boost, which moves power between CPU and GPU
#      and can leave the GPU capped); the GPU then runs at its fixed default power limit;
#   3. installs a watchdog service that checks every 20 s and, if the GPU is busy but stuck in a
#      low P-state under a software power cap for a minute, resets the clocks and logs it to
#      /var/log/gpu-nocap.log.
# Undo everything with scripts/gpu_power/uninstall.sh.
set -euo pipefail
[[ $EUID -eq 0 ]] || { echo "run with sudo" >&2; exit 1; }

nvidia-smi -pm 1
systemctl disable --now nvidia-powerd.service 2>/dev/null || true

install -m 0755 /dev/stdin /usr/local/bin/gpu-nocap-watchdog <<'SH'
#!/usr/bin/env bash
# Reset GPU clocks when the GPU is busy but stuck in a low P-state under a software power cap.
LOG=/var/log/gpu-nocap.log
strikes=0
while true; do
  IFS=', ' read -r pstate util cap < <(nvidia-smi --query-gpu=pstate,utilization.gpu,clocks_event_reasons.sw_power_cap \
      --format=csv,noheader,nounits 2>/dev/null | sed 's/ %//')
  if [[ "$util" =~ ^[0-9]+$ ]] && (( util >= 30 )) && [[ "$pstate" =~ ^P([5-9]|1[0-2])$ ]] && [[ "$cap" == Active* ]]; then
    strikes=$((strikes + 1))
  else
    strikes=0
  fi
  if (( strikes >= 3 )); then
    echo "$(date '+%F %T') stuck: pstate=$pstate util=$util% sw_power_cap=$cap -> resetting clocks" >> "$LOG"
    nvidia-smi -rgc >> "$LOG" 2>&1 || true
    nvidia-smi -rmc >> "$LOG" 2>&1 || true
    nvidia-smi -pm 1 >> "$LOG" 2>&1 || true
    if systemctl is-enabled --quiet nvidia-powerd.service 2>/dev/null; then
      systemctl restart nvidia-powerd.service >> "$LOG" 2>&1 || true
    fi
    sleep 30
    echo "$(date '+%F %T') after reset: $(nvidia-smi --query-gpu=pstate,clocks.mem,power.draw --format=csv,noheader)" >> "$LOG"
    strikes=0
  fi
  sleep 20
done
SH

cat > /etc/systemd/system/gpu-nocap-watchdog.service <<'UNIT'
[Unit]
Description=Keep the NVIDIA GPU out of a stuck software power cap during long runs
After=multi-user.target

[Service]
ExecStart=/usr/local/bin/gpu-nocap-watchdog
Restart=always

[Install]
WantedBy=multi-user.target
UNIT

systemctl daemon-reload
systemctl enable --now gpu-nocap-watchdog.service
echo "done:"
nvidia-smi --query-gpu=pstate,persistence_mode,clocks.mem,power.draw,power.limit,clocks_event_reasons.sw_power_cap --format=csv
systemctl is-active gpu-nocap-watchdog.service
