#!/usr/bin/env bash
# SO-101 Bimanual Language Lab - launcher.
#
# Runs the web app (and every training process it starts) inside ONE systemd user unit,
# so the kernel enforces the compute budget for the whole project:
#   RAM  : MemoryMax=16G (no swap)        CPU : CPUQuota=400% + CPUAffinity=0-3 (4 cores)
#   GPU  : 8 GB budget, enforced in PyTorch (allocator cap) and monitored with NVML
#
#   ./so101.sh start            start the web app        -> http://127.0.0.1:8101
#   ./so101.sh train [preset]   start a training run (improve | smoke | quick | standard | full)
#   ./so101.sh pause            save everything (model, optimiser, training data) and pause the run
#   ./so101.sh continue [run]   continue the paused run (default: the latest one)
#   ./so101.sh finish           stop training now: final evaluation of the best weights + export
#   ./so101.sh status           unit status, limits and current run
#   ./so101.sh logs             follow the app log
#   ./so101.sh open             open the web UI in the browser
#   ./so101.sh stop             stop everything (training checkpoints first)
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
UNIT=so101-lab
PORT="${SO101_PORT:-8101}"
PY="$DIR/.venv/bin/python"
URL="http://127.0.0.1:$PORT"

wait_up() {
  for _ in $(seq 1 60); do
    if curl -fsS "$URL/api/overview" >/dev/null 2>&1; then return 0; fi
    sleep 0.5
  done
  return 1
}

case "${1:-help}" in
  start)
    if systemctl --user is-active --quiet "$UNIT"; then
      echo "already running: $URL"; exit 0
    fi
    systemctl --user reset-failed "$UNIT" >/dev/null 2>&1 || true
    systemd-run --user --unit="$UNIT" --collect \
      --description="SO-101 Bimanual Language Lab" \
      --working-directory="$DIR" \
      -p MemoryMax=16G -p MemoryHigh=15G -p MemorySwapMax=0 \
      -p CPUQuota=400% -p CPUAffinity=0-3 \
      -p Restart=on-failure -p RestartSec=3 -p TimeoutStopSec=180 \
      --setenv=MUJOCO_GL=egl \
      --setenv=SO101_GPU_BUDGET_GB=8 --setenv=SO101_RAM_BUDGET_GB=16 --setenv=SO101_CPUS=0,1,2,3 \
      --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 --setenv=PYTHONUNBUFFERED=1 \
      --setenv=DISPLAY="${DISPLAY:-:1}" --setenv=XAUTHORITY="${XAUTHORITY:-/run/user/$(id -u)/gdm/Xauthority}" \
      "$PY" -m so101_lab.server --port "$PORT" >/dev/null
    if wait_up; then echo "SO-101 lab is up: $URL"; else echo "server did not come up; see: $0 logs"; exit 1; fi
    ;;
  train)
    curl -fsS -X POST "$URL/api/train/start" -H 'Content-Type: application/json' \
      -d "{\"preset\": \"${2:-improve}\"}"; echo
    ;;
  pause)
    curl -fsS -X POST "$URL/api/train/pause"; echo
    ;;
  finish)
    curl -fsS -X POST "$URL/api/train/finish"; echo
    ;;
  continue|resume)
    RUN="${2:-$(curl -fsS "$URL/api/overview" | "$PY" -c 'import json,sys; print((json.load(sys.stdin).get("run") or {}).get("run_id",""))')}"
    curl -fsS -X POST "$URL/api/train/resume" -H 'Content-Type: application/json' -d "{\"run_id\": \"$RUN\"}"; echo
    ;;
  stop)
    curl -fsS -X POST "$URL/api/train/stop" >/dev/null 2>&1 && sleep 5 || true
    systemctl --user stop "$UNIT" && echo "stopped"
    ;;
  status)
    systemctl --user status "$UNIT" --no-pager | head -12 || true
    echo "--- enforced limits"
    systemctl --user show "$UNIT" -p MemoryMax -p MemorySwapMax -p CPUQuotaPerSecUSec -p CPUAffinity 2>/dev/null || true
    curl -fsS "$URL/api/overview" 2>/dev/null | "$PY" -c 'import json,sys; d=json.load(sys.stdin); r=d.get("run") or {}; print("--- run", r.get("run_id"), r.get("state"), r.get("stage"), "progress", round(100*(r.get("progress") or 0),1), "%")' || true
    ;;
  logs)
    journalctl --user -u "$UNIT" -f -n 50
    ;;
  open)
    xdg-open "$URL" >/dev/null 2>&1 &
    ;;
  *)
    sed -n '2,17p' "$0"
    ;;
esac
