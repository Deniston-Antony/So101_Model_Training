#!/bin/bash
# Starts a new "improve" run once runs/20261201-224458_improve has finished (state "done").
# Gives up (starts nothing) if that run fails. Log: runs/next_run_watcher.log
ST=runs/20261201-224458_improve/status.json
cd "$(dirname "$0")/.."
while true; do
  s=$(python3 -c "import json;print(json.load(open('$ST'))['state'])" 2>/dev/null)
  if [ "$s" = "done" ]; then
    sleep 30
    echo "$(date) previous run done, starting new improve run" >> runs/next_run_watcher.log
    curl -s -X POST http://127.0.0.1:8101/api/train/start -H 'Content-Type: application/json' \
         -d '{"preset":"improve"}' >> runs/next_run_watcher.log; echo >> runs/next_run_watcher.log
    exit 0
  fi
  if [ "$s" = "failed" ]; then
    echo "$(date) previous run failed - not starting a new one" >> runs/next_run_watcher.log; exit 1
  fi
  sleep 60
done
