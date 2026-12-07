#!/bin/bash
# Start N workers without systemd (foreground logs, one background process each).
#
#   ./deploy/start-all.sh        # 8 workers on 18700..18770
#   NPUS=2 ./deploy/start-all.sh
set -eu
NPUS=${NPUS:-8}
PORT_BASE=${PORT_BASE:-18700}
HERE=$(cd "$(dirname "$0")" && pwd)
ROOT=$(dirname "$HERE")
LOG_DIR=${LOG_DIR:-$ROOT/logs}
mkdir -p "$LOG_DIR"

for i in $(seq 0 $((NPUS - 1))); do
  QWEN_GPU=$i QWEN_PORT_BASE=$PORT_BASE \
    setsid nohup "$ROOT/worker/serve-qwen-diffworker.sh" \
    >"$LOG_DIR/worker-$i.log" 2>&1 </dev/null &
  echo "worker $i -> port $((PORT_BASE + i * 10)) (log $LOG_DIR/worker-$i.log)"
done
echo "wait for /health to report ready (first start compiles every text bucket)"
