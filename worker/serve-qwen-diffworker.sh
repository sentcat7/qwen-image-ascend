#!/bin/bash
# Launch a worker; optionally set QWEN_GPU_TE to a distinct NPU for the encoder.
#
#   QWEN_GPU=0 QWEN_PORT_BASE=18700 QWEN_MODEL=/path/to/Qwen-Image-2.1 \
#     ./worker/serve-qwen-diffworker.sh
#
# Port = QWEN_PORT_BASE + QWEN_GPU*10, so the 8 cards land on 18700/18710/.../18770.
set -u
source "${ASCEND_ENV:-/usr/local/Ascend/cann-9.1.0/set_env.sh}"

HERE=$(cd "$(dirname "$0")" && pwd)
export QWEN_GPU=${QWEN_GPU:-0}
if [[ -n "${QWEN_GPU_TE:-}" && "$QWEN_GPU_TE" == "$QWEN_GPU" ]]; then
  echo "QWEN_GPU_TE must differ from QWEN_GPU" >&2; exit 2
fi
export QWEN_BIND=${QWEN_BIND:-127.0.0.1}
export QWEN_CPU_THREADS=${QWEN_CPU_THREADS:-48}
export QWEN_PORT_BASE=${QWEN_PORT_BASE:-18700}
export QWEN_PORT=$((QWEN_PORT_BASE + QWEN_GPU * 10))
export QWEN_MODEL=${QWEN_MODEL:-Qwen-Image-2.1}
export QWEN_BUCKETS=${QWEN_BUCKETS:-32,64,96,128}

# Persistent op-compiler cache: a restart must not repay the graph compilation
# for every text bucket. Keep it writable, or every first request after a
# restart pays minutes again.
export ACL_OP_COMPILER_CACHE_MODE=${ACL_OP_COMPILER_CACHE_MODE:-enable}

echo "qwen worker npu=$QWEN_GPU port=$QWEN_PORT model=$QWEN_MODEL buckets=$QWEN_BUCKETS"
exec "${QWEN_PYTHON:-python3}" "$HERE/qwen_diffusers_worker.py"
