#!/bin/bash
# Install the worker unit and start one instance per NPU.
#
#   sudo ./deploy/install.sh                 # installs to /opt/qwen-image
#   sudo INSTALL_DIR=/data/qwen ./deploy/install.sh
#
# After install, worker N listens on $PORT_BASE + N*10.
set -eu
INSTALL_DIR=${INSTALL_DIR:-/opt/qwen-image}
PORT_BASE=${PORT_BASE:-18700}
MODEL=${MODEL:-$INSTALL_DIR/Qwen-Image-2.1}
NPUS=${NPUS:-$(npu-smi info -l 2>/dev/null | grep -c '^NPU ID' || echo 8)}
HERE=$(cd "$(dirname "$0")" && pwd)
SRC=$(dirname "$HERE")

[ "$(id -u)" = 0 ] || { echo "run as root (systemd install)"; exit 1; }

mkdir -p "$INSTALL_DIR" /etc/qwen-worker
cp -r "$SRC/worker" "$INSTALL_DIR/"
cp "$SRC/requirements.txt" "$INSTALL_DIR/" 2>/dev/null || true

if [ ! -d "$MODEL" ]; then
  echo "WARN: model directory $MODEL does not exist."
  echo "      download Qwen-Image 2.1 there, or set MODEL=/path/to/weights"
fi

cat >/etc/qwen-worker/worker.env <<EOF
QWEN_PORT_BASE=$PORT_BASE
QWEN_MODEL=$MODEL
EOF

sed "s#/opt/qwen-image#$INSTALL_DIR#g" "$HERE/qwen-diffworker@.service" \
  >/etc/systemd/system/qwen-diffworker@.service
systemctl daemon-reload

for i in $(seq 0 $((NPUS - 1))); do
  systemctl enable --now "qwen-diffworker@$i"
done
echo "started $NPUS workers on ports $PORT_BASE,$((PORT_BASE+10)),..."
echo "check: curl -s http://127.0.0.1:$PORT_BASE/health"
