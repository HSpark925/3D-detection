#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
CARLA_DIR="${CARLA_DIR:-$ROOT_DIR/CARLA_0.9.12}"
CARLA_EGG="${CARLA_EGG:-$CARLA_DIR/PythonAPI/carla/dist/carla-0.9.12-py3.7-linux-x86_64.egg}"
CARLA_PYTHON="${CARLA_PYTHON:-/users/PAS2119/integin1212/miniconda3/envs/carla0912/bin/python}"
CARLA_HOST="${CARLA_HOST:-localhost}"
CARLA_PORT="${CARLA_PORT:-2000}"
CARLA_WAIT_SECONDS="${CARLA_WAIT_SECONDS:-180}"
CARLA_LOG="${CARLA_LOG:-$CARLA_DIR/carla_mcity_server.log}"
CONDA_LIB="${CONDA_LIB:-/users/PAS2119/integin1212/miniconda3/envs/carla0912/lib}"

mkdir -p "${XDG_RUNTIME_DIR:-/tmp/runtime-$USER}"
chmod 700 "${XDG_RUNTIME_DIR:-/tmp/runtime-$USER}" || true
export XDG_RUNTIME_DIR="${XDG_RUNTIME_DIR:-/tmp/runtime-$USER}"

if [[ -d "$CONDA_LIB" ]]; then
  export LD_LIBRARY_PATH="$CONDA_LIB:${LD_LIBRARY_PATH:-}"
fi

if [[ ! -x "$CARLA_DIR/CarlaUE4.sh" ]]; then
  echo "CARLA launcher not found or not executable: $CARLA_DIR/CarlaUE4.sh" >&2
  exit 1
fi

echo "Starting CARLA from $CARLA_DIR"
echo "Logging to $CARLA_LOG"
(
  cd "$CARLA_DIR"
  ./CarlaUE4.sh \
    -carla-rpc-port="$CARLA_PORT" \
    -RenderOffScreen \
    -quality-level=Low \
    -nosound \
    "$@"
) >"$CARLA_LOG" 2>&1 &
carla_pid=$!

sleep 3
if ! kill -0 "$carla_pid" 2>/dev/null; then
  echo "CARLA exited before accepting connections. Last log lines:" >&2
  tail -80 "$CARLA_LOG" >&2 || true
  exit 1
fi

echo "CARLA pid: $carla_pid"
PYTHONPATH="$CARLA_EGG:${PYTHONPATH:-}" "$CARLA_PYTHON" "$ROOT_DIR/data_collection/check_carla_ready.py" \
  --host "$CARLA_HOST" \
  --port "$CARLA_PORT" \
  --timeout 10 \
  --wait-seconds "$CARLA_WAIT_SECONDS"
