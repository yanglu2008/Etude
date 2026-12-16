#!/usr/bin/env bash
set -euo pipefail

# Resident VLAct + ProgressHead HTTP Server Launcher (supports --gpus/--gpu & --max-workers).
# Default: single worker pinned to GPU 1 on 127.0.0.1:18101; idempotent if already running.

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON_BIN="${PYTHON_BIN:-/home/ylu/miniconda3/envs/etude/bin/python}"
GPUS="${GPUS:-${GPU_ID:-1}}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-18101}"
MAX_WORKERS="${MAX_WORKERS:-1}"
VLA_VRAM_MIB="${VLA_VRAM_MIB:-11000}"
RESERVE_MIB="${RESERVE_MIB:-3072}"
PID_FILE="${ETUDE_ROOT}/outputs/vla_server.pid"
LOG_FILE="${ETUDE_ROOT}/outputs/vla_server.log"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus|--gpu)
      GPUS="$2"; shift 2 ;;
    --max-workers)
      MAX_WORKERS="$2"; shift 2 ;;
    --port)
      PORT="$2"; shift 2 ;;
    --host)
      HOST="$2"; shift 2 ;;
    *)
      echo "[start_vla_server] Unknown argument: $1" >&2
      exit 1 ;;
  esac
done

mkdir -p "${ETUDE_ROOT}/outputs"

if [ -f "${PID_FILE}" ]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "[start_vla_server] Already running (PID=${OLD_PID}). Checking /health..."
    curl -s "http://${HOST}:${PORT}/health" && echo ""
    exit 0
  else
    rm -f "${PID_FILE}"
  fi
fi

# Pick first GPU in --gpus list with sufficient live free VRAM (>= VLA_VRAM_MIB + RESERVE_MIB)
SELECTED_GPU="$("${PYTHON_BIN}" - "${GPUS}" "${VLA_VRAM_MIB}" "${RESERVE_MIB}" <<'PY'
import subprocess, sys
gpus = [int(x.strip()) for x in sys.argv[1].split(",") if x.strip() != ""]
need = int(sys.argv[2]) + int(sys.argv[3])
out = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=index,memory.free", "--format=csv,noheader,nounits"],
    text=True,
)
free_map = {}
for line in out.strip().splitlines():
    p = [x.strip() for x in line.split(",")]
    if len(p) >= 2:
        free_map[int(p[0])] = int(p[1])
best = None
for g in gpus:
    if free_map.get(g, 0) >= need:
        best = g
        break
print("" if best is None else best)
PY
)"

if [ -z "${SELECTED_GPU}" ]; then
  echo "[start_vla_server] ERROR: No GPU in [${GPUS}] has >= $((VLA_VRAM_MIB + RESERVE_MIB)) MiB free." >&2
  exit 1
fi

echo "[start_vla_server] Launching VLAct + ProgressHead server on GPU ${SELECTED_GPU} (${HOST}:${PORT}, max_workers=${MAX_WORKERS})..."
nohup env CUDA_VISIBLE_DEVICES="${SELECTED_GPU}" PYTHONPATH="${ETUDE_ROOT}/src" "${PYTHON_BIN}" \
  "${ETUDE_ROOT}/src/etude/serving/vla_server.py" \
  --etude-root "${ETUDE_ROOT}" \
  --host "${HOST}" \
  --port "${PORT}" \
  --device cuda:0 \
  > "${LOG_FILE}" 2>&1 < /dev/null &

NEW_PID=$!
echo "${NEW_PID}" > "${PID_FILE}"
echo "[start_vla_server] Started PID=${NEW_PID}, log=${LOG_FILE}. Waiting for /health..."

for i in $(seq 1 120); do
  if ! kill -0 "${NEW_PID}" 2>/dev/null; then
    echo "[start_vla_server] ERROR: Server process exited prematurely! Last 30 log lines:"
    tail -n 30 "${LOG_FILE}"
    rm -f "${PID_FILE}"
    exit 1
  fi
  if curl -sf "http://${HOST}:${PORT}/health" > /dev/null 2>&1; then
    echo "[start_vla_server] Server READY after ${i}s:"
    curl -s "http://${HOST}:${PORT}/health"
    echo ""
    exit 0
  fi
  sleep 1
done

echo "[start_vla_server] ERROR: Timed out waiting for /health after 120s."
tail -n 30 "${LOG_FILE}"
exit 1
