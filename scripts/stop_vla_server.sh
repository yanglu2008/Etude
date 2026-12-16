#!/usr/bin/env bash
set -euo pipefail

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PID_FILE="${ETUDE_ROOT}/outputs/vla_server.pid"

if [ ! -f "${PID_FILE}" ]; then
  echo "[stop_vla_server] No PID file found at ${PID_FILE}."
  exit 0
fi

PID="$(cat "${PID_FILE}")"
if kill -0 "${PID}" 2>/dev/null; then
  echo "[stop_vla_server] Stopping VLA server (PID=${PID})..."
  kill "${PID}"
  for i in $(seq 1 20); do
    if ! kill -0 "${PID}" 2>/dev/null; then
      break
    fi
    sleep 0.5
  done
  if kill -0 "${PID}" 2>/dev/null; then
    echo "[stop_vla_server] Force killing PID=${PID}..."
    kill -9 "${PID}" || true
  fi
  echo "[stop_vla_server] Stopped."
else
  echo "[stop_vla_server] Process PID=${PID} is not running."
fi

rm -f "${PID_FILE}"
