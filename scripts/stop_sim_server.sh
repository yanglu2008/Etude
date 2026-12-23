#!/usr/bin/env bash
set -euo pipefail

# Gracefully stop ALL running `sim_server.py` workers (from `outputs/sim_workers.json`
# and legacy `outputs/sim_server.pid`) WITHOUT EVER touching `vla_server.py`.

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON_BIN="${PYTHON_BIN:-/home/ylu/miniconda3/envs/etude/bin/python}"
WORKERS_JSON="${ETUDE_ROOT}/outputs/sim_workers.json"
LEGACY_PID_FILE="${ETUDE_ROOT}/outputs/sim_server.pid"

PIDS_TO_STOP=()

if [ -f "${WORKERS_JSON}" ]; then
  while read -r P; do
    if [ -n "${P}" ]; then
      PIDS_TO_STOP+=("${P}")
    fi
  done < <("${PYTHON_BIN}" -c '
import json, sys
try:
    data = json.load(open(sys.argv[1]))
    for w in data.get("workers", []):
        if w.get("pid"):
            print(w["pid"])
except Exception:
    pass
' "${WORKERS_JSON}")
fi

if [ -f "${LEGACY_PID_FILE}" ]; then
  LP="$(cat "${LEGACY_PID_FILE}" || true)"
  if [ -n "${LP}" ]; then
    PIDS_TO_STOP+=("${LP}")
  fi
fi

# Also find any stray sim_server.py owned by current user (strictly matching sim_server.py only)
while read -r P; do
  if [ -n "${P}" ]; then
    PIDS_TO_STOP+=("${P}")
  fi
done < <(pgrep -u "$(id -u)" -f "src/etude/serving/sim_server.py" || true)

# Revalidate the command and GPU before signaling a recorded or discovered PID.
UNIQ_PIDS=()
while read -r PID; do
  [[ $PID =~ ^[0-9]+$ && -r /proc/$PID/cmdline && -r /proc/$PID/environ ]] || continue
  if tr '\0' '\n' <"/proc/$PID/cmdline" 2>/dev/null | grep -Fx "${ETUDE_ROOT}/src/etude/serving/sim_server.py" >/dev/null &&
     tr '\0' '\n' <"/proc/$PID/environ" 2>/dev/null | grep -Ex 'CUDA_VISIBLE_DEVICES=[01]' >/dev/null; then
    UNIQ_PIDS+=("$PID")
  fi
done < <(printf "%s\n" "${PIDS_TO_STOP[@]:-}" | awk 'NF' | sort -u)

if [ "${#UNIQ_PIDS[@]}" -eq 0 ]; then
  echo "[stop_sim_server] No running sim_server workers found."
  rm -f "${LEGACY_PID_FILE}" "${WORKERS_JSON}"
  exit 0
fi

for PID in "${UNIQ_PIDS[@]}"; do
  if kill -0 "${PID}" 2>/dev/null; then
    echo "[stop_sim_server] Stopping sim_server worker PID=${PID}..."
    kill "${PID}" 2>/dev/null || true
  fi
done

for i in $(seq 1 20); do
  ALIVE=0
  for PID in "${UNIQ_PIDS[@]}"; do
    if kill -0 "${PID}" 2>/dev/null; then
      ALIVE=1
      break
    fi
  done
  if [ "${ALIVE}" -eq 0 ]; then
    break
  fi
  sleep 0.5
done

for PID in "${UNIQ_PIDS[@]}"; do
  if kill -0 "${PID}" 2>/dev/null; then
    echo "[stop_sim_server] Force killing PID=${PID}..."
    kill -9 "${PID}" 2>/dev/null || true
  fi
done

rm -f "${LEGACY_PID_FILE}" "${WORKERS_JSON}"
echo "[stop_sim_server] Stopped ${#UNIQ_PIDS[@]} sim_server worker(s). (vla_server untouched)"
