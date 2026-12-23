#!/usr/bin/env bash
set -euo pipefail

# GPU 0,1 Joint Memory-Aware Dynamic Parallel RoboTwin + cuRobo SimServer Pool Launcher.
# Preserves any running `vla_server.py` (never touches it!), gracefully stops old `sim_server`
# workers, queries live `nvidia-smi` free VRAM on each requested GPU, reserves >= 3.0 GiB per GPU,
# computes safe worker capacity per GPU, launches up to `--max-workers N` workers on sequential
# ports (`18102, 18103, ...`), verifies `/health` on every port, and writes `outputs/sim_workers.json`.

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON_BIN="${PYTHON_BIN:-/home/ylu/miniconda3/envs/etude/bin/python}"
HOST="${HOST:-127.0.0.1}"
BASE_PORT="${BASE_PORT:-18102}"
GPUS="${GPUS:-0,1}"
MAX_WORKERS="${MAX_WORKERS:-5}"
WORKER_VRAM_MIB="${WORKER_VRAM_MIB:-5160}"
RESERVE_MIB="${RESERVE_MIB:-3072}"
TASK_CONFIG="${TASK_CONFIG:-demo_clean}"
RUA_PKG="${RUA_PKG:-etude.rua_repair.causal_prevention}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --gpus)
      GPUS="$2"; shift 2 ;;
    --max-workers)
      MAX_WORKERS="$2"; shift 2 ;;
    --base-port|--port)
      BASE_PORT="$2"; shift 2 ;;
    --host)
      HOST="$2"; shift 2 ;;
    --worker-vram-mib)
      WORKER_VRAM_MIB="$2"; shift 2 ;;
    --reserve-mib)
      RESERVE_MIB="$2"; shift 2 ;;
    --task-config)
      TASK_CONFIG="$2"; shift 2 ;;
    --rua-pkg)
      RUA_PKG="$2"; shift 2 ;;
    *)
      echo "[start_sim_server] Unknown argument: $1" >&2
      exit 1 ;;
  esac
done

SIM_LOG_DIR="${ETUDE_SIM_LOG_DIR:-${ETUDE_ROOT}/outputs/sim_logs}"
if [[ ! $GPUS =~ ^([01])(,[01])?$ || $GPUS == 0,0 || $GPUS == 1,1 ]]; then
  printf 'Etude SimServer accepts only GPU 0 and/or GPU 1.\n' >&2
  exit 2
fi
mkdir -p "$SIM_LOG_DIR"
WORKERS_JSON="${ETUDE_ROOT}/outputs/sim_workers.json"

# 1. Gracefully stop ONLY old sim_server workers (NEVER touch vla_server.py!)
bash "${ETUDE_ROOT}/scripts/stop_sim_server.sh"
sleep 1

echo "[start_sim_server] Querying live nvidia-smi free VRAM for GPUs=[${GPUS}] (worker=${WORKER_VRAM_MIB} MiB, reserve>=${RESERVE_MIB} MiB, max_workers=${MAX_WORKERS})..."

# 2. Compute safe per-GPU capacity using live nvidia-smi free memory
PLAN_JSON="$("${PYTHON_BIN}" - "${GPUS}" "${MAX_WORKERS}" "${WORKER_VRAM_MIB}" "${RESERVE_MIB}" "${BASE_PORT}" <<'PY'
import json, subprocess, sys

gpus = [int(x.strip()) for x in sys.argv[1].split(",") if x.strip() != ""]
max_workers = int(sys.argv[2])
worker_vram = int(sys.argv[3])
reserve_mib = int(sys.argv[4])
base_port = int(sys.argv[5])

# Safety guardrail: enforce GPU 0,1 only on amax unless explicitly changed
out = subprocess.check_output(
    ["nvidia-smi", "-i", ",".join(map(str, gpus)), "--query-gpu=index,memory.total,memory.used,memory.free",
     "--format=csv,noheader,nounits"],
    text=True,
)
gpu_info = {}
for line in out.strip().splitlines():
    parts = [p.strip() for p in line.split(",")]
    if len(parts) >= 4:
        idx = int(parts[0])
        gpu_info[idx] = {
            "gpu_id": idx,
            "total_mib": int(parts[1]),
            "used_mib": int(parts[2]),
            "free_mib": int(parts[3]),
        }

assignments = []
per_gpu_summary = []
remaining_budget = max_workers
port = base_port

for gid in gpus:
    info = gpu_info.get(gid)
    if info is None:
        continue
    usable = max(0, info["free_mib"] - reserve_mib)
    safe_cap = usable // worker_vram
    alloc = min(safe_cap, remaining_budget)
    per_gpu_summary.append({
        "gpu_id": gid,
        "initial_free_mib": info["free_mib"],
        "initial_used_mib": info["used_mib"],
        "total_mib": info["total_mib"],
        "usable_mib": usable,
        "safe_capacity": safe_cap,
        "allocated_workers": alloc,
    })
    for _ in range(alloc):
        assignments.append({"gpu_id": gid, "port": port})
        port += 1
        remaining_budget -= 1

print(json.dumps({
    "max_workers": max_workers,
    "worker_vram_mib": worker_vram,
    "reserve_mib": reserve_mib,
    "actual_n": len(assignments),
    "per_gpu": per_gpu_summary,
    "assignments": assignments,
}))
PY
)"

echo "[start_sim_server] Allocation plan: ${PLAN_JSON}"

ACTUAL_N="$("${PYTHON_BIN}" -c 'import json,sys; print(json.loads(sys.argv[1])["actual_n"])' "${PLAN_JSON}")"
if [ "${ACTUAL_N}" -le 0 ]; then
  echo "[start_sim_server] ERROR: No GPU among [${GPUS}] has enough free VRAM (need >= $((WORKER_VRAM_MIB + RESERVE_MIB)) MiB)." >&2
  exit 1
fi

# 3. Launch all assigned workers concurrently across GPUs 0,1 and verify /health
PIDS=()
PORTS=()
GPU_IDS=()
LOGS=()

while IFS=$'\t' read -r GID PORT; do
  LOG_FILE="${SIM_LOG_DIR}/sim_server_gpu${GID}_port${PORT}.log"
  echo "[start_sim_server] Launching worker on GPU ${GID} (${HOST}:${PORT}, rua_pkg=${RUA_PKG}), log=${LOG_FILE}..."
  nohup env CUDA_VISIBLE_DEVICES="${GID}" PYTHONPATH="${ETUDE_ROOT}/src" "${PYTHON_BIN}" \
    "${ETUDE_ROOT}/src/etude/serving/sim_server.py" \
    --etude-root "${ETUDE_ROOT}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --task-config "${TASK_CONFIG}" \
    --rua-pkg "${RUA_PKG}" \
    > "${LOG_FILE}" 2>&1 < /dev/null &
  PID=$!
  PIDS+=("${PID}")
  PORTS+=("${PORT}")
  GPU_IDS+=("${GID}")
  LOGS+=("${LOG_FILE}")
done < <("${PYTHON_BIN}" -c '
import json, sys
for a in json.loads(sys.argv[1])["assignments"]:
    print(str(a["gpu_id"]) + "\t" + str(a["port"]))
' "${PLAN_JSON}")

# 4. Wait for ALL workers to become /health READY
READY_FLAGS=()
for idx in "${!PIDS[@]}"; do
  READY_FLAGS+=(0)
done

for sec in $(seq 1 240); do
  ALL_OK=1
  for idx in "${!PIDS[@]}"; do
    if [ "${READY_FLAGS[$idx]}" -eq 1 ]; then
      continue
    fi
    PID="${PIDS[$idx]}"
    PORT="${PORTS[$idx]}"
    if ! kill -0 "${PID}" 2>/dev/null; then
      echo "[start_sim_server] ERROR: Worker PID=${PID} (GPU ${GPU_IDS[$idx]}, port ${PORT}) exited prematurely!" >&2
      tail -n 30 "${LOGS[$idx]}" >&2
      exit 1
    fi
    if curl -sf "http://${HOST}:${PORT}/health" > /dev/null 2>&1; then
      READY_FLAGS[$idx]=1
      echo "[start_sim_server] Worker READY after ${sec}s: GPU=${GPU_IDS[$idx]} port=${PORT} PID=${PID}"
    else
      ALL_OK=0
    fi
  done
  if [ "${ALL_OK}" -eq 1 ]; then
    break
  fi
  sleep 1
done

for idx in "${!PIDS[@]}"; do
  if [ "${READY_FLAGS[$idx]}" -ne 1 ]; then
    echo "[start_sim_server] ERROR: Worker port=${PORTS[$idx]} timed out after 240s!" >&2
    tail -n 30 "${LOGS[$idx]}" >&2
    exit 1
  fi
done

# 5. Record active worker pool manifest `outputs/sim_workers.json` with live post-launch VRAM & /health
"${PYTHON_BIN}" - "${WORKERS_JSON}" "${HOST}" "${PLAN_JSON}" "${PIDS[*]}" "${PORTS[*]}" "${GPU_IDS[*]}" "${LOGS[*]}" <<'PY'
import json, subprocess, sys, time, urllib.request
from pathlib import Path

out_path = Path(sys.argv[1])
host = sys.argv[2]
plan = json.loads(sys.argv[3])
pids = [int(x) for x in sys.argv[4].split()]
ports = [int(x) for x in sys.argv[5].split()]
gpu_ids = [int(x) for x in sys.argv[6].split()]
logs = sys.argv[7].split()
visible = ",".join(map(str, sorted(set(gpu_ids))))

# Query post-launch per-PID OS VRAM from nvidia-smi
pid_vram = {}
try:
    nv = subprocess.check_output(
        ["nvidia-smi", "-i", visible, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in nv.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 2:
            pid_vram[int(parts[0])] = int(parts[1])
except Exception:
    pass

workers = []
for pid, port, gid, log in zip(pids, ports, gpu_ids, logs):
    url = f"http://{host}:{port}"
    with urllib.request.urlopen(url + "/health", timeout=10) as r:
        health = json.loads(r.read().decode("utf-8"))
    workers.append({
        "port": port,
        "gpu_id": gid,
        "pid": pid,
        "url": url,
        "log": log,
        "os_vram_mib": pid_vram.get(pid),
        "health": health,
    })

# Query post-launch GPU free memory
post_gpu = {}
try:
    nvg = subprocess.check_output(
        ["nvidia-smi", "-i", visible, "--query-gpu=index,memory.total,memory.used,memory.free",
         "--format=csv,noheader,nounits"],
        text=True,
    )
    for line in nvg.strip().splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 4:
            post_gpu[int(parts[0])] = {
                "total_mib": int(parts[1]),
                "used_mib": int(parts[2]),
                "free_mib": int(parts[3]),
            }
except Exception:
    pass

manifest = {
    "updated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    "host": host,
    "rua_pkg": workers[0]["health"].get("rua_pkg") if workers else None,
    "max_workers_requested": plan["max_workers"],
    "actual_n": len(workers),
    "worker_vram_mib_budget": plan["worker_vram_mib"],
    "reserve_mib_per_gpu": plan["reserve_mib"],
    "per_gpu_plan": plan["per_gpu"],
    "post_launch_gpu_vram": {str(g["gpu_id"]): post_gpu.get(g["gpu_id"]) for g in plan["per_gpu"]},
    "workers": workers,
}
out_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
print(f"[start_sim_server] Wrote active pool manifest ({len(workers)} workers, rua_pkg={manifest['rua_pkg']}) -> {out_path}")
for w in workers:
    print(f"  - GPU {w['gpu_id']} | port={w['port']} | PID={w['pid']} | os_vram={w['os_vram_mib']} MiB | rua_pkg={w['health'].get('rua_pkg')} | status={w['health'].get('status')}")
PY
