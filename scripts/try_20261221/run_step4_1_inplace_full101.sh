#!/usr/bin/env bash
set -euo pipefail

# Full 101-Episode 6-Way Parallel In-Place Recovery RUA Batch (Trajectory Tree + Two-Phase Refinement).
# Runs on `amax` against 6 balanced SimServer workers on GPUs 0 & 1 (`--rua-pkg etude.rua_repair.inplace_recovery`),
# with automatic `--resume` and atomic incremental `rua_summary.json` flushing.

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON_BIN="${PYTHON_BIN:-/home/ylu/miniconda3/envs/etude/bin/python}"
ROLLOUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step1_rollout"
INSPECTOR_SUMMARY="${ETUDE_ROOT}/outputs/try_20261221/step2_inspector/inspector_summary.json"
OUTPUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step4_1_inplace_recovery_full101"
WORKERS_JSON="${ETUDE_ROOT}/outputs/sim_workers.json"
API_CONFIG="${ETUDE_ROOT}/configs/api.yaml"
API_KEYS="${ETUDE_ROOT}/configs/.env.rua_api_keys"

mkdir -p "${OUTPUT_DIR}"

env PYTHONPATH="${ETUDE_ROOT}/src" "${PYTHON_BIN}" -u -m etude.rua_repair.inplace_recovery.rua_agent \
  --rollout-dir "${ROLLOUT_DIR}" \
  --inspector-summary "${INSPECTOR_SUMMARY}" \
  --output-dir "${OUTPUT_DIR}" \
  --workers-json "${WORKERS_JSON}" \
  --api-config "${API_CONFIG}" \
  --api-keys "${API_KEYS}" \
  --model deepseek-flash \
  --max-tokens 16384 \
  --max-action-ops 30 \
  --max-total-turns 60 \
  --save-freq 15 \
  --resume \
  "$@" \
  2>&1 | tee -a "${OUTPUT_DIR}/run.log"
