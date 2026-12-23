#!/usr/bin/env bash
set -euo pipefail

# Quick 3-episode verification on the 3 previously detouring cases (ep29, ep34, ep60)
# using live same-seed 9-frame reference demo + clean Turn 0 (no Inspector bias) + rollback-not-patch.

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON_BIN="${PYTHON_BIN:-/home/ylu/miniconda3/envs/etude/bin/python}"
ROLLOUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step1_rollout"
INSPECTOR_SUMMARY="${ETUDE_ROOT}/outputs/try_20261221/step2_inspector/inspector_summary.json"
OUTPUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step3_causal_ref9_test3"
WORKERS_JSON="${ETUDE_ROOT}/outputs/sim_workers.json"
API_CONFIG="${ETUDE_ROOT}/configs/api.yaml"
API_KEYS="${ETUDE_ROOT}/configs/.env.rua_api_keys"

mkdir -p "${OUTPUT_DIR}"

env PYTHONPATH="${ETUDE_ROOT}/src" "${PYTHON_BIN}" -u -m etude.rua_repair.causal_prevention.rua_agent \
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
  --tracks causal_prevention \
  --episodes \
    hanging_mug_ep29_seed100038_FAIL \
    hanging_mug_ep34_seed100511_FAIL \
    hanging_mug_ep60_seed100546_FAIL \
  2>&1 | tee "${OUTPUT_DIR}/run.log"
