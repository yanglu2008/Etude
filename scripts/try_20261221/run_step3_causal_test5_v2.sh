#!/usr/bin/env bash
set -euo pipefail

# Run 5 typical cross-task episodes on updated `etude.rua_repair.causal_prevention`
# (Layer 0 nearest-joint grasp + local minimal correction + no back_to_origin + 360s timeout)
# against Step 2 Inspector v2 (`step2_inspector/inspector_summary.json`) in 5-way concurrency.

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON_BIN="${PYTHON_BIN:-/home/ylu/miniconda3/envs/etude/bin/python}"
ROLLOUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step1_rollout"
INSPECTOR_SUMMARY="${ETUDE_ROOT}/outputs/try_20261221/step2_inspector/inspector_summary.json"
OUTPUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step3_causal_test5_v2"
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
    hanging_mug_ep20_seed100024_FAIL \
    hanging_mug_ep02_seed100002_FAIL \
    hanging_mug_ep00_seed100000_FAIL \
    stack_blocks_three_ep21_seed100023_FAIL \
    stack_blocks_three_ep15_seed100017_FAIL \
  2>&1 | tee "${OUTPUT_DIR}/run.log"
