#!/usr/bin/env bash
set -euo pipefail

# 6-Episode Parallel Smoke Test v3 (Milestone 1.8 Fixes A-D Verification) on the exact same 6 episodes.
# Runs on `amax` against 6 balanced SimServer workers on GPUs 0 & 1 (`--rua-pkg etude.rua_repair.inplace_recovery`).

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON_BIN="${PYTHON_BIN:-/home/ylu/miniconda3/envs/etude/bin/python}"
ROLLOUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step1_rollout"
INSPECTOR_SUMMARY="${ETUDE_ROOT}/outputs/try_20261221/step2_inspector/inspector_summary.json"
OUTPUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step4_1_inplace_recovery_smoke6_v3"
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
  --episodes \
    hanging_mug_ep00_seed100000_FAIL \
    hanging_mug_ep06_seed100008_FAIL \
    hanging_mug_ep08_seed100010_FAIL \
    hanging_mug_ep29_seed100038_FAIL \
    stack_blocks_three_ep08_seed100009_FAIL \
    stack_blocks_three_ep71_seed100773_FAIL \
  "$@" \
  2>&1 | tee "${OUTPUT_DIR}/run.log"
