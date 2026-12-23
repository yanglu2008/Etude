#!/usr/bin/env bash
set -euo pipefail

# Run all 101 failed episodes on `etude.rua_repair.causal_prevention` against Step 2 Inspector v2
# with automatic `--resume` and incremental `rua_summary.json` flushing across all active SimServer workers.
# TODO: Once the end-to-end pipeline is validated, capture the same-seed 9-frame `play_once()` reference grid
# during Step 1 `collect_base_rollouts.py` (when solvability is already checked) instead of re-running
# `play_once()` on-the-fly inside SimServer during Step 3.

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON_BIN="${PYTHON_BIN:-/home/ylu/miniconda3/envs/etude/bin/python}"
ROLLOUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step1_rollout"
INSPECTOR_SUMMARY="${ETUDE_ROOT}/outputs/try_20261221/step2_inspector/inspector_summary.json"
OUTPUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step3_causal_prevention"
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
  --resume \
  "$@" \
  2>&1 | tee -a "${OUTPUT_DIR}/run.log"
