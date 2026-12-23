#!/usr/bin/env bash
# Reproduce Step 2 5-episode zero-GPU pure-CPU Privileged Causal Inspector smoke test.
set -euo pipefail

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON="${PYTHON:-/home/ylu/miniconda3/envs/etude/bin/python}"
ROLLOUT_ROOT="${ROLLOUT_ROOT:-$ETUDE_ROOT/outputs/try_20261221/step1_rollout}"
OUT_DIR="${OUT_DIR:-$ETUDE_ROOT/outputs/try_20261221/step2_test5}"
API_KEYS="${API_KEYS:-$ETUDE_ROOT/configs/.env.rua_api_keys}"

mkdir -p "$OUT_DIR"
cd "$ETUDE_ROOT"

CUDA_VISIBLE_DEVICES="" PYTHONPATH="$ETUDE_ROOT/src" "$PYTHON" -u \
  -m etude.inspector.privileged_inspector \
  --etude-root "$ETUDE_ROOT" \
  --episode-dirs \
    "$ROLLOUT_ROOT/hanging_mug/hanging_mug_ep00_seed100000_FAIL" \
    "$ROLLOUT_ROOT/hanging_mug/hanging_mug_ep07_seed100009_FAIL" \
    "$ROLLOUT_ROOT/hanging_mug/hanging_mug_ep16_seed100020_FAIL" \
    "$ROLLOUT_ROOT/stack_blocks_three/stack_blocks_three_ep15_seed100017_FAIL" \
    "$ROLLOUT_ROOT/stack_blocks_three/stack_blocks_three_ep84_seed100789_FAIL" \
  --output-dir "$OUT_DIR" \
  --model deepseek-flash \
  --max-tokens 16384 \
  --max-queries 12 \
  --workers 5 \
  --api-keys "$API_KEYS"
