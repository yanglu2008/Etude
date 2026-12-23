#!/usr/bin/env bash
# Reproduce Step 2 full 101-episode zero-GPU pure-CPU Privileged Causal Inspector run (20 workers, multi-key).
set -euo pipefail

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON="${PYTHON:-/home/ylu/miniconda3/envs/etude/bin/python}"
ROLLOUT_ROOT="${ROLLOUT_ROOT:-$ETUDE_ROOT/outputs/try_20261221/step1_rollout}"
OUT_DIR="${OUT_DIR:-$ETUDE_ROOT/outputs/try_20261221/step2_inspector}"
API_KEYS="${API_KEYS:-$ETUDE_ROOT/configs/.env.rua_api_keys}"
WORKERS="${WORKERS:-20}"

mkdir -p "$OUT_DIR"
cd "$ETUDE_ROOT"

CUDA_VISIBLE_DEVICES="" PYTHONPATH="$ETUDE_ROOT/src" "$PYTHON" -u \
  -m etude.inspector.privileged_inspector \
  --etude-root "$ETUDE_ROOT" \
  --rollout-dir \
    "$ROLLOUT_ROOT/hanging_mug" \
    "$ROLLOUT_ROOT/stack_blocks_three" \
  --output-dir "$OUT_DIR" \
  --model deepseek-flash \
  --max-tokens 16384 \
  --max-queries 12 \
  --workers "$WORKERS" \
  --api-keys "$API_KEYS"
