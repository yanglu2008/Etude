#!/usr/bin/env bash
# Reproduce Step 1 full 3-camera + 1:1 per-step physics Base VLA rollouts on 3090 (amax).
# Runs hanging_mug (100 eps, 3 workers on GPU 0) and stack_blocks_three (100 eps, 2 workers on GPU 1)
# in parallel against the resident GPU 1 VLAct + ProgressHead server at http://127.0.0.1:18101.
set -euo pipefail

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON="${PYTHON:-/home/ylu/miniconda3/envs/etude/bin/python}"
VLA_URL="${VLA_URL:-http://127.0.0.1:18101}"
OUT_ROOT="${OUT_ROOT:-$ETUDE_ROOT/outputs/try_20261221/step1_rollout}"

mkdir -p "$OUT_ROOT/hanging_mug" "$OUT_ROOT/stack_blocks_three"
cd "$ETUDE_ROOT"

echo "[Step1] Verifying VLA Server at $VLA_URL..."
curl -fsS "$VLA_URL/health" >/dev/null

echo "[Step1] Launching hanging_mug (100 eps, workers=3, GPU 0) + stack_blocks_three (100 eps, workers=2, GPU 1)..."
CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$ETUDE_ROOT/src" "$PYTHON" -u \
  src/etude/rollout/collect_base_rollouts.py \
  --etude-root "$ETUDE_ROOT" \
  --task hanging_mug \
  --num-episodes 100 \
  --workers 3 \
  --base-seed 100000 \
  --vla-server-url "$VLA_URL" \
  --output-dir "$OUT_ROOT/hanging_mug" \
  > "$OUT_ROOT/hanging_mug.log" 2>&1 &
PID_HM=$!

CUDA_VISIBLE_DEVICES=1 PYTHONPATH="$ETUDE_ROOT/src" "$PYTHON" -u \
  src/etude/rollout/collect_base_rollouts.py \
  --etude-root "$ETUDE_ROOT" \
  --task stack_blocks_three \
  --num-episodes 100 \
  --workers 2 \
  --base-seed 100000 \
  --vla-server-url "$VLA_URL" \
  --output-dir "$OUT_ROOT/stack_blocks_three" \
  > "$OUT_ROOT/stack_blocks_three.log" 2>&1 &
PID_SB=$!

echo "[Step1] PID_HM=$PID_HM | PID_SB=$PID_SB"
RC_HM=0
RC_SB=0
wait "$PID_HM" || RC_HM=$?
echo "[Step1] hanging_mug finished (rc=$RC_HM)"
wait "$PID_SB" || RC_SB=$?
echo "[Step1] stack_blocks_three finished (rc=$RC_SB)"
exit $(( RC_HM != 0 || RC_SB != 0 ))
