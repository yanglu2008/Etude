#!/usr/bin/env bash
# Wave 3 (bs=4, ga=4 on empty A800 GPUs 0-3, ~75-80 min total):
#   - 60-65% task-balanced Base anchoring (HM base 3.57% -> 30.0%)
#   - 100% raw physical trajectories (dedup=0.0, preserving 17-frame gripper dwell)
#   - Calibrated routing odds (trigger=0.14 * w=3.0 vs action_w=1.0)
#   - L2-SP Action Expert anchor sweep (lambda=100/lr=1.5e-5 vs lambda=30/lr=2.5e-5)
set -euo pipefail

ETUDE_ROOT="/home/ylu/world-model/Etude"
PY="/home/ylu/miniconda3/envs/coachvla/bin/python"
BASE_OUT="$ETUDE_ROOT/outputs/try_20261221/step4_2_vla_train_v1"
MANIFEST="$BASE_OUT/dataset/manifest.json"
WARMUP="$BASE_OUT/stage3_1_warmup/warmup_lm_ckpt.pt"
VQA="$BASE_OUT/vqa_3k.jsonl"
CFG_DIR="$BASE_OUT/configs"
RUNS="$BASE_OUT/runs"

export PYTHONPATH="$ETUDE_ROOT/src"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$ETUDE_ROOT"

run_one() {
  local GPU="$1"
  local NAME="$2"
  local MODE="$3"
  local MODULE="$4"
  local CFG="$5"
  local USE_WARMUP="$6"

  local OUT="$RUNS/$NAME"
  mkdir -p "$OUT"
  local EXTRA=()
  if [[ "$USE_WARMUP" == "1" ]]; then
    EXTRA+=(--warmup-ckpt "$WARMUP" --vqa-jsonl "$VQA")
  fi

  echo "[Wave3] Starting $NAME on GPU $GPU..."
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u -m "$MODULE" \
    --manifest "$MANIFEST" \
    --output-dir "$OUT" \
    --config "$CFG" \
    --device cuda:0 \
    "${EXTRA[@]}" \
    > "$OUT/train.log" 2>&1

  echo "[Wave3] Finished training $NAME; running diagnose_ckpt on step_0500 & step_1000..."
  for ST in 000500 001000; do
    if [[ -f "$OUT/checkpoints/step_${ST}.pt" ]]; then
      CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u -m etude.vla_train.just_causal.common.diagnose_ckpt \
        --mode "$MODE" \
        --ckpt "$OUT/checkpoints/step_${ST}.pt" \
        --manifest "$MANIFEST" \
        --config "$CFG" \
        --output-json "$OUT/val_diag_step${ST}.json" \
        --device cuda:0 \
        >> "$OUT/diagnose.log" 2>&1
    fi
  done
  echo "[Wave3] DONE $NAME!"
}

run_one 5 wave3_pure_distillation_bal pure_distillation etude.vla_train.just_causal.pure_distillation.train "$CFG_DIR/wave3_pure_distillation_bal.yaml" 0 &
P0=$!
run_one 6 wave3_single_step_think_bal single_step_think etude.vla_train.just_causal.single_step_think.train "$CFG_DIR/wave3_single_step_think_bal.yaml" 1 &
P1=$!
run_one 2 wave3_persistent_think_bal persistent_think etude.vla_train.just_causal.persistent_think.train "$CFG_DIR/wave3_persistent_think_bal.yaml" 1 &
P2=$!
run_one 3 wave3_persistent_think_bal_fast persistent_think etude.vla_train.just_causal.persistent_think.train "$CFG_DIR/wave3_persistent_think_bal_fast.yaml" 1 &
P3=$!

echo "[Wave3] Launched all 4 runs: P0=$P0 (GPU5), P1=$P1 (GPU6), P2=$P2 (GPU2), P3=$P3 (GPU3)"
RC=0
for P in "$P0" "$P1" "$P2" "$P3"; do
  wait "$P" || RC=1
done
echo "[Wave3] ALL 4 RUNS COMPLETED (rc=$RC)"
exit "$RC"
