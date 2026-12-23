#!/usr/bin/env bash
# Ready-to-run clean lossless-RAW Stage 3.1 Warmup + Wave 4 (4-way parallel) script.
# Usage: bash run_wave4_raw.sh <GPU_PURE_DIST> <GPU_SINGLE_STEP> <GPU_PERS_BAL> <GPU_PERS_FAST>
# Example: bash run_wave4_raw.sh 1 2 3 4
set -euo pipefail

G_PD="${1:-1}"
G_SS="${2:-2}"
G_PB="${3:-3}"
G_PF="${4:-4}"

ETUDE_ROOT="/home/ylu/world-model/Etude"
PY="/home/ylu/miniconda3/envs/coachvla/bin/python"
BASE_OUT="$ETUDE_ROOT/outputs/try_20261221/step4_2_vla_train_v1"
MANIFEST="$BASE_OUT/dataset_raw/manifest.json"
VQA="$BASE_OUT/dataset_raw/vqa_3k_raw.jsonl"
WARMUP_DIR="$BASE_OUT/stage3_1_warmup_raw"
WARMUP_CKPT="$WARMUP_DIR/warmup_lm_ckpt.pt"
CFG_DIR="$BASE_OUT/configs"
RUNS="$BASE_OUT/runs"

export PYTHONPATH="$ETUDE_ROOT/src"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
cd "$ETUDE_ROOT"

# Step 1: Clean Stage 3.1 Warmup on 100% lossless RAW RGB (eliminates any residual MP4 shortcut in warmup LoRA/lm_head)
if [[ ! -f "$WARMUP_CKPT" ]]; then
  mkdir -p "$WARMUP_DIR"
  echo "[Wave4-Raw] Running clean Stage 3.1 LM Warmup on GPU $G_PB (~20-25 min)..."
  CUDA_VISIBLE_DEVICES="$G_PB" "$PY" -u -m etude.vla_train.just_causal.common.warmup_lm \
    --think-manifest "$MANIFEST" \
    --vqa-jsonl "$VQA" \
    --output-dir "$WARMUP_DIR" \
    --batch-size 4 \
    --grad-accum 4 \
    --epochs 2 \
    --lr-lora 5e-5 \
    --lr-lm-head 2e-4 \
    --device cuda:0 \
    > "$WARMUP_DIR/warmup.log" 2>&1
  echo "[Wave4-Raw] Stage 3.1 Warmup DONE -> $WARMUP_CKPT"
fi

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
    EXTRA+=(--warmup-ckpt "$WARMUP_CKPT" --vqa-jsonl "$VQA")
  fi

  echo "[Wave4-Raw] Starting $NAME on GPU $GPU..."
  CUDA_VISIBLE_DEVICES="$GPU" "$PY" -u -m "$MODULE" \
    --manifest "$MANIFEST" \
    --output-dir "$OUT" \
    --config "$CFG" \
    --device cuda:0 \
    "${EXTRA[@]}" \
    > "$OUT/train.log" 2>&1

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
  echo "[Wave4-Raw] DONE $NAME!"
}

run_one "$G_PD" wave4_raw_pure_distillation_bal pure_distillation etude.vla_train.just_causal.pure_distillation.train "$CFG_DIR/wave3_pure_distillation_bal.yaml" 0 &
P0=$!
run_one "$G_SS" wave4_raw_single_step_think_bal single_step_think etude.vla_train.just_causal.single_step_think.train "$CFG_DIR/wave3_single_step_think_bal.yaml" 1 &
P1=$!
run_one "$G_PB" wave4_raw_persistent_think_bal persistent_think etude.vla_train.just_causal.persistent_think.train "$CFG_DIR/wave3_persistent_think_bal.yaml" 1 &
P2=$!
run_one "$G_PF" wave4_raw_persistent_think_bal_fast persistent_think etude.vla_train.just_causal.persistent_think.train "$CFG_DIR/wave3_persistent_think_bal_fast.yaml" 1 &
P3=$!

echo "[Wave4-Raw] Launched all 4 runs: P0=$P0 (GPU$G_PD), P1=$P1 (GPU$G_SS), P2=$P2 (GPU$G_PB), P3=$P3 (GPU$G_PF)"
RC=0
for P in "$P0" "$P1" "$P2" "$P3"; do
  wait "$P" || RC=1
done
echo "[Wave4-Raw] ALL 4 RUNS COMPLETED (rc=$RC)"
exit "$RC"
