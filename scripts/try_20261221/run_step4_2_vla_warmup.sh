#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:?Usage: $0 <GPU_ID>}"
ETUDE_ROOT="/home/ylu/world-model/Etude"
PYTHON_BIN="/home/ylu/miniconda3/envs/coachvla/bin/python"
export PYTHONPATH="${ETUDE_ROOT}/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

OUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step4_2_vla_train_v1"

"${PYTHON_BIN}" -m etude.vla_train.just_causal.common.warmup_lm \
  --vqa-jsonl "${OUT_DIR}/vqa_3k.jsonl" \
  --think-manifest "${OUT_DIR}/dataset/manifest.json" \
  --output-dir "${OUT_DIR}/stage3_1_warmup" \
  --lora-r 32 \
  --lora-alpha 64 \
  --batch-size 2 \
  --grad-accum 8 \
  --epochs 2 \
  --lr-lora 5e-5 \
  --lr-lm-head 2e-4 \
  --device "cuda:0" \
  --seed 42 \
  "${@:2}"
