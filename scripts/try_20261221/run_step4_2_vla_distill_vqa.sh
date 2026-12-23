#!/usr/bin/env bash
set -euo pipefail

GPU_ID="${1:?Usage: $0 <GPU_ID>}"
ETUDE_ROOT="/home/ylu/world-model/Etude"
PYTHON_BIN="/home/ylu/miniconda3/envs/coachvla/bin/python"
export PYTHONPATH="${ETUDE_ROOT}/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

OUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step4_2_vla_train_v1"

"${PYTHON_BIN}" -m etude.vla_train.data_prep.distill_local_vqa \
  --dataset-manifest "${OUT_DIR}/dataset/manifest.json" \
  --output-jsonl "${OUT_DIR}/vqa_3k.jsonl" \
  --teacher-vlm "${ETUDE_ROOT}/checkpoints/vlm/Qwen3-VL-4B-Instruct" \
  --num-samples 3000 \
  --batch-size 16 \
  --max-new-tokens 96 \
  --device "cuda:0" \
  --seed 42 \
  "${@:2}"
