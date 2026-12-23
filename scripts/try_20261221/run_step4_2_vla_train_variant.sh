#!/usr/bin/env bash
set -euo pipefail

VARIANT="${1:?Usage: $0 <pure_distillation|single_step_think|persistent_think|dual_mode> <GPU_ID> <RUN_NAME> [extra args...]}"
GPU_ID="${2:?Usage: $0 <variant> <GPU_ID> <RUN_NAME>}"
RUN_NAME="${3:?Usage: $0 <variant> <GPU_ID> <RUN_NAME>}"
shift 3

ETUDE_ROOT="${ETUDE_ROOT:-/home/ylu/world-model/Etude}"
PYTHON_BIN="${PYTHON_BIN:-/home/ylu/miniconda3/envs/coachvla/bin/python}"
export PYTHONPATH="${ETUDE_ROOT}/src:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="${GPU_ID}"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"

OUT_DIR="${OUT_DIR:-${ETUDE_ROOT}/outputs/try_20261221/step4_2_vla_train_v1}"
RUN_DIR="${OUT_DIR}/runs/${RUN_NAME}"
mkdir -p "${RUN_DIR}"

if [[ -z "${MANIFEST_PATH:-}" ]]; then
  if [[ -f "${OUT_DIR}/dataset_raw/manifest.json" ]]; then
    MANIFEST_PATH="${OUT_DIR}/dataset_raw/manifest.json"
  else
    MANIFEST_PATH="${OUT_DIR}/dataset/manifest.json"
  fi
fi
WARMUP_CKPT="${WARMUP_CKPT:-${OUT_DIR}/stage3_1_warmup_raw/warmup_lm_ckpt.pt}"
if [[ ! -f "${WARMUP_CKPT}" ]]; then
  WARMUP_CKPT="${OUT_DIR}/stage3_1_warmup/warmup_lm_ckpt.pt"
fi

if [[ "${VARIANT}" == "pure_distillation" ]]; then
  "${PYTHON_BIN}" -m etude.vla_train.just_causal.pure_distillation.train \
    --manifest "${MANIFEST_PATH}" \
    --output-dir "${RUN_DIR}" \
    --device "cuda:0" \
    "$@"
elif [[ "${VARIANT}" == "single_step_think" ]]; then
  "${PYTHON_BIN}" -m etude.vla_train.just_causal.single_step_think.train \
    --manifest "${MANIFEST_PATH}" \
    --output-dir "${RUN_DIR}" \
    --warmup-ckpt "${WARMUP_CKPT}" \
    --vqa-jsonl "${OUT_DIR}/vqa_3k.jsonl" \
    --device "cuda:0" \
    "$@"
elif [[ "${VARIANT}" == "persistent_think" ]]; then
  "${PYTHON_BIN}" -m etude.vla_train.just_causal.persistent_think.train \
    --manifest "${MANIFEST_PATH}" \
    --output-dir "${RUN_DIR}" \
    --warmup-ckpt "${WARMUP_CKPT}" \
    --vqa-jsonl "${OUT_DIR}/vqa_3k.jsonl" \
    --device "cuda:0" \
    "$@"
elif [[ "${VARIANT}" == "dual_mode" ]]; then
  "${PYTHON_BIN}" -m etude.vla_train.just_causal.dual_mode.train \
    --manifest "${MANIFEST_PATH}" \
    --output-dir "${RUN_DIR}" \
    --warmup-ckpt "${WARMUP_CKPT}" \
    --vqa-jsonl "${OUT_DIR}/vqa_3k.jsonl" \
    --device "cuda:0" \
    "$@"
else
  echo "Unknown variant: ${VARIANT}" >&2
  exit 1
fi
