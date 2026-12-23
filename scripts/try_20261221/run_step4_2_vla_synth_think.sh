#!/usr/bin/env bash
set -euo pipefail

ETUDE_ROOT="/home/ylu/world-model/Etude"
PYTHON_BIN="/home/ylu/miniconda3/envs/coachvla/bin/python"
export PYTHONPATH="${ETUDE_ROOT}/src:${PYTHONPATH:-}"

OUT_DIR="${ETUDE_ROOT}/outputs/try_20261221/step4_2_vla_train_v1"
mkdir -p "${OUT_DIR}"

"${PYTHON_BIN}" -m etude.vla_train.data_prep.synth_think \
  --rua-dir "${ETUDE_ROOT}/outputs/try_20261221/step3_causal_prevention" \
  --inspector-summary "${ETUDE_ROOT}/outputs/try_20261221/step2_inspector/inspector_summary.json" \
  --out-index "${OUT_DIR}/think_index_k4.json" \
  --api-config "${ETUDE_ROOT}/configs/api.yaml" \
  --api-keys "${ETUDE_ROOT}/configs/.env.rua_api_keys" \
  --model "deepseek-flash" \
  --workers 8 \
  --num-variants 4 \
  --temperature 0.75 \
  "$@"
