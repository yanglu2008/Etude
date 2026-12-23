#!/usr/bin/env bash
# Paired 50+50 unseen-seed closed-loop RoboTwin evaluator on amax (GPUs 0 & 1 ONLY).
# Architecture:
#   - GPU 1: 1 resident eval_policy_server (single model weights, per-session latch isolation)
#   - GPU 0: 4 RoboTwin simulator workers (2 shards x hanging_mug + 2 shards x stack_blocks_three)
# Uses exact (seed, instruction) pairs from Base VLA eval_summary JSONs (skips play_once).
set -euo pipefail

MODEL_TAG="$1"
VARIANT="$2"
CKPT_PATH="$3"
CONFIG_PATH="$4"
THINK_THRESHOLD="${5:-}"
PORT="${6:-18110}"

ETUDE_ROOT="/home/ylu/world-model/Etude"
PY="/home/ylu/miniconda3/envs/etude/bin/python"
EVAL_ROOT="$ETUDE_ROOT/outputs/try_20261221/step4_2_vla_train_v1/eval_unseen50"
REF_HM="$EVAL_ROOT/base_vla/hanging_mug/eval_summary_base_vla_hanging_mug_demo_clean.json"
REF_SB="$EVAL_ROOT/base_vla/stack_blocks_three/eval_summary_base_vla_stack_blocks_three_demo_clean.json"
OUT_DIR="$EVAL_ROOT/$MODEL_TAG"

mkdir -p "$OUT_DIR/hanging_mug" "$OUT_DIR/stack_blocks_three"
cd "$ETUDE_ROOT"
export PYTHONPATH="$ETUDE_ROOT/src"

SERVER_PID=""
cleanup() {
  if [[ -n "$SERVER_PID" ]]; then
    kill "$SERVER_PID" 2>/dev/null || true
    wait "$SERVER_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

EXTRA_SERVER_ARGS=()
if [[ -n "$THINK_THRESHOLD" && "$THINK_THRESHOLD" != "none" ]]; then
  EXTRA_SERVER_ARGS+=(--think-threshold "$THINK_THRESHOLD")
fi

echo "[$MODEL_TAG] Starting eval_policy_server on GPU 1 (port $PORT)..."
CUDA_VISIBLE_DEVICES=1 "$PY" -u -m etude.vla_train.just_causal.common.eval_policy_server \
  --variant "$VARIANT" \
  --ckpt "$CKPT_PATH" \
  --config "$CONFIG_PATH" \
  --device cuda:0 \
  --port "$PORT" \
  "${EXTRA_SERVER_ARGS[@]}" \
  > "$OUT_DIR/policy_server.log" 2>&1 &
SERVER_PID=$!

# Wait up to 180s for /health
READY=0
for _ in $(seq 1 90); do
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[$MODEL_TAG] ERROR: policy server exited prematurely:"
    tail -n 40 "$OUT_DIR/policy_server.log"
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; then
    READY=1
    break
  fi
  sleep 2
done
if [[ "$READY" -ne 1 ]]; then
  echo "[$MODEL_TAG] ERROR: policy server failed to become healthy in 180s"
  tail -n 40 "$OUT_DIR/policy_server.log"
  exit 1
fi
echo "[$MODEL_TAG] Policy server healthy: $(curl -fsS "http://127.0.0.1:$PORT/health")"

URL="http://127.0.0.1:$PORT"
PIDS=()

for SHARD in 0 1; do
  CUDA_VISIBLE_DEVICES=0 "$PY" -u -m etude.vla_train.just_causal.common.eval_robotwin \
    --variant "$VARIANT" \
    --ckpt "$CKPT_PATH" \
    --task hanging_mug \
    --task-config demo_clean \
    --num-episodes 50 \
    --exec-steps 32 \
    --max-steps 900 \
    --no-videos \
    --save-videos-first-n 3 \
    --seeds-from-summary "$REF_HM" \
    --policy-server-url "$URL" \
    --session-id "hm_s${SHARD}" \
    --shard-index "$SHARD" \
    --num-shards 2 \
    "${EXTRA_SERVER_ARGS[@]}" \
    --output-dir "$OUT_DIR/hanging_mug" \
    > "$OUT_DIR/hanging_mug_shard${SHARD}.log" 2>&1 &
  PIDS+=($!)

  CUDA_VISIBLE_DEVICES=0 "$PY" -u -m etude.vla_train.just_causal.common.eval_robotwin \
    --variant "$VARIANT" \
    --ckpt "$CKPT_PATH" \
    --task stack_blocks_three \
    --task-config demo_clean \
    --num-episodes 50 \
    --exec-steps 32 \
    --max-steps 1200 \
    --no-videos \
    --save-videos-first-n 3 \
    --seeds-from-summary "$REF_SB" \
    --policy-server-url "$URL" \
    --session-id "sb_s${SHARD}" \
    --shard-index "$SHARD" \
    --num-shards 2 \
    "${EXTRA_SERVER_ARGS[@]}" \
    --output-dir "$OUT_DIR/stack_blocks_three" \
    > "$OUT_DIR/stack_blocks_three_shard${SHARD}.log" 2>&1 &
  PIDS+=($!)
done

echo "[$MODEL_TAG] Launched 4 sim workers on GPU 0 (PIDs: ${PIDS[*]})..."
FAIL=0
for PID in "${PIDS[@]}"; do
  wait "$PID" || FAIL=1
done
if [[ "$FAIL" -ne 0 ]]; then
  echo "[$MODEL_TAG] ERROR: one or more sim shards failed!"
  for f in "$OUT_DIR"/*.log; do
    echo "=== tail $f ==="
    tail -n 15 "$f" || true
  done
  exit 1
fi

"$PY" -u -m etude.vla_train.just_causal.common.eval_robotwin \
  --variant "$VARIANT" --task hanging_mug --task-config demo_clean \
  --output-dir "$OUT_DIR/hanging_mug" --num-shards 2 --merge-shards

"$PY" -u -m etude.vla_train.just_causal.common.eval_robotwin \
  --variant "$VARIANT" --task stack_blocks_three --task-config demo_clean \
  --output-dir "$OUT_DIR/stack_blocks_three" --num-shards 2 --merge-shards

echo "[$MODEL_TAG] ALL 100 PAIRED EPISODES COMPLETE!"
