#!/usr/bin/env bash
set -uo pipefail
cd /home/ylu/world-model/Etude
export PYTHONPATH="$PWD/src"
py=/home/ylu/miniconda3/envs/etude/bin/python
model="$1"
root="$2"
mkdir -p "$root"
find src/etude -type f -name '*.py' -print0 | sort -z | xargs -0 sha256sum > "$root/source.sha256"
cp outputs/sim_workers.json "$root/sim_workers.json"

run_task() {
    local task="$1" out="$root/$1"
    local cohort=()
    if [ "$task" = hanging_mug ]; then
        cohort=(--cohort-summary outputs/step1_hanging_mug_10ep/summary.json)
    fi
    mkdir -p "$out"
    date -Is > "$out/started_at"
    CUDA_VISIBLE_DEVICES=0 "$py" -u -m etude.rollout.collect_base_rollouts --task "$task" --num-episodes 10 "${cohort[@]}" --vla-server-url http://127.0.0.1:18101 --output-dir "$out/step1_rollout" > "$out/step1.log" 2>&1 || return 11
    CUDA_VISIBLE_DEVICES= "$py" -u -m etude.inspector.causal_inspector --model deepseek-flash --max-tokens 16384 --rollout-dir "$out/step1_rollout" --output-dir "$out/step2_inspector" > "$out/step2.log" 2>&1 || return 12
    CUDA_VISIBLE_DEVICES= "$py" -u -m etude.rua.rua_agent --model "$model" --rollout-dir "$out/step1_rollout" --inspector-summary "$out/step2_inspector/inspector_summary.json" --output-dir "$out/step3_rua" > "$out/step3.log" 2>&1 || return 13
    CUDA_VISIBLE_DEVICES= "$py" -u -m etude.rua.think_synthesizer --model deepseek-flash --rollout-dir "$out/step1_rollout" --inspector-summary "$out/step2_inspector/inspector_summary.json" --rua-output-dir "$out/step3_rua" > "$out/think.log" 2>&1 || return 14
    sha256sum -c "$root/source.sha256" > "$out/source_check.log" || return 15
    date -Is > "$out/completed_at"
}
for task in hanging_mug stack_blocks_three; do
    run_task "$task"
    printf '%s\n' "$?" > "$root/$task/pipeline_exit_status"
done
date -Is > "$root/driver_exited_at"
