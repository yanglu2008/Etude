#!/usr/bin/env bash
set -euo pipefail
cd /home/ylu/world-model/Etude
root=outputs/step3_rua_validation
ctl=outputs/step2b_v4_run_control
authority=ylu@202.38.69.241
ssh_command=(ssh -o BatchMode=yes -o ConnectTimeout=8 -p 39222 "$authority")
while true; do
    state="$("${ssh_command[@]}" 'cd /home/ylu/world-model/Etude; p=outputs/step3_rua_validation; if test -f "$p/driver_exited_at"; then printf done; elif test -f "$p/driver.pid" && kill -0 "$(cat "$p/driver.pid")" 2>/dev/null; then printf running; else printf missing; fi')" || state=unreachable
    case "$state" in
        done) break ;;
        missing) printf 'Final validation driver missing without completion marker\n'; exit 3 ;;
    esac
    sleep 60
done
mkdir -p "$root"
rsync -a --delay-updates -e 'ssh -o BatchMode=yes -p 39222' "$authority:/home/ylu/world-model/Etude/$root/" "$root/"
sha256sum --quiet -c "$root/source.sha256"
for task in hanging_mug stack_blocks_three; do
    code="$(cat "$root/$task/pipeline_exit_status")"
    printf '%s pipeline exit %s\n' "$task" "$code"
    [ "$code" -eq 0 ]
done
CUDA_VISIBLE_DEVICES= PYTHONPATH=src /home/ylu/miniconda3/envs/coachvla/bin/python "$ctl/audit_validation.py" "$root" | tee "$root/artifact_audit.txt"
