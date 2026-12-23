#!/usr/bin/env bash
set -euo pipefail
umask 077

usage() {
    printf 'Usage: %s --thread UUID --status /REMOTE/STATUS.json [--host amax] [--ssh-option KEY=VALUE] [--interval SECONDS] [--deadline SECONDS] [--stage NAME]\n' "$(basename "$0")" >&2
    exit 2
}

foreground=false
host=amax
interval=120
deadline=0
thread=
status_path=
stage=
ssh_options=(-o BatchMode=yes -o ConnectTimeout=5)
args=("$@")
while (( $# )); do
    case "$1" in
        --watch) foreground=true; shift; continue ;;
        --host|--interval|--deadline|--thread|--status|--stage|--ssh-option) [[ $# -gt 1 ]] || usage ;;
        *) usage ;;
    esac
    case "$1" in
        --host) host=$2 ;;
        --interval) interval=$2 ;;
        --deadline) deadline=$2 ;;
        --thread) thread=$2 ;;
        --status) status_path=$2 ;;
        --stage) stage=$2 ;;
        --ssh-option) ssh_options+=(-o "$2") ;;
    esac
    shift 2
done
[[ -n $thread && $status_path == /* && $host != -* && -n $host ]] || usage
[[ $interval =~ ^[1-9][0-9]*$ && $deadline =~ ^(0|[1-9][0-9]*)$ ]] || usage
[[ $(hostname -s) == gpu ]] || { printf 'Run the wake watcher on gpu.\n' >&2; exit 2; }
command -v codex >/dev/null

if ! "$foreground"; then
    log=$(mktemp /tmp/etude-watch.XXXXXXXX.log)
    launcher=$(realpath -- "$0")
    setsid nohup bash "$launcher" --watch "${args[@]}" >"$log" 2>&1 </dev/null &
    pid=$!
    kill -0 "$pid"
    printf 'pid=%s log=%s\n' "$pid" "$log"
    exit 0
fi

printf 'watcher_host=%s execution_host=%s status_path=%s interval=%ss\n' "$(hostname -s)" "$host" "$status_path" "$interval"
quoted_path="'${status_path//\'/\'\\\'\'}'"
while (( deadline == 0 || SECONDS < deadline )); do
    terminal=
    if payload=$(timeout 12s ssh "${ssh_options[@]}" "$host" "test -f $quoted_path && cat -- $quoted_path"); then
        if [[ $payload =~ ^\{[[:space:]]*\"status\"[[:space:]]*:[[:space:]]*\"(DONE|QUOTA_STOP|ERROR)\" ]]; then
            terminal=${BASH_REMATCH[1]}
        fi
    fi
    if [[ -n $terminal ]]; then
        printf 'detected_at=%s state=%s\n' "$(date -u +%FT%TZ)" "$terminal"
        log_path=$(readlink -- "/proc/$$/fd/1" || true)
        message="ETUDE_JOB_TERMINAL：${stage:+$stage }状态=$terminal，结果索引为 $host:$status_path，gpu 唤醒日志 $log_path。按当前任务指令及 AGENTS.md 处理终态与最终汇总。"
        rc=0
        codex queue --thread "$thread" --message "$message" --resume || rc=$?
        printf 'QUEUE_EXIT_CODE=%s\n' "$rc"
        exit "$rc"
    fi
    pause=$interval
    if (( deadline > 0 && SECONDS + pause > deadline )); then
        pause=$((deadline - SECONDS))
    fi
    if (( pause > 0 )); then
        sleep "$pause"
    fi
done
printf 'WATCH_TIMEOUT=%s\n' "$deadline"
exit 124
