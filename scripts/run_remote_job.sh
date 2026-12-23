#!/usr/bin/env bash
set -euo pipefail
umask 077

# Run this launcher on the execution host. Exit 75 signals an API quota stop.
usage() {
    printf 'Usage: %s JOB_DIR -- COMMAND [ARG ...]\n' "$(basename "$0")" >&2
    exit 2
}

publish_status() {
    python3 - "$job_dir" "$started_at" "$1" <<'PY'
import datetime
import json
import os
import pathlib
import re
import sys
import tempfile

job = pathlib.Path(sys.argv[1])
started_at = sys.argv[2]
rc = int(sys.argv[3])
status = {0: "DONE", 75: "QUOTA_STOP"}.get(rc, "ERROR")
try:
    progress = json.loads((job / "PROGRESS.json").read_text())
    if not isinstance(progress, dict):
        progress = {}
except (OSError, ValueError):
    progress = {}

def redact(value):
    if isinstance(value, str):
        value = re.sub(r"(?i)\b(bearer)\s+[^\s,;]+", r"\1 [REDACTED]", value)
        return re.sub(
            r"(?i)\b(api[_-]?key|token|authorization|password|secret)\s*[:=]\s*[^\s,;]+",
            r"\1=[REDACTED]", value,
        )
    if isinstance(value, dict):
        return {
            key: redact(item)
            for key, item in value.items()
            if not re.search(r"(?i)api[_-]?key|token|authorization|password|secret", key)
        }
    if isinstance(value, list):
        return [redact(item) for item in value]
    return value

error = None
if status != "DONE":
    error = redact(progress.get("error") or {
        "code": "QUOTA_STOP" if status == "QUOTA_STOP" else "COMMAND_FAILED",
        "message": f"Command exited with status {rc}.",
    })
payload = {
    "status": status,
    "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    "started_at": started_at,
    "exit_code": rc,
    "progress": redact(progress.get("progress", {})),
    "error": error,
    "outputs": redact(progress.get("outputs", {})),
    "job_dir": str(job),
    "log_path": str(job / "job.log"),
}
with tempfile.NamedTemporaryFile("w", dir=job, prefix=".STATUS.", delete=False) as fp:
    json.dump(payload, fp, ensure_ascii=False, separators=(",", ":"))
    fp.write("\n")
    fp.flush()
    os.fsync(fp.fileno())
os.replace(fp.name, job / "STATUS.json")
PY
}

if [[ ${1:-} == --worker ]]; then
    job_dir=$2
    shift 2
    started_at=$(date -u +%FT%TZ)
    export ETUDE_JOB_DIR="$job_dir" ETUDE_JOB_PROGRESS="$job_dir/PROGRESS.json"

    child=
    finish() {
        local rc=$1
        trap - EXIT HUP INT TERM
        publish_status "$rc"
        exit "$rc"
    }
    interrupt() {
        local signal_status=$1
        if [[ -n $child ]]; then
            kill -TERM -- "-$child" 2>/dev/null || true
        fi
        exit "$signal_status"
    }
    trap 'finish "$?"' EXIT
    trap 'interrupt 129' HUP
    trap 'interrupt 130' INT
    trap 'interrupt 143' TERM

    setsid -- "$@" &
    child=$!
    wait "$child"
    exit 0
fi

[[ $# -ge 3 && $2 == -- ]] || usage
job_dir=$(realpath -m -- "$1")
shift 2
command -v python3 >/dev/null
mkdir -p -- "$(dirname -- "$job_dir")"
mkdir -- "$job_dir"
launcher=$(realpath -- "$0")
setsid nohup bash "$launcher" --worker "$job_dir" "$@" >"$job_dir/job.log" 2>&1 </dev/null &
pid=$!
printf '%s\n' "$pid" >"$job_dir/job.pid"
kill -0 "$pid" 2>/dev/null || test -s "$job_dir/STATUS.json"
printf 'pid=%s status=%s\n' "$pid" "$job_dir/STATUS.json"
