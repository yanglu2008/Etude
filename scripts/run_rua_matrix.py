#!/usr/bin/env python3
"""Run a frozen RUA configuration matrix and publish terminal progress."""

import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import urllib.request

import requests
import yaml


ROOT = Path(__file__).resolve().parents[1]


def write_json(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temp.replace(path)


def collect(output_dir, expected):
    rows = {}
    for file in output_dir.glob("*/*/result.json"):
        row = json.loads(file.read_text())
        rows[row["episode_name"], row["track"]] = row
    counts = {}
    for label, track in (("T1", "causal_prevention"), ("T2", "inplace_recovery")):
        selected = [row for (_, mode), row in rows.items() if mode == track]
        api_errors = Counter(
            f"HTTP {error['http_status']}" if error.get("http_status") else error["kind"]
            for row in selected if (error := row.get("api_error"))
        )
        counts[label] = {
            "passed": sum(bool(row.get("hard_gate_passed")) for row in selected),
            "finished": len(selected), "expected": expected,
            "skipped": sum(bool(row.get("skipped")) for row in selected),
            "execution_errors": sum(row.get("termination_reason") == "execution_error" for row in selected),
            "api_errors": api_errors,
        }
    counts["passed_ratio"] = f"{counts['T1']['passed']}:{counts['T2']['passed']}"
    counts["tokens"] = sum((row.get("total_tokens") or {}).get("total", 0) for row in rows.values())
    counts["submitted"] = sum(row.get("submitted_node") is not None for row in rows.values())
    return counts


def check_api_after_matrix(config_path):
    """Make one short non-streaming request after the full matrix."""
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    provider = config["providers"][config.get("default_provider") or next(iter(config["providers"]))]
    model = "deepseek-flash"
    result = {"model": model, "timestamp": datetime.now(timezone.utc).isoformat(), "ok": False}
    try:
        with requests.post(
            provider["base_url"].rstrip("/") + "/chat/completions",
            headers={"Authorization": f"Bearer {provider['api_key']}"},
            json={"model": model, "messages": [{"role": "user", "content": "您好"}]},
            timeout=(10, 45),
            allow_redirects=False,
        ) as response:
            result["http_status"] = response.status_code
            result["retry_after"] = response.headers.get("Retry-After")
            try:
                body = response.json()
            except ValueError:
                body = {}
            choices = body.get("choices") if isinstance(body, dict) else None
            result["ok"] = bool(response.ok and choices)
            error = body.get("error") if isinstance(body, dict) else None
            if isinstance(error, dict):
                for key in ("code", "type"):
                    value = error.get(key)
                    if value is not None and re.fullmatch(r"(?:[A-Za-z][A-Za-z0-9_]{0,63}|[0-9]{1,8})", str(value)):
                        result[f"provider_error_{key}"] = str(value)
    except requests.RequestException as error:
        result["transport_error"] = type(error).__name__
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", type=Path, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    sys.stdout.reconfigure(line_buffering=True)
    job = Path(os.environ["ETUDE_JOB_DIR"])
    progress = Path(os.environ["ETUDE_JOB_PROGRESS"])
    plan = json.loads(args.plan.read_text())
    inspector = Path(plan["inspector_summary"])
    rollout_dir = Path(plan["rollout_dir"])
    episodes = json.loads(inspector.read_text())["episodes"]
    names = {episode["episode_name"] for episode in episodes}
    if len(episodes) != len(names) or len(names) != int(plan["expected_episodes"]):
        raise ValueError("Inspector input does not contain the expected unique episode set.")
    for name in names:
        if not (rollout_dir / name / "replay_trace.pt").is_file():
            raise FileNotFoundError(f"Missing source rollout: {name}")
    combinations = plan["combinations"]
    keys = [(row["version"], row["model"], row["media"]) for row in combinations]
    if len(keys) != len(set(keys)) or any(not all(word.replace("-", "").replace("_", "").replace(".", "").isalnum() for word in key) for key in keys):
        raise ValueError("Matrix combinations must have distinct filesystem-safe labels.")

    lock_path = ROOT / "outputs" / ".etude_rua_matrix.lock"
    lock = lock_path.open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    shutil.copyfile(args.plan, job / "matrix_plan.json")
    source_files = sorted((ROOT / "src" / "etude").rglob("*.py"))
    source_files += [ROOT / "scripts" / name for name in ("run_rua_matrix.py", "start_sim_server.sh", "stop_sim_server.sh")]
    write_json(job / "source_sha256.json", {
        str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest() for path in source_files
    })
    shutil.copyfile(inspector, job / "inspector_summary.json")

    index = job / "matrix_summary.json"
    rows = []
    outputs = {"matrix_summary": str(index), "plan": str(job / "matrix_plan.json")}
    api_check = None

    def checkpoint(current=None, error=None):
        write_json(index, {"comparisons": rows, "current": current, "expected_episodes": len(names), "post_matrix_api_check": api_check})
        write_json(progress, {
            "progress": {
                "completed": sum(row["status"] == "DONE" for row in rows), "attempted": len(rows),
                "total": len(combinations), "current": current,
            },
            "outputs": outputs, "error": error,
        })

    checkpoint("sim_server_startup")
    with (job / "sim_start.log").open("w") as log:
        env = {**os.environ, "ETUDE_SIM_LOG_DIR": str(job / "sim_logs")}
        subprocess.run(
            ["bash", "scripts/start_sim_server.sh", "--gpus", "0,1", "--max-workers", "5", "--reserve-mib", "2816"],
            env=env, stdout=log, stderr=subprocess.STDOUT, check=True,
        )
    workers_path = job / "sim_workers.json"
    shutil.copyfile(ROOT / "outputs" / "sim_workers.json", workers_path)
    with urllib.request.urlopen("http://127.0.0.1:18101/health", timeout=10) as response:
        write_json(job / "vla_health.json", json.load(response))

    for flags in combinations:
        label = "/".join((flags["version"], flags["model"], flags["media"]))
        combination = job / label
        combination.mkdir(parents=True)
        out_dir = combination / "rua"
        checkpoint({"combination": label, "status": "RUNNING"})
        command = [
            sys.executable, "-u", "-m", "etude.rua.rua_agent",
            "--rollout-dir", str(rollout_dir),
            "--inspector-summary", str(job / "inspector_summary.json"),
            "--workers-json", str(workers_path),
            "--output-dir", str(out_dir),
            "--model", flags["model"],
            "--include-upstream-unrecoverable",
        ]
        if flags.get("disable_thinking"):
            command.append("--disable-thinking")
        if flags.get("tree"):
            command.extend(["--trajectory-tree", "--refine-actions", str(flags.get("refine_actions", 8)),
                            "--refine-turns", str(flags.get("refine_turns", 12))])
        if flags["media"] == "video":
            command.append("--video-feedback")
        with (combination / "run.log").open("w") as log:
            result = subprocess.run(
                command, env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(ROOT / "src")},
                stdout=log, stderr=subprocess.STDOUT,
            )
        counts = collect(out_dir, len(names))
        row = {**flags, **counts, "path": str(combination), "exit_code": result.returncode}
        summary = out_dir / "rua_summary.json"
        complete = not result.returncode and summary.is_file() and all(
            counts[track]["finished"] == len(names) for track in ("T1", "T2")
        )
        row["status"] = "DONE" if complete else "ERROR"
        if complete:
            row["wall_sec"] = json.loads(summary.read_text())["batch_wall_sec"]
        rows.append(row)
        checkpoint()

    checkpoint("post_matrix_api_check")
    api_check = check_api_after_matrix(ROOT / "configs" / "api.yaml")
    api_path = job / "post_matrix_api_check.json"
    write_json(api_path, api_check)
    outputs["post_matrix_api_check"] = str(api_path)
    incomplete = [row["path"] for row in rows if row["status"] != "DONE"]
    checkpoint(error={"code": "INCOMPLETE_COMBINATIONS", "paths": incomplete} if incomplete else None)
    lock.close()
    return 1 if incomplete else 0


if __name__ == "__main__":
    raise SystemExit(main())
