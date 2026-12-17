"""Verify final Etude trajectory deliverables and generate task summaries."""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch


def load(path):
    return json.loads(path.read_text())


def assert_frames(video, frames):
    probe = subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "stream=nb_frames", "-of", "json", str(video),
    ], text=True)
    actual = int(json.loads(probe)["streams"][0]["nb_frames"])
    assert actual == frames, (str(video), actual, frames)


def audit(task_dir):
    base_dir = task_dir / "step1_rollout"
    summaries = load(base_dir / "summary.json")
    inspection = load(task_dir / "step2_inspector" / "inspector_summary.json")
    rua_dir = task_dir / "step3_rua"
    rua = load(rua_dir / "rua_summary.json")
    thinks = load(rua_dir / "think_index.json")
    episodes = {Path(row["paths"]["episode_dir"]).name: row for row in summaries["episodes"]}
    failures = {name for name, row in episodes.items() if not row["success"]}
    assert len(episodes) == 10 and len({row["seed"] for row in episodes.values()}) == 10
    if summaries.get("cohort_summary"):
        historical = load(Path(summaries["cohort_summary"]))
        key = lambda row: (row["seed"], row["instruction"])
        assert [key(row) for row in summaries["episodes"]] == [key(row) for row in historical["episodes"]]
    assert failures and {e["episode_name"] for e in inspection["episodes"]} == failures
    diagnosis = {row["episode_name"]: row for row in inspection["episodes"]}
    for name, episode in episodes.items():
        trace = torch.load(base_dir / name / "replay_trace.pt", map_location="cpu", weights_only=False)
        assert len(trace["executed_actions"]) == episode["total_steps"]
        assert trace["chunk_snapshots"][0]["actor_poses"], name
        assert_frames(base_dir / name / "full_video.mp4", episode["total_steps"] + 1)
    expected_tracks = {"causal_prevention", "inplace_recovery"}
    assert {(e["episode_name"], e["track"]) for e in rua["results"]} == {
        (name, track) for name in failures for track in expected_tracks
    }
    golden = {(e["episode_name"], e["track"]) for e in rua["results"] if e["hard_gate_passed"]}
    assert {(e["episode_name"], e["track"]) for e in thinks["samples"]} == golden
    for result in rua["results"]:
        name, track = result["episode_name"], result["track"]
        diagnosis_row = diagnosis[name]
        decision = diagnosis_row.get("recovery_path") or {}
        assert diagnosis_row["_validation"]["all_valid"], name
        assert diagnosis_row["_validation"]["t_cause_grounded"], name
        assert 0 <= diagnosis_row["causal_path"]["t_cause"] < diagnosis_row["t_now"], name
        saved = load(rua_dir / name / track / "result.json")
        assert saved["hard_gate_passed"] == result["hard_gate_passed"]
        if track == "inplace_recovery":
            assert bool(result.get("skipped")) == (decision["recovery_feasibility"] == "unrecoverable")
            assert result["t_start"] == diagnosis_row["t_now"]
        if result["hard_gate_passed"]:
            assert result["pass1_check_success"] and result["pass2_check_success"]
            assert result["pass2_plan_success"] and result["pass2_integrity_passed"]
            assert result["pass2_replay_mode"] == "fresh_scene"
    for sample in thinks["samples"]:
        name, track = sample["episode_name"], sample["track"]
        folder = rua_dir / name / track
        result = load(folder / "result.json")
        payload = torch.load(folder / "rescue_traj.pt", map_location="cpu", weights_only=False)
        expected = result["recorded_frames"]
        assert expected == sample["recorded_frames"] == payload["num_frames"] and expected >= 2
        assert len(result["clean_tool_trace"]) == sample["clean_steps"]
        for camera in ("head_rgb", "left_rgb", "right_rgb"):
            assert payload[camera].shape[0] == expected and payload[camera].shape[-1] == 3
        for tensor in ("observation.state", "action"):
            assert payload[tensor].shape == (expected, 14)
            assert np.isfinite(payload[tensor]).all()
        assert payload["think_sentence"] == result["think_sentence"] == sample["think_sentence"]
        assert sample["causal_visual_context_spec"]["verified"]
        assert sample["causal_visual_context_spec"]["num_frames"] == (3 if track == "causal_prevention" else 7)
        assert_frames(folder / "rescue_preview.mp4", expected + min(32, result["t_start"] + 1) + 8)
    return {
        "episodes": len(episodes), "failures": len(failures), "golden_samples": len(golden),
        "prevention": rua["track1_passed"], "recovery": rua["track2_passed"],
        "recovery_skipped": rua["track2_skipped"],
        "recovery_episodes": sorted(name for name, track in golden if track == "inplace_recovery"),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("result_root", type=Path)
    args = parser.parse_args()
    for task in ("hanging_mug", "stack_blocks_three"):
        print(task, json.dumps(audit(args.result_root / task)), flush=True)
