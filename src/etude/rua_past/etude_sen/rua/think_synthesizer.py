"""100% Task-Agnostic Natural-Language `<think>...</think>` Synthesizer & `think_index.json` Exporter.

For every Pass-2-verified Step 2B golden sample (Track 1 + Track 2):
  1. Calls `etude.progress.build_causal_visual_context_spec` (Progress subsystem boundary) to attach
     verified 7-frame causal visual context metadata (Track 2) or 3-camera instantaneous spec (Track 1).
  2. Uses concurrent `deepseek-flash` calls (NO global API lock; standard exponential backoff retries)
     to synthesize crisp, smooth, 1–3 sentence natural English `<think>...</think>` strictly aligned
     with both upstream Inspector diagnosis and the pruned waste-free `clean_tool_trace`.
  3. Enforces strict style validation: ZERO `[...]`, ZERO `->`/`→`, ZERO `(1)/(2)/(3)` or numbered/bulleted
     lists, ZERO section headers (`Visual anomaly:`, etc.). Auto-retries on any style violation.
  4. Persists `think_sentence` and `causal_visual_context_spec` into:
     - each sample's `result.json`
     - each sample's `rescue_traj.pt`
     - master `<output_dir>/think_index.json`
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import requests
import torch
import yaml

from etude.serving.vlm_http import check_model_response

ETUDE_ROOT = Path(__file__).resolve().parents[3]
if str(ETUDE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ETUDE_ROOT / "src"))

from etude.progress import build_causal_visual_context_spec


SYNTH_SYSTEM_PROMPT = """You are a robotics training-data writer crafting concise, natural inner thoughts (`<think>...</think>`) for a Vision-Language-Action (VLA) policy.

## Core Goal
Given a task instruction, an upstream failure/state diagnosis, and the EXACT verified sequence of clean corrective robot actions that actually succeeded in simulation, write a natural 1–3 sentence inner thought wrapped ONLY in `<think>` and `</think>` tags.

## Track Semantics
- If `track == "causal_prevention"` (intervention at a pre-failure critical state):
  Naturally weave three ideas into 2–3 smooth flowing sentences:
  (a) the immediate visual contact or pose anomaly visible right now,
  (b) the counterfactual physical consequence if execution continues unchanged,
  (c) the immediate preventive corrective action matching the verified clean action trace.
- If `track == "inplace_recovery"` (in-place recovery at a stall/alarm state):
  Naturally weave two ideas into 1–3 smooth flowing sentences:
  (a) the current workspace/object failure state visible right now,
  (b) the concrete in-place recovery direction matching the verified clean action trace (including retracting any obstructing idle arm first if present in the trace, or performing a bimanual handoff if present).

## STRICT FORMATTING & STYLE REDLINES (ZERO TOLERANCE)
1. Output ONLY `<think>...</think>` with NO extra prose outside the tags.
2. NEVER use square brackets `[` or `]`.
3. NEVER use arrows `->` or `→`.
4. NEVER use numbering like `(1)`, `(2)`, `(3)`, `1.`, `2.`, `3.` or bullet points (`- `, `* `, `•`).
5. NEVER use section labels or colons like `Visual anomaly:`, `Counterfactual consequence:`, `Preventive action:`, `Diagnosis:`, `Recovery:`, or `Plan:`.
6. NEVER mention simulator internals, step numbers, JSON field names, tool names (`place_object`, `back_to_origin`, `move_to_pose`, `propose_obb_grasps`), coordinates, or `t_cause`/`t_now`. Use natural physical robotic manipulation language only.
7. **Factual Precedence Rule (CRITICAL)**: Stay 100% faithful to the actual verified `clean_tool_trace`. If any advisory action in the upstream diagnosis conflicts with or goes beyond `clean_tool_trace`, you MUST treat `clean_tool_trace` as the SOLE ground truth of what corrective action is executed. NEVER mention, imply, or fabricate any action that did not actually happen in `clean_tool_trace` (e.g., never mention re-grasping, releasing and re-grabbing, re-seating in the gripper, or retracting an arm unless that exact action is present in `clean_tool_trace`).
8. Keep it concise, grounded, and calm: 1–3 sentences total, around 25–65 words."""


_FORBIDDEN_PATTERNS: List[Tuple[str, str]] = [
    (r"[\[\]]", "contains square brackets []"),
    (r"->|→", "contains arrow -> or →"),
    (r"\(\d+\)", "contains parenthesized numbering (1)/(2)/(3)"),
    (r"[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?", "contains raw coordinates"),
    (r"(?:^|\n)\s*[-*•]\s+", "contains bullet list"),
    (r"(?:^|\s)\d+\.\s+", "contains numbered list"),
    (
        r"\b(?:visual anomaly|counterfactual|preventive action|diagnosis|recovery(?:\s+direction)?|observation|note|rationale|summary|step \d+|plan)\s*:",
        "contains section header label",
    ),
    (
        r"\b(?:place_object|grasp_object|move_to_pose|move_by_displacement|back_to_origin|set_gripper|"
        r"propose_obb_grasps|propose_reorient_handover|propose_pull_closer|align_ee_for_object_target|"
        r"preview_grasp_candidates|compute_geometry|get_object_details|get_scene_state|rollback|declare_infeasible|"
        r"t_cause|t_now|check_success|settled_check_success|grippers_clear_of_objects|up_z_vs_init|"
        r"functional_point(?:_id)?|contact_point(?:_id)?|target_pose|clean_tool_trace|inplace_recovery|causal_prevention)\b",
        "leaks internal tool or variable name",
    ),
]


def validate_think_sentence(text: str) -> Tuple[bool, List[str]]:
    """Strictly verify natural prose style redlines on `<think>...</think>`."""
    errors: List[str] = []
    s = (text or "").strip()
    if not (s.startswith("<think>") and s.endswith("</think>")):
        errors.append("must start with <think> and end with </think>")
        return False, errors
    inner = s[len("<think>") : -len("</think>")].strip()
    if not inner:
        errors.append("empty content inside <think>")
        return False, errors
    if "<think>" in inner or "</think>" in inner:
        errors.append("nested <think> tags")
    if "\n" in inner:
        errors.append("contains line breaks (must be single smooth paragraph)")
    for pat, msg in _FORBIDDEN_PATTERNS:
        if re.search(pat, inner, flags=re.IGNORECASE):
            errors.append(msg)
    # Count sentences roughly (do not split on decimal points like 0.5)
    sents = [x.strip() for x in re.split(r"(?<!\d)[.!?]+(?!\d)", inner) if x.strip()]
    if len(sents) < 1 or len(sents) > 4:
        errors.append(f"sentence count {len(sents)} outside 1–4 range")
    words = inner.split()
    if len(words) < 12 or len(words) > 95:
        errors.append(f"word count {len(words)} outside 12–95 range")
    return len(errors) == 0, errors


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(payload: Any, path: Path) -> None:
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def summarize_clean_tool_trace(clean_tool_trace: List[Dict[str, Any]], include_coordinates: bool = True) -> str:
    """Create a concise human- and LLM-readable summary of the pruned waste-free action sequence."""
    parts: List[str] = []
    for entry in clean_tool_trace:
        name = str(entry.get("tool_name", ""))
        args = entry.get("args") or {}
        arm = args.get("arm", "")
        if name == "grasp_object":
            oid = args.get("object_id", "object")
            is_obb = args.get("grasp_pose_xyz_wxyz") is not None or args.get("pre_grasp_pose_xyz_wxyz") is not None
            lift_dz = _safe_float(args.get("lift_dz"), 0.0)
            grasp_kind = "uses an explicit OBB grasp on" if is_obb else "grasps"
            lift_str = " and lifts it to verify pickup" if lift_dz > 0.0 else ""
            parts.append(f"{arm} arm {grasp_kind} {oid}{lift_str}")
        elif name == "place_object":
            oid = args.get("object_id", "object")
            is_open = bool(args.get("is_open", True)) if args.get("is_open") is not None else True
            constrain = args.get("constrain", "auto")
            fp_id = args.get("functional_point_id")
            retreat_dis = _safe_float(args.get("retreat_dis"), 0.0)
            mode = "aligns & seats" if (constrain == "align" or fp_id is not None) else "sets down"
            pose = args.get("target_pose")
            coord_str = ""
            if include_coordinates and isinstance(pose, (list, tuple)) and len(pose) >= 3:
                coord_str = f" at world position ({_safe_float(pose[0]):.3f}, {_safe_float(pose[1]):.3f}, {_safe_float(pose[2]):.3f})"
            target_oid = args.get("target_object_id")
            if target_oid is not None:
                target = f" at destination {target_oid} attachment point {args.get('target_functional_point_id')}" + coord_str
            else:
                target = coord_str if coord_str else " at the target support pose"
            alignment = f" using alignment point {fp_id}" if fp_id is not None else " using the object origin"
            if is_open:
                rel = "releases and retreats" if retreat_dis > 0.0 else "and releases"
            else:
                rel = "while holding"
            parts.append(f"{arm} arm {mode} {oid}{target}{alignment} {rel}")
        elif name == "back_to_origin":
            parts.append(f"{arm} arm retracts to home pose")
        elif name == "move_by_displacement":
            dx = _safe_float(args.get("dx"), 0.0)
            dy = _safe_float(args.get("dy"), 0.0)
            dz = _safe_float(args.get("dz"), 0.0)
            axis = args.get("move_axis", "world")
            if include_coordinates:
                parts.append(f"{arm} arm translates ({dx:+.2f},{dy:+.2f},{dz:+.2f}m, {axis})")
            else:
                dirs: List[str] = []
                if dz > 0.015:
                    dirs.append("retracts along the wrist" if axis == "arm" else "lifts upward")
                elif dz < -0.015:
                    dirs.append("advances along the wrist" if axis == "arm" else "lowers downward")
                if abs(dx) > 0.015 or abs(dy) > 0.015:
                    dirs.append("shifts laterally")
                motion = " and ".join(dirs) if dirs else "makes a small position adjustment"
                parts.append(f"{arm} arm {motion}")
        elif name == "move_to_pose":
            tp = args.get("target_pose")
            if include_coordinates and isinstance(tp, (list, tuple)) and len(tp) >= 3:
                parts.append(f"{arm} arm moves to pose ({_safe_float(tp[0]):.2f},{_safe_float(tp[1]):.2f},{_safe_float(tp[2]):.2f})")
            else:
                parts.append(f"{arm} arm repositions to a target pose")
        elif name == "set_gripper":
            val = _safe_float(args.get("target_pos"), 1.0)
            parts.append(f"{arm} gripper {'opens' if val >= 0.5 else 'closes'} ({val:.1f})" if include_coordinates else f"{arm} gripper {'opens' if val >= 0.5 else 'closes'}")
        else:
            parts.append(f"{name}({arm})")
    return "; ".join(parts)


def _call_synth_api(
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    max_tokens: int = 8192,
    max_retries: int = 5,
) -> Tuple[str, Dict[str, Any], float]:
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": 0.2,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    last_err: Optional[Exception] = None
    for attempt in range(1, max_retries + 1):
        t0 = time.perf_counter()
        try:
            with requests.post(endpoint, headers=headers, json=payload, timeout=(20, 180), stream=True) as resp:
                check_model_response(resp)
                parts: List[str] = []
                reasoning_parts: List[str] = []
                finish_reason: Optional[str] = None
                usage: Dict[str, Any] = {}
                saw_sse_data = False
                for raw in resp.iter_lines(decode_unicode=True):
                    if not raw:
                        continue
                    line = raw.strip()
                    if not line.startswith("data:"):
                        continue
                    saw_sse_data = True
                    data_str = line[5:].strip()
                    if data_str == "[DONE]":
                        break
                    chunk = json.loads(data_str)
                    if chunk.get("error"):
                        raise RuntimeError(f"Model gateway stream error: {str(chunk['error'])[:200]}")
                    if chunk.get("usage"):
                        usage = chunk["usage"]
                    choices = chunk.get("choices") or []
                    if choices:
                        c0 = choices[0]
                        if c0.get("finish_reason"):
                            finish_reason = c0["finish_reason"]
                        delta = c0.get("delta") or {}
                        if delta.get("reasoning_content"):
                            reasoning_parts.append(str(delta["reasoning_content"]))
                        if delta.get("content"):
                            parts.append(str(delta["content"]))
            if not saw_sse_data or (not parts and not reasoning_parts and finish_reason is None):
                raise RuntimeError("Empty or non-SSE 200 response from model gateway")
            if finish_reason == "length" and not parts:
                print(f"  [ThinkSynth WARN] truncated (length) with empty content (model={model})", flush=True)
            return "".join(parts).strip(), usage, time.perf_counter() - t0
        except Exception as exc:
            if (
                isinstance(exc, requests.HTTPError)
                and exc.response is not None
                and 400 <= exc.response.status_code < 500
                and exc.response.status_code != 429
            ):
                raise
            last_err = exc
            retry_after = float(getattr(exc, "retry_after_s", 0.0) or 0.0)
            if retry_after > 300.0:
                raise RuntimeError(f"Think synthesizer gateway retry_after_s={retry_after:.0f}s exceeds 300s cap") from exc
            wait = min(300.0, max(retry_after, min(25.0, 2.0 * (2 ** (attempt - 1)))))
            if attempt < max_retries:
                time.sleep(wait + random.uniform(0.1, 1.2))
    raise RuntimeError(f"Think synthesizer API failed after {max_retries} attempts: {last_err}")


def synthesize_one_sample(
    sample_entry: Dict[str, Any],
    rollout_dir: Path,
    inspector_by_ep: Dict[str, Dict[str, Any]],
    output_dir: Path,
    base_url: str,
    api_key: str,
    model: str,
) -> Dict[str, Any]:
    ep_name = sample_entry["episode_name"]
    track = sample_entry["track"]
    t_start = int(sample_entry["t_start"])
    sample_dir = output_dir / ep_name / track
    result_path = sample_dir / "result.json"
    traj_path = sample_dir / "rescue_traj.pt"
    ep_dir = rollout_dir / ep_name

    res_data = json.loads(result_path.read_text(encoding="utf-8"))
    insp = inspector_by_ep.get(ep_name) or {}
    clean_trace = res_data.get("clean_tool_trace") or []
    trace_summary = summarize_clean_tool_trace(clean_trace, include_coordinates=True)
    prompt_trace_summary = summarize_clean_tool_trace(clean_trace, include_coordinates=False)

    # 1. Build & verify causal visual context metadata via `etude.progress` subsystem
    ctx_spec = build_causal_visual_context_spec(
        episode_dir=ep_dir,
        track=track,
        t_start=t_start,
        rescue_traj_path=traj_path if traj_path.exists() else None,
        verify_frames=True,
    )

    # 2. Synthesize natural-language `<think>...</think>` strictly aligned with clean_tool_trace
    cp = insp.get("causal_path") or {}
    rp = insp.get("recovery_path") or {}
    if track == "causal_prevention":
        diag_block = (
            f"Failure mechanism: {cp.get('failure_mechanism', 'unknown')}\n"
            f"Observed visual/action evidence: {cp.get('evidence_summary', '')}\n"
            f"Upstream causal notes: {cp.get('counterfactual_think', '')}"
        )
    else:
        diag_block = (
            f"Current failure-state rationale: {rp.get('recovery_rationale', '')}\n"
            f"Upstream recovery notes: {rp.get('recovery_think', '')}"
        )

    user_prompt = (
        f"Task instruction: \"{res_data.get('instruction', '')}\"\n"
        f"Track: `{track}`\n"
        f"{diag_block}\n\n"
        f"Verified waste-free corrective actions actually executed ({len(clean_trace)} steps):\n"
        f"{prompt_trace_summary}\n\n"
        "Use the executed placement and functional-point information for the corrective action. "
        "Mention a support surface only if the evidence establishes it. Never copy numerical coordinates into the thought.\n"
        f"Write the final natural-language `<think>...</think>` now (1–3 smooth sentences, ZERO brackets, ZERO arrows, ZERO numbering, ZERO labels, ZERO tool names)."
    )

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": SYNTH_SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    think_text = ""
    valid = False
    val_errors: List[str] = []
    total_sec = 0.0
    total_tok = 0
    for regen_idx in range(1, 5):
        raw_out, usage, sec = _call_synth_api(base_url, api_key, model, messages)
        total_sec += sec
        total_tok += int((usage or {}).get("total_tokens", 0) or 0)
        # Extract <think>...</think> if model accidentally added whitespace
        m = re.search(r"<think>.*?</think>", raw_out, flags=re.DOTALL)
        cand = m.group(0).strip() if m else raw_out.strip()
        # Normalize internal newlines/multi-spaces
        if cand.startswith("<think>") and cand.endswith("</think>"):
            inner_clean = re.sub(r"\s+", " ", cand[len("<think>") : -len("</think>")]).strip()
            cand = f"<think>{inner_clean}</think>"
        valid, val_errors = validate_think_sentence(cand)
        think_text = cand
        if valid:
            break
        messages.append({"role": "assistant", "content": raw_out})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Style validation FAILED: {'; '.join(val_errors)}. "
                    "Rewrite strictly as 1–3 smooth natural English sentences inside `<think>...</think>` "
                    "with ZERO brackets, ZERO arrows, ZERO numbering, ZERO labels, and ZERO tool/code names."
                ),
            }
        )

    if not valid:
        raise RuntimeError(f"Failed style validation for {ep_name}/{track}: {val_errors} | text={think_text}")

    # 3. Persist to ALL 3 locations: result.json, rescue_traj.pt, and return index entry
    res_data["think_sentence"] = think_text
    res_data["causal_visual_context_spec"] = ctx_spec
    res_data["clean_tool_trace_summary"] = trace_summary
    _atomic_write_text(result_path, json.dumps(res_data, indent=2, ensure_ascii=False))

    if traj_path.exists():
        traj_payload = torch.load(traj_path, map_location="cpu", weights_only=False)
        traj_payload["think_sentence"] = think_text
        traj_payload["causal_visual_context_spec"] = ctx_spec
        traj_payload["clean_tool_trace_summary"] = trace_summary
        _atomic_torch_save(traj_payload, traj_path)

    print(
        f"  [ThinkSynth OK] {ep_name} | {track} | ctx={ctx_spec['mode']}({ctx_spec['num_frames']}f, ver={ctx_spec['verified']}) | "
        f"{total_sec:.1f}s | {think_text}",
        flush=True,
    )
    return {
        "episode_name": ep_name,
        "task_name": res_data.get("task_name"),
        "seed": res_data.get("seed"),
        "instruction": res_data.get("instruction"),
        "track": track,
        "t_start": t_start,
        "clean_steps": int(res_data.get("clean_steps", 0)),
        "recorded_frames": int(res_data.get("recorded_frames", 0)),
        "causal_visual_context_spec": ctx_spec,
        "think_sentence": think_text,
        "clean_tool_trace_summary": trace_summary,
        "preview_video": res_data.get("preview_video_path"),
        "rescue_traj_path": res_data.get("saved_traj_path"),
        "synth_tokens": total_tok,
        "synth_sec": round(total_sec, 2),
    }


def synthesize_all(
    rollout_dir: Path,
    inspector_summary_path: Path,
    rua_output_dir: Path,
    api_config_path: Path = ETUDE_ROOT / "configs/api.yaml",
    model: str = "deepseek-flash",
    max_workers: int = 5,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    rollout_dir = Path(rollout_dir).resolve()
    rua_output_dir = Path(rua_output_dir).resolve()
    rua_summary = json.loads((rua_output_dir / "rua_summary.json").read_text(encoding="utf-8"))
    insp_summary = json.loads(Path(inspector_summary_path).read_text(encoding="utf-8"))
    inspector_by_ep = {e["episode_name"]: e for e in insp_summary["episodes"]}

    with open(api_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    prov_name = cfg.get("default_provider") or next(iter(cfg["providers"].keys()))
    prov = cfg["providers"][prov_name]
    base_url = str(prov["base_url"]).rstrip("/")
    api_key = str(prov["api_key"])
    resolved_model = str(model or prov["model"])

    golden = [r for r in rua_summary.get("results", []) if r.get("hard_gate_passed")]
    print(f"[ThinkSynth] Synthesizing `<think>` + Progress context for {len(golden)} golden samples (workers={max_workers})...", flush=True)

    entries: List[Dict[str, Any]] = []
    failed_samples: List[Dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=min(max_workers, max(1, len(golden)))) as pool:
        fut_map = {
            pool.submit(
                synthesize_one_sample,
                sample_entry=g,
                rollout_dir=rollout_dir,
                inspector_by_ep=inspector_by_ep,
                output_dir=rua_output_dir,
                base_url=base_url,
                api_key=api_key,
                model=resolved_model,
            ): g
            for g in golden
        }
        for fut in as_completed(fut_map):
            sample = fut_map[fut]
            try:
                entries.append(fut.result())
            except Exception as exc:
                err_rec = {
                    "episode_name": sample.get("episode_name"),
                    "track": sample.get("track"),
                    "error": f"{type(exc).__name__}: {exc}",
                }
                failed_samples.append(err_rec)
                print(
                    f"  [ThinkSynth FAIL] {err_rec['episode_name']} | {err_rec['track']} | {err_rec['error']}",
                    flush=True,
                )

    entries.sort(key=lambda x: (x["track"], x["episode_name"]))
    failed_samples.sort(key=lambda x: (str(x.get("track")), str(x.get("episode_name"))))
    index_payload = {
        "model": resolved_model,
        "num_golden_samples": len(entries),
        "num_failed": len(failed_samples),
        "num_track1": sum(1 for e in entries if e["track"] == "causal_prevention"),
        "num_track2": sum(1 for e in entries if e["track"] == "inplace_recovery"),
        "all_style_validated": len(failed_samples) == 0,
        "all_contexts_verified": all(bool(e["causal_visual_context_spec"].get("verified")) for e in entries),
        "total_wall_sec": round(time.perf_counter() - t0, 2),
        "samples": entries,
        "failed_samples": failed_samples,
    }
    out_path = rua_output_dir / "think_index.json"
    _atomic_write_text(out_path, json.dumps(index_payload, indent=2, ensure_ascii=False))
    print(f"[ThinkSynth DONE] Wrote {len(entries)} samples (failed={len(failed_samples)}) -> {out_path} in {index_payload['total_wall_sec']}s", flush=True)
    return index_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Task-Agnostic Natural-Language <think> Synthesizer & Index Exporter")
    parser.add_argument("--rollout-dir", type=str, required=True)
    parser.add_argument("--inspector-summary", type=str, required=True)
    parser.add_argument("--rua-output-dir", type=str, required=True)
    parser.add_argument("--api-config", type=str, default=str(ETUDE_ROOT / "configs/api.yaml"))
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--max-workers", type=int, default=5)
    args = parser.parse_args()

    synthesize_all(
        rollout_dir=Path(args.rollout_dir),
        inspector_summary_path=Path(args.inspector_summary),
        rua_output_dir=Path(args.rua_output_dir),
        api_config_path=Path(args.api_config),
        model=args.model,
        max_workers=args.max_workers,
    )


if __name__ == "__main__":
    main()
