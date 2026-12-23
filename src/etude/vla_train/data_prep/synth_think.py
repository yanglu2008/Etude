"""Batch synthesize visually-grounded, multi-variant natural counterfactual `<think>...</think>`
for Pass-2-verified `causal_prevention` golden rescues.

Key properties:
  - 100% read-only with respect to upstream `step1_rollout`, `step2_inspector`, and `step3_causal_prevention`
    (never mutates upstream `.pt` or `.json` files).
  - 100% task-agnostic (zero hardcoded task names or object names).
  - Visually grounded: attaches the actual `t_start` head RGB image (`observations/turn00_takeover.jpg` /
    `turn00_init.jpg` / fallback frame 0 of `rescue_traj.pt`) alongside a concise `t_start` privileged
    scene summary, upstream counterfactual failure context, and the verified RUA `clean_tool_trace`.
  - Independent multi-variant sampling: makes `K` separate VLM API calls per episode at configurable
    `--temperature` (default `0.75`) so `think_variants` captures genuine linguistic diversity.
"""

from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import requests
import torch
import yaml
from PIL import Image

from etude.serving.rua_api import load_rua_api_keys
from etude.serving.vlm_http import check_model_response

ETUDE_ROOT = Path(__file__).resolve().parents[4]

VISUALLY_GROUNDED_SYNTH_SYSTEM_PROMPT = """You are a robotics training-data writer crafting concise, natural inner thoughts (`<think>...</think>`) for a Vision-Language-Action (VLA) policy at a pre-failure intervention frame.

## What You Receive
1. The live head-camera image captured RIGHT NOW, BEFORE any failure occurs.
2. A concise summary of the live scene state RIGHT NOW (which arm/gripper is open or closed, which object is held or contacted, object orientations and contacts).
3. The task instruction.
4. Upstream failure-risk notes explaining ONLY what WOULD go wrong physically if execution continues unchanged (this failure has NOT happened yet in the image).
5. The verified clean corrective action sequence that actually succeeded from this exact live state.

## Goal
Write 1 to 2 smooth, natural English sentences wrapped ONLY in `<think>...</think>`, strictly around 18 to 45 words total, that naturally weave together:
1. The immediate visual/contact issue visible RIGHT NOW in the attached image and live scene state (never claim a future drop or collision has already occurred).
2. The brief physical consequence if the robot continues unchanged.
3. The exact immediate preventive corrective action matching the verified clean action sequence.

## STRICT FACTUAL & FORMATTING REDLINES (ZERO TOLERANCE)
1. Output ONLY `<think>...</think>` with NO extra prose outside the tags and NO line breaks inside.
2. **Exact Arm Fidelity**: Match the exact left/right arm(s) in the live scene state and verified action sequence. NEVER swap left and right arms, and NEVER mention an idle unused arm unless it acts in the verified action sequence.
3. **Strict Action Fidelity**: Treat the verified clean action sequence as the SOLE ground truth of what preventive motion is taken. NEVER contradict it (for example, never say "keep closed and lift" if the sequence opens the gripper first, and NEVER write a self-contradiction like "closing now would pinch/miss ... so I should close the gripper" — when the sequence re-grasps an object, state clearly that the arm re-centers or repositions first before grasping), NEVER invent unexecuted actions, and NEVER describe already-completed stages as still pending.
4. **Natural Idiomatic Phrasing**: Paraphrase the corrective action smoothly to match the physical manipulation in the task instruction (rather than parroting stiff log phrases like "align and place ... then release and retreat" or "shifts laterally" verbatim).
5. **Natural Visual Object Names**: Refer to objects naturally by visible appearance/name (matching the task instruction and scene), NEVER by raw simulator IDs like `block1`, `block2`, or `block3`.
6. **Zero Technical Artifacts**: NEVER use square brackets `[]`, arrows `->`/`→`, colons `:`, numbering (`(1)`, `1.`), bullet points, coordinates, step numbers, or simulator/tool/field names.
7. Keep it crisp, calm, and grounded: 1–2 natural sentences, ~18–45 words."""

# Independent, 100% task-agnostic phrasing lenses so K=4 independent calls produce genuinely varied syntax
VARIANT_STYLE_LENSES: Tuple[str, ...] = (
    "Phrasing lens: concise first-person assessment (2 sentences; state what you see now and the risk, then say what 'I should' or 'I will' do next in natural task wording).",
    "Phrasing lens: risk-first counterfactual framing (2 sentences; open with what would go wrong if execution continues from this pose, then state the exact corrective motion naturally without repeating log wording).",
    "Phrasing lens: single flowing cause-and-effect sentence (1 smooth sentence combining the current contact/alignment cue, the physical risk if unchanged, and the immediate corrective action).",
    "Phrasing lens: direct operational coaching voice (2 short sentences; note the live visual cue and hazard, then state the preventive sequence cleanly using direct verbs like guide, ease, center, or lift).",
)

DESCRIPTIVE_SYSTEM_PROMPT = """You are a robotics training-data writer crafting concise descriptive action thoughts (`<think>...</think>`) for an ablation baseline.

## Goal
Given the live head-camera image, live scene state, task instruction, and verified clean corrective robot actions, write 1–2 smooth natural English sentences wrapped ONLY in `<think>...</think>` describing ONLY the immediate corrective action to take next (do NOT speculate about counterfactual consequences).

## STRICT FORMATTING REDLINES
1. Output ONLY `<think>...</think>` with NO extra prose outside the tags and NO line breaks inside.
2. Match the exact left/right arm(s) and actions in the verified action sequence; use natural visual object names (no raw IDs like `block1`/`block2`/`block3`).
3. NEVER use brackets `[]`, arrows `->`/`→`, colons `:`, numbering, bullets, coordinates, step numbers, or simulator tool names.
4. Keep it concise: 1–2 sentences, 18–45 words."""


_FORBIDDEN_PATTERNS: List[Tuple[str, str]] = [
    (r"[\[\]]", "contains square brackets []"),
    (r"->|→", "contains arrow -> or →"),
    (r":", "contains colon"),
    (r"\(\d+\)", "contains parenthesized numbering"),
    (r"[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?\s*,\s*[-+]?\d+(?:\.\d+)?", "contains raw coordinates"),
    (r"(?:^|\n)\s*[-*•]\s+", "contains bullet list"),
    (r"(?:^|\s)\d+\.\s+", "contains numbered list"),
    (r"\b(?:block|cube|obj|object|box|item|cup|mug|rack)_?\d+\b", "leaks raw indexed simulator object ID"),
    (
        r"\b(?:place_object|grasp_object|move_to_pose|move_by_displacement|back_to_origin|set_gripper|"
        r"propose_obb_grasps|propose_reorient_handover|propose_pull_closer|align_ee_for_object_target|"
        r"preview_grasp_candidates|compute_geometry|get_object_details|get_scene_state|rollback|declare_infeasible|"
        r"t_cause|t_now|t_start|check_success|settled_check_success|grippers_clear_of_objects|up_z_vs_init|"
        r"functional_point(?:_id)?|contact_point(?:_id)?|target_pose|clean_tool_trace|inplace_recovery|"
        r"causal_prevention|attachment\s+point|alignment\s+point|functional\s+point|world\s+position|obb|step\s+\d+)\b",
        "leaks internal simulator/tool/prompt term",
    ),
]


def _atomic_write_text(path: Path, text: str) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _safe_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        return float(val)
    except (TypeError, ValueError):
        return default


def _rgb_to_color_name(rgb: Any) -> Optional[str]:
    """Generic RGB-to-basic-color helper for saturated solid-colored simulation actors."""
    if not isinstance(rgb, (list, tuple)) or len(rgb) < 3:
        return None
    r, g, b = _safe_float(rgb[0]), _safe_float(rgb[1]), _safe_float(rgb[2])
    mx, mn = max(r, g, b), min(r, g, b)
    if (mx - mn) < 0.35:
        return None  # neutral white/gray/black — skip color prefix
    if r >= 0.7 and g < 0.35 and b < 0.35:
        return "red"
    if g >= 0.7 and r < 0.35 and b < 0.35:
        return "green"
    if b >= 0.7 and r < 0.35 and g < 0.35:
        return "blue"
    if r >= 0.7 and g >= 0.7 and b < 0.35:
        return "yellow"
    if r >= 0.7 and 0.3 <= g < 0.7 and b < 0.35:
        return "orange"
    if g >= 0.7 and b >= 0.7 and r < 0.35:
        return "cyan"
    if r >= 0.5 and b >= 0.5 and g < 0.35:
        return "purple"
    return None


def _build_object_label_map(scene_state: Optional[Dict[str, Any]]) -> Dict[str, str]:
    """Build a 100% task-agnostic map from simulator object_id to natural visual phrase."""
    if not scene_state or not isinstance(scene_state.get("objects"), dict):
        return {}
    label_map: Dict[str, str] = {}
    for oid, oinfo in scene_state["objects"].items():
        if not isinstance(oinfo, dict):
            label_map[oid] = str(oid).replace("_", " ")
            continue
        color = _rgb_to_color_name(oinfo.get("solid_color_rgb"))
        base = re.sub(r"[_\d]+$", "", str(oid)).replace("_", " ").strip() or str(oid).replace("_", " ")
        if color and re.search(r"\d+$", str(oid)):
            label_map[oid] = f"the {color} {base}"
        elif color and base not in color:
            label_map[oid] = f"the {color} {base}"
        else:
            label_map[oid] = f"the {str(oid).replace('_', ' ')}"
    return label_map


def _extract_t_start_scene_state(sample_dir: Path) -> Optional[Dict[str, Any]]:
    """Read the initial takeover privileged scene state JSON from `conversation_trace.json` (read-only)."""
    conv_path = sample_dir / "conversation_trace.json"
    if not conv_path.is_file():
        return None
    try:
        conv = json.loads(conv_path.read_text(encoding="utf-8"))
        turns = conv.get("turns") or []
        if not turns:
            return None
        t0_text = str(turns[0].get("text", ""))
        m = re.search(r"## Initial Privileged Scene State\s*```json\s*(\{.*?\})\s*```", t0_text, flags=re.DOTALL)
        if not m:
            return None
        return json.loads(m.group(1))
    except Exception:
        return None


def _orientation_desc(up_z: float) -> str:
    if up_z >= 0.85:
        return "upright"
    if up_z >= 0.35:
        return "tilted"
    if up_z > -0.35:
        return "sideways/horizontal"
    return "inverted"


def _summarize_t_start_scene_state(
    scene_state: Optional[Dict[str, Any]],
    label_map: Dict[str, str],
) -> Tuple[str, Set[str]]:
    """Produce a concise, coordinate-free, 100% task-agnostic summary of the live `t_start` scene state.

    Also returns the set of arms (`left`/`right`) that are currently grasping or touching any object.
    """
    if not scene_state:
        return "Live scene state JSON unavailable; rely on the attached head-camera image.", set()

    def _lbl(oid: str) -> str:
        return label_map.get(oid, f"the {str(oid).replace('_', ' ')}")

    lines: List[str] = []
    active_arms: Set[str] = set()
    robot = scene_state.get("robot") or {}
    for arm in ("left", "right"):
        rinfo = robot.get(arm) or {}
        if not rinfo:
            continue
        is_open = bool(rinfo.get("is_open", False))
        is_close = bool(rinfo.get("is_close", False))
        grip_state = "open" if is_open else ("closed" if is_close else "partially open")
        grasped = [_lbl(o) for o in (rinfo.get("grasped_objects") or [])]
        f_contacts = rinfo.get("finger_contacts") or {}
        touched = [f"{_lbl(o)} ({cnt} finger{'s' if int(cnt) != 1 else ''})" for o, cnt in f_contacts.items()]
        if grasped or touched:
            active_arms.add(arm)
        parts = [f"gripper {grip_state}"]
        if grasped:
            parts.append(f"holding {', '.join(grasped)}")
        elif touched:
            parts.append(f"touching {', '.join(touched)} without holding")
        else:
            parts.append("not touching any object (idle/clear)")
        lines.append(f"- {arm.capitalize()} arm: {'; '.join(parts)}.")

    table_z = _safe_float(scene_state.get("table_surface_z"), 0.74)
    objects = scene_state.get("objects") or {}
    for oid, oinfo in objects.items():
        if not isinstance(oinfo, dict):
            continue
        up_z = _safe_float(oinfo.get("up_z_vs_init"), 1.0)
        ori = _orientation_desc(up_z)
        contacts = oinfo.get("contacts") or {}
        on_table = bool(contacts.get("table", False))
        pose = oinfo.get("pose_xyz_wxyz") or []
        bbox_min = (oinfo.get("bbox_world") or {}).get("min") or []
        z_bottom = _safe_float(bbox_min[2], _safe_float(pose[2], table_z)) if len(bbox_min) >= 3 else _safe_float(pose[2] if len(pose) >= 3 else table_z)
        elevated = (not on_table) and ((z_bottom - table_z) > 0.03)
        other_objs = [_lbl(x) for x in (contacts.get("other_objects") or [])]
        grip_bits: List[str] = []
        if contacts.get("left_gripper"):
            grip_bits.append("left gripper")
            active_arms.add("left")
        if contacts.get("right_gripper"):
            grip_bits.append("right gripper")
            active_arms.add("right")

        desc_bits = [ori]
        if on_table:
            desc_bits.append("resting on the table")
        elif elevated:
            desc_bits.append("lifted above the table")
        if other_objs:
            desc_bits.append(f"in contact with {', '.join(other_objs)}")
        if grip_bits:
            desc_bits.append(f"contacted by {' and '.join(grip_bits)}")
        lines.append(f"- Object {_lbl(oid)}: {', '.join(desc_bits)}.")

    return "\n".join(lines), active_arms


def _strip_upstream_advisory_action(cf_notes: str) -> str:
    """Keep ONLY the current-pose and counterfactual-risk sentences from upstream inspector notes.

    Strips speculative advisory sentences ('Preventive action: ...', 'The preventive action is ...', etc.)
    written before RUA ran, so they can never contradict the verified `clean_tool_trace`.
    """
    text = re.sub(r"\s+", " ", (cf_notes or "").strip())
    if not text:
        return ""
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+(?=[A-Z])", text) if s.strip()]
    advisory_re = re.compile(
        r"^(?:the\s+)?(?:preventive|corrective|recommended)\s+(?:action|fix|step|plan|move|motion)\b|"
        r"^(?:instead|to\s+prevent\s+this|to\s+avoid\s+this|correction|fix|action)\b[:,\s]|"
        r"\bpreventive\s+action\s*(?:is|:)",
        flags=re.IGNORECASE,
    )
    kept: List[str] = []
    semicolon_advisory_re = re.compile(
        r";\s*(?:instead\b|rather,\s*|the\s+(?:arm|robot|gripper|policy)\s+(?:should|must|needs)\b|"
        r"(?:the\s+)?(?:preventive|corrective)\b|so\s+the\s+(?:arm|robot|gripper)\s+(?:should|must)\b).*$",
        flags=re.IGNORECASE,
    )
    for sent in sents:
        if advisory_re.search(sent):
            break
        cleaned_sent = semicolon_advisory_re.sub(".", sent).strip()
        if cleaned_sent:
            kept.append(cleaned_sent)
    return " ".join(kept) if kept else (sents[0] if sents else "")


def summarize_clean_trace_natural(
    clean_tool_trace: Sequence[Dict[str, Any]],
    label_map: Dict[str, str],
    table_z: float = 0.74,
    initial_gripper_vals: Optional[Dict[str, float]] = None,
) -> Tuple[str, Set[str]]:
    """Summarize verified RUA `clean_tool_trace` into accurate, state-aware, coordinate-free English steps.

    Tracks each arm's gripper opening relative to its live `t_start` value so gradual releases
    (e.g. `0.0 -> 0.3 -> 0.55 -> 0.7 -> 1.0`) are accurately reported as gradual opening, never closing,
    and coalesces repetitive adjacent micro-steps on the same arm.
    """

    def _lbl(oid: Any) -> str:
        s = str(oid or "object")
        return label_map.get(s, f"the {s.replace('_', ' ')}")

    cur_grip: Dict[str, float] = {
        "left": _safe_float((initial_gripper_vals or {}).get("left"), 1.0),
        "right": _safe_float((initial_gripper_vals or {}).get("right"), 1.0),
    }

    # Build structured step events first so we can coalesce consecutive partial opens / displacements cleanly
    events: List[Tuple[str, str, str]] = []  # (arm, kind, description)
    trace_arms: Set[str] = set()

    for entry in clean_tool_trace:
        name = str(entry.get("tool_name", ""))
        args = entry.get("args") or {}
        arm = str(args.get("arm", "")).strip().lower()
        if arm in ("left", "right"):
            trace_arms.add(arm)
        arm_str = f"{arm} arm" if arm else "arm"
        g_str = f"{arm} gripper" if arm else "gripper"

        if name == "grasp_object":
            obj = _lbl(args.get("object_id", "object"))
            lift_dz = _safe_float(args.get("lift_dz"), 0.0)
            lift_str = " and lifts it" if lift_dz > 0.0 else ""
            events.append(
                (arm, "grasp", f"{arm_str} re-centers and re-approaches {obj} for a secure centered grasp{lift_str}")
            )
            if arm in cur_grip:
                cur_grip[arm] = 0.0
        elif name == "place_object":
            obj = _lbl(args.get("object_id", "object"))
            is_open = bool(args.get("is_open", True)) if args.get("is_open") is not None else True
            constrain = str(args.get("constrain", "auto"))
            fp_id = args.get("functional_point_id")
            retreat_dis = _safe_float(args.get("retreat_dis"), 0.0)
            target_oid = args.get("target_object_id")
            pose = args.get("target_pose")
            verb = "aligns and seats" if (constrain == "align" or fp_id is not None) else "places"
            if target_oid is not None:
                tgt_str = f" onto {_lbl(target_oid)}"
            elif isinstance(pose, (list, tuple)) and len(pose) >= 3 and (_safe_float(pose[2], table_z) - table_z) < 0.12:
                tgt_str = " down on the table"
            else:
                tgt_str = " at the target support location"
            if is_open:
                rel = ", then opens and pulls clear" if retreat_dis > 0.0 else " and releases"
            else:
                rel = " while keeping hold of it"
            events.append((arm, "place", f"{arm_str} {verb} {obj}{tgt_str}{rel}"))
            if arm in cur_grip and is_open:
                cur_grip[arm] = 1.0
        elif name == "back_to_origin":
            events.append((arm, "retract", f"{arm_str} retracts back to its home position"))
        elif name == "move_by_displacement":
            dx = _safe_float(args.get("dx"), 0.0)
            dy = _safe_float(args.get("dy"), 0.0)
            dz = _safe_float(args.get("dz"), 0.0)
            axis = str(args.get("move_axis", "world"))
            dirs: List[str] = []
            if dz > 0.015:
                dirs.append("retracts along the wrist" if axis == "arm" else "lifts upward")
            elif dz > 0.002:
                dirs.append("eases slightly upward")
            elif dz < -0.015:
                dirs.append("advances along the wrist" if axis == "arm" else "lowers downward")
            if abs(dx) > 0.015 or abs(dy) > 0.015:
                dirs.append("clears to the side")
            motion = " and ".join(dirs) if dirs else "makes a slight adjustment"
            # Coalesce consecutive displacements on the same arm
            if events and events[-1][0] == arm and events[-1][1] == "move":
                prev_desc = events[-1][2]
                if "lifts upward" in prev_desc and "clears to the side" in motion:
                    events[-1] = (arm, "move", f"{arm_str} lifts upward and clears to the side")
                elif motion not in prev_desc:
                    events[-1] = (arm, "move", f"{prev_desc}, then {motion}")
            else:
                events.append((arm, "move", f"{arm_str} {motion}"))
        elif name == "move_to_pose":
            events.append((arm, "move_pose", f"{arm_str} repositions carefully for alignment"))
        elif name == "set_gripper":
            val = _safe_float(args.get("target_pos"), 1.0)
            prev_val = cur_grip.get(arm, 1.0 if val < 0.5 else 0.0)
            if val > prev_val + 0.05:
                if val < 0.85:
                    if events and events[-1][0] == arm and events[-1][1] == "grip_partial_open":
                        events[-1] = (arm, "grip_partial_open", f"{g_str} gradually opens wider")
                    else:
                        events.append((arm, "grip_partial_open", f"{g_str} gradually begins opening"))
                else:
                    if events and events[-1][0] == arm and events[-1][1] == "grip_partial_open":
                        events[-1] = (arm, "grip_open", f"{g_str} gradually opens fully")
                    else:
                        events.append((arm, "grip_open", f"{g_str} opens"))
            elif val < prev_val - 0.05:
                desc = f"{g_str} closes" if val <= 0.15 else f"{g_str} partially closes"
                events.append((arm, "grip_close", desc))
            else:
                # Essentially holding same opening level
                desc = f"{g_str} stays open" if val >= 0.5 else f"{g_str} holds closed"
                events.append((arm, "grip_hold", desc))
            if arm in cur_grip:
                cur_grip[arm] = val
        else:
            events.append((arm, "other", f"{arm_str} performs a corrective adjustment"))

    return "; ".join(desc for _, _, desc in events), trace_arms


def _load_t_start_head_image_b64(sample_dir: Path) -> Tuple[str, str]:
    """Load the `t_start` head RGB image as base64 JPEG (read-only).

    Search order:
      1. `observations/turn00_takeover.jpg`
      2. `observations/turn00_init.jpg`
      3. Frame 0 (`head_rgb[0]`) of `rescue_traj.pt`
    """
    for rel in ("observations/turn00_takeover.jpg", "observations/turn00_init.jpg"):
        img_path = sample_dir / rel
        if img_path.is_file():
            raw_bytes = img_path.read_bytes()
            return base64.b64encode(raw_bytes).decode("ascii"), rel

    traj_path = sample_dir / "rescue_traj.pt"
    if traj_path.is_file():
        payload = torch.load(traj_path, map_location="cpu", weights_only=False)
        head_rgb = payload.get("head_rgb")
        if head_rgb is not None and len(head_rgb) > 0:
            im = Image.fromarray(head_rgb[0])
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=92)
            return base64.b64encode(buf.getvalue()).decode("ascii"), "rescue_traj.pt:head_rgb[0]"

    raise FileNotFoundError(f"No t_start head RGB image found under {sample_dir}")


def _extract_and_normalize_think(raw_out: str) -> str:
    s = (raw_out or "").strip()
    m = re.search(r"<think>.*?</think>", s, flags=re.DOTALL)
    cand = m.group(0).strip() if m else s
    if cand.startswith("<think>") and cand.endswith("</think>"):
        inner = re.sub(r"\s+", " ", cand[len("<think>") : -len("</think>")]).strip()
        cand = f"<think>{inner}</think>"
    return cand


def validate_vla_think_sentence(
    text: str,
    *,
    allowed_arms: Optional[Set[str]] = None,
    min_words: int = 15,
    max_words: int = 52,
    max_sentences: int = 2,
) -> Tuple[bool, List[str]]:
    """Strictly verify natural-prose, conciseness, and arm-consistency redlines on `<think>...</think>`."""
    errors: List[str] = []
    s = (text or "").strip()
    if not (s.startswith("<think>") and s.endswith("</think>")):
        return False, ["must start with <think> and end with </think>"]
    inner = s[len("<think>") : -len("</think>")].strip()
    if not inner:
        return False, ["empty content inside <think>"]
    if "<think>" in inner or "</think>" in inner:
        errors.append("nested <think> tags")
    if "\n" in inner:
        errors.append("contains line breaks")
    for pat, msg in _FORBIDDEN_PATTERNS:
        if re.search(pat, inner, flags=re.IGNORECASE):
            errors.append(msg)

    sents = [x.strip() for x in re.split(r"(?<!\d)[.!?]+(?!\d)", inner) if x.strip()]
    if len(sents) < 1 or len(sents) > int(max_sentences):
        errors.append(f"sentence count {len(sents)} outside 1–{max_sentences} range")

    words = inner.split()
    if len(words) < int(min_words) or len(words) > int(max_words):
        errors.append(f"word count {len(words)} outside {min_words}–{max_words} range")

    # Task-agnostic arm consistency guard: reject references to completely idle/unused arms
    if allowed_arms:
        if "left" not in allowed_arms and re.search(r"\bleft\s+(?:arm|gripper|hand|wrist|fingers?)\b", inner, flags=re.IGNORECASE):
            errors.append("mentions left arm/gripper even though only right arm is active in scene/trace")
        if "right" not in allowed_arms and re.search(r"\bright\s+(?:arm|gripper|hand|wrist|fingers?)\b", inner, flags=re.IGNORECASE):
            errors.append("mentions right arm/gripper even though only left arm is active in scene/trace")

    # Guard against self-contradictory "closing now would fail ... so I should close the gripper" without repositioning
    premature_close_risk = re.search(
        r"\b(?:closing\s+(?:now|immediately|from\s+here|at\s+this\s+angle|unchanged)|"
        r"if\s+(?:it|i|the\s+(?:left\s+|right\s+)?(?:arm|gripper))\s+closes?\s+(?:now|immediately|here))\b",
        inner,
        flags=re.IGNORECASE,
    )
    direct_close_fix = re.search(
        r"\b(?:i|it|the\s+(?:left\s+|right\s+)?(?:arm|gripper))\s+"
        r"(?:should|will|must|need(?:s)?\s+to)\s+close\s+(?:the\s+)?(?:left\s+|right\s+)?(?:gripper|fingers?)\b",
        inner,
        flags=re.IGNORECASE,
    )
    reposition_cue = re.search(
        r"\b(?:re-?center\w*|reposition\w*|re-?align\w*|re-?approach\w*|shift\w*|adjust\w*|"
        r"move\w*|ease\w*|guide\w*|open\w*|back\s+off|clear\w*)\b",
        inner,
        flags=re.IGNORECASE,
    )
    if premature_close_risk and direct_close_fix and not reposition_cue:
        errors.append("self-contradictory 'closing now fails -> close gripper' without repositioning/re-centering first")

    return len(errors) == 0, errors


def _call_vlm_synth_api(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: List[Dict[str, Any]],
    temperature: float = 0.75,
    max_tokens: int = 8192,
    max_retries: int = 5,
) -> Tuple[str, Dict[str, Any], float]:
    """Call OpenAI-compatible multimodal chat completions endpoint with configurable temperature & backoff."""
    endpoint = base_url.rstrip("/") + "/chat/completions"
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": model,
        "messages": messages,
        "max_tokens": int(max_tokens),
        "temperature": float(temperature),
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
                raise RuntimeError(f"VLM synth gateway retry_after_s={retry_after:.0f}s exceeds 300s cap") from exc
            wait = min(300.0, max(retry_after, min(25.0, 2.0 * (2 ** (attempt - 1)))))
            if attempt < max_retries:
                time.sleep(wait + random.uniform(0.1, 1.2))
    raise RuntimeError(f"VLM synth API failed after {max_retries} attempts: {last_err}")


def _synthesize_single_variant_with_retry(
    *,
    system_prompt: str,
    user_text: str,
    img_b64: str,
    allowed_arms: Set[str],
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.75,
    max_attempts: int = 4,
) -> Dict[str, Any]:
    """Run one independent multimodal synthesis call (with style/arm validation retries only)."""
    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": system_prompt},
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{img_b64}"}},
                {"type": "text", "text": user_text},
            ],
        },
    ]
    text = ""
    errs: List[str] = []
    usage: Dict[str, Any] = {}
    latency = 0.0
    for attempt in range(1, max_attempts + 1):
        raw, usage, lat = _call_vlm_synth_api(
            base_url=base_url,
            api_key=api_key,
            model=model,
            messages=messages,
            temperature=temperature,
            max_tokens=8192,
        )
        latency += lat
        cand = _extract_and_normalize_think(raw)
        ok, errs = validate_vla_think_sentence(cand, allowed_arms=allowed_arms)
        text = cand
        if ok:
            inner = cand[len("<think>") : -len("</think>")].strip()
            sents = [x.strip() for x in re.split(r"(?<!\d)[.!?]+(?!\d)", inner) if x.strip()]
            return {
                "text": cand,
                "valid": True,
                "errors": [],
                "attempts": attempt,
                "word_count": len(inner.split()),
                "sentence_count": len(sents),
                "latency_sec": round(latency, 3),
                "usage": usage,
            }
        messages.append({"role": "assistant", "content": raw})
        messages.append(
            {
                "role": "user",
                "content": (
                    f"Validation failed: {'; '.join(errs)}. "
                    "Rewrite strictly inside `<think>...</think>` as 1–2 concise natural English sentences (18–45 words total). "
                    "Keep exact left/right arm accuracy, use natural visual object names (no raw IDs), "
                    "and include ZERO brackets, ZERO arrows, ZERO colons, ZERO numbering, ZERO coordinates, and ZERO tool names."
                ),
            }
        )
    return {
        "text": text,
        "valid": False,
        "errors": errs,
        "attempts": max_attempts,
        "word_count": len(text.split()),
        "sentence_count": 0,
        "latency_sec": round(latency, 3),
        "usage": usage,
    }


def _prepare_episode_context(
    *,
    entry: Dict[str, Any],
    inspector_by_ep: Dict[str, Dict[str, Any]],
    rua_dir: Path,
) -> Dict[str, Any]:
    """Read-only preparation of visual + privileged scene + clean trace context for one episode."""
    ep_name = entry["episode_name"]
    track = entry.get("track", "causal_prevention")
    sample_dir = rua_dir / ep_name / track
    res_data = json.loads((sample_dir / "result.json").read_text(encoding="utf-8"))
    insp = inspector_by_ep.get(ep_name) or {}
    cp = insp.get("causal_path") or {}
    clean_trace = res_data.get("clean_tool_trace") or []

    scene_state = _extract_t_start_scene_state(sample_dir)
    table_z = _safe_float((scene_state or {}).get("table_surface_z"), 0.74)
    label_map = _build_object_label_map(scene_state)
    scene_summary, state_active_arms = _summarize_t_start_scene_state(scene_state, label_map)

    init_grip: Dict[str, float] = {}
    robot_st = (scene_state or {}).get("robot") or {}
    for arm in ("left", "right"):
        if arm in robot_st and isinstance(robot_st[arm], dict):
            init_grip[arm] = _safe_float(
                robot_st[arm].get("gripper_val"),
                1.0 if robot_st[arm].get("is_open", True) else 0.0,
            )

    trace_summary, trace_arms = summarize_clean_trace_natural(
        clean_trace, label_map, table_z=table_z, initial_gripper_vals=init_grip
    )
    allowed_arms = trace_arms | state_active_arms

    img_b64, visual_source = _load_t_start_head_image_b64(sample_dir)
    instruction = str(res_data.get("instruction", ""))

    # Build clean counterfactual risk context (strip speculative upstream action guesses!)
    failure_mech = str(cp.get("failure_mechanism", "unknown")).replace("_", " ")
    cf_notes = _strip_upstream_advisory_action(str(cp.get("counterfactual_think", "")))
    # Replace raw object IDs inside upstream notes as well so the VLM stays in natural visual wording
    for oid, nat_lbl in label_map.items():
        if re.search(r"\d+$", oid):
            cf_notes = re.sub(rf"\b{re.escape(oid)}\b", nat_lbl, cf_notes)

    cf_user_text = (
        f'Task instruction: "{instruction}"\n\n'
        f"Live Scene State RIGHT NOW (matching the attached head-camera image; BEFORE any failure):\n"
        f"{scene_summary}\n\n"
        f"Future Failure Risk If Execution Continues Unchanged (has NOT happened yet in this image; for risk context ONLY):\n"
        f"- Risk category: {failure_mech}\n"
        f"- Physical risk: {cf_notes}\n\n"
        f"Verified Clean Preventive Action Sequence Actually Executed From This Frame ({len(clean_trace)} steps — SOLE ground truth for the action):\n"
        f"{trace_summary}\n\n"
        "Write ONE concise, natural counterfactual inner thought inside `<think>...</think>` "
        "(1–2 smooth sentences, ~18–45 words). Ground what is visible right now in the image and live scene state, "
        "briefly note what would go wrong if unchanged, and express the exact immediate preventive action from the verified sequence "
        "in natural task language (exact left/right arm, natural object names, ZERO brackets, ZERO arrows, ZERO colons, ZERO coordinates, ZERO tool names)."
    )

    desc_user_text = (
        f'Task instruction: "{instruction}"\n\n'
        f"Live Scene State RIGHT NOW (matching the attached head-camera image):\n"
        f"{scene_summary}\n\n"
        f"Verified Clean Corrective Action Sequence ({len(clean_trace)} steps):\n"
        f"{trace_summary}\n\n"
        "Write ONE concise descriptive `<think>...</think>` (1–2 sentences, 18–45 words) stating only the immediate "
        "corrective action to take next (no counterfactual speculation, exact left/right arm, natural object names, "
        "ZERO brackets, ZERO arrows, ZERO colons, ZERO coordinates, ZERO tool names)."
    )

    return {
        "episode_name": ep_name,
        "task_name": res_data.get("task_name"),
        "seed": res_data.get("seed"),
        "instruction": instruction,
        "track": track,
        "t_start": int(res_data.get("t_start", entry.get("t_start", 0))),
        "t_cause_upstream": res_data.get("t_cause_upstream", cp.get("t_cause")),
        "failure_mechanism": cp.get("failure_mechanism", "unknown"),
        "clean_steps": len(clean_trace),
        "recorded_frames": int(res_data.get("recorded_frames", 0)),
        "traj_path": str((sample_dir / "rescue_traj.pt").resolve()),
        "visual_source": visual_source,
        "t_start_scene_summary": scene_summary,
        "clean_trace_summary": trace_summary,
        "allowed_arms": sorted(allowed_arms),
        "img_b64": img_b64,
        "cf_user_text": cf_user_text,
        "desc_user_text": desc_user_text,
    }


def run_synthesize(
    *,
    rua_dir: Path,
    inspector_summary_path: Path,
    out_index_path: Path,
    api_config_path: Path = ETUDE_ROOT / "configs/api.yaml",
    api_keys_path: Optional[Path] = None,
    model: str = "deepseek-flash",
    workers: int = 8,
    num_variants: int = 4,
    temperature: float = 0.75,
    include_descriptive_ablation: bool = False,
    resume: bool = True,
    max_episodes: Optional[int] = None,
) -> Dict[str, Any]:
    """Run visually-grounded independent K-variant `<think>` synthesis (strictly read-only on upstream files)."""
    if int(num_variants) < 1:
        raise ValueError(f"num_variants must be >= 1, got {num_variants}")
    rua_dir = Path(rua_dir).resolve()
    out_index_path = Path(out_index_path).resolve()
    out_index_path.parent.mkdir(parents=True, exist_ok=True)

    with open(api_config_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    prov_name = cfg.get("default_provider") or next(iter(cfg["providers"].keys()))
    prov = cfg["providers"][prov_name]
    base_url = str(prov["base_url"]).rstrip("/")

    keys = [k.secret for k in load_rua_api_keys(api_keys_path)] if api_keys_path is not None else []
    if not keys:
        keys = [str(prov["api_key"])]

    rua_sum = json.loads((rua_dir / "rua_summary.json").read_text(encoding="utf-8"))
    insp_sum = json.loads(Path(inspector_summary_path).read_text(encoding="utf-8"))
    insp_by_ep = {e["episode_name"]: e for e in insp_sum.get("episodes", [])}

    passed = [
        r for r in rua_sum.get("results", [])
        if r.get("track") == "causal_prevention" and r.get("hard_gate_passed")
    ]
    if max_episodes is not None:
        passed = passed[: int(max_episodes)]

    existing: Dict[str, Dict[str, Any]] = {}
    if resume and out_index_path.is_file():
        old = json.loads(out_index_path.read_text(encoding="utf-8"))
        for rec in old.get("entries", []):
            variants = rec.get("think_variants") or []
            if len(variants) >= int(num_variants) and rec.get("think_valid"):
                if (not include_descriptive_ablation) or rec.get("descriptive_valid"):
                    existing[rec["episode_name"]] = rec

    todo_entries = [r for r in passed if r["episode_name"] not in existing]
    print(
        f"[SynthThink] Golden passed={len(passed)} | resumed={len(existing)} | todo={len(todo_entries)} | "
        f"K={num_variants} | temp={temperature} | keys={len(keys)} | workers={workers} | model={model}",
        flush=True,
    )

    t0 = time.perf_counter()
    results: Dict[str, Dict[str, Any]] = dict(existing)

    # Prepare episode contexts (read-only local I/O) before spawning independent API calls
    contexts: Dict[str, Dict[str, Any]] = {}
    for entry in todo_entries:
        ctx = _prepare_episode_context(entry=entry, inspector_by_ep=insp_by_ep, rua_dir=rua_dir)
        contexts[ctx["episode_name"]] = ctx

    # Submit K INDEPENDENT API calls per episode across the bounded thread pool (<= workers in-flight!)
    variant_results: Dict[str, List[Optional[Dict[str, Any]]]] = {
        ep: [None] * int(num_variants) for ep in contexts
    }
    desc_results: Dict[str, Optional[Dict[str, Any]]] = {ep: None for ep in contexts}

    if contexts:
        tasks: List[Tuple[str, str, int]] = []  # (ep_name, kind, variant_idx)
        for ep_name in sorted(contexts.keys()):
            for k in range(int(num_variants)):
                tasks.append((ep_name, "cf", k))
            if include_descriptive_ablation:
                tasks.append((ep_name, "desc", 0))

        completed_calls = 0
        total_calls = len(tasks)
        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futs = {}
            for call_idx, (ep_name, kind, v_idx) in enumerate(tasks):
                ctx = contexts[ep_name]
                key = keys[call_idx % len(keys)]
                if kind == "cf":
                    lens = VARIANT_STYLE_LENSES[v_idx % len(VARIANT_STYLE_LENSES)]
                    user_text_v = f"{ctx['cf_user_text']}\n\n{lens}"
                    fut = pool.submit(
                        _synthesize_single_variant_with_retry,
                        system_prompt=VISUALLY_GROUNDED_SYNTH_SYSTEM_PROMPT,
                        user_text=user_text_v,
                        img_b64=ctx["img_b64"],
                        allowed_arms=set(ctx["allowed_arms"]),
                        base_url=base_url,
                        api_key=key,
                        model=model,
                        temperature=float(temperature),
                    )
                else:
                    fut = pool.submit(
                        _synthesize_single_variant_with_retry,
                        system_prompt=DESCRIPTIVE_SYSTEM_PROMPT,
                        user_text=ctx["desc_user_text"],
                        img_b64=ctx["img_b64"],
                        allowed_arms=set(ctx["allowed_arms"]),
                        base_url=base_url,
                        api_key=key,
                        model=model,
                        temperature=float(temperature),
                    )
                futs[fut] = (ep_name, kind, v_idx)

            for fut in as_completed(futs):
                ep_name, kind, v_idx = futs[fut]
                res = fut.result()
                completed_calls += 1
                if kind == "cf":
                    variant_results[ep_name][v_idx] = res
                else:
                    desc_results[ep_name] = res
                if completed_calls % 20 == 0 or completed_calls == total_calls:
                    print(
                        f"  [SynthThink] calls={completed_calls}/{total_calls} | last={ep_name}[{kind}:{v_idx}] "
                        f"valid={res['valid']} words={res['word_count']} ({time.perf_counter() - t0:.1f}s)",
                        flush=True,
                    )

        # Deduplicate exact-match variants within an episode by running one fresh higher-temp independent resample
        dedup_tasks: List[Tuple[str, int]] = []
        for ep_name, vlist in variant_results.items():
            seen_norm: Set[str] = set()
            for v_idx, vr in enumerate(vlist):
                if vr and vr["valid"]:
                    norm = vr["text"].strip().lower()
                    if norm in seen_norm:
                        dedup_tasks.append((ep_name, v_idx))
                    else:
                        seen_norm.add(norm)
        if dedup_tasks:
            print(f"  [SynthThink] Resampling {len(dedup_tasks)} exact-duplicate variants independently...", flush=True)
            with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
                futs = {}
                for call_idx, (ep_name, v_idx) in enumerate(dedup_tasks):
                    ctx = contexts[ep_name]
                    key = keys[call_idx % len(keys)]
                    lens = VARIANT_STYLE_LENSES[v_idx % len(VARIANT_STYLE_LENSES)]
                    user_text_v = f"{ctx['cf_user_text']}\n\n{lens}"
                    fut = pool.submit(
                        _synthesize_single_variant_with_retry,
                        system_prompt=VISUALLY_GROUNDED_SYNTH_SYSTEM_PROMPT,
                        user_text=user_text_v,
                        img_b64=ctx["img_b64"],
                        allowed_arms=set(ctx["allowed_arms"]),
                        base_url=base_url,
                        api_key=key,
                        model=model,
                        temperature=min(1.0, float(temperature) + 0.1),
                    )
                    futs[fut] = (ep_name, v_idx)
                for fut in as_completed(futs):
                    ep_name, v_idx = futs[fut]
                    cand = fut.result()
                    if cand["valid"]:
                        variant_results[ep_name][v_idx] = cand

        # Assemble episode records
        for ep_name, ctx in contexts.items():
            vlist = [v for v in variant_results[ep_name] if v is not None]
            valid_variants: List[str] = []
            details: List[Dict[str, Any]] = []
            for v_idx, vr in enumerate(vlist):
                details.append(
                    {
                        "variant_idx": v_idx,
                        "text": vr["text"],
                        "valid": vr["valid"],
                        "errors": vr["errors"],
                        "attempts": vr["attempts"],
                        "word_count": vr["word_count"],
                        "sentence_count": vr["sentence_count"],
                        "latency_sec": vr["latency_sec"],
                    }
                )
                if vr["valid"]:
                    valid_variants.append(vr["text"])

            desc_res = desc_results.get(ep_name)
            first_think = valid_variants[0] if valid_variants else (details[0]["text"] if details else "")
            results[ep_name] = {
                "episode_name": ctx["episode_name"],
                "task_name": ctx["task_name"],
                "seed": ctx["seed"],
                "instruction": ctx["instruction"],
                "track": ctx["track"],
                "t_start": ctx["t_start"],
                "t_cause_upstream": ctx["t_cause_upstream"],
                "failure_mechanism": ctx["failure_mechanism"],
                "clean_steps": ctx["clean_steps"],
                "recorded_frames": ctx["recorded_frames"],
                "traj_path": ctx["traj_path"],
                "visual_source": ctx["visual_source"],
                "allowed_arms": ctx["allowed_arms"],
                "t_start_scene_summary": ctx["t_start_scene_summary"],
                "clean_trace_summary": ctx["clean_trace_summary"],
                "think_sentence": first_think,
                "think_valid": len(valid_variants) > 0,
                "num_variants_requested": int(num_variants),
                "num_variants_valid": len(valid_variants),
                "num_unique_valid_variants": len({v.strip().lower() for v in valid_variants}),
                "think_variants": valid_variants,
                "think_variant_details": details,
                "descriptive_think": desc_res["text"] if desc_res else None,
                "descriptive_valid": desc_res["valid"] if desc_res else None,
            }

    entries = [results[k] for k in sorted(results.keys())]
    total_valid_variants = sum(int(e.get("num_variants_valid", len(e.get("think_variants") or []))) for e in entries)
    total_req_variants = len(entries) * int(num_variants)
    summary = {
        "rua_dir": str(rua_dir),
        "model": model,
        "num_variants_per_episode": int(num_variants),
        "temperature": float(temperature),
        "visually_grounded": True,
        "total_golden": len(passed),
        "total_entries": len(entries),
        "valid_counterfactual": sum(1 for e in entries if e.get("think_valid")),
        "episodes_with_all_k_valid": sum(
            1 for e in entries if len(e.get("think_variants") or []) >= int(num_variants)
        ),
        "total_valid_variants": total_valid_variants,
        "total_requested_variants": total_req_variants,
        "valid_descriptive": sum(1 for e in entries if e.get("descriptive_valid")),
        "wall_sec": round(time.perf_counter() - t0, 2),
        "entries": entries,
    }
    _atomic_write_text(out_index_path, json.dumps(summary, indent=2, ensure_ascii=False))
    print(
        f"[SynthThink DONE] episodes_valid={summary['valid_counterfactual']}/{summary['total_entries']} | "
        f"all_k_valid={summary['episodes_with_all_k_valid']}/{summary['total_entries']} | "
        f"variants_valid={total_valid_variants}/{total_req_variants} | wall={summary['wall_sec']}s | saved -> {out_index_path}",
        flush=True,
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Visually-grounded independent multi-variant <think> synthesizer (read-only on upstream files)."
    )
    parser.add_argument("--rua-dir", type=Path, required=True)
    parser.add_argument("--inspector-summary", type=Path, required=True)
    parser.add_argument("--out-index", type=Path, required=True)
    parser.add_argument("--api-config", type=Path, default=ETUDE_ROOT / "configs/api.yaml")
    parser.add_argument("--api-keys", type=Path, default=None)
    parser.add_argument("--model", type=str, default="deepseek-flash")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--num-variants", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.75)
    parser.add_argument("--include-descriptive", action="store_true", default=False)
    parser.add_argument("--no-resume", action="store_false", dest="resume", default=True)
    parser.add_argument("--max-episodes", type=int, default=None)
    args = parser.parse_args()

    run_synthesize(
        rua_dir=args.rua_dir,
        inspector_summary_path=args.inspector_summary,
        out_index_path=args.out_index,
        api_config_path=args.api_config,
        api_keys_path=args.api_keys,
        model=args.model,
        workers=args.workers,
        num_variants=args.num_variants,
        temperature=args.temperature,
        include_descriptive_ablation=args.include_descriptive,
        resume=args.resume,
        max_episodes=args.max_episodes,
    )


if __name__ == "__main__":
    main()
