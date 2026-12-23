"""100% Task-Agnostic Pure-Physics & cuRobo IK Probe (ZERO LLM Calls).

Replays failed trajectories silently to `t_now` and objectively tests:
  1. World-frame OBB, pose, orientation (`up_z_vs_init`), and clearance to surrounding static objects & table edges.
  2. Native `grasp_actor` across all annotated `contact_points` on both left and right arms (exact failure reasons + lift test).
  3. Generic OBB top-down / tilted / rim-edge / side-approach 6-DoF grasp grid via cuRobo IK + live physical grasp & 5 cm lift test.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

ETUDE_ROOT = Path(__file__).resolve().parents[4]
if str(ETUDE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ETUDE_ROOT / "src"))

from etude.rua_repair.causal_prevention.scene_introspect import (
    DiscoveredObject,
    _aabb_min_distance,
    _compute_world_obb,
    _count_points,
    _extract_contacts_by_identity,
    get_scene_state_summary,
    propose_obb_grasps,
)
from etude.rua_repair.causal_prevention.sim_harness import PrivilegedSimHarness, restore_snapshot


def _bootstrap_robotwin(sim_root: Path) -> None:
    sim_root = sim_root.resolve()
    for p in (str(sim_root), str(sim_root / "description" / "utils")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(sim_root)


def _select_manipulable_objects(
    objects: Dict[str, DiscoveredObject],
    scene_state: Dict[str, Any],
) -> List[str]:
    """Task-agnostically pick dynamic / graspable scene objects (no hardcoded object names)."""
    objs_meta = scene_state.get("objects") or {}
    graspable = [oid for oid, m in objs_meta.items() if int(m.get("num_contact_points", 0)) > 0]
    if graspable:
        # Sort by displacement from initial pose descending (most disturbed dynamic object first)
        graspable.sort(key=lambda oid: float(objs_meta[oid].get("delta_xyz_from_init") or 0.0), reverse=True)
        return graspable
    # Fallback: pick object with largest displacement
    all_oids = list(objects.keys())
    all_oids.sort(key=lambda oid: float((objs_meta.get(oid) or {}).get("delta_xyz_from_init") or 0.0), reverse=True)
    return all_oids[:1]


def _measure_clearances(
    target_oid: str,
    objects: Dict[str, DiscoveredObject],
) -> Dict[str, Any]:
    target_obb = _compute_world_obb(objects[target_oid])
    if target_obb is None:
        return {"error": "No OBB for target object."}
    t_min, t_max = target_obb["aabb_min"], target_obb["aabb_max"]
    t_center = target_obb["center_world"]

    other_clearances: Dict[str, Dict[str, float]] = {}
    for oid, obj in objects.items():
        if oid == target_oid:
            continue
        o_obb = _compute_world_obb(obj)
        if o_obb is None:
            continue
        aabb_dist = _aabb_min_distance(t_min, t_max, o_obb["aabb_min"], o_obb["aabb_max"])
        center_dist = float(np.linalg.norm(t_center - o_obb["center_world"]))
        xy_center_dist = float(np.linalg.norm(t_center[:2] - o_obb["center_world"][:2]))
        other_clearances[oid] = {
            "aabb_min_dist_m": round(aabb_dist, 4),
            "center_dist_m": round(center_dist, 4),
            "xy_center_dist_m": round(xy_center_dist, 4),
        }

    # Standard RoboTwin tabletop bounds: x in [-0.60, +0.60], y in [-0.35, +0.35]
    return {
        "obb_center_world": [round(float(v), 4) for v in t_center],
        "obb_full_extents_m": [round(float(v), 4) for v in target_obb["full_extents"]],
        "aabb_min": [round(float(v), 4) for v in t_min],
        "aabb_max": [round(float(v), 4) for v in t_max],
        "table_margin_x_min_m": round(float(t_min[0] - (-0.60)), 4),
        "table_margin_x_max_m": round(float(0.60 - t_max[0]), 4),
        "table_margin_y_front_m": round(float(t_min[1] - (-0.35)), 4),
        "table_margin_y_back_m": round(float(0.35 - t_max[1]), 4),
        "nearby_objects": other_clearances,
    }


def _run_lift_verification(
    harness: PrivilegedSimHarness,
    target_oid: str,
    arm: str,
    pre_grasp_pose: List[float],
    grasp_pose: List[float],
    lift_dz: float = 0.05,
) -> Dict[str, Any]:
    """Execute open -> pre_grasp -> grasp -> close -> vertical lift 5cm from current S_0."""
    env = harness.task_env
    from envs.utils import ArmTag

    arm_tag = ArmTag(arm)
    p0 = np.asarray(harness.objects[target_oid].wrapper.get_pose().p, dtype=np.float64)
    other_p0 = {
        oid: np.asarray(o.wrapper.get_pose().p, dtype=np.float64)
        for oid, o in harness.objects.items()
        if oid != target_oid
    }

    env.plan_success = True
    env.need_plan = True
    env.save_data = False

    # 1. Ensure gripper open
    gval = float(env.robot.get_left_gripper_val() if arm == "left" else env.robot.get_right_gripper_val())
    if gval < 0.85:
        ok = env.move(env.open_gripper(arm_tag=arm_tag, pos=1.0))
        if not ok or not env.plan_success:
            return {"outcome": "open_gripper_failed", "lifted": False}

    # 2. Move to pre-grasp
    ok = env.move(env.move_to_pose(arm_tag=arm_tag, target_pose=pre_grasp_pose))
    if not ok or not env.plan_success:
        return {"outcome": "pre_grasp_plan_failed", "lifted": False}

    # 3. Move to grasp
    ok = env.move(env.move_to_pose(arm_tag=arm_tag, target_pose=grasp_pose))
    if not ok or not env.plan_success:
        return {"outcome": "grasp_plan_failed", "lifted": False}

    p_before_close = np.asarray(harness.objects[target_oid].wrapper.get_pose().p, dtype=np.float64)
    pre_close_knock = float(np.linalg.norm(p_before_close[:2] - p0[:2]))

    # 4. Close gripper
    ok = env.move(env.close_gripper(arm_tag=arm_tag, pos=0.0))
    if not ok or not env.plan_success:
        return {"outcome": "close_gripper_failed", "lifted": False}

    contacts_after_close, _ = _extract_contacts_by_identity(env, harness.objects)
    grip_key = "left_gripper" if arm == "left" else "right_gripper"
    contact_at_close = bool(contacts_after_close[target_oid][grip_key])
    p_after_close = np.asarray(harness.objects[target_oid].wrapper.get_pose().p, dtype=np.float64)

    # 5. Lift vertically +5 cm
    ok_lift = env.move(env.move_by_displacement(arm_tag=arm_tag, z=float(lift_dz), move_axis="world"))
    if not ok_lift or not env.plan_success:
        return {
            "outcome": "lift_plan_failed",
            "lifted": False,
            "contact_at_close": contact_at_close,
            "pre_close_knock_m": round(pre_close_knock, 4),
        }

    p_after_lift = np.asarray(harness.objects[target_oid].wrapper.get_pose().p, dtype=np.float64)
    contacts_after_lift, _ = _extract_contacts_by_identity(env, harness.objects)
    contact_at_lift = bool(contacts_after_lift[target_oid][grip_key])
    delta_z = float(p_after_lift[2] - p0[2])
    xy_shift = float(np.linalg.norm(p_after_lift[:2] - p0[:2]))
    other_max_shift = max(
        (
            float(np.linalg.norm(np.asarray(o.wrapper.get_pose().p, dtype=np.float64) - other_p0[oid]))
            for oid, o in harness.objects.items()
            if oid != target_oid
        ),
        default=0.0,
    )

    lifted = bool(delta_z >= 0.03 and contact_at_lift)
    if lifted:
        outcome = "LIFT_SUCCESS"
    elif not contact_at_close:
        outcome = "closed_no_contact_or_pushed_away"
    elif not contact_at_lift:
        outcome = "slipped_during_lift"
    else:
        outcome = f"contact_but_insufficient_lift(dz={delta_z:.3f}m)"

    return {
        "outcome": outcome,
        "lifted": lifted,
        "delta_z_m": round(delta_z, 4),
        "xy_shift_m": round(xy_shift, 4),
        "pre_close_knock_m": round(pre_close_knock, 4),
        "contact_at_close": contact_at_close,
        "contact_at_lift": contact_at_lift,
        "other_object_max_shift_m": round(other_max_shift, 4),
        "p_after_close": [round(float(v), 4) for v in p_after_close],
        "p_after_lift": [round(float(v), 4) for v in p_after_lift],
    }


def probe_episode(
    harness: PrivilegedSimHarness,
    episode_dir: Path,
    t_now: int,
    max_lift_tests_per_arm: int = 8,
) -> Dict[str, Any]:
    """Run full pure-physics & IK probe on a single episode at `t_now`."""
    t0 = time.perf_counter()
    trace = torch.load(episode_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
    task_name = str(trace["task_name"])
    seed = int(trace["seed"])
    executed_actions = [list(map(float, row)) for row in trace["executed_actions"]]

    reset_res = harness.reset_to_episode(
        task_name=task_name,
        seed=seed,
        executed_actions=executed_actions,
        t_start=int(t_now),
    )
    scene_state = reset_res["scene_state"]
    s0 = harness.checkpoints[0]
    env = harness.task_env

    target_oids = _select_manipulable_objects(harness.objects, scene_state)
    target_oid = target_oids[0]
    obj_summary = scene_state["objects"][target_oid]
    clearances = _measure_clearances(target_oid, harness.objects)

    # ------------------------------------------------------------------
    # Test 1: Native `grasp_actor` across ALL annotated contact points
    # ------------------------------------------------------------------
    wrapper = harness.objects[target_oid].wrapper
    n_cp = _count_points(wrapper, "contact")
    native_results: Dict[str, List[Dict[str, Any]]] = {"left": [], "right": []}

    from envs.utils import ArmTag

    for arm in ("left", "right"):
        arm_tag = ArmTag(arm)
        for cp_id in range(n_cp):
            restore_snapshot(env, s0, force_explicit=harness.use_explicit_fallback)
            env.plan_success = True
            env.need_plan = True
            env.save_data = False
            pre_pose = env.get_grasp_pose(wrapper, arm_tag=arm_tag, contact_point_id=cp_id, pre_dis=0.06)
            if pre_pose is None:
                native_results[arm].append(
                    {"contact_point_id": cp_id, "ik_pre_pose": False, "outcome": "get_grasp_pose_returned_None"}
                )
                continue

            # Try full native grasp_actor + 5cm vertical lift
            p0 = np.asarray(wrapper.get_pose().p, dtype=np.float64)
            act_tuple = env.grasp_actor(
                wrapper, arm_tag=arm_tag, pre_grasp_dis=0.06, grasp_dis=0.0, gripper_pos=0.0, contact_point_id=cp_id
            )
            ok_grasp = bool(act_tuple and act_tuple[0] is not None and env.move(act_tuple) and env.plan_success)
            if not ok_grasp:
                native_results[arm].append(
                    {
                        "contact_point_id": cp_id,
                        "ik_pre_pose": True,
                        "pre_pose_xyz": [round(float(v), 4) for v in pre_pose[:3]],
                        "outcome": "native_grasp_plan_failed",
                        "lifted": False,
                    }
                )
                continue

            ok_lift = bool(env.move(env.move_by_displacement(arm_tag=arm_tag, z=0.05, move_axis="world")) and env.plan_success)
            p1 = np.asarray(wrapper.get_pose().p, dtype=np.float64)
            contacts_now, _ = _extract_contacts_by_identity(env, harness.objects)
            grip_key = "left_gripper" if arm == "left" else "right_gripper"
            dz = float(p1[2] - p0[2])
            lifted = bool(ok_lift and dz >= 0.03 and contacts_now[target_oid][grip_key])
            native_results[arm].append(
                {
                    "contact_point_id": cp_id,
                    "ik_pre_pose": True,
                    "pre_pose_xyz": [round(float(v), 4) for v in pre_pose[:3]],
                    "outcome": "NATIVE_LIFT_SUCCESS" if lifted else ("lift_plan_failed" if not ok_lift else "grasped_but_no_lift_or_slipped"),
                    "lifted": lifted,
                    "delta_z_m": round(dz, 4),
                    "contact_at_lift": bool(contacts_now[target_oid][grip_key]),
                }
            )

    # ------------------------------------------------------------------
    # Test 2: Generic OBB Top-Down / Tilted / Edge / Side Candidate Grid
    # ------------------------------------------------------------------
    obb_results: Dict[str, Any] = {}
    for arm in ("left", "right"):
        restore_snapshot(env, s0, force_explicit=harness.use_explicit_fallback)
        env.plan_success = True
        proposal = harness.compute_geometry(
            "propose_obb_grasps",
            {"object_id": target_oid, "arm": arm, "pre_grasp_dis": 0.07, "max_candidates": max_lift_tests_per_arm},
        )
        cands = proposal.get("candidates") or []
        tested: List[Dict[str, Any]] = []
        n_lifted = 0
        first_success: Optional[Dict[str, Any]] = None
        for cand in cands[:max_lift_tests_per_arm]:
            restore_snapshot(env, s0, force_explicit=harness.use_explicit_fallback)
            lift_res = _run_lift_verification(
                harness=harness,
                target_oid=target_oid,
                arm=arm,
                pre_grasp_pose=cand["pre_grasp_pose_xyz_wxyz"],
                grasp_pose=cand["grasp_pose_xyz_wxyz"],
                lift_dz=0.05,
            )
            entry = {
                "candidate_id": cand["candidate_id"],
                "grasp_type": cand["grasp_type"],
                "tcp_xyz": cand["tcp_xyz"],
                "pre_grasp_pose_xyz_wxyz": cand["pre_grasp_pose_xyz_wxyz"],
                "grasp_pose_xyz_wxyz": cand["grasp_pose_xyz_wxyz"],
                **lift_res,
            }
            tested.append(entry)
            if lift_res.get("lifted"):
                n_lifted += 1
                if first_success is None:
                    first_success = entry
        obb_results[arm] = {
            "total_generated": proposal.get("total_generated", 0),
            "pre_grasp_feasible": proposal.get("pre_grasp_feasible", 0),
            "ik_feasible": proposal.get("num_feasible", 0),
            "tested_in_sim": len(tested),
            "lift_success_count": n_lifted,
            "first_lift_success": first_success,
            "trials": tested,
        }

    # Also test: does retracting idle arm first improve reachability?
    retract_bonus: Dict[str, Any] = {}
    for arm in ("left", "right"):
        if obb_results[arm]["lift_success_count"] > 0:
            continue
        other_arm = "right" if arm == "left" else "left"
        restore_snapshot(env, s0, force_explicit=harness.use_explicit_fallback)
        env.plan_success = True
        env.move(env.back_to_origin(arm_tag=ArmTag(other_arm)))
        s_retracted = harness.checkpoints[0]  # save state after retracting other arm
        from etude.rua_repair.causal_prevention.sim_harness import capture_snapshot
        s_ret = capture_snapshot(env, include_explicit_fallback=True)
        prop_ret = harness.compute_geometry(
            "propose_obb_grasps",
            {"object_id": target_oid, "arm": arm, "pre_grasp_dis": 0.07, "max_candidates": 4},
        )
        lifted_ret = 0
        for cand in (prop_ret.get("candidates") or [])[:4]:
            restore_snapshot(env, s_ret, force_explicit=harness.use_explicit_fallback)
            lr = _run_lift_verification(
                harness, target_oid, arm, cand["pre_grasp_pose_xyz_wxyz"], cand["grasp_pose_xyz_wxyz"], 0.05
            )
            if lr.get("lifted"):
                lifted_ret += 1
        retract_bonus[arm] = {
            "after_retracting_other_arm": other_arm,
            "ik_feasible": prop_ret.get("num_feasible", 0),
            "lift_success_count": lifted_ret,
        }

    any_native_lift = any(r.get("lifted") for arm in ("left", "right") for r in native_results[arm])
    any_obb_lift = any(obb_results[arm]["lift_success_count"] > 0 for arm in ("left", "right")) or any(
        v.get("lift_success_count", 0) > 0 for v in retract_bonus.values()
    )
    any_ik = any(obb_results[arm]["ik_feasible"] > 0 for arm in ("left", "right"))

    if any_native_lift:
        verdict = "RECOVERABLE_NATIVE_GRASP"
    elif any_obb_lift:
        verdict = "RECOVERABLE_VIA_OBB_GRASP (previous tool/budget gap)"
    elif any_ik:
        verdict = "IK_FEASIBLE_BUT_PHYSICALLY_SLIPPED_OR_BLOCKED"
    else:
        verdict = "TRUE_KINEMATIC_OR_WORKSPACE_DEADEND"

    return {
        "episode_name": episode_dir.name,
        "task_name": task_name,
        "seed": seed,
        "t_now": int(t_now),
        "target_object_id": target_oid,
        "target_state_at_t_now": {
            "pose_xyz_wxyz": obj_summary["pose_xyz_wxyz"],
            "rpy_deg": obj_summary["rpy_deg"],
            "up_z_vs_init": obj_summary["up_z_vs_init"],
            "delta_xyz_from_init": obj_summary["delta_xyz_from_init"],
            "contacts": obj_summary["contacts"],
            "num_contact_points": n_cp,
        },
        "robot_state_at_t_now": scene_state["robot"],
        "clearances": clearances,
        "native_grasp_probe": native_results,
        "obb_grasp_probe": obb_results,
        "retract_idle_arm_probe": retract_bonus,
        "verdict": verdict,
        "probe_elapsed_sec": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Task-Agnostic Pure-Physics / cuRobo IK Probe (Zero LLM Calls)")
    parser.add_argument("--etude-root", type=str, default=str(ETUDE_ROOT))
    parser.add_argument("--rollout-dir", type=str, required=True)
    parser.add_argument("--inspector-summary", type=str, required=True)
    parser.add_argument("--episodes", type=str, nargs="+", required=True)
    parser.add_argument("--output-json", type=str, required=True)
    parser.add_argument("--max-lift-tests", type=int, default=8)
    parser.add_argument("--sim-root", type=str, default=None, help="RoboTwin root (auto-detected if omitted).")
    args = parser.parse_args()

    etude_root = Path(args.etude_root).resolve()
    from etude.sim.robotwin_env import resolve_sim_root

    sim_root = resolve_sim_root(etude_root, args.sim_root)
    _bootstrap_robotwin(sim_root)

    insp = json.loads(Path(args.inspector_summary).read_text(encoding="utf-8"))
    ep_map = {e["episode_name"]: e for e in insp["episodes"]}

    harness = PrivilegedSimHarness(sim_root=sim_root, task_config="demo_clean")
    results: List[Dict[str, Any]] = []
    for ep_name in args.episodes:
        if ep_name not in ep_map:
            raise ValueError(f"Episode '{ep_name}' not found in {args.inspector_summary}")
        t_now = int(ep_map[ep_name]["t_now"])
        ep_dir = Path(args.rollout_dir).resolve() / ep_name
        print(f"\n[PhysicsProbe] Probing {ep_name} @ t_now={t_now}...", flush=True)
        res = probe_episode(harness, ep_dir, t_now=t_now, max_lift_tests_per_arm=args.max_lift_tests)
        results.append(res)
        L_nat = sum(1 for r in res["native_grasp_probe"]["left"] if r.get("lifted"))
        R_nat = sum(1 for r in res["native_grasp_probe"]["right"] if r.get("lifted"))
        L_obb = res["obb_grasp_probe"]["left"]
        R_obb = res["obb_grasp_probe"]["right"]
        print(
            f"  -> {ep_name} | target={res['target_object_id']} | up_z={res['target_state_at_t_now']['up_z_vs_init']} | "
            f"native_lift(L/R)={L_nat}/{R_nat} | "
            f"OBB_IK(L/R)={L_obb['ik_feasible']}/{R_obb['ik_feasible']} | "
            f"OBB_lift(L/R)={L_obb['lift_success_count']}/{R_obb['lift_success_count']} | "
            f"VERDICT={res['verdict']} ({res['probe_elapsed_sec']}s)",
            flush=True,
        )

    out_path = Path(args.output_json).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"episodes": results}, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[PhysicsProbe DONE] Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
