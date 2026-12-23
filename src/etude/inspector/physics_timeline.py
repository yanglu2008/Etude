"""Strictly causal (`step <= t_now`) 100% task-agnostic physical event timeline extractor.

Guarantees 1:1 per-step equivalence between:
  1. Stored mode (`StoredCausalPhysicsProvider`, 0 GPU, 0 simulation replay):
     Reads per-step `step_physics` saved during Step 1 rollout (`PhysicsStepRecorder`) and decodes
     `full_video.mp4` + `left_wrist_video.mp4` + `right_wrist_video.mp4`, strictly sliced to `step <= t_now`.
  2. Replay mode (`CausalPhysicsSession`, fallback for legacy rollouts without `step_physics`):
     Uses the EXACT SAME `PhysicsStepRecorder` + `build_timeline_from_step_physics` pipeline during
     deterministic replay 0..t_now.
"""

from __future__ import annotations

import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch

from etude.sim.robotwin_env import RoboTwinContext, build_task_args, capture_3cam_rgb, create_task_env
from etude.sim.scene_objects import DiscoveredObject, discover_scene_objects


# ---------------------------------------------------------------------------
# SE(3) & quaternion math (wxyz convention)
# ---------------------------------------------------------------------------


def _quat_wxyz_to_mat(q: Sequence[float]) -> np.ndarray:
    w, x, y, z = [float(v) for v in q]
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def _rot_angle_deg(R1: np.ndarray, R2: np.ndarray) -> float:
    tr = float(np.trace(R1.T @ R2))
    c = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    return math.degrees(math.acos(c))


def _pose7_to_T(p7: Sequence[float]) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _quat_wxyz_to_mat(p7[3:7])
    T[:3, 3] = [float(p7[0]), float(p7[1]), float(p7[2])]
    return T


def _T_inv(T: np.ndarray) -> np.ndarray:
    inv = np.eye(4, dtype=np.float64)
    Rt = T[:3, :3].T
    inv[:3, :3] = Rt
    inv[:3, 3] = -(Rt @ T[:3, 3])
    return inv


def _relative_pose_diff(T_a: np.ndarray, T_b: np.ndarray) -> Tuple[float, float]:
    """Return (translation_mm, rotation_deg) between two SE(3) transforms."""
    dpos_mm = float(np.linalg.norm(T_b[:3, 3] - T_a[:3, 3])) * 1000.0
    drot_deg = _rot_angle_deg(T_a[:3, :3], T_b[:3, :3])
    return dpos_mm, drot_deg


# ---------------------------------------------------------------------------
# SAPIEN / RoboTwin generic physical probes (100% task-agnostic)
# ---------------------------------------------------------------------------


def _is_dynamic_object(obj: DiscoveredObject) -> bool:
    """True if the underlying PhysX body is dynamic (movable), False for static/kinematic fixtures."""
    import sapien.physx as px

    if obj.actor_type == "ArticulationActor":
        return True
    ent = obj.wrapper.actor if obj.actor_type == "Actor" else obj.wrapper
    for comp in getattr(ent, "get_components", lambda: ())():
        if isinstance(comp, px.PhysxRigidDynamicComponent):
            if getattr(comp, "kinematic", False):
                return False
            return float(getattr(comp, "mass", 0.0)) > 0.0
        if isinstance(comp, px.PhysxRigidStaticComponent):
            return False
    return False


def _finger_link_names(robot: Any, arm: str) -> set[str]:
    names: set[str] = set(getattr(robot, f"{arm}_fix_gripper_name", []) or [])
    for g in getattr(robot, f"{arm}_gripper", []) or []:
        try:
            names.add(str(g[0].child_link.get_name()))
        except Exception:
            pass
    return names


def _robot_link_entity_ids(robot: Any) -> Dict[int, str]:
    """Map every robot link/entity id -> link name for non-finger collision checks."""
    mapping: Dict[int, str] = {}
    for attr in ("left_entity", "right_entity", "_entity"):
        art = getattr(robot, attr, None)
        if art is None or not hasattr(art, "get_links"):
            continue
        for lk in art.get_links():
            lname = str(lk.get_name()) if hasattr(lk, "get_name") else ""
            mapping[id(lk)] = lname
            ent = getattr(lk, "entity", None)
            if ent is not None:
                mapping[id(ent)] = lname
    return mapping


def _actual_gripper_opening(task_env: Any, arm: str) -> float:
    """Normalized live finger joint opening in [0.0 (closed), 1.0 (open)]."""
    robot = task_env.robot
    joints = getattr(robot, f"{arm}_gripper", None) or []
    scale = getattr(robot, f"{arm}_gripper_scale", None)
    entity = robot.left_entity if arm == "left" else robot.right_entity
    try:
        qpos = np.asarray(entity.get_qpos(), dtype=np.float64)
        active = entity.get_active_joints()
        if joints and scale is not None:
            j0, m0, o0 = joints[0]
            q0 = float(qpos[active.index(j0)])
            lo, hi = float(scale[0]), float(scale[1])
            base_q = (q0 - float(o0)) / float(m0) if abs(float(m0)) > 1e-9 else q0
            return float(np.clip((base_q - lo) / max(hi - lo, 1e-9), 0.0, 1.0))
    except Exception:
        pass
    return float(robot.get_left_gripper_val() if arm == "left" else robot.get_right_gripper_val())


def _sample_contacts(
    task_env: Any,
    ent_to_oid: Dict[int, str],
    left_fingers: set[str],
    right_fingers: set[str],
    robot_links: Dict[int, str],
    all_oids: Sequence[str],
) -> Dict[str, Dict[str, Any]]:
    """Extract per-object contact summary at the current simulator step."""
    per_obj: Dict[str, Dict[str, Any]] = {
        oid: {"L_f": set(), "R_f": set(), "robot_body": False, "table": False, "others": set()}
        for oid in all_oids
    }
    for contact in task_env.scene.get_contacts():
        if len(contact.points) == 0:
            continue
        e0, e1 = contact.bodies[0].entity, contact.bodies[1].entity
        id0, id1 = id(e0), id(e1)
        n0, n1 = str(e0.name), str(e1.name)
        o0, o1 = ent_to_oid.get(id0), ent_to_oid.get(id1)

        for self_oid, other_id, other_name, other_oid in ((o0, id1, n1, o1), (o1, id0, n0, o0)):
            if self_oid is None:
                continue
            entry = per_obj[self_oid]
            if other_name in left_fingers:
                entry["L_f"].add(other_name)
            elif other_name in right_fingers:
                entry["R_f"].add(other_name)
            elif other_id in robot_links:
                entry["robot_body"] = True
            elif other_name == "table":
                entry["table"] = True
            elif other_oid is not None and other_oid != self_oid:
                entry["others"].add(other_oid)

    out: Dict[str, Dict[str, Any]] = {}
    for oid, e in per_obj.items():
        out[oid] = {
            "L_f": len(e["L_f"]),
            "R_f": len(e["R_f"]),
            "robot_body": bool(e["robot_body"]),
            "table": bool(e["table"]),
            "others": sorted(e["others"]),
        }
    return out


def _color_hint(rgb: Optional[Tuple[float, float, float]]) -> str:
    if rgb is None:
        return ""
    r, g, b = rgb
    return f"rgb=({r:.2f},{g:.2f},{b:.2f})"


# ---------------------------------------------------------------------------
# Shared 1:1 Per-Step Physics Recorder (used by BOTH rollout & replay paths!)
# ---------------------------------------------------------------------------


class PhysicsStepRecorder:
    """Lossless 1:1 per-step privileged physics recorder (stride=1, ZERO subsampling).

    Used identically by `collect_base_rollouts.py` (during Step 1 rollout) AND by
    `CausalPhysicsSession` (fallback replay on legacy rollouts), guaranteeing bit-exact
    identical raw arrays and downstream physical event timelines.
    """

    def __init__(self, task_env: Any, objects: Optional[Dict[str, DiscoveredObject]] = None) -> None:
        self.env = task_env
        self.objects = objects if objects is not None else discover_scene_objects(task_env)
        self.all_oids = sorted(self.objects.keys())
        self.dynamic_oids = [oid for oid in self.all_oids if _is_dynamic_object(self.objects[oid])]
        if not self.dynamic_oids:
            self.dynamic_oids = list(self.all_oids)

        self._ent_to_oid: Dict[int, str] = {}
        for oid, obj in self.objects.items():
            for eid in obj.entity_ids:
                self._ent_to_oid[eid] = oid
        self._left_fingers = _finger_link_names(task_env.robot, "left")
        self._right_fingers = _finger_link_names(task_env.robot, "right")
        self._robot_links = _robot_link_entity_ids(task_env.robot)

        self._init_up_local: Dict[str, np.ndarray] = {}
        self.obj_meta: Dict[str, Dict[str, Any]] = {}
        for oid in self.all_oids:
            p = self.objects[oid].wrapper.get_pose()
            R0 = _quat_wxyz_to_mat(p.q)
            self._init_up_local[oid] = R0.T @ np.array([0.0, 0.0, 1.0], dtype=np.float64)
            self.obj_meta[oid] = {
                "object_id": oid,
                "model_name": self.objects[oid].model_name,
                "is_dynamic": oid in self.dynamic_oids,
                "solid_color_rgb": (
                    list(self.objects[oid].solid_color_rgb) if self.objects[oid].solid_color_rgb else None
                ),
            }

        self._qpos: List[np.ndarray] = []
        self._ee_left: List[np.ndarray] = []
        self._ee_right: List[np.ndarray] = []
        self._grip_act_L: List[float] = []
        self._grip_act_R: List[float] = []
        self._obj_poses: Dict[str, List[np.ndarray]] = {oid: [] for oid in self.all_oids}
        self._obj_up_z: Dict[str, List[float]] = {oid: [] for oid in self.all_oids}
        self._contacts: List[Dict[str, Dict[str, Any]]] = []

    def record_current_step(self) -> None:
        """Append exact current simulator physics state (must be called at step=0 and after every take_action)."""
        env = self.env
        left_q = list(env.robot.get_left_arm_jointState())
        right_q = list(env.robot.get_right_arm_jointState())
        self._qpos.append(np.asarray(left_q + right_q, dtype=np.float32))
        self._ee_left.append(np.asarray(env.robot.get_left_ee_pose(), dtype=np.float64)[:7].copy())
        self._ee_right.append(np.asarray(env.robot.get_right_ee_pose(), dtype=np.float64)[:7].copy())
        self._grip_act_L.append(_actual_gripper_opening(env, "left"))
        self._grip_act_R.append(_actual_gripper_opening(env, "right"))

        z_world = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        for oid in self.all_oids:
            p = self.objects[oid].wrapper.get_pose()
            p7 = np.concatenate([p.p, p.q]).astype(np.float64)
            self._obj_poses[oid].append(p7)
            R = _quat_wxyz_to_mat(p.q)
            self._obj_up_z[oid].append(float(np.dot(R @ self._init_up_local[oid], z_world)))

        self._contacts.append(
            _sample_contacts(
                env, self._ent_to_oid, self._left_fingers, self._right_fingers, self._robot_links, self.all_oids
            )
        )

    def finalize(self) -> Dict[str, Any]:
        """Serialize lossless 1:1 per-step arrays ready for `replay_trace.pt['step_physics']`."""
        n = len(self._ee_left)
        return {
            "schema_version": 1,
            "n_steps": n,
            "all_oids": list(self.all_oids),
            "dynamic_oids": list(self.dynamic_oids),
            "obj_meta": dict(self.obj_meta),
            "qpos": np.stack(self._qpos, axis=0).astype(np.float32) if n else np.zeros((0, 14), dtype=np.float32),
            "ee_left": np.stack(self._ee_left, axis=0).astype(np.float64) if n else np.zeros((0, 7), dtype=np.float64),
            "ee_right": np.stack(self._ee_right, axis=0).astype(np.float64) if n else np.zeros((0, 7), dtype=np.float64),
            "grip_act_L": np.asarray(self._grip_act_L, dtype=np.float32),
            "grip_act_R": np.asarray(self._grip_act_R, dtype=np.float32),
            "obj_poses": {
                oid: (
                    np.stack(self._obj_poses[oid], axis=0).astype(np.float64)
                    if n
                    else np.zeros((0, 7), dtype=np.float64)
                )
                for oid in self.all_oids
            },
            "obj_up_z": {oid: np.asarray(self._obj_up_z[oid], dtype=np.float32) for oid in self.all_oids},
            "contacts": list(self._contacts),
        }


# ---------------------------------------------------------------------------
# Single Shared Causal Timeline Builder (`step <= t_now` ONLY)
# ---------------------------------------------------------------------------


def build_timeline_from_step_physics(
    step_physics: Dict[str, Any],
    executed_actions: np.ndarray,
    *,
    task_name: str,
    seed: int,
    instruction: str,
    t_stall: Optional[int],
    t_now: int,
    extract_sec: float = 0.0,
    source_mode: str = "stored_zero_replay",
) -> Dict[str, Any]:
    """Compute strictly causal (`0..t_now`) derived kinematics and events from 1:1 `step_physics`."""
    raw_n = int(step_physics["n_steps"])
    t_now = max(0, min(int(t_now), raw_n - 1, len(executed_actions)))
    n_steps = t_now + 1
    causal_actions = np.asarray(executed_actions[:t_now], dtype=np.float64)

    all_oids = list(step_physics["all_oids"])
    dynamic_oids = list(step_physics["dynamic_oids"])
    obj_meta = dict(step_physics["obj_meta"])

    ee_left = np.asarray(step_physics["ee_left"][:n_steps], dtype=np.float64).copy()
    ee_right = np.asarray(step_physics["ee_right"][:n_steps], dtype=np.float64).copy()
    grip_act_L = np.asarray(step_physics["grip_act_L"][:n_steps], dtype=np.float32).copy()
    grip_act_R = np.asarray(step_physics["grip_act_R"][:n_steps], dtype=np.float32).copy()
    obj_poses = {oid: np.asarray(step_physics["obj_poses"][oid][:n_steps], dtype=np.float64).copy() for oid in all_oids}
    obj_up_z = {oid: np.asarray(step_physics["obj_up_z"][oid][:n_steps], dtype=np.float32).copy() for oid in all_oids}
    contacts_by_step = list(step_physics["contacts"][:n_steps])

    grip_cmd_L = np.ones(n_steps, dtype=np.float32)
    grip_cmd_R = np.ones(n_steps, dtype=np.float32)
    arm_dL2_L = np.zeros(n_steps, dtype=np.float32)
    arm_dL2_R = np.zeros(n_steps, dtype=np.float32)
    for s in range(n_steps):
        if s == 0:
            grip_cmd_L[0] = float(causal_actions[0, 6]) if len(causal_actions) else float(grip_act_L[0])
            grip_cmd_R[0] = float(causal_actions[0, 13]) if len(causal_actions) else float(grip_act_R[0])
        else:
            grip_cmd_L[s] = float(causal_actions[s - 1, 6])
            grip_cmd_R[s] = float(causal_actions[s - 1, 13])
            if s >= 2:
                arm_dL2_L[s] = float(np.linalg.norm(causal_actions[s - 1, :6] - causal_actions[s - 2, :6]))
                arm_dL2_R[s] = float(np.linalg.norm(causal_actions[s - 1, 7:13] - causal_actions[s - 2, 7:13]))

    derived: Dict[str, Dict[str, Any]] = {}
    T_ee_L_inv = [_T_inv(_pose7_to_T(ee_left[s])) for s in range(n_steps)]
    T_ee_R_inv = [_T_inv(_pose7_to_T(ee_right[s])) for s in range(n_steps)]

    for oid in dynamic_oids:
        T_obj = [_pose7_to_T(obj_poses[oid][s]) for s in range(n_steps)]
        dpos_mm = np.zeros(n_steps, dtype=np.float32)
        drot_deg = np.zeros(n_steps, dtype=np.float32)
        in_ee_dpos_1 = np.zeros(n_steps, dtype=np.float32)
        in_ee_drot_1 = np.zeros(n_steps, dtype=np.float32)
        in_ee_dpos_4 = np.zeros(n_steps, dtype=np.float32)
        in_ee_drot_4 = np.zeros(n_steps, dtype=np.float32)
        active_arm: List[str] = [""] * n_steps

        for s in range(1, n_steps):
            dp, dr = _relative_pose_diff(T_obj[s - 1], T_obj[s])
            dpos_mm[s] = dp
            drot_deg[s] = dr

            c_now = contacts_by_step[s][oid]
            c_prev = contacts_by_step[s - 1][oid]
            arm = ""
            if c_now["R_f"] > 0 and c_prev["R_f"] > 0:
                arm = "R"
                T_inv = T_ee_R_inv
            elif c_now["L_f"] > 0 and c_prev["L_f"] > 0:
                arm = "L"
                T_inv = T_ee_L_inv
            if arm:
                active_arm[s] = arm
                rel_prev = T_inv[s - 1] @ T_obj[s - 1]
                rel_now = T_inv[s] @ T_obj[s]
                ep1, er1 = _relative_pose_diff(rel_prev, rel_now)
                in_ee_dpos_1[s] = ep1
                in_ee_drot_1[s] = er1
                s0 = max(0, s - 4)
                fk = "R_f" if arm == "R" else "L_f"
                if all(contacts_by_step[k][oid][fk] > 0 for k in range(s0, s + 1)):
                    rel_0 = T_inv[s0] @ T_obj[s0]
                    ep4, er4 = _relative_pose_diff(rel_0, rel_now)
                    in_ee_dpos_4[s] = ep4
                    in_ee_drot_4[s] = er4

        derived[oid] = {
            "dpos_mm": dpos_mm,
            "drot_deg": drot_deg,
            "in_ee_dpos_1": in_ee_dpos_1,
            "in_ee_drot_1": in_ee_drot_1,
            "in_ee_dpos_4": in_ee_dpos_4,
            "in_ee_drot_4": in_ee_drot_4,
            "active_arm": active_arm,
        }

    timeline = {
        "source_mode": source_mode,
        "task_name": task_name,
        "seed": int(seed),
        "instruction": instruction,
        "t_stall": t_stall,
        "t_now": t_now,
        "n_steps": n_steps,
        "all_oids": all_oids,
        "dynamic_oids": dynamic_oids,
        "obj_meta": obj_meta,
        "ee_left": ee_left,
        "ee_right": ee_right,
        "grip_cmd_L": grip_cmd_L,
        "grip_cmd_R": grip_cmd_R,
        "grip_act_L": grip_act_L,
        "grip_act_R": grip_act_R,
        "arm_dL2_L": arm_dL2_L,
        "arm_dL2_R": arm_dL2_R,
        "obj_poses": obj_poses,
        "obj_up_z": obj_up_z,
        "contacts": contacts_by_step,
        "derived": derived,
        "extract_sec": round(float(extract_sec), 3),
    }
    timeline["events"] = detect_physical_events(timeline)
    return timeline


# ---------------------------------------------------------------------------
# Provider 1 (Primary, 0 GPU, 0 Replay): Stored Per-Step Physics + 3 MP4s
# ---------------------------------------------------------------------------


def _decode_video_steps(video_path: Path, steps: Sequence[int], max_frame: int) -> Dict[int, np.ndarray]:
    safe_steps = sorted({max(0, min(int(s), max_frame)) for s in steps})
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open video: {video_path}")
    out: Dict[int, np.ndarray] = {}
    try:
        for st in safe_steps:
            cap.set(cv2.CAP_PROP_POS_FRAMES, st)
            ok, bgr = cap.read()
            if not ok or bgr is None:
                raise RuntimeError(f"Failed decoding frame {st} from {video_path}")
            out[st] = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()
    return out


class StoredCausalPhysicsProvider:
    """Zero-GPU, zero-replay causal physics & 3-camera provider reading stored 1:1 rollout data."""

    def __init__(self, episode_dir: Path) -> None:
        self.episode_dir = Path(episode_dir).resolve()
        self.head_video = self.episode_dir / "full_video.mp4"
        self.left_video = self.episode_dir / "left_wrist_video.mp4"
        self.right_video = self.episode_dir / "right_wrist_video.mp4"
        self._trace = torch.load(self.episode_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
        if "step_physics" not in self._trace:
            raise ValueError(f"Episode missing stored `step_physics`: {self.episode_dir}")
        for vp in (self.head_video, self.left_video, self.right_video):
            if not vp.exists():
                raise FileNotFoundError(f"Episode missing stored camera video: {vp}")

        self.task_name = str(self._trace["task_name"])
        self.seed = int(self._trace["seed"])
        self.instruction = str(self._trace["instruction"])
        all_actions = np.asarray(self._trace["executed_actions"], dtype=np.float64)
        trig = self._trace.get("first_trigger") or {}
        if trig.get("triggered"):
            self.t_now = max(0, min(int(trig["t_now"]), len(all_actions)))
            self.t_stall: Optional[int] = max(0, min(int(trig["t_stall"]), self.t_now))
        else:
            self.t_now = len(all_actions)
            self.t_stall = None
        self._causal_actions = all_actions[: self.t_now].copy()
        self.timeline: Optional[Dict[str, Any]] = None

    @staticmethod
    def is_available(episode_dir: Path) -> bool:
        ep = Path(episode_dir).resolve()
        if not (
            (ep / "replay_trace.pt").exists()
            and (ep / "full_video.mp4").exists()
            and (ep / "left_wrist_video.mp4").exists()
            and (ep / "right_wrist_video.mp4").exists()
        ):
            return False
        trace = torch.load(ep / "replay_trace.pt", map_location="cpu", weights_only=False)
        return isinstance(trace.get("step_physics"), dict) and int(trace["step_physics"].get("n_steps", 0)) > 0

    def close(self) -> None:
        return None

    def extract_timeline(self) -> Dict[str, Any]:
        t0 = time.perf_counter()
        self.timeline = build_timeline_from_step_physics(
            self._trace["step_physics"],
            self._causal_actions,
            task_name=self.task_name,
            seed=self.seed,
            instruction=self.instruction,
            t_stall=self.t_stall,
            t_now=self.t_now,
            extract_sec=time.perf_counter() - t0,
            source_mode="stored_zero_replay",
        )
        return self.timeline

    def render_multiview_steps(self, steps: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
        """Decode exact 3-camera RGB frames from stored MP4s, strictly clamped to <= t_now."""
        safe_steps = sorted({max(0, min(int(s), self.t_now)) for s in steps})
        h_map = _decode_video_steps(self.head_video, safe_steps, self.t_now)
        l_map = _decode_video_steps(self.left_video, safe_steps, self.t_now)
        r_map = _decode_video_steps(self.right_video, safe_steps, self.t_now)
        return {
            s: {"head": h_map[s], "left_wrist": l_map[s], "right_wrist": r_map[s]}
            for s in safe_steps
        }


# ---------------------------------------------------------------------------
# Provider 2 (Legacy Fallback): Deterministic Replay using SAME Recorder
# ---------------------------------------------------------------------------


class CausalPhysicsSession:
    """Fallback deterministic `<= t_now` replay session for legacy rollouts lacking `step_physics`."""

    def __init__(
        self,
        episode_dir: Path,
        etude_root: Path,
        task_config: str = "demo_clean",
    ) -> None:
        self.episode_dir = Path(episode_dir).resolve()
        self.etude_root = Path(etude_root).resolve()
        self.sim_root = self.etude_root / "simulators" / "RoboTwin" / "simulator"
        self.task_config = task_config

        trace = torch.load(self.episode_dir / "replay_trace.pt", map_location="cpu", weights_only=False)
        self.task_name = str(trace["task_name"])
        self.seed = int(trace["seed"])
        self.instruction = str(trace["instruction"])
        all_actions = np.asarray(trace["executed_actions"], dtype=np.float64)
        trig = trace.get("first_trigger") or {}
        if trig.get("triggered"):
            self.t_now = max(0, min(int(trig["t_now"]), len(all_actions)))
            self.t_stall: Optional[int] = max(0, min(int(trig["t_stall"]), self.t_now))
        else:
            self.t_now = len(all_actions)
            self.t_stall = None
        self._causal_actions = all_actions[: self.t_now].copy()
        self._task_env: Any = None
        self._multiview_cache: Dict[int, Dict[str, np.ndarray]] = {}
        self.timeline: Optional[Dict[str, Any]] = None

    def _ensure_env(self) -> Any:
        if self._task_env is None:
            self._task_env = create_task_env(self.sim_root, self.task_name)
        return self._task_env

    def close(self) -> None:
        if self._task_env is not None:
            try:
                with RoboTwinContext(self.sim_root):
                    self._task_env.close_env(clear_cache=True)
            except Exception:
                pass
            self._task_env = None

    def extract_timeline(self) -> Dict[str, Any]:
        """Run silent deterministic replay 0..t_now using the exact shared `PhysicsStepRecorder`."""
        t0 = time.perf_counter()
        env = self._ensure_env()
        task_args = build_task_args(
            sim_root=self.sim_root,
            task_name=self.task_name,
            task_config=self.task_config,
            enable_depth=False,
            enable_pointcloud=False,
            render_freq=0,
        )
        with RoboTwinContext(self.sim_root):
            env.setup_demo(now_ep_num=0, seed=self.seed, is_test=True, **task_args)
            recorder = PhysicsStepRecorder(env)
            recorder.record_current_step()
            for idx in range(self.t_now):
                env.take_action(self._causal_actions[idx], action_type="qpos")
                recorder.record_current_step()
            h, l, r = capture_3cam_rgb(env)
            self._multiview_cache[self.t_now] = {"head": h, "left_wrist": l, "right_wrist": r}
            step_physics = recorder.finalize()

        self.timeline = build_timeline_from_step_physics(
            step_physics,
            self._causal_actions,
            task_name=self.task_name,
            seed=self.seed,
            instruction=self.instruction,
            t_stall=self.t_stall,
            t_now=self.t_now,
            extract_sec=time.perf_counter() - t0,
            source_mode="replay_fallback",
        )
        return self.timeline

    def render_multiview_steps(self, steps: Sequence[int]) -> Dict[int, Dict[str, np.ndarray]]:
        safe_steps = sorted({max(0, min(int(s), self.t_now)) for s in steps})
        missing = [s for s in safe_steps if s not in self._multiview_cache]
        if missing:
            env = self._ensure_env()
            task_args = build_task_args(
                sim_root=self.sim_root,
                task_name=self.task_name,
                task_config=self.task_config,
                enable_depth=False,
                enable_pointcloud=False,
                render_freq=0,
            )
            max_need = max(missing)
            missing_set = set(missing)
            with RoboTwinContext(self.sim_root):
                env.setup_demo(now_ep_num=0, seed=self.seed, is_test=True, **task_args)
                if 0 in missing_set:
                    h, l, r = capture_3cam_rgb(env)
                    self._multiview_cache[0] = {"head": h, "left_wrist": l, "right_wrist": r}
                for idx in range(max_need):
                    env.take_action(self._causal_actions[idx], action_type="qpos")
                    st = idx + 1
                    if st in missing_set:
                        h, l, r = capture_3cam_rgb(env)
                        self._multiview_cache[st] = {"head": h, "left_wrist": l, "right_wrist": r}
        return {s: self._multiview_cache[s] for s in safe_steps}


def open_causal_physics_provider(
    episode_dir: Path,
    etude_root: Path,
    task_config: str = "demo_clean",
    force_replay: bool = False,
):
    """Auto-select zero-GPU stored provider when 1:1 `step_physics` + 3 MP4s exist, else replay fallback."""
    if not force_replay and StoredCausalPhysicsProvider.is_available(episode_dir):
        return StoredCausalPhysicsProvider(episode_dir)
    return CausalPhysicsSession(episode_dir=episode_dir, etude_root=etude_root, task_config=task_config)


# ---------------------------------------------------------------------------
# 100% Task-Agnostic Chronological Physical Event Detector & Formatter
# ---------------------------------------------------------------------------


def _merge_step_windows(steps: Sequence[int], max_gap: int = 4) -> List[Tuple[int, int]]:
    if not steps:
        return []
    ordered = sorted(set(int(s) for s in steps))
    windows: List[Tuple[int, int]] = []
    cur_s = cur_e = ordered[0]
    for s in ordered[1:]:
        if s <= cur_e + max_gap:
            cur_e = s
        else:
            windows.append((cur_s, cur_e))
            cur_s = cur_e = s
    windows.append((cur_s, cur_e))
    return windows


def detect_physical_events(tl: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Extract chronological, 100% task-agnostic physical events strictly within [0, t_now]."""
    n_steps = int(tl["n_steps"])
    events: List[Dict[str, Any]] = []

    # 1. Gripper command transitions (with command vs actual finger-opening check!)
    for arm, cmd, act in (
        ("L", tl["grip_cmd_L"], tl["grip_act_L"]),
        ("R", tl["grip_cmd_R"], tl["grip_act_R"]),
    ):
        for s in range(1, n_steps):
            prev_open = float(cmd[s - 1]) >= 0.5
            curr_open = float(cmd[s]) >= 0.5
            if prev_open != curr_open:
                kind = "OPEN" if curr_open else "CLOSE"
                later = min(n_steps - 1, s + 6)
                act_now = float(act[s])
                act_later = float(act[later])
                note = ""
                if curr_open and act_later < 0.35:
                    note = f" [CMD/ACTUAL MISMATCH: actual_opening stayed {act_later:.2f} at step {later} -> fingers constrained/wedged]"
                elif (not curr_open) and act_later > 0.65:
                    note = f" [actual_opening stayed {act_later:.2f} at step {later}]"
                touched = [
                    f"{oid}({tl['contacts'][s][oid][f'{arm}_f']}f)"
                    for oid in tl["dynamic_oids"]
                    if tl["contacts"][s][oid][f"{arm}_f"] > 0
                ]
                t_str = f" touching={touched}" if touched else " touching=none"
                events.append(
                    {
                        "step": s,
                        "end_step": s,
                        "type": "GRIP_CMD",
                        "summary": f"{arm}_grip {kind} (cmd {cmd[s-1]:.2f}->{cmd[s]:.2f}, actual={act_now:.2f}->{act_later:.2f}@{later}){t_str}{note}",
                    }
                )

    # 2. Per-dynamic-object events
    for oid in tl["dynamic_oids"]:
        poses = tl["obj_poses"][oid]
        up_z = tl["obj_up_z"][oid]
        contacts = [c[oid] for c in tl["contacts"]]
        der = tl["derived"][oid]

        # 2a. Grasp contact spans
        for arm in ("L", "R"):
            fk = f"{arm}_f"
            cmd = tl[f"grip_cmd_{arm}"]
            in_touch = False
            start_s = 0
            peak_f = 0
            for s in range(n_steps):
                nf = int(contacts[s][fk])
                if nf > 0 and not in_touch:
                    in_touch = True
                    start_s = s
                    peak_f = nf
                elif nf > 0 and in_touch:
                    peak_f = max(peak_f, nf)
                elif nf == 0 and in_touch:
                    in_touch = False
                    if s - start_s >= 3:
                        z0, z1 = float(poses[start_s, 2]), float(poses[s - 1, 2])
                        z_peak = float(np.max(poses[start_s:s, 2]))
                        events.append(
                            {
                                "step": start_s,
                                "end_step": s - 1,
                                "type": "GRIPPER_CONTACT_SPAN",
                                "summary": (
                                    f"{arm}_fingers contacted `{oid}` steps {start_s}..{s-1} (max {peak_f}f, "
                                    f"z={z0:.3f}->peak {z_peak:.3f}->end {z1:.3f}m, "
                                    f"end_cmd={cmd[min(s, n_steps-1)]:.2f}, end_others={contacts[s-1]['others']}, end_table={contacts[s-1]['table']})"
                                ),
                            }
                        )
            if in_touch and (n_steps - start_s) >= 3:
                z0, z1 = float(poses[start_s, 2]), float(poses[-1, 2])
                z_peak = float(np.max(poses[start_s:, 2]))
                events.append(
                    {
                        "step": start_s,
                        "end_step": n_steps - 1,
                        "type": "GRIPPER_CONTACT_SPAN",
                        "summary": (
                            f"{arm}_fingers contacted `{oid}` steps {start_s}..{n_steps-1} (still touching at t_now, "
                            f"max {peak_f}f, z={z0:.3f}->peak {z_peak:.3f}->end {z1:.3f}m)"
                        ),
                    }
                )

        # 2b. In-gripper slip / collision pivot while gripper is CLOSED
        slip_steps = []
        for s in range(1, n_steps):
            arm = der["active_arm"][s]
            if not arm:
                continue
            if float(tl[f"grip_cmd_{arm}"][s]) >= 0.5:
                continue
            if float(der["in_ee_drot_4"][s]) >= 12.0 or float(der["in_ee_dpos_4"][s]) >= 15.0 or float(der["in_ee_drot_1"][s]) >= 6.0:
                slip_steps.append(s)
        for ws, we in _merge_step_windows(slip_steps, max_gap=5):
            arm = der["active_arm"][ws] or der["active_arm"][we] or "?"
            if arm in ("L", "R"):
                fk = f"{arm}_f"
                first_touch_age = 0
                k = ws
                while k > 0 and contacts[k - 1][fk] > 0:
                    first_touch_age += 1
                    k -= 1
                if first_touch_age < 6 and (we - ws) < 6 and float(np.max(der["in_ee_drot_4"][ws : we + 1])) < 20.0:
                    continue
            peak_s = ws + int(np.argmax(der["in_ee_drot_4"][ws : we + 1] + der["in_ee_dpos_4"][ws : we + 1]))
            max_rot = float(np.max(der["in_ee_drot_4"][ws : we + 1]))
            max_pos = float(np.max(der["in_ee_dpos_4"][ws : we + 1]))
            dz_mm = (float(poses[we, 2]) - float(poses[max(0, ws - 1), 2])) * 1000.0
            other_hits = sorted({o for k in range(max(0, ws - 2), min(n_steps, we + 3)) for o in contacts[k]["others"]})
            table_hit = any(contacts[k]["table"] for k in range(ws, we + 1))
            events.append(
                {
                    "step": ws,
                    "end_step": we,
                    "type": "IN_GRIPPER_SLIP_OR_PIVOT",
                    "summary": (
                        f"`{oid}` SLIPPED/PIVOTED inside CLOSED {arm}_gripper at steps {ws}..{we} (peak@{peak_s}: "
                        f"in_ee_drot={max_rot:.1f}deg, in_ee_dpos={max_pos:.1f}mm, dz={dz_mm:+.1f}mm, "
                        f"up_z {up_z[max(0, ws-1)]:.2f}->{up_z[we]:.2f}, contact_others={other_hits}, table={table_hit})"
                    ),
                }
            )

        # 2c. Unheld / post-release motion, drop, knock-over, or topple
        free_motion_steps = []
        for s in range(1, n_steps):
            held = (contacts[s]["L_f"] > 0 and float(tl["grip_cmd_L"][s]) < 0.5) or (
                contacts[s]["R_f"] > 0 and float(tl["grip_cmd_R"][s]) < 0.5
            )
            if held:
                continue
            if float(der["dpos_mm"][s]) >= 6.0 or float(der["drot_deg"][s]) >= 8.0 or contacts[s]["robot_body"]:
                free_motion_steps.append(s)
        for ws, we in _merge_step_windows(free_motion_steps, max_gap=4):
            s_pre = max(0, ws - 1)
            net_pos_mm = float(np.linalg.norm(poses[we, :3] - poses[s_pre, :3])) * 1000.0
            dz_mm = (float(poses[we, 2]) - float(poses[s_pre, 2])) * 1000.0
            net_rot_deg = _rot_angle_deg(_quat_wxyz_to_mat(poses[s_pre, 3:7]), _quat_wxyz_to_mat(poses[we, 3:7]))
            if net_pos_mm < 15.0 and abs(dz_mm) < 15.0 and net_rot_deg < 15.0:
                continue
            body_hit = any(contacts[k]["robot_body"] for k in range(max(0, ws - 2), min(n_steps, we + 2)))
            f_hit = any((contacts[k]["L_f"] > 0 or contacts[k]["R_f"] > 0) for k in range(max(0, ws - 2), min(n_steps, we + 2)))
            other_hits = sorted({o for k in range(max(0, ws - 2), min(n_steps, we + 2)) for o in contacts[k]["others"]})
            events.append(
                {
                    "step": ws,
                    "end_step": we,
                    "type": "UNHELD_DROP_OR_DISTURBANCE",
                    "summary": (
                        f"`{oid}` moved/fell while unheld at steps {ws}..{we}: "
                        f"net_dpos={net_pos_mm:.1f}mm (dz={dz_mm:+.1f}mm), net_drot={net_rot_deg:.1f}deg, "
                        f"up_z {up_z[s_pre]:.2f}->{up_z[we]:.2f}, z={poses[s_pre,2]:.3f}->{poses[we,2]:.3f}m, "
                        f"finger_touch={f_hit}, robot_body_hit={body_hit}, others={other_hits}"
                    ),
                }
            )

        # 2d. Dynamic object <-> other object/fixture contact onset/offset
        prev_others: set[str] = set(contacts[0]["others"])
        for s in range(1, n_steps):
            curr_others = set(contacts[s]["others"])
            added = sorted(curr_others - prev_others)
            removed = sorted(prev_others - curr_others)
            if added:
                events.append(
                    {
                        "step": s,
                        "end_step": s,
                        "type": "OBJ_CONTACT_ON",
                        "summary": f"`{oid}` began touching {added} at step {s} (z={poses[s,2]:.3f}m, up_z={up_z[s]:.2f}, L_f={contacts[s]['L_f']}, R_f={contacts[s]['R_f']})",
                    }
                )
            if removed and not any(other in contacts[min(n_steps - 1, s + 2)]["others"] for other in removed):
                events.append(
                    {
                        "step": s,
                        "end_step": s,
                        "type": "OBJ_CONTACT_OFF",
                        "summary": f"`{oid}` lost contact with {removed} at step {s} (z={poses[s,2]:.3f}m, up_z={up_z[s]:.2f}, L_f={contacts[s]['L_f']}, R_f={contacts[s]['R_f']})",
                    }
                )
            prev_others = curr_others

    # 3. Large arm joint-displacement spikes (>= 0.15 rad in 1 step)
    for arm, dL2 in (("L", tl["arm_dL2_L"]), ("R", tl["arm_dL2_R"])):
        spike_steps = [s for s in range(1, n_steps) if float(dL2[s]) >= 0.15]
        for ws, we in _merge_step_windows(spike_steps, max_gap=2):
            pk = ws + int(np.argmax(dL2[ws : we + 1]))
            events.append(
                {
                    "step": pk,
                    "end_step": we,
                    "type": "ARM_MOTION_SPIKE",
                    "summary": f"{arm}_arm abrupt joint jump at step {pk} (dL2={dL2[pk]:.3f} rad, grip_cmd={tl[f'grip_cmd_{arm}'][pk]:.2f}, actual={tl[f'grip_act_{arm}'][pk]:.2f})",
                }
            )

    events.sort(key=lambda e: (e["step"], e["end_step"], e["type"]))
    return events


def format_objects_table(tl: Dict[str, Any]) -> str:
    """Concise 100% task-agnostic object table comparing step=0 and step=t_now."""
    lines = ["object_id | kind | color | pos@0 -> pos@t_now (dxyz) | up_z@t_now | contacts@t_now"]
    lines.append("----------+------+-------+---------------------------+------------+---------------")
    t_now = int(tl["t_now"])
    for oid in tl["all_oids"]:
        meta = tl["obj_meta"][oid]
        kind = "dynamic" if meta["is_dynamic"] else "static"
        col = _color_hint(tuple(meta["solid_color_rgb"])) if meta["solid_color_rgb"] else "-"
        p0 = tl["obj_poses"][oid][0, :3]
        pn = tl["obj_poses"][oid][t_now, :3]
        dxyz = float(np.linalg.norm(pn - p0))
        uz = float(tl["obj_up_z"][oid][t_now])
        c = tl["contacts"][t_now][oid]
        c_parts = []
        if c["L_f"]:
            c_parts.append(f"L_grip({c['L_f']}f)")
        if c["R_f"]:
            c_parts.append(f"R_grip({c['R_f']}f)")
        if c["robot_body"]:
            c_parts.append("robot_body")
        if c["table"]:
            c_parts.append("table")
        if c["others"]:
            c_parts.extend(c["others"])
        c_str = ",".join(c_parts) if c_parts else "none(airborne)"
        lines.append(
            f"{oid} | {kind} | {col} | "
            f"[{p0[0]:+.3f},{p0[1]:+.3f},{p0[2]:+.3f}]->[{pn[0]:+.3f},{pn[1]:+.3f},{pn[2]:+.3f}] ({dxyz:.3f}m) | "
            f"{uz:+.3f} | {c_str}"
        )
    return "\n".join(lines)


def format_event_timeline(tl: Dict[str, Any], max_events: int = 45) -> str:
    """Format chronological physical events strictly within [0, t_now]."""
    events = tl.get("events") or []
    if not events:
        return "(No significant physical events detected before t_now.)"
    if len(events) > max_events:
        priority = {"IN_GRIPPER_SLIP_OR_PIVOT", "UNHELD_DROP_OR_DISTURBANCE", "GRIP_CMD", "GRIPPER_CONTACT_SPAN", "ARM_MOTION_SPIKE"}
        filtered = [e for e in events if e["type"] in priority]
        events = filtered if len(filtered) <= max_events else filtered[:max_events]
    lines = []
    for e in events:
        span = f"step {e['step']}" if e["step"] == e["end_step"] else f"steps {e['step']}..{e['end_step']}"
        lines.append(f"- [{span}] ({e['type']}) {e['summary']}")
    return "\n".join(lines)


def format_physics_window_table(
    tl: Dict[str, Any],
    start_step: int,
    end_step: int,
    stride: int = 1,
) -> Dict[str, Any]:
    """Return dense step-by-step privileged physics telemetry strictly clamped to [0, t_now]."""
    t_now = int(tl["t_now"])
    req_s, req_e, req_st = int(start_step), int(end_step), max(1, int(stride))
    notes: List[str] = []
    if req_e > t_now:
        notes.append(f"CAUSAL GUARD: end_step={req_e} clamped to t_now={t_now}.")
    s = max(0, min(req_s, t_now))
    e = max(s, min(req_e, t_now))
    steps = list(range(s, e + 1, req_st))
    if len(steps) > 45:
        eff_st = max(req_st, int(math.ceil((e - s + 1) / 45.0)))
        steps = list(range(s, e + 1, eff_st))
        notes.append(f"Stride auto-adjusted to {eff_st} to keep <= 45 rows.")
    else:
        eff_st = req_st

    lines = ["step | L_cmd/act(dL2) | R_cmd/act(dL2) | dynamic objects [oid: z, up_z, in_ee(dp/dr), contacts]"]
    lines.append("-----+----------------+----------------+-------------------------------------------------------")
    for st in steps:
        l_str = f"{tl['grip_cmd_L'][st]:.2f}/{tl['grip_act_L'][st]:.2f}({tl['arm_dL2_L'][st]:.2f})"
        r_str = f"{tl['grip_cmd_R'][st]:.2f}/{tl['grip_act_R'][st]:.2f}({tl['arm_dL2_R'][st]:.2f})"
        obj_parts = []
        for oid in tl["dynamic_oids"]:
            p = tl["obj_poses"][oid][st]
            uz = float(tl["obj_up_z"][oid][st])
            c = tl["contacts"][st][oid]
            der = tl["derived"][oid]
            c_tags = []
            if c["L_f"]:
                c_tags.append(f"Lf{c['L_f']}")
            if c["R_f"]:
                c_tags.append(f"Rf{c['R_f']}")
            if c["robot_body"]:
                c_tags.append("body")
            if c["table"]:
                c_tags.append("tbl")
            c_tags.extend(c["others"])
            ee_note = ""
            if der["active_arm"][st]:
                ee_note = f" ee({der['in_ee_dpos_4'][st]:.0f}mm/{der['in_ee_drot_4'][st]:.0f}d)"
            obj_parts.append(f"{oid}:z={p[2]:.3f},u={uz:+.2f}{ee_note}[{','.join(c_tags) or 'air'}]")
        lines.append(f"{st:4d} | {l_str:14s} | {r_str:14s} | " + " ; ".join(obj_parts))

    return {
        "effective_range": [s, e],
        "effective_stride": eff_st,
        "returned_steps": steps,
        "clamped_notes": notes,
        "table_text": "\n".join(lines),
    }
