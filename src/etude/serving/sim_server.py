"""Resident local HTTP Sim Server wrapping RoboTwin 2.0 + cuRobo + Task-Agnostic RUA Harness.

Intended to run on 3090 (`amax`) with `CUDA_VISIBLE_DEVICES=0`, bound to `127.0.0.1:18102`.
Keeps GPU 0 SAPIEN + cuRobo warm across episodes and exposes clean HTTP JSON endpoints:
  - GET  /health
  - POST /reset_episode
  - POST /smoke_snapshot
  - POST /scene_state
  - POST /object_details
  - POST /compute_geometry
  - POST /exec_tool
  - POST /rollback
  - POST /record_clean
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict

import torch
from flask import Flask, jsonify, request

ETUDE_ROOT = Path(__file__).resolve().parents[3]
if str(ETUDE_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ETUDE_ROOT / "src"))


def _bootstrap_robotwin(sim_root: Path) -> None:
    sim_root = sim_root.resolve()
    for p in (str(sim_root), str(sim_root / "description" / "utils")):
        if p not in sys.path:
            sys.path.insert(0, p)
    os.chdir(sim_root)


def create_app(etude_root: Path, task_config: str = "demo_clean") -> Flask:
    root = Path(etude_root).resolve()
    sim_root = root / "simulators" / "RoboTwin" / "simulator"
    _bootstrap_robotwin(sim_root)

    from etude.rua.clean_recorder import record_clean_pass, render_rescue_preview_mp4
    from etude.rua.sim_harness import PrivilegedSimHarness, _ensure_curobo_obb_cache
    from etude.sim.robotwin_env import build_task_args
    import sapien.core as sapien
    from envs.robot import Robot

    _ensure_curobo_obb_cache(obb_slots=16)

    t0 = time.perf_counter()
    print(f"[SimServer] Warming up SAPIEN + RoboTwin + cuRobo on GPU (cwd={os.getcwd()})...", flush=True)

    task_args = build_task_args(
        sim_root=sim_root,
        task_name="generic_warmup",
        task_config=task_config,
        enable_depth=False,
        enable_pointcloud=False,
        render_freq=0,
    )
    warmup_scene = sapien.Scene([sapien.physx.PhysxCpuSystem(), sapien.render.RenderSystem("cuda:0")])
    warmup_scene.set_timestep(1 / 250)
    warmup_robot = Robot(warmup_scene, need_topp=True, **task_args)
    warmup_robot.set_planner(warmup_scene)
    warmup_robot.init_joints()
    load_sec = time.perf_counter() - t0

    harness = PrivilegedSimHarness(sim_root=sim_root, task_config=task_config)

    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    vram_alloc = torch.cuda.memory_allocated(0) / 2**30 if torch.cuda.is_available() else 0.0
    vram_res = torch.cuda.memory_reserved(0) / 2**30 if torch.cuda.is_available() else 0.0
    print(
        f"[SimServer] Full RUA Server READY in {load_sec:.1f}s | gpu={gpu_name} | "
        f"vram_alloc={vram_alloc:.2f}GB | vram_reserved={vram_res:.2f}GB",
        flush=True,
    )

    app = Flask(__name__)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    lock = threading.Lock()
    state: Dict[str, Any] = {
        "started_at": time.time(),
        "load_sec": round(load_sec, 2),
        "mode": "full_rua_harness",
        "num_requests": 0,
        "warmup_scene": warmup_scene,
        "warmup_robot": warmup_robot,
    }

    def _release_warmup_if_needed() -> None:
        if state["warmup_robot"] is not None or state["warmup_scene"] is not None:
            state["warmup_robot"] = None
            state["warmup_scene"] = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    @app.route("/health", methods=["GET"])
    def health():
        v_alloc = torch.cuda.memory_allocated(0) / 2**30 if torch.cuda.is_available() else 0.0
        v_res = torch.cuda.memory_reserved(0) / 2**30 if torch.cuda.is_available() else 0.0
        v_peak = torch.cuda.max_memory_allocated(0) / 2**30 if torch.cuda.is_available() else 0.0
        return jsonify(
            {
                "status": "ok",
                "ready": True,
                "service": "robotwin_curobo_sim_server",
                "mode": state["mode"],
                "active_task": harness.current_task_name,
                "active_seed": harness.current_seed,
                "stack_depth": len(harness.clean_stack),
                "gpu_name": gpu_name,
                "vram_alloc_gb": round(v_alloc, 3),
                "vram_reserved_gb": round(v_res, 3),
                "vram_peak_gb": round(v_peak, 3),
                "load_sec": state["load_sec"],
                "uptime_sec": round(time.time() - state["started_at"], 1),
                "num_requests": state["num_requests"],
            }
        )

    @app.route("/reset_episode", methods=["POST"])
    def reset_episode():
        payload = request.get_json(force=True)
        with lock:
            state["num_requests"] += 1
            _release_warmup_if_needed()
            res = harness.reset_to_episode(
                task_name=str(payload["task_name"]),
                seed=int(payload["seed"]),
                executed_actions=payload.get("executed_actions") or [],
                t_start=int(payload.get("t_start", 0)),
            )
        return jsonify(res)

    @app.route("/smoke_snapshot", methods=["POST"])
    def smoke_snapshot():
        with lock:
            state["num_requests"] += 1
            res = harness.run_snapshot_smoke_test()
        return jsonify(res)

    @app.route("/scene_state", methods=["POST"])
    def scene_state():
        payload = request.get_json(force=True) or {}
        with lock:
            state["num_requests"] += 1
            res = harness.get_scene_state(include_image=bool(payload.get("include_image", True)))
        return jsonify(res)

    @app.route("/object_details", methods=["POST"])
    def object_details():
        payload = request.get_json(force=True)
        with lock:
            state["num_requests"] += 1
            res = harness.get_object_details(str(payload["object_id"]))
        return jsonify(res)

    @app.route("/compute_geometry", methods=["POST"])
    def compute_geom():
        payload = request.get_json(force=True)
        with lock:
            state["num_requests"] += 1
            res = harness.compute_geometry(op=str(payload["op"]), params=payload.get("params") or {})
        return jsonify(res)

    @app.route("/exec_tool", methods=["POST"])
    def exec_tool():
        payload = request.get_json(force=True)
        with lock:
            state["num_requests"] += 1
            res = harness.exec_primitive(
                tool_name=str(payload["tool_name"]),
                args=payload.get("args") or {},
            )
        return jsonify(res)

    @app.route("/rollback", methods=["POST"])
    def rollback():
        payload = request.get_json(force=True)
        with lock:
            state["num_requests"] += 1
            res = harness.rollback(to_step=int(payload.get("to_step", 0)))
        return jsonify(res)

    @app.route("/record_clean", methods=["POST"])
    def record_clean():
        payload = request.get_json(force=True)
        save_freq = int(payload.get("save_freq", 15))
        save_traj_path = Path(payload["save_traj_path"]) if payload.get("save_traj_path") else None
        preview_video_path = Path(payload["preview_video_path"]) if payload.get("preview_video_path") else None
        base_video_path = Path(payload["base_video_path"]) if payload.get("base_video_path") else None
        metadata = payload.get("metadata") or {}

        with lock:
            state["num_requests"] += 1
            rec = record_clean_pass(
                harness=harness,
                save_freq=save_freq,
                save_traj_path=save_traj_path,
                metadata=metadata,
            )
            head_frames = rec.pop("head_frames", [])
            preview_str = None
            if rec.get("hard_gate_passed") and preview_video_path is not None and base_video_path is not None:
                preview_str = render_rescue_preview_mp4(
                    save_path=preview_video_path,
                    base_video_path=base_video_path,
                    t_start=harness.t_start,
                    clean_head_frames=head_frames,
                    pre_window=32,
                    fps=15,
                )
            rec["preview_video_path"] = preview_str
        return jsonify(rec)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Resident RoboTwin + cuRobo + RUA Sim Server")
    parser.add_argument("--etude-root", type=str, default=str(ETUDE_ROOT))
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18102)
    parser.add_argument("--task-config", type=str, default="demo_clean")
    args = parser.parse_args()

    app = create_app(etude_root=Path(args.etude_root), task_config=args.task_config)
    app.run(host=args.host, port=args.port, threaded=True, use_reloader=False)


if __name__ == "__main__":
    main()
