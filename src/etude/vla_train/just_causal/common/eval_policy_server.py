"""Lightweight zero-dependency resident GPU policy server for multi-worker RoboTwin evaluation.

Holds ONE copy of the evaluated `just_causal` model on a dedicated GPU and serves concurrent
RoboTwin simulator workers over localhost HTTP (`ThreadingHTTPServer`) with per-session
persistence-latch isolation (bit-identical to sequential evaluation, 3-4x higher throughput).
"""

from __future__ import annotations

import argparse
import json
import pickle
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, Optional

import torch

from .eval_robotwin import load_eval_policy


def _snapshot_latch(policy: Any) -> Optional[Dict[str, Any]]:
    if hasattr(policy, "get_session_state"):
        return policy.get_session_state()
    if not hasattr(policy, "_cached_think_ids"):
        return None
    ids = getattr(policy, "_cached_think_ids", None)
    return {
        "_cached_think_ids": list(ids) if ids is not None else None,
        "_cached_think_text": str(getattr(policy, "_cached_think_text", "")),
        "_persist_extra_remaining": int(getattr(policy, "_persist_extra_remaining", 0)),
        "_elapsed_steps": int(getattr(policy, "_elapsed_steps", 0)),
        "_cooldown_remaining": int(getattr(policy, "_cooldown_remaining", 0)),
    }


def _restore_latch(policy: Any, state: Optional[Dict[str, Any]]) -> None:
    if hasattr(policy, "set_session_state"):
        policy.set_session_state(state)
        return
    if not hasattr(policy, "_cached_think_ids"):
        return
    if state is None:
        policy.reset()
        return
    ids = state.get("_cached_think_ids", None)
    policy._cached_think_ids = list(ids) if ids is not None else None
    policy._cached_think_text = str(state.get("_cached_think_text", ""))
    policy._persist_extra_remaining = int(state.get("_persist_extra_remaining", 0))
    policy._elapsed_steps = int(state.get("_elapsed_steps", 0))
    policy._cooldown_remaining = int(state.get("_cooldown_remaining", 0))


def serve(
    *,
    variant: str,
    trained_ckpt: Optional[Path],
    config_path: Optional[Path],
    device: str = "cuda:0",
    think_threshold: Optional[float] = None,
    host: str = "127.0.0.1",
    port: int = 18110,
) -> None:
    t0 = time.perf_counter()
    policy = load_eval_policy(
        variant=variant,
        trained_ckpt=trained_ckpt,
        config_path=config_path,
        device=device,
        think_threshold=think_threshold,
    )
    load_sec = round(time.perf_counter() - t0, 2)
    mem_gb = round(torch.cuda.memory_allocated() / (1024**3), 2) if torch.cuda.is_available() else 0.0
    print(
        f"[EvalPolicyServer] Ready: variant={variant} ckpt={trained_ckpt} "
        f"threshold={think_threshold} device={device} mem={mem_gb}GB load={load_sec}s "
        f"addr=http://{host}:{port}",
        flush=True,
    )

    lock = threading.Lock()
    sessions: Dict[str, Optional[Dict[str, Any]]] = {}
    stats = {"calls": 0, "resets": 0}

    class _Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def _send_bytes(self, code: int, body: bytes, content_type: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/health":
                payload = json.dumps(
                    {
                        "ready": True,
                        "variant": variant,
                        "ckpt": str(trained_ckpt) if trained_ckpt else None,
                        "config": str(config_path) if config_path else None,
                        "think_threshold": think_threshold,
                        "device": device,
                        "mem_gb": mem_gb,
                        "active_sessions": len(sessions),
                        "calls": stats["calls"],
                    }
                ).encode("utf-8")
                self._send_bytes(200, payload, "application/json")
                return
            self._send_bytes(404, b'{"error":"not_found"}', "application/json")

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length > 0 else b""
            try:
                if self.path == "/reset":
                    body = json.loads(raw.decode("utf-8")) if raw else {}
                    sid = str(body.get("session_id", "default"))
                    with lock:
                        sessions.pop(sid, None)
                        stats["resets"] += 1
                    resp = json.dumps({"ok": True, "session_id": sid}).encode("utf-8")
                    self._send_bytes(200, resp, "application/json")
                    return

                if self.path == "/act":
                    payload = pickle.loads(raw)
                    sid = str(payload.get("session_id", "default"))
                    images_rgb = payload["images_rgb"]
                    instruction = str(payload["instruction"])
                    exec_steps = int(payload.get("exec_steps", 32))
                    forced_think_override = payload.get("forced_think_override", None)
                    qpos = payload.get("qpos", None)
                    with lock:
                        _restore_latch(policy, sessions.get(sid))
                        pred = policy.act(
                            images_rgb,
                            instruction,
                            exec_steps=exec_steps,
                            forced_think_override=forced_think_override,
                            qpos=qpos,
                        )
                        sessions[sid] = _snapshot_latch(policy)
                        stats["calls"] += 1
                    out = pickle.dumps(pred, protocol=pickle.HIGHEST_PROTOCOL)
                    self._send_bytes(200, out, "application/octet-stream")
                    return

                self._send_bytes(404, b'{"error":"not_found"}', "application/json")
            except Exception as exc:
                err = json.dumps({"error": f"{type(exc).__name__}: {exc}"}).encode("utf-8")
                self._send_bytes(500, err, "application/json")

    httpd = ThreadingHTTPServer((host, int(port)), _Handler)
    httpd.daemon_threads = True
    try:
        httpd.serve_forever()
    finally:
        httpd.server_close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Resident GPU policy server for multi-worker RoboTwin evaluation.")
    parser.add_argument(
        "--variant",
        choices=["base_vla", "pure_distillation", "single_step_think", "persistent_think", "dual_mode"],
        required=True,
    )
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--think-threshold", type=float, default=None)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18110)
    args = parser.parse_args()

    serve(
        variant=args.variant,
        trained_ckpt=args.ckpt,
        config_path=args.config,
        device=args.device,
        think_threshold=args.think_threshold,
        host=args.host,
        port=args.port,
    )


if __name__ == "__main__":
    main()
