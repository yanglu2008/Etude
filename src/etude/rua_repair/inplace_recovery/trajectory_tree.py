"""Persistent Trajectory Tree for In-Place Recovery RUA.

Records root takeover state (node 0) and every executed action attempt (succeeded
and failed/auto-rolled-back) in an atomic JSON file (`trajectory_tree.json`).
Supports arbitrary branching via `checkout_node(node_id)`, concise global overview
via `list_tree()`, and Two-Phase solve tracking (`solved_nodes`, `best_solved_node`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional


def summarize_args(tool_name: str, args: Dict[str, Any]) -> Dict[str, Any]:
    """Return a concise, human- and VLM-readable subset of primitive arguments."""
    keep = (
        "object_id", "arm", "contact_point_id", "pre_grasp_dis", "grasp_dis", "lift_dz",
        "verify_contact", "functional_point_id", "target_object_id", "target_functional_point_id",
        "constrain", "pre_dis", "dis", "pre_dis_axis", "is_open", "retreat_dis",
        "dx", "dy", "dz", "move_axis", "target_pos",
    )
    out: Dict[str, Any] = {k: args[k] for k in keep if k in args and args[k] is not None}
    if tool_name == "grasp_object" and args.get("grasp_pose_xyz_wxyz") is not None:
        gp = args["grasp_pose_xyz_wxyz"]
        out["explicit_grasp_xyz"] = [round(float(v), 3) for v in gp[:3]] if isinstance(gp, list) and len(gp) >= 3 else True
    if isinstance(args.get("target_pose"), list) and len(args["target_pose"]) >= 3:
        out["target_xyz"] = [round(float(v), 3) for v in args["target_pose"][:3]]
    return out


class TrajectoryTree:
    """Persistent branching tree of executed recovery actions anchored at node 0 (`t_now`)."""

    def __init__(self, path: Path, origin: Dict[str, Any], init_state: Dict[str, Any]) -> None:
        self.path = Path(path)
        self.origin = dict(origin)
        raw_ok = bool(init_state.get("check_success", False))
        settled = bool(init_state.get("settled_check_success", False))
        clear = bool(init_state.get("grippers_clear_of_objects", False))
        self.nodes: Dict[int, Dict[str, Any]] = {
            0: {
                "id": 0,
                "parent": None,
                "turn": 0,
                "tool": "takeover",
                "args": {},
                "ok": True,
                "check_success": raw_ok,
                "settled_check_success": settled,
                "grippers_clear": clear,
                "solved": bool(raw_ok and settled and clear),
                "error": None,
                "object_deltas": {},
                "lineage_depth": 0,
                "elapsed_sec": 0.0,
                "origin": self.origin,
            }
        }
        self.active_node: int = 0
        self.solved_nodes: List[int] = []
        self.best_solved_node: Optional[int] = None
        self.checkout_history: List[Dict[str, Any]] = []
        self.submitted_node: Optional[int] = None
        self.submission_mode: str = "none"
        self._save()

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "origin": self.origin,
            "active_node": self.active_node,
            "active_lineage": self.lineage(self.active_node),
            "node_count": len(self.nodes),
            "solved_nodes": list(self.solved_nodes),
            "best_solved_node": self.best_solved_node,
            "submitted_node": self.submitted_node,
            "submission_mode": self.submission_mode,
            "checkout_history": self.checkout_history,
            "nodes": [self.nodes[nid] for nid in sorted(self.nodes.keys())],
        }
        tmp = self.path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def _recompute_best_solved(self) -> None:
        if not self.solved_nodes:
            self.best_solved_node = None
            return
        self.best_solved_node = min(
            self.solved_nodes,
            key=lambda nid: (int(self.nodes[nid]["lineage_depth"]), int(nid)),
        )

    def record_attempt(
        self,
        *,
        node_id: int,
        parent_id: int,
        turn: int,
        tool: str,
        args: Dict[str, Any],
        ok: bool,
        check_success: bool,
        settled_check_success: bool,
        grippers_clear: bool,
        error: Optional[str],
        object_deltas: Dict[str, Any],
        elapsed_sec: float = 0.0,
        snapshot_summary: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        parent_depth = int(self.nodes[parent_id]["lineage_depth"]) if parent_id in self.nodes else 0
        depth = (parent_depth + 1) if ok else parent_depth
        solved = bool(ok and check_success and settled_check_success and grippers_clear)
        rec: Dict[str, Any] = {
            "id": int(node_id),
            "parent": int(parent_id),
            "turn": int(turn),
            "tool": str(tool),
            "args": {k: v for k, v in (args or {}).items() if not str(k).startswith("_")},
            "args_brief": summarize_args(tool, args or {}),
            "ok": bool(ok),
            "check_success": bool(check_success),
            "settled_check_success": bool(settled_check_success),
            "grippers_clear": bool(grippers_clear),
            "solved": solved,
            "error": str(error)[:240] if error else None,
            "object_deltas": object_deltas or {},
            "lineage_depth": depth,
            "elapsed_sec": round(float(elapsed_sec), 3),
        }
        if ok and snapshot_summary is not None:
            rec["snapshot_summary"] = snapshot_summary
        self.nodes[int(node_id)] = rec
        if ok:
            self.active_node = int(node_id)
            if solved and int(node_id) not in self.solved_nodes:
                self.solved_nodes.append(int(node_id))
                self._recompute_best_solved()
        self._save()
        return rec

    def record_checkout(self, node_id: int, turn: int) -> None:
        prev = self.active_node
        self.active_node = int(node_id)
        self.checkout_history.append({"turn": int(turn), "from_node": prev, "to_node": int(node_id)})
        self._save()

    def mark_submitted(self, node_id: int, mode: str) -> None:
        self.submitted_node = int(node_id)
        self.submission_mode = str(mode)
        self._save()

    def has_node(self, node_id: int) -> bool:
        return int(node_id) in self.nodes

    def is_accepted(self, node_id: int) -> bool:
        nid = int(node_id)
        return nid in self.nodes and bool(self.nodes[nid]["ok"])

    def is_solved(self, node_id: int) -> bool:
        return int(node_id) in self.solved_nodes

    def best_solved(self) -> Optional[int]:
        return self.best_solved_node

    def ranked_solved_nodes(self, preferred: Optional[int] = None) -> List[int]:
        ordered = sorted(
            self.solved_nodes,
            key=lambda nid: (int(self.nodes[nid]["lineage_depth"]), int(nid)),
        )
        if preferred is not None and int(preferred) in ordered:
            pref = int(preferred)
            ordered = [pref] + [n for n in ordered if n != pref]
        return ordered

    def lineage(self, node_id: int) -> List[int]:
        nid: Optional[int] = int(node_id)
        if nid not in self.nodes:
            return [0]
        path: List[int] = []
        seen: set[int] = set()
        while nid is not None and nid not in seen and nid in self.nodes:
            seen.add(nid)
            path.append(nid)
            nid = self.nodes[nid]["parent"]
        return path[::-1]

    def compact_status(self) -> Dict[str, Any]:
        return {
            "active_node": self.active_node,
            "active_lineage": self.lineage(self.active_node),
            "tree_nodes": len(self.nodes),
            "solved_nodes": list(self.solved_nodes),
            "best_solved_node": self.best_solved_node,
        }

    def list_view(self, max_nodes: int = 80) -> Dict[str, Any]:
        ordered_ids = sorted(self.nodes.keys())
        shown_ids = ordered_ids[-int(max_nodes):] if len(ordered_ids) > max_nodes else ordered_ids
        rows: List[Dict[str, Any]] = []
        for nid in shown_ids:
            n = self.nodes[nid]
            row: Dict[str, Any] = {
                "id": n["id"],
                "parent": n["parent"],
                "depth": n["lineage_depth"],
                "tool": n["tool"],
                "ok": n["ok"],
            }
            if n.get("args_brief"):
                row["args"] = n["args_brief"]
            if n["solved"]:
                row["solved"] = True
            elif n["ok"] and n["check_success"]:
                row["raw_success_unsettled"] = True
            if n.get("error"):
                row["error"] = n["error"][:120]
            if n.get("object_deltas"):
                row["deltas"] = {
                    oid: round(float(d.get("dist_m", 0.0)), 3)
                    for oid, d in n["object_deltas"].items()
                }
            rows.append(row)
        return {
            "active_node": self.active_node,
            "active_lineage": self.lineage(self.active_node),
            "total_nodes": len(self.nodes),
            "solved_candidates": [
                {
                    "node_id": nid,
                    "lineage_depth": int(self.nodes[nid]["lineage_depth"]),
                    "lineage": self.lineage(nid),
                }
                for nid in self.ranked_solved_nodes()
            ],
            "best_solved_node": self.best_solved_node,
            "nodes": rows,
        }
