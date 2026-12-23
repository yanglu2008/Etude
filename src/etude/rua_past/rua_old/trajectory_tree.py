"""Persistent recovery branches and their compact native control logs."""

from __future__ import annotations

import gzip
import json
from pathlib import Path


class TrajectoryTree:
    def __init__(self, path: Path, origin: dict) -> None:
        self.path = path
        self.nodes = [{"id": 0, "parent": None, "accepted": True, "takeover": origin}]
        self.active = 0
        self.entries = {}
        self._save()

    def _save(self) -> None:
        temp = self.path.with_suffix(".tmp")
        temp.write_text(json.dumps({"active": self.active, "nodes": self.nodes}, ensure_ascii=False) + "\n")
        temp.replace(self.path)

    def add(self, tool, args, result, entry, controls, source_pose) -> dict:
        node_id = len(self.nodes)
        ticks = sum(max(
            (len(part["position"]) if "position" in part else int(part["num_step"]) for part in row.values() if part is not None),
            default=0,
        ) for row in (controls[-1] if controls else ()))
        node = {
            "id": node_id, "parent": self.active, "tool": tool, "args": entry.args if entry else args,
            "accepted": entry is not None, "goal": bool(result.get("check_success")),
            "error": result.get("error"), "planning_failure": result.get("planning_failure"),
            "motion_phases": result.get("motion_phases"), "native_ticks": ticks,
            "source_object_pose": source_pose,
        }
        if any(controls):
            control_path = self.path.with_name(f"trajectory_motion_{node_id:03d}.json.gz")
            temporary = control_path.with_suffix(".tmp")
            with gzip.open(temporary, "wt", encoding="utf-8") as out:
                json.dump(controls, out, default=lambda value: value.tolist(), separators=(",", ":"))
            temporary.replace(control_path)
            node["motion_path"] = control_path.name
        self.nodes.append(node)
        if entry is not None:
            self.entries[node_id] = entry
            self.active = node_id
        self._save()
        return node

    def node(self, node_id: int) -> dict:
        if node_id < 0 or node_id >= len(self.nodes):
            raise ValueError(f"Unknown trajectory node {node_id}.")
        return self.nodes[node_id]

    def lineage(self, node_id: int) -> list[int]:
        self.node(node_id)
        route = []
        while node_id is not None:
            route.append(node_id)
            node_id = self.nodes[node_id]["parent"]
        return route[::-1]

    def checkout(self, node_id: int) -> None:
        self.active = node_id
        self._save()

    def inspect(self, start: int, limit: int) -> dict:
        if start < 0 or not 1 <= limit <= 100:
            raise ValueError("Use a non-negative start and a limit from 1 to 100.")
        fields = ("id", "parent", "tool", "args", "accepted", "goal", "error", "native_ticks")
        return {
            "active_node": self.active, "active_lineage": self.lineage(self.active), "node_count": len(self.nodes),
            "nodes": [{name: node[name] for name in fields if name in node} for node in self.nodes[start:start + limit]],
        }

    def suffix(self, anchor: int, leaf: int, delete: int) -> list[dict]:
        line = self.lineage(leaf)
        if anchor not in line or not self.node(leaf)["accepted"]:
            raise ValueError("The anchor must be on the path to a playable leaf.")
        suffix = line[line.index(anchor) + 1:]
        if delete < 0 or delete > len(suffix):
            raise ValueError("The delete count is outside the suffix.")
        return [
            {"tool_name": self.nodes[node]["tool"], "args": self.nodes[node]["args"], "reference_node": node}
            for node in suffix[delete:]
        ]
