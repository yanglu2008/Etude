"""API-key assignment and request diagnostics for the historical RUA runners."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import shlex
import threading
import time
from urllib.parse import urlsplit

import requests


def _append_json(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as log:
        log.write(json.dumps(row, ensure_ascii=False) + "\n")


@dataclass
class RUAApiKey:
    alias: str
    secret: str = field(repr=False)
    _not_before: float = field(default=0.0, init=False, repr=False)
    _lock: threading.Lock = field(default_factory=threading.Lock, init=False, repr=False)

    def defer(self, delay: float) -> None:
        with self._lock:
            self._not_before = max(self._not_before, time.monotonic() + delay)

    def wait(self) -> None:
        while True:
            with self._lock:
                remaining = self._not_before - time.monotonic()
            if remaining <= 0:
                return
            time.sleep(remaining)

    def redact(self, text: str) -> str:
        text = text.replace(self.secret, "[REDACTED]")
        return re.sub(r"(?i)\bbearer\s+[^\s,;\"']+|\bsk-[\w-]+|data:[^\s\"']+", "[REDACTED]", text)


def load_rua_api_keys(path: Path) -> tuple[RUAApiKey, ...]:
    entries: dict[int, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"\s*(?:export\s+)?RUA_API_KEY_([1-9]\d*)\s*=\s*(.*)", line)
        if match is None:
            continue
        number = int(match[1])
        values = shlex.split(match[2], comments=True)
        if number in entries or len(values) != 1 or not values[0]:
            raise ValueError(f"RUA_API_KEY_{number} must have one nonempty definition.")
        entries[number] = values[0]
    if len(entries) < 2 or len(set(entries.values())) != len(entries):
        raise ValueError("The RUA key file must define at least two distinct keys.")
    return tuple(RUAApiKey(f"key_{number}", entries[number]) for number in sorted(entries))


class RUAJobQueue:
    """Draw the next job and its API key together, when a worker is ready."""

    def __init__(self, jobs, keys: tuple[RUAApiKey, ...], log_path: Path) -> None:
        self._jobs = iter(jobs)
        self._keys = keys
        self._log_path = log_path
        self._lock = threading.Lock()
        self._dequeued = 0

    def take(self):
        with self._lock:
            job = next(self._jobs)
            if not self._keys:
                return job, None
            key = self._keys[self._dequeued % len(self._keys)]
            self._dequeued += 1
            _, track, episode = job
            _append_json(self._log_path, {
                "dequeue_index": self._dequeued, "episode_name": episode["episode_name"],
                "track": track, "key_alias": key.alias,
            })
            return job, key


@dataclass(frozen=True)
class RUAApiDiagnostics:
    path: Path
    key: RUAApiKey

    def record(
        self, endpoint: str, payload: dict, *, turn: int | None, t_start: int | None,
        attempt: int, kind: str, detail: str, response: requests.Response | None = None,
    ) -> None:
        messages = []
        image_count = 0
        for message in payload["messages"]:
            content = message.get("content")
            blocks = [block.get("type") for block in content] if isinstance(content, list) else None
            image_count += blocks.count("image_url") if blocks is not None else 0
            messages.append({
                "role": message["role"],
                "content": blocks if blocks is not None else type(content).__name__,
                "tool_call_id": message.get("tool_call_id"),
                "tool_calls": [
                    {"id": call.get("id"), "name": (call.get("function") or {}).get("name")}
                    for call in message.get("tool_calls") or []
                ],
                "has_reasoning_content": "reasoning_content" in message,
            })

        headers = {}
        if response is not None:
            headers = {
                name.lower(): self.key.redact(value)
                for name, value in response.headers.items()
                if name.lower() in {"request-id", "x-request-id", "x-litellm-call-id", "retry-after"}
                or name.lower().startswith(("ratelimit", "x-ratelimit"))
            }
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        safe_detail = self.key.redact(detail)
        _append_json(self.path, {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "key_alias": self.key.alias, "episode_name": self.path.parent.parent.name,
            "track": self.path.parent.name, "version": self.path.parent.parent.parent.name,
            "turn": turn, "t_start": t_start, "attempt": attempt, "kind": kind,
            "method": "POST", "path": urlsplit(endpoint).path, "model": payload["model"],
            "request_sha256": hashlib.sha256(encoded).hexdigest(), "request_bytes": len(encoded),
            "image_count": image_count, "messages": messages,
            "tools": [tool["function"]["name"] for tool in payload.get("tools", [])],
            "tool_choice": payload.get("tool_choice"), "max_tokens": payload.get("max_tokens"),
            "http_status": response.status_code if response is not None else None,
            "response_headers": headers, "response_body": safe_detail[:8000],
            "response_body_truncated": len(safe_detail) > 8000,
        })
