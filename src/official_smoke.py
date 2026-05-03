"""Exact payloads from challenge §7 «We provide: a smoke test» (live API only)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import httpx

USER_ID = "user-1"
SESSION_INGEST = "smoke-1"
SESSION_RECALL = "smoke-2"

TURN_BODY: dict[str, Any] = {
    "session_id": SESSION_INGEST,
    "user_id": USER_ID,
    "messages": [
        {
            "role": "user",
            "content": "I just moved to Berlin from NYC last month. Loving it so far.",
        },
        {
            "role": "assistant",
            "content": "That sounds exciting! Berlin is a great city. How are you settling in?",
        },
    ],
    "timestamp": "2025-03-15T10:30:00Z",
    "metadata": {},
}

RECALL_BODY: dict[str, Any] = {
    "query": "Where does this user live?",
    "session_id": SESSION_RECALL,
    "user_id": USER_ID,
    "max_tokens": 512,
}


@dataclass
class OfficialSmokeResult:
    health_ok: bool
    turn_status: int
    recall_status: int
    recall_mentions_berlin: bool
    recall_mentions_nyc: bool
    memories_count: int
    memories_have_keys: bool
    errors: list[str]

    @property
    def ok(self) -> bool:
        return (
            self.health_ok
            and self.turn_status == 201
            and self.recall_status == 200
            and self.recall_mentions_berlin
            and self.memories_count > 0
            and self.memories_have_keys
            and not self.errors
        )


def run_official_smoke(client: httpx.Client, *, cleanup_user: bool = True) -> OfficialSmokeResult:
    """Run the challenge smoke sequence. Optionally DELETE /users/user-1 at the end."""
    errors: list[str] = []

    h = client.get("/health")
    health_ok = h.status_code == 200

    w = client.post("/turns", json=TURN_BODY)
    if w.status_code != 201:
        errors.append(f"POST /turns expected 201, got {w.status_code}: {w.text[:500]}")

    r = client.post("/recall", json=RECALL_BODY)
    recall_status = r.status_code
    ctx = ""
    if r.status_code == 200:
        ctx = (r.json().get("context") or "").lower()
    else:
        errors.append(f"POST /recall expected 200, got {r.status_code}: {r.text[:500]}")

    recall_mentions_berlin = "berlin" in ctx
    recall_mentions_nyc = "nyc" in ctx or "new york" in ctx

    m = client.get(f"/users/{USER_ID}/memories")
    memories_count = 0
    memories_have_keys = False
    if m.status_code == 200:
        mems = m.json().get("memories") or []
        memories_count = len(mems)
        memories_have_keys = all(
            isinstance(x.get("key"), str) and len(x.get("key", "").strip()) > 0 for x in mems
        )
        if memories_count == 0:
            errors.append("GET /memories returned zero rows (expected structured memories)")
        if mems and not memories_have_keys:
            errors.append("memories missing non-empty key field")
    else:
        errors.append(f"GET /memories expected 200, got {m.status_code}")

    if not recall_mentions_berlin:
        errors.append("recall context should mention Berlin (challenge smoke note)")

    if cleanup_user:
        d = client.delete(f"/users/{USER_ID}")
        if d.status_code not in (204, 404):
            errors.append(f"DELETE /users/{USER_ID} expected 204, got {d.status_code}")

    return OfficialSmokeResult(
        health_ok=health_ok,
        turn_status=w.status_code,
        recall_status=r.status_code,
        recall_mentions_berlin=recall_mentions_berlin,
        recall_mentions_nyc=recall_mentions_nyc,
        memories_count=memories_count,
        memories_have_keys=memories_have_keys,
        errors=errors,
    )


def report_lines(res: OfficialSmokeResult) -> list[str]:
    lines = [
        "=== Challenge §7 official smoke ===",
        f"GET  /health                     → {'OK' if res.health_ok else 'FAIL'}",
        f"POST /turns (smoke-1, user-1)    → {res.turn_status}",
        f"POST /recall (Berlin query)      → {res.recall_status}",
        f"  context mentions Berlin        → {res.recall_mentions_berlin}",
        f"  context mentions NYC/move      → {res.recall_mentions_nyc} (ideal, not required)",
        f"GET  /users/user-1/memories      → count={res.memories_count}, structured keys={res.memories_have_keys}",
        f"OVERALL                          → {'PASS' if res.ok else 'FAIL'}",
    ]
    for e in res.errors:
        lines.append(f"  ! {e}")
    return lines
