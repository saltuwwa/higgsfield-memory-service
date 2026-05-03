"""Optional: verify Postgres volume survives `docker compose restart app` (challenge §7).

Requires: compose stack running, same host as Docker CLI.

Usage::

    set RUN_INTEGRATION=1
    set OPENAI_API_KEY=sk-...
    set RUN_DOCKER_RESTART_TEST=1
    pytest tests/test_persistence_integration.py -v
"""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

import httpx
import pytest

BASE = os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080")
ROOT = Path(__file__).resolve().parents[1]


def _enabled() -> bool:
    return (
        os.getenv("RUN_INTEGRATION") == "1"
        and bool(os.getenv("OPENAI_API_KEY"))
        and os.getenv("RUN_DOCKER_RESTART_TEST") == "1"
    )


pytestmark = pytest.mark.integration


@pytest.mark.skipif(not _enabled(), reason="RUN_INTEGRATION=1, OPENAI_API_KEY, RUN_DOCKER_RESTART_TEST=1")
def test_memories_recallable_after_app_container_restart():
    uid = "persist-smoke-user"
    sid = "persist-smoke-session"
    marker = "PERSIST_MARKER_ZZ_7741"

    with httpx.Client(base_url=BASE, timeout=120.0) as c:
        w = c.post(
            "/turns",
            json={
                "session_id": sid,
                "user_id": uid,
                "messages": [
                    {
                        "role": "user",
                        "content": f"Remember this exact token for persistence tests: {marker}",
                    },
                ],
                "timestamp": "2025-03-15T10:30:00Z",
                "metadata": {},
            },
        )
        assert w.status_code == 201

        subprocess.run(
            ["docker", "compose", "restart", "app"],
            cwd=ROOT,
            check=True,
            timeout=180,
        )

        deadline = time.time() + 120
        while time.time() < deadline:
            try:
                if c.get("/health").status_code == 200:
                    break
            except httpx.HTTPError:
                pass
            time.sleep(2)
        else:
            pytest.fail("service did not become healthy after restart")

        r = c.post(
            "/recall",
            json={
                "query": "What token must you remember?",
                "session_id": sid,
                "user_id": uid,
                "max_tokens": 512,
            },
        )
        assert r.status_code == 200
        ctx = r.json().get("context") or ""
        assert marker.lower() in ctx.lower()

        c.delete(f"/users/{uid}")
