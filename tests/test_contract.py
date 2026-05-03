"""Contract roundtrip (integration)."""

import os

import httpx
import pytest

BASE = os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080")


def _enabled() -> bool:
    return os.getenv("RUN_INTEGRATION") == "1" and bool(os.getenv("OPENAI_API_KEY"))


pytestmark = pytest.mark.integration


@pytest.mark.skipif(not _enabled(), reason="Set RUN_INTEGRATION=1 and OPENAI_API_KEY for live tests")
def test_write_recall_roundtrip():
    session = "contract-session-1"
    user = "contract-user-1"
    body_turn = {
        "session_id": session,
        "user_id": user,
        "messages": [
            {"role": "user", "content": "My favorite color is teal."},
            {"role": "assistant", "content": "Teal is a great color."},
        ],
        "timestamp": "2025-03-15T10:30:00Z",
        "metadata": {},
    }
    with httpx.Client(base_url=BASE, timeout=120.0) as c:
        w = c.post("/turns", json=body_turn)
        assert w.status_code == 201
        assert "id" in w.json()

        r = c.post(
            "/recall",
            json={
                "query": "What is this user's favorite color?",
                "session_id": session,
                "user_id": user,
                "max_tokens": 256,
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert "context" in data and "citations" in data
        assert isinstance(data["citations"], list)

        m = c.get(f"/users/{user}/memories")
        assert m.status_code == 200
        assert "memories" in m.json()

        c.delete(f"/sessions/{session}")
        assert c.delete(f"/users/{user}").status_code == 204
