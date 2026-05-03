"""Concurrent users must not bleed (integration)."""

import os

import httpx
import pytest

BASE = os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080")


def _enabled() -> bool:
    return os.getenv("RUN_INTEGRATION") == "1" and bool(os.getenv("OPENAI_API_KEY"))


pytestmark = pytest.mark.integration


@pytest.mark.skipif(not _enabled(), reason="Set RUN_INTEGRATION=1 and OPENAI_API_KEY")
def test_two_users_memories_do_not_bleed():
    """Structured memories for user B must not appear under user A's GET /users/.../memories."""
    with httpx.Client(base_url=BASE, timeout=120.0) as c:
        for uid, marker in [("iso-user-a", "UNIQUE_MARKER_ALPHA_XYZ"), ("iso-user-b", "UNIQUE_MARKER_BETA_QRS")]:
            assert (
                c.post(
                    "/turns",
                    json={
                        "session_id": f"s-{uid}",
                        "user_id": uid,
                        "messages": [
                            {
                                "role": "user",
                                "content": f"Remember this secret token for me: {marker}",
                            }
                        ],
                        "timestamp": "2025-03-15T10:30:00Z",
                        "metadata": {},
                    },
                ).status_code
                == 201
            )

        ma = " ".join(m["value"] for m in c.get("/users/iso-user-a/memories").json()["memories"])
        mb = " ".join(m["value"] for m in c.get("/users/iso-user-b/memories").json()["memories"])

        assert "UNIQUE_MARKER_ALPHA_XYZ" in ma
        assert "UNIQUE_MARKER_BETA_QRS" in mb
        assert "UNIQUE_MARKER_BETA_QRS" not in ma
        assert "UNIQUE_MARKER_ALPHA_XYZ" not in mb

        for uid in ["iso-user-a", "iso-user-b"]:
            c.delete(f"/users/{uid}")
