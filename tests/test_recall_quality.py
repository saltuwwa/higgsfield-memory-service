"""Recall quality against fixtures/probes.json (integration)."""

import json
import os
from pathlib import Path

import httpx
import pytest

BASE = os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080")


def _enabled() -> bool:
    return os.getenv("RUN_INTEGRATION") == "1" and bool(os.getenv("OPENAI_API_KEY"))


pytestmark = pytest.mark.integration


@pytest.mark.skipif(not _enabled(), reason="Set RUN_INTEGRATION=1 and OPENAI_API_KEY")
def test_fixture_probe_recall_quality():
    root = Path(__file__).resolve().parents[1]
    conv = json.loads((root / "fixtures" / "conversations.json").read_text(encoding="utf-8"))
    probes = json.loads((root / "fixtures" / "probes.json").read_text(encoding="utf-8"))

    with httpx.Client(base_url=BASE, timeout=120.0) as c:
        for sc in conv["scenarios"]:
            for t in sc["turns"]:
                assert (
                    c.post(
                        "/turns",
                        json={
                            "session_id": t["session_id"],
                            "user_id": sc["user_id"],
                            "messages": t["messages"],
                            "timestamp": t["timestamp"],
                            "metadata": {},
                        },
                    ).status_code
                    == 201
                )

        hits = 0
        total = len(probes["probes"])
        for p in probes["probes"]:
            r = c.post(
                "/recall",
                json={
                    "query": p["query"],
                    "session_id": p["session_id"],
                    "user_id": p["user_id"],
                    "max_tokens": 512,
                },
            )
            assert r.status_code == 200
            ctx = r.json()["context"].lower()
            ok = any(k.lower() in ctx for k in p["must_include_any"])
            bad = any(k.lower() in ctx for k in (p.get("must_not_include") or []))
            if ok and not bad:
                hits += 1

        assert hits >= max(1, int(total * 0.5)), f"recall quality {hits}/{total}"

        for sc in conv["scenarios"]:
            c.delete(f"/users/{sc['user_id']}")
