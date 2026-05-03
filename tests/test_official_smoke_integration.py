"""Live run of challenge §7 official smoke (same as scripts/run_official_smoke.py)."""

import os

import httpx
import pytest

from src.official_smoke import run_official_smoke

BASE = os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080")


def _enabled() -> bool:
    return os.getenv("RUN_INTEGRATION") == "1" and bool(os.getenv("OPENAI_API_KEY"))


pytestmark = pytest.mark.integration


@pytest.mark.skipif(not _enabled(), reason="RUN_INTEGRATION=1 and OPENAI_API_KEY")
def test_challenge_pdf_smoke_exact_payloads():
    with httpx.Client(base_url=BASE, timeout=120.0) as client:
        res = run_official_smoke(client, cleanup_user=True)
    assert res.ok, res.errors
