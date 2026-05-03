"""TL-style stricter suite (fixtures/tl_*.json)."""

import os

import pytest

from src.service_evaluation import run_tl_regression

BASE = os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080")


def _enabled() -> bool:
    return os.getenv("RUN_INTEGRATION") == "1" and bool(os.getenv("OPENAI_API_KEY"))


pytestmark = pytest.mark.integration


@pytest.mark.skipif(not _enabled(), reason="RUN_INTEGRATION=1 and OPENAI_API_KEY")
def test_tl_regression_minimum_quality():
    """Local proxy for §9 categories — threshold below self-eval defaults (noise probe is brittle)."""
    ev = run_tl_regression(BASE, cleanup=True)
    assert ev.recall_outcomes and ev.search_outcomes
    assert ev.combined_relevance_pct >= 55.0, (
        f"TL combined score low: {ev.combined_relevance_pct}% — inspect failures above"
    )
