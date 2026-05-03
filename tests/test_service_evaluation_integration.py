"""Full-stack evaluation: same probes as scripts/eval_memory_service.py (integration)."""

import os

import pytest

from src.service_evaluation import run_full_evaluation, report_json

BASE = os.getenv("MEMORY_SERVICE_URL", "http://127.0.0.1:8080")


def _enabled() -> bool:
    return os.getenv("RUN_INTEGRATION") == "1" and bool(os.getenv("OPENAI_API_KEY"))


pytestmark = pytest.mark.integration


@pytest.mark.skipif(not _enabled(), reason="Set RUN_INTEGRATION=1 and OPENAI_API_KEY")
def test_service_evaluation_end_to_end():
    """Machine-check recall + search probe suites; assert minimum combined quality."""
    ev = run_full_evaluation(BASE, cleanup=True)

    assert ev.recall_outcomes, "no recall probes ran"
    assert ev.search_outcomes, "no search probes ran"

    assert ev.recall_hit_rate >= 0.5, f"recall hit rate too low: {ev.recall_hit_rate}"
    assert ev.search_hit_rate >= 0.5, f"search hit rate too low: {ev.search_hit_rate}"

    payload = report_json(ev)
    assert "combined_relevance_pct" in payload
    assert payload["combined_relevance_pct"] == ev.combined_relevance_pct
