"""Offline evaluation helpers: seed fixtures and score recall/search against JSON probes."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx


@dataclass
class ProbeOutcome:
    probe_type: str
    description: str
    query: str
    ok: bool
    rank: int | None
    mrr: float


@dataclass
class ServiceEvaluation:
    recall_hit_rate: float
    search_hit_rate: float
    recall_mrr: float
    search_mrr: float
    combined_relevance_pct: float
    recall_outcomes: list[ProbeOutcome] = field(default_factory=list)
    search_outcomes: list[ProbeOutcome] = field(default_factory=list)


def _first_match_rank(contents_lower: list[str], needles: list[str]) -> int | None:
    for i, blob in enumerate(contents_lower):
        if any(n.lower() in blob for n in needles):
            return i + 1
    return None


def _mrr(rank: int | None) -> float:
    return 1.0 / rank if rank else 0.0


def seed_conversations(
    client: httpx.Client,
    root: Path,
    *,
    conversations_file: str = "conversations.json",
) -> None:
    conv = json.loads((root / "fixtures" / conversations_file).read_text(encoding="utf-8"))
    for sc in conv["scenarios"]:
        for t in sc["turns"]:
            r = client.post(
                "/turns",
                json={
                    "session_id": t["session_id"],
                    "user_id": sc["user_id"],
                    "messages": t["messages"],
                    "timestamp": t["timestamp"],
                    "metadata": {},
                },
            )
            if r.status_code != 201:
                raise RuntimeError(f"POST /turns failed {r.status_code}: {r.text}")


def cleanup_users(
    client: httpx.Client,
    root: Path,
    *,
    conversations_file: str = "conversations.json",
) -> None:
    conv = json.loads((root / "fixtures" / conversations_file).read_text(encoding="utf-8"))
    for sc in conv["scenarios"]:
        client.delete(f"/users/{sc['user_id']}")


def evaluate_recall(
    client: httpx.Client,
    root: Path,
    *,
    probes_file: str = "probes.json",
    max_tokens: int = 512,
) -> list[ProbeOutcome]:
    probes = json.loads((root / "fixtures" / probes_file).read_text(encoding="utf-8"))
    outcomes: list[ProbeOutcome] = []
    for p in probes["probes"]:
        r = client.post(
            "/recall",
            json={
                "query": p["query"],
                "session_id": p["session_id"],
                "user_id": p["user_id"],
                "max_tokens": max_tokens,
            },
        )
        if r.status_code != 200:
            outcomes.append(
                ProbeOutcome(
                    probe_type="recall",
                    description=p.get("description", ""),
                    query=p["query"],
                    ok=False,
                    rank=None,
                    mrr=0.0,
                )
            )
            continue
        ctx = r.json()["context"].lower()
        must_any = p.get("must_include_any")
        if must_any is None:
            must_any = []
        must_not = p.get("must_not_include") or []
        if must_any:
            ok = any(k.lower() in ctx for k in must_any)
        else:
            ok = True
        bad = any(k.lower() in ctx for k in must_not)
        ok = ok and not bad
        outcomes.append(
            ProbeOutcome(
                probe_type="recall",
                description=p.get("description", ""),
                query=p["query"],
                ok=ok,
                rank=1 if ok else None,
                mrr=1.0 if ok else 0.0,
            )
        )
    return outcomes


def evaluate_search(
    client: httpx.Client,
    root: Path,
    *,
    search_probes_file: str = "search_probes.json",
) -> list[ProbeOutcome]:
    cfg = json.loads((root / "fixtures" / search_probes_file).read_text(encoding="utf-8"))
    top_k = int(cfg.get("top_k", 10))
    outcomes: list[ProbeOutcome] = []
    for p in cfg["probes"]:
        r = client.post(
            "/search",
            json={
                "query": p["query"],
                "session_id": p["session_id"],
                "user_id": p["user_id"],
                "limit": top_k,
            },
        )
        if r.status_code != 200:
            outcomes.append(
                ProbeOutcome(
                    probe_type="search",
                    description=p.get("description", ""),
                    query=p["query"],
                    ok=False,
                    rank=None,
                    mrr=0.0,
                )
            )
            continue
        results = r.json().get("results") or []
        contents = [str(x.get("content", "")).lower() for x in results]
        needles = p.get("match_any") or []
        rank = _first_match_rank(contents, needles)
        ok = rank is not None
        outcomes.append(
            ProbeOutcome(
                probe_type="search",
                description=p.get("description", ""),
                query=p["query"],
                ok=ok,
                rank=rank,
                mrr=_mrr(rank),
            )
        )
    return outcomes


def run_full_evaluation(
    base_url: str,
    root: Path | None = None,
    *,
    timeout: float = 120.0,
    cleanup: bool = True,
    conversations_file: str = "conversations.json",
    probes_file: str = "probes.json",
    search_probes_file: str = "search_probes.json",
) -> ServiceEvaluation:
    root = root or Path(__file__).resolve().parents[1]
    with httpx.Client(base_url=base_url.rstrip("/"), timeout=timeout) as client:
        seed_conversations(client, root, conversations_file=conversations_file)
        try:
            recall = evaluate_recall(client, root, probes_file=probes_file)
            search = evaluate_search(client, root, search_probes_file=search_probes_file)
        finally:
            if cleanup:
                cleanup_users(client, root, conversations_file=conversations_file)

    r_hit = sum(1 for o in recall if o.ok) / len(recall) if recall else 0.0
    s_hit = sum(1 for o in search if o.ok) / len(search) if search else 0.0
    r_mrr = sum(o.mrr for o in recall) / len(recall) if recall else 0.0
    s_mrr = sum(o.mrr for o in search) / len(search) if search else 0.0
    combined = 100.0 * (r_hit + s_hit) / 2.0

    return ServiceEvaluation(
        recall_hit_rate=r_hit,
        search_hit_rate=s_hit,
        recall_mrr=r_mrr,
        search_mrr=s_mrr,
        combined_relevance_pct=combined,
        recall_outcomes=recall,
        search_outcomes=search,
    )


def run_tl_regression(
    base_url: str,
    root: Path | None = None,
    *,
    timeout: float = 120.0,
    cleanup: bool = True,
) -> ServiceEvaluation:
    """Stricter local suite (fixtures/tl_*.json) aligned with challenge §9 categories."""
    return run_full_evaluation(
        base_url,
        root,
        timeout=timeout,
        cleanup=cleanup,
        conversations_file="tl_conversations.json",
        probes_file="tl_probes.json",
        search_probes_file="tl_search_probes.json",
    )


def report_lines(ev: ServiceEvaluation) -> list[str]:
    lines: list[str] = []
    lines.append("=== Memory service evaluation ===")
    lines.append("")
    lines.append(
        f"Recall:  hit_rate={ev.recall_hit_rate:.1%}  MRR={ev.recall_mrr:.3f}  "
        f"({sum(1 for o in ev.recall_outcomes if o.ok)}/{len(ev.recall_outcomes)} probes)"
    )
    lines.append(
        f"Search:  hit_rate={ev.search_hit_rate:.1%}  MRR@k={ev.search_mrr:.3f}  "
        f"({sum(1 for o in ev.search_outcomes if o.ok)}/{len(ev.search_outcomes)} probes)"
    )
    lines.append("")
    lines.append(f"Combined relevance score: {ev.combined_relevance_pct:.1f}%")
    lines.append("  (average of recall hit-rate and search hit-rate, ×100)")
    lines.append("")
    lines.append("--- Recall probes ---")
    for o in ev.recall_outcomes:
        lines.append(f"  [{'PASS' if o.ok else 'FAIL'}] {o.description}: {o.query[:60]}…")
    lines.append("")
    lines.append("--- Search probes ---")
    for o in ev.search_outcomes:
        rk = f"rank={o.rank}" if o.rank else "miss"
        lines.append(f"  [{'PASS' if o.ok else 'FAIL'}] {rk}  {o.description}: {o.query[:60]}…")
    return lines


def report_json(ev: ServiceEvaluation) -> dict[str, Any]:
    return {
        "recall_hit_rate": ev.recall_hit_rate,
        "search_hit_rate": ev.search_hit_rate,
        "recall_mrr": ev.recall_mrr,
        "search_mrr_at_k": ev.search_mrr,
        "combined_relevance_pct": ev.combined_relevance_pct,
        "recall_probes": [
            {
                "ok": o.ok,
                "query": o.query,
                "description": o.description,
                "mrr": o.mrr,
            }
            for o in ev.recall_outcomes
        ],
        "search_probes": [
            {
                "ok": o.ok,
                "query": o.query,
                "description": o.description,
                "rank": o.rank,
                "mrr": o.mrr,
            }
            for o in ev.search_outcomes
        ],
    }
