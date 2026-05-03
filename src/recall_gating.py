"""Noise resistance for /recall: skip dumping unrelated stable facts into the prompt."""

from __future__ import annotations

import math

from src.models import Memory


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0.0 or nb == 0.0:
        return 0.0
    return dot / (na * nb)


def max_query_memory_similarity(query_emb: list[float], memories: list[Memory]) -> float:
    best = 0.0
    for m in memories:
        if m.embedding is None:
            continue
        best = max(best, cosine_similarity(query_emb, m.embedding))
    return best


def gate_stable_rows(
    query_emb: list[float],
    stable_rows: list[Memory],
    min_cos: float,
) -> list[Memory]:
    """
    When ``min_cos`` > 0, drop the stable profile block if the query is weakly related
    to every stored embedding (typical off-topic / noise probes).

    ``min_cos`` <= 0 disables gating (legacy behaviour: always show stable facts).
    """
    if min_cos <= 0.0:
        return stable_rows
    if not stable_rows:
        return stable_rows
    if max_query_memory_similarity(query_emb, stable_rows) < min_cos:
        return []
    return stable_rows


def gate_ranked_memories(
    query_emb: list[float],
    ranked: list[tuple[Memory, float]],
    min_cos: float,
) -> list[tuple[Memory, float]]:
    """
    Drop hybrid retrieval hits when the query is unrelated to every returned memory
    (max cosine below ``min_cos``). Reduces off-topic «Relevant memories» / search noise.

    ``min_cos`` <= 0 disables (always return ranked list as-is).
    """
    if min_cos <= 0.0 or not ranked:
        return ranked
    mems = [m for m, _ in ranked]
    if max_query_memory_similarity(query_emb, mems) < min_cos:
        return []
    return ranked
