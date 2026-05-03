"""Hybrid retrieval: pgvector ANN + PostgreSQL FTS + RRF + optional cross-encoder rerank."""

from __future__ import annotations

import re
import uuid
from collections import defaultdict
from sqlalchemy import and_, func, or_, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from src.config import Settings
from src.embeddings import embed_query
from src.models import Memory, Turn


def memory_scope_clause(user_id: str | None, session_id: str):
    """Recall/search scope: full user when user_id set; else memories tied to this session only."""
    if user_id is not None:
        return Memory.user_id == user_id
    return and_(Memory.user_id.is_(None), Memory.source_session == session_id)


_rr_model = None


def _employment_query_hint(query: str) -> bool:
    """True when the query likely asks about work / role (FTS often misses 'job' vs values without that word)."""
    q = query.lower()
    needles = (
        "job",
        "work",
        "career",
        "employ",
        "position",
        "company",
        "where do i work",
        "what do i do",
        "my role",
        "my office",
    )
    return any(n in q for n in needles)


def _get_cross_encoder(settings: Settings):
    global _rr_model
    if settings.disable_reranker:
        return None
    if _rr_model is None:
        from sentence_transformers import CrossEncoder

        _rr_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")
    return _rr_model


async def hybrid_search(
    session: AsyncSession,
    settings: Settings,
    client,
    *,
    query: str,
    user_id: str | None,
    session_id: str,
    limit: int,
    query_embedding: list[float] | None = None,
) -> list[tuple[Memory, float]]:
    """Returns memories with relevance scores (reranker logits mapped to a stable scale when enabled)."""
    scope = and_(Memory.active.is_(True), memory_scope_clause(user_id, session_id))
    if query_embedding is not None:
        q_emb = query_embedding
    else:
        q_emb = await embed_query(
            client,
            settings.embedding_model,
            query,
            dimensions=settings.embedding_dimensions,
        )

    vec_stmt = (
        select(Memory)
        .where(scope, Memory.embedding.is_not(None))
        .order_by(Memory.embedding.cosine_distance(q_emb))
        .limit(30)
    )
    vec_rows = list((await session.execute(vec_stmt)).scalars().all())

    doc = func.to_tsvector("english", func.concat_ws(" ", Memory.key, Memory.value))
    tsq = func.plainto_tsquery("english", query)
    fts_stmt = (
        select(Memory)
        .where(
            scope,
            text(
                "to_tsvector('english', coalesce(memories.key,'') || ' ' || coalesce(memories.value,'')) "
                "@@ plainto_tsquery('english', :fts_query)"
            ).bindparams(fts_query=query),
        )
        .order_by(func.ts_rank_cd(doc, tsq).desc())
        .limit(30)
    )
    fts_rows = list((await session.execute(fts_stmt)).scalars().all())

    vec_ids = [m.id for m in vec_rows]
    fts_ids = [m.id for m in fts_rows]

    k = 60
    rrf: dict[uuid.UUID, float] = defaultdict(float)

    for i, mid in enumerate(vec_ids):
        rrf[mid] += 1.0 / (k + i + 1)
    for i, mid in enumerate(fts_ids):
        rrf[mid] += 1.0 / (k + i + 1)

    if not rrf:
        return []

    mem_map: dict[uuid.UUID, Memory] = {m.id: m for m in vec_rows}
    for m in fts_rows:
        mem_map.setdefault(m.id, m)

    expanded = _extract_entities(query, [mem_map[i] for i in list(rrf.keys())[:10] if i in mem_map])
    if expanded:
        ilikes = [Memory.value.ilike(f"%{e}%") for e in expanded[:8]]
        if ilikes:
            extra_stmt = (
                select(Memory)
                .where(
                    scope,
                    Memory.embedding.is_not(None),
                    or_(*ilikes),
                )
                .limit(15)
            )
            extra_rows = list((await session.execute(extra_stmt)).scalars().all())
            for m in extra_rows:
                if m.id not in rrf:
                    rrf[m.id] = 0.15
                    mem_map[m.id] = m

    pool_ids = sorted(rrf.keys(), key=lambda x: rrf[x], reverse=True)[:25]

    if _employment_query_hint(query):
        emp_stmt = select(Memory).where(scope, Memory.key.like("employment%"))
        emp_rows = list((await session.execute(emp_stmt)).scalars().all())
        if emp_rows:
            for m in emp_rows:
                mem_map[m.id] = m
            emp_ids = [m.id for m in emp_rows]
            seen: set[uuid.UUID] = set()
            merged: list[uuid.UUID] = []
            for eid in emp_ids:
                if eid not in seen:
                    merged.append(eid)
                    seen.add(eid)
            for pid in pool_ids:
                if pid not in seen and len(merged) < 25:
                    merged.append(pid)
                    seen.add(pid)
            pool_ids = merged

    pool = [mem_map[i] for i in pool_ids if i in mem_map]

    ce = _get_cross_encoder(settings)
    if ce is not None and pool:
        pairs = [[query, m.value[:2000]] for m in pool]
        scores = ce.predict(pairs)
        order = sorted(range(len(pool)), key=lambda i: scores[i], reverse=True)
        reranked = [pool[i] for i in order]
        score_map = {pool[i].id: float(scores[i]) for i in range(len(pool))}
        out: list[tuple[Memory, float]] = []
        for m in reranked[:limit]:
            out.append((m, score_map.get(m.id, rrf.get(m.id, 0.0))))
        return out

    reranked = sorted(pool, key=lambda m: rrf[m.id], reverse=True)
    return [(m, float(rrf[m.id])) for m in reranked[:limit]]


def _extract_entities(query: str, memories: list[Memory]) -> list[str]:
    text_blob = query + " " + " ".join(m.value for m in memories)
    caps = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)?\b", text_blob)
    seen: set[str] = set()
    out: list[str] = []
    for c in caps:
        if len(c) < 2 or c.lower() in ("the", "i", "user", "assistant"):
            continue
        if c not in seen:
            seen.add(c)
            out.append(c.strip())
    return out[:12]


async def recent_turn_snippets(
    session: AsyncSession,
    *,
    session_id: str,
    user_id: str | None,
    max_turns: int = 8,
) -> list[tuple[str, str]]:
    """Recent conversation text for this session (for recall bucket C)."""
    q = select(Turn).where(Turn.session_id == session_id)
    if user_id is not None:
        q = q.where(Turn.user_id == user_id)
    q = q.order_by(Turn.created_at.desc()).limit(max_turns)
    rows = list((await session.execute(q)).scalars().all())
    rows.reverse()
    out: list[tuple[str, str]] = []
    for t in rows:
        parts: list[str] = []
        for m in t.messages:
            role = m.get("role", "")
            content = (m.get("content") or "")[:500]
            parts.append(f"{role}: {content}")
        blob = "\n".join(parts)
        label = t.turn_timestamp.isoformat()
        out.append((label, blob))
    return out
