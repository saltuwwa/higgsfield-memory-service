"""FastAPI entrypoint.

**FastAPI:** `app` is an ASGI application. Each route is an async function; dependencies
inject DB sessions and optional auth. **Uvicorn** (in Dockerfile CMD) runs ASGI.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from datetime import UTC, datetime

from openai import APIError

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.responses import Response
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.auth import verify_optional_auth
from src.config import settings
from src.context_assembly import build_recall_context, fetch_stable_profile_memories
from src.database import engine, ensure_vector_extension, get_session, init_db
from src.embeddings import embed_query, embed_texts, openai_client
from src.extraction import extract_memories_from_turn
from src.models import Memory, Turn
from src.recall_gating import gate_ranked_memories, gate_stable_rows
from src.retrieval import hybrid_search, memory_scope_clause, recent_turn_snippets
from src.schemas import (
    Citation,
    MemoriesListOut,
    MemoryOut,
    RecallIn,
    RecallOut,
    SearchIn,
    SearchOut,
    SearchResultItem,
    TurnCreated,
    TurnIn,
)
from src.supersession import apply_supersession_and_insert


def _rows_to_memory_outs(rows: list[Memory]) -> list[MemoryOut]:
    return [
        MemoryOut(
            id=str(m.id),
            user_id=m.user_id,
            type=m.memory_type.value,
            key=m.key,
            value=m.value,
            confidence=m.confidence,
            source_session=m.source_session,
            source_turn=str(m.source_turn_id),
            created_at=m.created_at,
            updated_at=m.updated_at,
            supersedes=str(m.supersedes_id) if m.supersedes_id else None,
            active=m.active,
        )
        for m in rows
    ]


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Initializes DB unless ``SKIP_DB_INIT=1`` (used by lightweight pytest without Postgres)."""
    if os.getenv("SKIP_DB_INIT") != "1":
        await ensure_vector_extension()
        await init_db()
    try:
        yield
    finally:
        await engine.dispose()


app = FastAPI(title="Memory Service", lifespan=lifespan)


@app.get("/health")
async def health():
    return {"status": "ok"}


@app.post("/turns", response_model=TurnCreated, status_code=201, dependencies=[Depends(verify_optional_auth)])
async def post_turn(
    body: TurnIn,
    session: AsyncSession = Depends(get_session),
):
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    msgs = [m.model_dump(exclude_none=True) for m in body.messages]
    turn = Turn(
        session_id=body.session_id,
        user_id=body.user_id,
        messages=msgs,
        turn_timestamp=body.timestamp,
        metadata_=body.metadata or {},
    )
    session.add(turn)
    await session.flush()

    try:
        client = openai_client(settings)
        candidates = await extract_memories_from_turn(client, settings, msgs)
        texts = [f"{c['key']}: {c['value']}" for c in candidates]
        embeddings = await embed_texts(
            client,
            settings.embedding_model,
            texts,
            dimensions=settings.embedding_dimensions,
        )

        await apply_supersession_and_insert(
            session,
            user_id=body.user_id,
            source_session=body.session_id,
            source_turn_id=turn.id,
            candidates=candidates,
            embeddings=embeddings,
        )
        await session.commit()
    except APIError as e:
        await session.rollback()
        raise HTTPException(
            status_code=502,
            detail=f"OpenAI API error: {e!s}",
        ) from e
    except Exception as e:
        await session.rollback()
        raise HTTPException(
            status_code=500,
            detail=f"{type(e).__name__}: {e!s}",
        ) from e

    return TurnCreated(id=str(turn.id))


@app.post("/recall", response_model=RecallOut, dependencies=[Depends(verify_optional_auth)])
async def post_recall(
    body: RecallIn,
    session: AsyncSession = Depends(get_session),
):
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    client = openai_client(settings)
    q_emb = await embed_query(
        client,
        settings.embedding_model,
        body.query,
        dimensions=settings.embedding_dimensions,
    )
    ranked = await hybrid_search(
        session,
        settings,
        client,
        query=body.query,
        user_id=body.user_id,
        session_id=body.session_id,
        limit=18,
        query_embedding=q_emb,
    )
    ranked = gate_ranked_memories(q_emb, ranked, settings.recall_ranked_min_cos)
    stable = await fetch_stable_profile_memories(
        session,
        user_id=body.user_id,
        session_id=body.session_id,
    )
    stable = gate_stable_rows(q_emb, stable, settings.recall_stable_min_cos)
    recent = await recent_turn_snippets(
        session,
        session_id=body.session_id,
        user_id=body.user_id,
    )
    recent_lines = [(label, blob[:1200]) for label, blob in recent]

    ctx, cites = build_recall_context(
        max_tokens=body.max_tokens,
        stable_rows=stable,
        ranked_memories=ranked,
        recent_lines=recent_lines,
    )
    citations = [
        Citation(turn_id=a, score=s, snippet=sn[:500]) for (a, sn, s) in cites
    ]
    return RecallOut(context=ctx, citations=citations)


@app.post("/search", response_model=SearchOut, dependencies=[Depends(verify_optional_auth)])
async def post_search(
    body: SearchIn,
    session: AsyncSession = Depends(get_session),
):
    if not settings.openai_api_key:
        raise HTTPException(status_code=503, detail="OPENAI_API_KEY not configured")

    client = openai_client(settings)
    if body.user_id is None and not body.session_id:
        raise HTTPException(
            status_code=400,
            detail="Provide session_id or user_id for scoped search",
        )
    sid = body.session_id or ""

    q_emb = await embed_query(
        client,
        settings.embedding_model,
        body.query,
        dimensions=settings.embedding_dimensions,
    )
    ranked = await hybrid_search(
        session,
        settings,
        client,
        query=body.query,
        user_id=body.user_id,
        session_id=sid,
        limit=max(1, min(body.limit, 50)),
        query_embedding=q_emb,
    )
    ranked = gate_ranked_memories(q_emb, ranked, settings.recall_ranked_min_cos)

    results: list[SearchResultItem] = []
    for m, score in ranked:
        t_row = await session.get(Turn, m.source_turn_id)
        ts = t_row.turn_timestamp if t_row else datetime.now(UTC)
        meta = (t_row.metadata_ if t_row else {}) or {}
        results.append(
            SearchResultItem(
                content=f"{m.key}: {m.value}",
                score=score,
                session_id=m.source_session,
                timestamp=ts,
                metadata=meta,
                user_id=m.user_id,
            )
        )
    return SearchOut(results=results)


@app.get("/memories", response_model=MemoriesListOut, dependencies=[Depends(verify_optional_auth)])
async def list_memories_recent(
    session: AsyncSession = Depends(get_session),
    user_id: str | None = Query(
        default=None,
        description="If set, only this user; if omitted, all users (newest updates first).",
    ),
    limit: int = Query(default=100, ge=1, le=500),
):
    """Debug/inspection: last updated memory rows, like refreshing a SQL table view."""
    if user_id is not None:
        stmt = (
            select(Memory)
            .where(Memory.user_id == user_id)
            .order_by(Memory.updated_at.desc())
            .limit(limit)
        )
    else:
        stmt = select(Memory).order_by(Memory.updated_at.desc()).limit(limit)
    rows = list((await session.execute(stmt)).scalars().all())
    return MemoriesListOut(memories=_rows_to_memory_outs(rows))


@app.get("/users/{user_id}/memories", response_model=MemoriesListOut, dependencies=[Depends(verify_optional_auth)])
async def get_user_memories(
    user_id: str,
    session: AsyncSession = Depends(get_session),
):
    stmt = (
        select(Memory)
        .where(Memory.user_id == user_id)
        .order_by(Memory.updated_at.desc())
    )
    rows = list((await session.execute(stmt)).scalars().all())
    return MemoriesListOut(memories=_rows_to_memory_outs(rows))


@app.delete("/sessions/{session_id}", status_code=204, dependencies=[Depends(verify_optional_auth)])
async def delete_session(
    session_id: str,
    session: AsyncSession = Depends(get_session),
):
    await session.execute(delete(Turn).where(Turn.session_id == session_id))
    await session.commit()
    return Response(status_code=204)


@app.delete("/users/{user_id}", status_code=204, dependencies=[Depends(verify_optional_auth)])
async def delete_user(
    user_id: str,
    session: AsyncSession = Depends(get_session),
):
    await session.execute(delete(Turn).where(Turn.user_id == user_id))
    await session.commit()
    return Response(status_code=204)


__all__ = ["app"]
