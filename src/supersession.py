"""Mark older memories inactive when the same semantic `key` is updated."""

import uuid
from datetime import datetime, timezone

from sqlalchemy import and_, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from src.models import Memory, MemoryType


def _coerce_memory_type(raw: str) -> MemoryType:
    try:
        return MemoryType(raw)
    except ValueError:
        return MemoryType.fact


def _same_slot_clause(user_id: str | None, source_session: str, key: str):
    """Scope supersession: per-user globally, or per-session when user_id is null."""
    key_match = Memory.key == key
    active = Memory.active.is_(True)
    if user_id is None:
        return and_(
            Memory.user_id.is_(None),
            Memory.source_session == source_session,
            key_match,
            active,
        )
    return and_(Memory.user_id == user_id, key_match, active)


async def apply_supersession_and_insert(
    session: AsyncSession,
    *,
    user_id: str | None,
    source_session: str,
    source_turn_id: uuid.UUID,
    candidates: list[dict],
    embeddings: list[list[float]],
) -> list[Memory]:
    """Deactivate prior active rows with the same `key` in scope, then insert new Memory rows."""
    created: list[Memory] = []
    if len(embeddings) != len(candidates):
        raise ValueError("embeddings length must match candidates")

    for cand, emb in zip(candidates, embeddings, strict=True):
        key = cand["key"]

        stmt = (
            select(Memory)
            .where(_same_slot_clause(user_id, source_session, key))
            .order_by(Memory.updated_at.desc())
        )
        prev_rows = list((await session.execute(stmt)).scalars().all())

        supersedes_id: uuid.UUID | None = None
        if prev_rows:
            latest = prev_rows[0]
            supersedes_id = latest.id
            await session.execute(
                update(Memory)
                .where(_same_slot_clause(user_id, source_session, key))
                .values(active=False, updated_at=datetime.now(timezone.utc))
            )

        row = Memory(
            user_id=user_id,
            source_session=source_session,
            source_turn_id=source_turn_id,
            memory_type=_coerce_memory_type(cand["type"]),
            key=key,
            value=cand["value"],
            confidence=float(cand.get("confidence", 0.8)),
            embedding=emb,
            supersedes_id=supersedes_id,
            active=True,
        )
        session.add(row)
        created.append(row)

    await session.flush()
    return created
