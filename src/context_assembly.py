"""Turn ranked memories + facts + recent turns into a bounded `context` string."""

from __future__ import annotations

import tiktoken
from sqlalchemy import and_, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from src.models import Memory, MemoryType
from src.retrieval import memory_scope_clause


def _encoder():
    try:
        return tiktoken.encoding_for_model("gpt-4o")
    except KeyError:
        return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
    return len(_encoder().encode(text))


def truncate_text_to_token_budget(text: str, max_tokens: int) -> str:
    """Hard cap: clip encoded text to at most ``max_tokens`` (tiktoken)."""
    if max_tokens <= 0:
        return ""
    enc = _encoder()
    ids = enc.encode(text)
    if len(ids) <= max_tokens:
        return text
    return enc.decode(ids[:max_tokens])


async def fetch_stable_profile_memories(
    session: AsyncSession,
    *,
    user_id: str | None,
    session_id: str,
    limit: int = 40,
) -> list[Memory]:
    """High-priority durable traits: facts + confident preferences."""
    scope = memory_scope_clause(user_id, session_id)
    stmt = (
        select(Memory)
        .where(
            and_(
                Memory.active.is_(True),
                scope,
                or_(
                    Memory.memory_type == MemoryType.fact,
                    Memory.memory_type == MemoryType.preference,
                ),
            )
        )
        .order_by(Memory.updated_at.desc())
        .limit(limit)
    )
    return list((await session.execute(stmt)).scalars().all())


def build_recall_context(
    *,
    max_tokens: int,
    stable_rows: list[Memory],
    ranked_memories: list[tuple[Memory, float]],
    recent_lines: list[tuple[str, str]],
) -> tuple[str, list[tuple[str, str, float]]]:
    """
    Priority under tight budget:
    1) Stable profile (facts + preferences)
    2) Query-ranked hybrid retrieval memories (dedup against stable)
    3) Recent session snippets

    Returns (context_string, citations as (turn_id, snippet, score)).
    """
    facts_lines: list[str] = []
    for m in stable_rows:
        facts_lines.append(f"- ({m.memory_type.value}) {m.value}")

    seen_values: set[str] = {m.value.strip().lower() for m in stable_rows}
    rel_lines: list[str] = []
    citations: list[tuple[str, str, float]] = []
    for m, score in ranked_memories:
        key = m.value.strip().lower()
        if key in seen_values:
            continue
        seen_values.add(key)
        rel_lines.append(f"- [{m.memory_type.value}] {m.value}")
        citations.append((str(m.source_turn_id), m.value[:240], float(score)))

    recent_fmt: list[str] = []
    for ts_label, blob in recent_lines:
        recent_fmt.append(f"- [{ts_label}] {blob}")

    sections: list[tuple[str, list[str]]] = [
        ("## Known facts about this user", facts_lines),
        ("## Relevant memories", rel_lines),
        ("## Relevant from recent conversations", recent_fmt),
    ]

    def render(include_mask: tuple[bool, bool, bool]) -> str:
        parts: list[str] = []
        for i, (title, lines) in enumerate(sections):
            if not include_mask[i] or not lines:
                continue
            parts.append(title + "\n" + "\n".join(lines))
        return "\n\n".join(parts)

    mask = (True, True, True)
    text = render(mask)
    if count_tokens(text) <= max_tokens:
        return text, citations

    mask = (True, True, False)
    text = render(mask)
    if count_tokens(text) > max_tokens:
        rel_lines = _truncate_lines(rel_lines, max(max_tokens // 3, 48))
        sections[1] = ("## Relevant memories", rel_lines)
        text = render(mask)

    if count_tokens(text) > max_tokens:
        facts_lines = _truncate_lines(facts_lines, max(max_tokens // 3, 48))
        sections[0] = ("## Known facts about this user", facts_lines)
        text = render((True, True, False))

    if count_tokens(text) > max_tokens:
        text = render((True, False, False))

    if count_tokens(text) > max_tokens:
        facts_lines = _truncate_lines(facts_lines, max(64, max_tokens - 32))
        sections[0] = ("## Known facts about this user", facts_lines)
        text = render((True, False, False))

    if count_tokens(text) > max_tokens:
        text = truncate_text_to_token_budget(text, max_tokens)

    return text, citations


def _truncate_lines(lines: list[str], token_budget: int) -> list[str]:
    out: list[str] = []
    used = 0
    for ln in lines:
        c = count_tokens(ln)
        if used + c > token_budget:
            break
        out.append(ln)
        used += c
    return out
