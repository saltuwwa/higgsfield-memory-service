"""LLM extraction: raw turn → structured memory candidates (JSON)."""

import json
from typing import Any

from openai import AsyncOpenAI

from src.config import Settings

SYSTEM_PROMPT = """You extract durable memories from a conversation turn for a user-assistant agent.

Return STRICT JSON with this shape:
{
  "memories": [
    {
      "type": "fact | preference | opinion | event",
      "key": "semantic.key.in.dot.form (stable topic id, e.g. employment.current, location.city, pet.name)",
      "value": "short third-person statement suitable for a memory bank",
      "confidence": 0.0-1.0,
      "implicit_from": "optional: quote or paraphrase from the user message that supports implicit inference",
      "supersedes_same_key": true or false
    }
  ]
}

Rules:
- Extract personal facts, preferences, opinions, and notable events.
- Use the SAME `key` when updating an existing topic (e.g. job change: keep employment.current).
- Set supersedes_same_key=true when the user corrects or updates prior info (new job, new city).
- Capture implicit facts (e.g. "walking Biscuit" → pet.name=Biscuit).
- Merge duplicates in this batch; do not output contradictory active facts with the same key.
- Ignore transient small talk with no memory value.
- If nothing worth storing, return {"memories": []}.
"""


async def extract_memories_from_turn(
    client: AsyncOpenAI,
    settings: Settings,
    messages_for_prompt: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    user_blob = json.dumps(messages_for_prompt, ensure_ascii=False)
    resp = await client.chat.completions.create(
        model=settings.extraction_model,
        temperature=0.1,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": f"Conversation fragment (JSON):\n{user_blob}\n\nExtract memories.",
            },
        ],
    )
    raw = resp.choices[0].message.content or "{}"
    data = json.loads(raw)
    items = data.get("memories") or []
    out: list[dict[str, Any]] = []
    for m in items:
        try:
            out.append(
                {
                    "type": str(m.get("type", "fact")).lower(),
                    "key": str(m["key"]).strip(),
                    "value": str(m["value"]).strip(),
                    "confidence": float(m.get("confidence", 0.8)),
                    "implicit_from": m.get("implicit_from"),
                    "supersedes_same_key": bool(m.get("supersedes_same_key", False)),
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return out
