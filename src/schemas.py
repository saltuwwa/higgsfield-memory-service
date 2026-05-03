from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


# --- POST /turns ---


class TurnMessage(BaseModel):
    role: Literal["user", "assistant", "tool"]
    content: str
    name: str | None = None


class TurnIn(BaseModel):
    session_id: str
    user_id: str | None = None
    messages: list[TurnMessage]
    timestamp: datetime
    metadata: dict[str, Any] = Field(default_factory=dict)


class TurnCreated(BaseModel):
    id: str


# --- POST /recall ---


class RecallIn(BaseModel):
    query: str
    session_id: str
    user_id: str | None = None
    max_tokens: int = 1024


class Citation(BaseModel):
    turn_id: str
    score: float
    snippet: str


class RecallOut(BaseModel):
    context: str
    citations: list[Citation]


# --- POST /search ---


class SearchIn(BaseModel):
    query: str
    session_id: str | None = None
    user_id: str | None = None
    limit: int = 10


class SearchResultItem(BaseModel):
    content: str
    score: float
    session_id: str
    timestamp: datetime
    metadata: dict[str, Any]
    user_id: str | None = None


class SearchOut(BaseModel):
    results: list[SearchResultItem]


# --- GET /users/{user_id}/memories ---


class MemoryOut(BaseModel):
    id: str
    user_id: str | None = None
    type: Literal["fact", "preference", "opinion", "event"]
    key: str
    value: str
    confidence: float
    source_session: str
    source_turn: str
    created_at: datetime
    updated_at: datetime
    supersedes: str | None
    active: bool


class MemoriesListOut(BaseModel):
    memories: list[MemoryOut]
