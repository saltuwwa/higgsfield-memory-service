"""Recall stable-profile gating (noise resistance)."""

from uuid import uuid4

from src.models import Memory, MemoryType
from src.recall_gating import (
    cosine_similarity,
    gate_ranked_memories,
    gate_stable_rows,
    max_query_memory_similarity,
)


def _mem(emb: list[float] | None, value: str = "x") -> Memory:
    return Memory(
        id=uuid4(),
        user_id="u",
        source_session="s",
        source_turn_id=uuid4(),
        memory_type=MemoryType.fact,
        key="k",
        value=value,
        embedding=emb,
    )


def test_cosine_orthogonal_low():
    a = [1.0, 0.0, 0.0]
    b = [0.0, 1.0, 0.0]
    assert abs(cosine_similarity(a, b)) < 1e-6


def test_gate_disabled_when_min_cos_zero():
    q = [1.0, 0.0]
    stable = [_mem([1.0, 0.0])]
    assert len(gate_stable_rows(q, stable, 0.0)) == 1


def test_gate_drops_when_unrelated():
    q = [1.0, 0.0, 0.0]
    stable = [_mem([0.0, 1.0, 0.0], "vegetarian")]
    assert gate_stable_rows(q, stable, min_cos=0.25) == []


def test_gate_keeps_when_related():
    q = [1.0, 0.0, 0.0]
    v = [0.99, 0.1, 0.0]
    stable = [_mem(v, "works at X")]
    assert len(gate_stable_rows(q, stable, min_cos=0.2)) == 1


def test_max_sim_skips_missing_embedding():
    q = [1.0, 0.0]
    m1 = _mem(None)
    m2 = _mem([0.0, 1.0])
    assert max_query_memory_similarity(q, [m1, m2]) == 0.0


def test_gate_ranked_drops_when_all_unrelated():
    q = [1.0, 0.0, 0.0]
    r = [(_mem([0.0, 1.0, 0.0], "a"), -1.0), (_mem([0.0, 0.9, 0.1], "b"), -2.0)]
    assert gate_ranked_memories(q, r, min_cos=0.25) == []


def test_gate_ranked_keeps_when_related():
    q = [1.0, 0.0, 0.0]
    r = [(_mem([0.95, 0.1, 0.0], "job"), -1.0)]
    assert len(gate_ranked_memories(q, r, min_cos=0.2)) == 1


def test_gate_ranked_disabled_when_min_zero():
    q = [1.0, 0.0]
    r = [(_mem([0.0, 1.0], "x"), 0.0)]
    assert len(gate_ranked_memories(q, r, min_cos=0.0)) == 1
