# Memory Service

Dockerized HTTP memory layer for an AI agent: ingest turns → extract structured memories (LLM) → hybrid retrieval → token-bounded context for `/recall`.

## Architecture

```mermaid
flowchart LR
  turns[POST /turns] --> llm[LLM extraction]
  llm --> pg[(PostgreSQL + pgvector)]
  emb[Embeddings] --> pg
  recall[POST /recall] --> hybrid[Vector + FTS + RRF]
  hybrid --> rerank[Cross-encoder]
  rerank --> pack[Context assembly]
```

1. **Ingest:** each turn is stored in `turns`, then **GPT-4o-mini** returns JSON memories (`type`, `key`, `value`, …). Same semantic `key` → prior active rows are deactivated; the new row points at the previous via `supersedes_id`.
2. **Store:** each memory row gets an embedding (**text-embedding-3-small**, 1536-d) for dense retrieval; PostgreSQL **full-text search** (`english`) covers lexical probes (names, companies).
3. **Recall:** query embedding + FTS each yield ranked lists → **RRF** fusion → optional **cross-encoder** rerank (`cross-encoder/ms-marco-MiniLM-L-6-v2`) → light entity expansion from capitalized spans → **tiktoken** budgeting with sections: stable profile facts/preferences → query-ranked hits → recent session snippets.

## Why PostgreSQL + pgvector

Single ACID store for turns, supersession chains, `tsvector`/GIN-friendly text, and `<=>` vector ops—no separate vector DB to sync.

## Extraction pipeline

**How it works:** one chat completion per turn with strict JSON schema (`response_format=json_object`), temperature **0.1**. The model emits dotted semantic keys (e.g. `employment.current`), types (`fact` \| `preference` \| `opinion` \| `event`), optional `supersedes_same_key`, and short third-person values.

**What we miss or accept tradeoffs on:**

- **Key drift:** if the model uses different keys for the same topic across turns (`job.title` vs `employment.current`), supersession does not merge them automatically—see CHANGELOG for mitigation ideas.
- **Low-signal turns:** small talk is intentionally filtered by the prompt; transient instructions may be skipped.
- **Non-English:** prompts are English-centric; mixed-language chat may yield sparser keys.

## Recall strategy (`/recall`)

End-to-end: **embed query** → hybrid retrieval over **active** memories in scope → optional rerank → **`fetch_stable_profile_memories`** (facts + preferences, recency) merged with ranked hits (dedup by value) → recent turn lines from the **current** `session_id` → **tiktoken** budget.

**Priority when `max_tokens` is tight:** keep stable profile first; shrink “Relevant memories”; drop recent conversation snippets; finally hard-truncate with **tiktoken** (not raw characters).

**Cross-session behavior:** when **`user_id` is set**, retrieval uses **all sessions for that user** (shared long-term memory). When **`user_id` is null**, scope is **anonymous**: memories are tied to `session_id` only—different sessions do not share facts. This matches “one logged-in user vs ephemeral session” and is intentional for eval scenarios.

**Noise / off-topic queries:** (1) **Stable facts** — omitted when max cosine(query, stable memories) is **below** **`RECALL_STABLE_MIN_COS`** (default `0.2`). (2) **Hybrid hits** (`## Relevant memories` / **`POST /search`**) — if max cosine(query, **any** returned hit) is **below** **`RECALL_RANKED_MIN_COS`** (default `0.2`), those hits are **dropped** so unrelated questions do not surface random profile rows. Set either env to **`0`** to restore legacy behaviour (always include stable facts / always return ranks). Recent-turn snippets in `/recall` are unchanged. Empty stores → **`200`** with empty `context` / **`results: []`** (per contract).

## Fact evolution

Updates reuse the same dotted **`key`** (e.g. `employment.current`). Within scope (`user_id` or anonymous `session_id`), older rows become **`active=false`**; history remains visible via **`GET /users/{user_id}/memories`** with `supersedes` chains.

**Opinion arcs** (e.g. gradually shifting stance): not modeled as a separate graph—partially handled when the model keeps one key and overwrites narrative in the value, or emits `supersedes_same_key`. Nuanced “arc” without a stable key may appear as multiple opinion rows; tightening that would need key normalization or summarization (future work).

## Tradeoffs

- **Optimized for** recall quality and inspectable structured memories.
- **Cost:** OpenAI calls per turn + embeddings; optional **`DISABLE_RERANKER=1`** skips the PyTorch cross-encoder for speed/smaller images.
- **Latency:** reranker loads once; first request may be slower.

## Failure modes

| Condition | Behavior |
|-----------|----------|
| No `OPENAI_API_KEY` | **`503`** on ingest/recall/search |
| Cold session / no memories | **`200`**, empty `context` / empty `results` |
| Malformed JSON body | **`422`** validation |
| Optional auth | Set **`MEMORY_AUTH_TOKEN`**; send `Authorization: Bearer <token>` |

## How to run

```bash
cd memory-service
cp .env.example .env
# set OPENAI_API_KEY in .env
docker compose up --build
```

Wait for `GET http://localhost:8080/health` → `{"status":"ok"}`.

Optional auth: set `MEMORY_AUTH_TOKEN` in `.env` and send `Authorization: Bearer <token>` on requests.

## Tests

**Fast (no Docker / no DB):**

```bash
pip install -r requirements.txt
pytest tests/test_robustness.py tests/test_retrieval_hints.py tests/test_context_budget.py tests/test_recall_gating.py
```

Uses `SKIP_DB_INIT=1` via `conftest.py` so lightweight routes and validation run without Postgres.

**Integration (running API + Postgres + OpenAI):**

```bash
docker compose up --build -d
set OPENAI_API_KEY=sk-...
set RUN_INTEGRATION=1
pytest tests/test_contract.py tests/test_concurrent.py tests/test_recall_quality.py tests/test_service_evaluation_integration.py tests/test_official_smoke_integration.py tests/test_tl_regression_integration.py -v
```

**Search + relevance script** (same stack):

```bash
python scripts/eval_memory_service.py --base-url http://127.0.0.1:8080
```

**Optional — persistence after container restart** (requires Docker CLI + compose project from this directory):

```bash
set RUN_DOCKER_RESTART_TEST=1
pytest tests/test_persistence_integration.py -v
```

Verifies data in the **`pgdata`** volume survives `docker compose restart app`.

### Challenge §7 official smoke (exact PDF payloads)

Same sequence as the brief (`user-1`, `smoke-1` / `smoke-2`): health → `POST /turns` → `POST /recall` → `GET /users/user-1/memories`, then cleanup.

```bash
python scripts/run_official_smoke.py --base-url http://127.0.0.1:8080
```

```bash
pytest tests/test_official_smoke_integration.py -v
```

### TL regression (stricter local suite)

Inspired by challenge §9 categories (fact evolution, multi-hop, correction, **noise**). **Not** identical to the hidden harness — a **stress proxy** for your own iteration.

```bash
python scripts/run_tl_regression.py --base-url http://127.0.0.1:8080
```

```bash
pytest tests/test_tl_regression_integration.py -v
```

Fixtures: `fixtures/tl_conversations.json`, `tl_probes.json`, `tl_search_probes.json`.

## Docker & FastAPI (short primer)

- **Image (`Dockerfile`):** installs dependencies, copies `src`, runs **uvicorn** on port **8080**.
- **Compose:** service **`db`** is hostname **`db`** from **`app`**; named volume **`pgdata`** persists Postgres across `docker compose down`.
- **FastAPI:** async routes; `lifespan` runs `CREATE EXTENSION vector` and schema creation on startup.

## HTTP contract

Challenge §3 — implemented: `GET /health`, `POST /turns`, `POST /recall`, `POST /search`, `GET /users/{user_id}/memories`, `DELETE /sessions/{session_id}`, `DELETE /users/{user_id}`.

**Extra (debug):** `GET /memories` — recent memory rows across users or filtered by `user_id`.

## Models (documented in `.env.example`)

| Setting | Purpose |
|---------|---------|
| `OPENAI_API_KEY` | Required for extraction + embeddings |
| `DATABASE_URL` | Async SQLAlchemy URL (default matches compose `db`) |
| `MEMORY_AUTH_TOKEN` | Optional bearer auth |
| `DISABLE_RERANKER` | Set `1` to skip cross-encoder rerank |
| `RECALL_STABLE_MIN_COS` | Min cosine(query, stable memories) to show stable block; `0` = off |
| `RECALL_RANKED_MIN_COS` | Min cosine(query, hybrid hits) to keep ranked `/recall` + `/search` results; `0` = off |

**Memory JSON:** `GET /memories`, `GET /users/{user_id}/memories` — each memory includes **`user_id`** (nullable for anonymous session scope).

**Defaults:** extraction **`gpt-4o-mini`**, embeddings **`text-embedding-3-small`** — see `src/config.py`.

### Interview cheat-sheet (tradeoffs & originality)

- **Tradeoffs** means: for every major choice you can say *what you optimized*, *what you gave up*, and *how you’d tune it in prod*. Examples: **noise gate** improves unrelated-query behaviour but can hide stable facts on borderline wording → tune **`RECALL_STABLE_MIN_COS`** or disable with `0`. **Keys** depend on the extractor LLM → risk of drift; mitigation is supersession + README honesty. **Latency** = OpenAI + reranker → **`DISABLE_RERANKER`**, caching, batching.
- **Originality** means: your **design narrative** — Postgres + pgvector + FTS + RRF was chosen here for one ACID store and hybrid recall, not because you cloned another repo’s layout; name **two differences** from off-the-shelf «memory SDK» patterns (e.g. explicit supersession chain in SQL, tiktoken section budgeting).

## Future work (beyond the 2-day scope)

Reasonable next steps if you had more time:

- **Key normalization** — map LLM key drift (`job.title` vs `employment.current`) via fuzzy clustering or a second consolidation pass.
- **Tighter relevance** — optional per-hit **reranker score floor** on `/search`, or cite **stable** rows in `citations` for provenance.
- **Eval calibration** — LLM-as-judge or semantic similarity on probe answers instead of substring checks; offline rerank of fixtures against production traces.
- **Latency** — cache cross-encoder model; batch embeddings; optional async warmup.
- **Observability** — structured logs per stage (`extract_ms`, `retrieve_ms`), metrics endpoint.
- **Stronger DELETE semantics** — explicit `DELETE` paths if you ever detach memories from turns without CASCADE.

None of these block submitting the challenge as-is; they are typical senior follow-ups.

## Challenge alignment (self-check)

| Challenge | Status |
|-----------|--------|
| HTTP contract | Documented under **HTTP contract**; `GET /memories` is an extra. |
| `docker compose up`, volume persistence | **Docker & FastAPI** + `pgdata` volume. |
| Internal tests + recall-quality fixture | **Tests** + `fixtures/`, `eval_memory_service.py`, smoke + TL. |
| `README.md` — architecture, store, recall | This file. |
| `CHANGELOG.md` — iteration | **CHANGELOG.md** (v0.1–v0.8). |
| `.env.example` | Present with keys + noise gates. |
