## v0.8 — Ranked retrieval gate + `user_id` on memories

**What changed:** **`gate_ranked_memories`** — if max cosine(query, hybrid hits) is **below** **`RECALL_RANKED_MIN_COS`** (default `0.2`, `0` = off), `/recall` drops the «Relevant memories» lines and **`POST /search`** returns **`results: []`**. Reuses one **`embed_query`** per `/search` (passed into **`hybrid_search`**). **`MemoryOut`** and **`SearchResultItem`** now expose **`user_id`**.

**Why:** Off-topic queries (e.g. Mars weather) should not list unrelated stored facts when embeddings agree nothing matches.

**Tradeoff:** Legitimate queries with weak embedding overlap may lose hits — tune **`RECALL_RANKED_MIN_COS`** or set **`0`**.

---

## v0.7 — Recall noise gate (stable facts)

**What changed:** `/recall` embeds the query once, passes it into `hybrid_search` (no duplicate embedding call). **`gate_stable_rows`** drops the «Known facts» section when max cosine(query, stable memories) is below **`RECALL_STABLE_MIN_COS`** (default `0.2`; set `0` to restore always-on stable block). New module `src/recall_gating.py`, tests `tests/test_recall_gating.py`.

**Why:** Challenge §9 noise resistance — unrelated questions should not surface the whole profile just because facts exist.

**Tradeoff:** Rare queries weakly overlapping embeddings might hide legitimately useful stable facts; tune env or disable with `0`.

---

## v0.6 — Official smoke + TL regression suite

**What changed:** Implemented challenge §7 smoke verbatim (`src/official_smoke.py`, `scripts/run_official_smoke.py`, `tests/test_official_smoke_integration.py`). Added stricter **TL** fixtures (`fixtures/tl_*.json`) covering supersession, multi-hop, correction, and a **noise** probe (`must_not_include` only). Scripts `scripts/run_tl_regression.py` + `tests/test_tl_regression_integration.py`; `service_evaluation` accepts alternate fixture filenames; recall probes allow empty `must_include_any` for negative-only checks. README documents both flows and a **Future work** section.

**Why:** Practice the published smoke before submit; local TL suite approximates §9 stress categories without pretending to be the private eval.

**Result:** Two-tier testing: minimal PDF smoke vs deeper regression; combined TL threshold set conservatively (55%) because extraction variance affects noise probe.

**Next:** Optional CI step: run official smoke after compose health.

---

## v0.5 — README completeness, token-safe truncation, optional persistence test

**What changed:** Expanded README to match challenge §6: extraction limits, cross-session vs anonymous scoping, recall priorities, opinion-arc honesty, failure-mode table, model/env table, eval script + persistence test instructions. Replaced final `/recall` character chop with **tiktoken**-based `truncate_text_to_token_budget`. Added `tests/test_context_budget.py`, optional `tests/test_persistence_integration.py` (`RUN_DOCKER_RESTART_TEST=1` + `docker compose restart app`). Removed placeholder `test_persistence.py`.

**Why:** Human review scores documentation and iteration; §7 explicitly calls out restart persistence—optional automated check complements manual volume verification.

**Result:** Contract behavior unchanged; tighter token cap edge case; reviewers can run one command for restart survival when Docker CLI is available.

**Next:** CI job matrix: fast pytest + optional integration with secrets.

---

## v0.4 — Tests + fixtures + recall probe metric

**What changed:** Added `fixtures/conversations.json` + `probes.json`, integration tests (`RUN_INTEGRATION=1`) for contract, isolation, and substring-based recall score; lightweight unit tests for `/health` and 422 paths with `SKIP_DB_INIT`.

**Why:** Challenge requires both contract coverage and a self-eval recall loop; separating integration avoids blocking contributors without GPU/Docker.

**Result:** Local `pytest tests/test_robustness.py` passes without Postgres; full suite validates against a live compose stack.

**Next:** Automate restart persistence in CI (compose restart step).

---

## v0.3 — Hybrid retrieval + context packing

**What changed:** Implemented pgvector cosine ordering + PostgreSQL FTS with `@@`, reciprocal rank fusion (k=60), optional cross-encoder rerank, naive entity expansion from capitalized spans, and tiktoken-bounded sections for `/recall`.

**Why:** Pure embedding top-k misses keyword-heavy queries; vanilla cosine is explicitly discouraged in the brief.

**Result:** Ranked pool is denser on proper nouns + paraphrases; latency trades off with reranker (disable via env).

**Next:** Tighter entity linking for multi-hop eval cases.

---

## v0.2 — Supersession + scoped storage

**What changed:** Structured LLM extraction (JSON), semantic dotted keys, deactivate-on-update within `(user_id)` or anonymous `(session_id)` scope, `supersedes_id` chain, embeddings persisted per memory row.

**Why:** Eval differentiates memory systems from chat logs; contradictions must remain inspectable.

**Result:** `/users/{id}/memories` shows structured rows instead of raw chunks.

**Next:** Key normalization / fuzzy domain matching if LLM drifts keys between turns.

---

## v0.1 — Scaffold + Postgres/pgvector + FastAPI shell

**What changed:** Repo layout, `docker-compose` with volume-backed Postgres 16 + pgvector, async SQLAlchemy + psycopg3, `SKIP_DB_INIT` for tests, HTTP routes wired end-to-end.

**Why:** Establish reproducible `docker compose up` baseline before tuning retrieval quality.

**Result:** Service boots and persists extension + tables; OpenAI-dependent routes return `503` without keys (explicit failure mode).

**Next:** End-to-end extraction quality iteration using fixtures.
