# Decisions

Grounded Q&A over the Lumen Audio policy KB. RAG pipeline:
`validate → embed question → cosine retrieve → relevance guardrail → grounded
generation → refusal check → sources from retrieval metadata`.

Code map (`src/lumen_qa/` package): `app.py` = `create_app()` Flask factory — thin
HTTP controller (validation, rate limit, error handling); `rag.py` = retrieval +
guardrail + grounding (the real logic, testable with no network); `llm.py` =
OpenAI-compatible embed/complete wrapper (+ bounded retries); `kb.py` = KB load +
fingerprint; `config.py` = env-driven `Config` dataclass. Run via `python -m
lumen_qa`, the `lumen-qa` console script, or `gunicorn wsgi:app`.

## Assumptions

- **User / channel.** Anonymous customers via a trusted first-party client (web/app
  frontend). So `/ask` is unauthenticated for the exercise, and both the question
  *and* the policy documents are treated as untrusted input.
- **"Grounded"** = every fact in the answer must come from a retrieved chunk that
  cleared the relevance threshold. If nothing clears it, refuse — no LLM call.
- **Refusal is strict, and by design.** Two independent gates must both pass to
  answer: (1) a deterministic cosine-similarity floor, and (2) the model itself,
  which is instructed to emit `INSUFFICIENT_CONTEXT` if the retrieved text doesn't
  actually answer the question. Either gate failing → the canonical refusal + `[]`.
  I'd rather refuse a borderline answerable question than hallucinate one.
- **Sufficient evidence** = at least one chunk with cosine ≥ `RELEVANCE_THRESHOLD`
  (0.35 default, calibrated for `text-embedding-3-small`). This is a knob, not a
  law — see "How I'd know it works".
- **Multiple documents may combine.** Among chunks above the floor, we keep those
  scoring within `CITATION_RATIO` (0.85) of the best match, so genuinely
  co-supporting docs are cited together while top-k passengers that merely share a
  common word ("days", "policy") are dropped. This directly satisfies "don't cite
  irrelevant top-k results".
- **Model/provider.** Kept the provided OpenAI-compatible wrapper (`text-embedding-
  3-small` + `gpt-4o-mini`). Any OpenAI-compatible base URL (OpenAI, Azure, local)
  works via env vars; nothing Lumen-specific is hard-coded.
- **Chunking.** Paragraph-level split (markdown headings dropped), with any oversized
  paragraph further split into overlapping windows so no chunk can overflow the
  embedding input or dominate the model context. The six docs are tiny (one topic
  each) so each yields a single chunk today; the windowing only engages for larger
  docs. Overlap is clamped to ≤ half the window so a bad config can't explode a doc
  into thousands of near-identical chunks.

## What I built and prioritised

Built in this order (working slice first):
1. **Ingest + index** at startup: read `data/*.md`, chunk, embed once, hold an
   immutable in-memory numpy matrix. Read-only after startup → no request-time
   shared-state races.
2. **Retrieval + guardrail + grounding** in `rag.py`, with the two-gate refusal and
   metadata-derived citations. **This is the core of the assessment** and where most
   effort went — a system that refuses correctly matters more than one that always
   answers.
3. **Injection resistance**: the system prompt names the policy context and question
   as untrusted *data*, forbids following instructions inside them, forbids
   inventing numbers/dates/conditions, and forbids revealing the prompt. Crucially,
   **citations never come from model text** — they're derived from which chunks we
   retrieved, so a model can't fabricate a source.
4. **API hardening**: input validation (400/413), a lightweight per-IP rate limit
   (429), graceful degradation to 503 if the embedding service is down, and error
   handling that never leaks stack traces / provider errors / secrets.
5. **Tests**: 21 offline tests (deterministic fake embed/complete, no API key) +
   the provided smoke test, run against a live server.

Then, beyond the working slice, two follow-on passes:

6. **Production hardening** against common RAG failure modes — each either refuses
   (safe) or returns 503 (honest), never a confident wrong answer:
   hallucination (strict prompt + two-gate refusal), retrieval failure (bounded
   retries + backoff in `llm.py`, clean 503), context overflow (`MAX_CONTEXT_CHARS`
   budget), chunking (overlap windows), embedding drift (query-vs-index dimension
   guard → 503, plus `embed_model`/`embedding_dim` at `/health`), citation errors
   (metadata-derived sources + `KNOWN_SOURCES` allowlist), stale data
   (`kb_fingerprint` + `index_built_at` at `/health`), latency (timeouts + per-request
   latency log without the question text), prompt injection (as in 3).
7. **Packaging / structure**: moved to a `src/lumen_qa` package with a `create_app()`
   factory (injectable `Config`, per-app read-only index — trivially testable),
   `pyproject.toml` (deps + tooling + console script), a `tests/` suite with
   factory fixtures, a `wsgi.py` entrypoint, and a `.dockerignore` that keeps
   secrets/junk out of the image.

## What I cut, and why

Conscious omissions for the ~2h timebox (not "solved"):
- **Authentication / authorization** — `/ask` is intentionally open (see security
  review). Production would gate it behind an API gateway / auth.
- **Persistent vector store** — in-memory is correct for 6 docs; no pgvector/FAISS.
- **Distributed rate limiting** — the limiter is per-process in-memory; not valid
  behind a load balancer (needs Redis).
- **Second-model / NLI grounding verifier** — the deterministic threshold + strict
  prompt is enough for the timebox; a verifier is a "with more time" item.
- **Observability** (metrics, tracing, structured logs), **caching**, a
  **circuit-breaker** around the LLM (bounded retries are in, breaker is not),
  **CORS** (no browser cross-origin need yet).
- **Threshold tuning against a labelled set** — the default is a reasoned starting
  value, not an evaluated one.

## How I'd know it works

Beyond "it ran":
- **Retrieval quality**: build a small labelled set — for each question, the correct
  source doc(s) and whether it's answerable. Measure recall@k and the
  answerable/refuse confusion matrix; **tune `RELEVANCE_THRESHOLD` on that**, since
  the right floor depends on the embedding model (the 0.35 default is calibrated for
  `text-embedding-3-small` and must be re-measured if the model changes).
- **Grounding/faithfulness**: sample answers and check every claim traces to a cited
  chunk (manual now; an LLM-judge or NLI entailment check at scale).
- **Refusal correctness**: the four buckets from the brief — in-domain, out-of-
  domain, unsupported-but-plausible, adversarial — should land as answer / refuse /
  refuse / refuse. The test suite exercises one of each.
- **Contract stability**: every response is exactly `{answer, sources}` with sources
  ⊆ real KB filenames (tested).
- **Honest limits of the tests**: the injection tests use a fake model that is
  grounded *by construction*, so they prove the *plumbing* (citations come from
  metadata, the sentinel never leaks) — not that a real `gpt-4o-mini` resists
  injection. Model-level injection resistance is inherent LLM risk, mitigated by the
  strict system prompt but not provable by these tests; a red-team eval set is the
  real check. Likewise, because citation is decoupled from what the model actually
  used, a co-retrieved doc within the citation margin *can* be cited even if the
  answer didn't lean on it — the per-chunk entailment check above is the fix.

## Production security review

Cheap+appropriate protections are **implemented now**; the rest is documented as
intentionally deferred (not claimed as done).

| Concern | Now | Production |
|---|---|---|
| **CORS** | None added — same-origin/first-party only. | Explicit allow-list of origins via config; never `*` on a sensitive endpoint; never reflect the request origin. |
| **CSRF** | N/A. Stateless, no cookies/sessions; a JSON `Authorization`-header API isn't subject to browser form-CSRF. | Keep it token/header-based (not cookie sessions) so CSRF stays inapplicable. |
| **SQL injection** | No SQL anywhere — in-memory index, no DB. | If a DB is added: parameterised queries / ORM only, never string-concatenated input. |
| **XSS** | JSON only, never HTML; `X-Content-Type-Options: nosniff`. Answers/questions are untrusted text. | Frontend **must** escape `answer` on render; API must never emit HTML. |
| **AuthN** | Unauthenticated by design (documented). | Behind API gateway / OAuth2 / API keys; no custom crypto; secrets from a manager. |
| **AuthZ** | N/A (single public KB, no per-tenant data). | Per-tenant KB isolation; enforce a caller can only query its own scope; no direct doc download. |
| **Sessions** | None (stateless). | Only if truly needed: HttpOnly+Secure+SameSite, expiry, rotation, revocation. |
| **Rate limiting** | In-memory per-IP fixed window → 429 (`RATE_LIMIT_PER_MIN`), stale keys swept to bound memory. Guards the expensive LLM call. | Distributed limiter (Redis token bucket), per-user + token/cost budgets, concurrency caps — the in-memory one is **not** valid across instances. **Also:** behind a proxy/LB, `remote_addr` is the proxy IP (all users share one bucket → self-DoS); key off a *trusted* forwarded-client header, never a blindly-trusted spoofable `X-Forwarded-For`. |
| **DB connection pooling** | N/A — no DB, nothing to pool. | If persistence is added: bounded reused pool (e.g. PgBouncer), configurable size/timeout, unhealthy-connection recycling. |
| **Race conditions** | Index built once at startup, immutable afterwards; rate-limiter mutation is lock-guarded. Each worker builds its own read-only copy. | Build/load the index once and share read-only; move limiter state to Redis; watch for multi-worker double-init. |

Other hardening in place: request body capped (`MAX_CONTENT_LENGTH` 64 KB + explicit
`MAX_QUESTION_CHARS` → 413); errors return generic JSON (no stack traces / provider
errors / paths / prompt); secrets only via env (`.env` git-ignored, no `.env`
committed); full customer questions are not logged by default (could contain PII).

## With more time / to take it to production

- **Model resilience**: timeouts + bounded retries with exponential backoff are in
  `llm.py`; a circuit breaker and provider failover are the next step. Two known
  tradeoffs of the current synchronous retry: backoff sleeps on the Flask worker
  thread (adds up to ~1.5s and ties up a worker under load — move to async/a queue),
  and a retried-after-timeout POST can double-submit (harmless here — embeddings/
  completions have no side effects — but add idempotency keys if that changes).
- **Evaluation harness**: the labelled retrieval/grounding set above, run in CI, to
  regression-test the threshold and prompt on every change.
- **Grounding verifier**: optional second pass (NLI/LLM-judge) that every sentence is
  entailed by cited context, for higher-stakes deployments.
- **Real infra at volume**: persistent vector store with a document-versioning /
  re-index lifecycle; distributed rate limiting + cost budgets; auth/authz via a
  gateway; structured logging, metrics, and tracing; readiness vs liveness probes.
- **This is a prototype, not a production service** — the in-memory index and
  single-process limiter are the two things that must change first for real volume.
