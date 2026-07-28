"""
Lumen Audio — grounded Q&A HTTP layer (Flask application factory).

Thin controller only: validate -> rate-limit -> delegate to rag.answer_question
-> shape the JSON. All retrieval/grounding logic lives in rag.py; the index is
built once per app at startup and is read-only afterwards, so request handling
touches no mutable shared state beyond the lock-guarded rate limiter.
"""

import logging
import threading
import time
from collections import deque
from datetime import datetime, timezone

from flask import Flask, jsonify, request

from . import kb, llm, rag
from .config import Config

log = logging.getLogger("lumen")


class RateLimiter:
    """Fixed-window per-key limiter. In-memory / per-process — not for a
    horizontally scaled deployment (see DECISIONS.md, rate limiting).
    ponytail: swap for Redis token-bucket when running more than one instance."""

    def __init__(self, limit_per_min: int):
        self.limit = limit_per_min
        self._hits: dict[str, deque] = {}
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        if self.limit <= 0:
            return True
        now = time.monotonic()
        with self._lock:
            # Bound memory: silent keys leave empty deques behind, so sweep stale
            # entries once the map grows large. ponytail: O(n) sweep gated on size;
            # production keys off Redis with per-key TTL instead.
            if len(self._hits) > 10_000:
                for k in [k for k, dq in self._hits.items()
                          if not dq or now - dq[-1] > 60.0]:
                    del self._hits[k]
            q = self._hits.setdefault(key, deque())
            while q and now - q[0] > 60.0:
                q.popleft()
            if len(q) >= self.limit:
                return False
            q.append(now)
            return True


def create_app(config: Config | None = None) -> Flask:
    """Build a configured Flask app: load the KB, build the index once, wire routes.

    Injectable config + per-app index make this trivially testable: a test patches
    llm.embed/llm.complete, calls create_app(), and gets a fresh app with an index
    built against the fakes — no import-order tricks, no global state.
    """
    cfg = config or Config.from_env()
    app = Flask(__name__)
    # Reject oversized bodies before reading them into memory (defense in depth).
    app.config["MAX_CONTENT_LENGTH"] = cfg.max_content_bytes

    documents = kb.load_documents(cfg.data_dir)
    known_sources = {name for name, _ in documents}
    kb_fingerprint = kb.fingerprint(documents)
    limiter = RateLimiter(cfg.rate_limit_per_min)

    # Build the index once at startup. If the embedding service is unreachable
    # (e.g. no API key), keep serving /health and return a clean 503 from /ask
    # rather than crashing the worker.
    index: rag.Index | None
    built_at: str | None = None
    try:
        index = rag.build_index(documents, llm.embed, cfg.max_chunk_chars, cfg.chunk_overlap)
        built_at = datetime.now(timezone.utc).isoformat()
        log.info("Indexed %d chunks from %d documents", len(index.chunks), len(documents))
    except Exception:
        index = None
        log.exception("Failed to build index at startup; /ask will return 503")

    # Ready only with a non-empty index: an empty KB (e.g. misresolved data dir)
    # is "unavailable" (503), not a service that silently refuses everything.
    def _ready() -> bool:
        return index is not None and bool(index.chunks)

    def _err(status: int, message: str):
        return jsonify({"error": message}), status

    @app.route("/health")
    def health():
        # Surface index/KB provenance so staleness and embedding drift are
        # observable by ops (no secrets — model *name* only, never the key).
        return jsonify({
            "ok": True,
            "index_ready": _ready(),
            "documents_loaded": len(documents),
            "chunks_indexed": len(index.chunks) if index is not None else 0,
            "embed_model": llm.EMBED_MODEL,
            "embedding_dim": index.dim if index is not None else 0,
            "kb_fingerprint": kb_fingerprint,
            "index_built_at": built_at,
        })

    @app.route("/ask", methods=["POST"])
    def ask():
        # --- Input validation ----------------------------------------------
        payload = request.get_json(silent=True)
        if not isinstance(payload, dict):
            return _err(400, "Request body must be a JSON object like {\"question\": \"...\"}.")
        question = payload.get("question")
        if question is None:
            return _err(400, "Missing 'question' field.")
        if not isinstance(question, str):
            return _err(400, "'question' must be a string.")
        question = question.strip()
        if not question:
            return _err(400, "'question' must not be empty.")
        if len(question) > cfg.max_question_chars:
            return _err(413, f"'question' exceeds {cfg.max_question_chars} characters.")

        # --- Rate limiting --------------------------------------------------
        if not limiter.allow(request.remote_addr or "unknown"):
            return _err(429, "Too many requests. Please slow down.")

        if not _ready():
            return _err(503, "The service is temporarily unavailable. Please try again later.")

        # --- Retrieve + guardrail + grounded generation ---------------------
        started = time.monotonic()
        try:
            answer, sources = rag.answer_question(
                question, index, llm.embed, llm.complete,
                threshold=cfg.relevance_threshold, top_k=cfg.top_k,
                citation_ratio=cfg.citation_ratio, max_context_chars=cfg.max_context_chars,
            )
        except Exception:
            # Never leak provider errors / stack traces / secrets to the client.
            log.exception("answer_question failed")
            return _err(503, "The service is temporarily unavailable. Please try again later.")

        # Defence in depth: a citation may ONLY be a real KB filename. Sources are
        # already metadata-derived, so this should never drop anything — but it
        # makes a fabricated/renamed source impossible by construction.
        sources = [s for s in sources if s in known_sources]

        # Observe latency without logging the (possibly sensitive) question text.
        log.info("ask served in %.0fms (sources=%d)",
                 (time.monotonic() - started) * 1000, len(sources))
        return jsonify({"answer": answer, "sources": sources})

    @app.errorhandler(404)
    def _not_found(_e):
        return _err(404, "Not found.")

    @app.errorhandler(405)
    def _method_not_allowed(_e):
        return _err(405, "Method not allowed.")

    @app.errorhandler(413)
    def _too_large(_e):
        return _err(413, "Request payload too large.")

    @app.errorhandler(500)
    def _internal(_e):
        return _err(500, "Internal server error.")

    @app.after_request
    def _security_headers(resp):
        # JSON API: tell browsers not to sniff or render responses as HTML.
        resp.headers["X-Content-Type-Options"] = "nosniff"
        return resp

    return app
