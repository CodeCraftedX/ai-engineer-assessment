"""
Lumen Audio — grounded Q&A over the policy knowledge base.

Flow (see rag.py for the retrieval/guardrail core):
    POST /ask -> validate -> retrieve -> relevance guardrail
      -> refuse (empty sources)  OR  answer only from retrieved context
      -> sources derived from retrieved chunk metadata (never from the model)

The index is built once at startup and is read-only afterwards, so request
handling touches no mutable shared state (see DECISIONS.md, race conditions).
"""

import hashlib
import logging
import os
import threading
import time
from collections import deque
from datetime import datetime, timezone

from flask import Flask, jsonify, request

import llm  # embed() and complete() — see llm.py
import rag

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("lumen")

DATA_DIR = os.path.join(os.path.dirname(__file__), "data")

# --- Configuration (env-overridable; no secrets here) ----------------------
# Cosine-similarity floor for a chunk to count as evidence. Calibrated for
# text-embedding-3-small; retune per embedding model (see DECISIONS.md).
RELEVANCE_THRESHOLD = float(os.environ.get("RELEVANCE_THRESHOLD", "0.35"))
TOP_K = int(os.environ.get("TOP_K", "3"))
# Among chunks above the threshold, cite only those scoring within this ratio of
# the best match — drops top-k passengers so we don't cite irrelevant documents.
CITATION_RATIO = float(os.environ.get("CITATION_RATIO", "0.85"))
MAX_QUESTION_CHARS = int(os.environ.get("MAX_QUESTION_CHARS", "2000"))
RATE_LIMIT_PER_MIN = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))
MAX_CONTEXT_CHARS = int(os.environ.get("MAX_CONTEXT_CHARS", str(rag.DEFAULT_MAX_CONTEXT_CHARS)))
MAX_CHUNK_CHARS = int(os.environ.get("MAX_CHUNK_CHARS", str(rag.DEFAULT_MAX_CHUNK_CHARS)))
CHUNK_OVERLAP = int(os.environ.get("CHUNK_OVERLAP", str(rag.DEFAULT_CHUNK_OVERLAP)))

app = Flask(__name__)
# Reject oversized bodies before we read them into memory (defense in depth).
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # 64 KB is ample for one question


def load_documents():
    """Load every markdown article in data/ as (source_name, text)."""
    import glob

    docs = []
    for path in sorted(glob.glob(os.path.join(DATA_DIR, "*.md"))):
        with open(path, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read().strip()))
    return docs


DOCUMENTS = load_documents()
# Valid citation targets: sources may ONLY be real KB filenames (defence against
# a citation ever escaping the known set — see /ask).
KNOWN_SOURCES = {name for name, _ in DOCUMENTS}
# Fingerprint the KB so staleness is observable at /health: if the docs on disk
# change, this hash changes, signalling the running index is stale until restart.
KB_FINGERPRINT = hashlib.sha256(
    "\n".join(f"{name}:{text}" for name, text in sorted(DOCUMENTS)).encode("utf-8")
).hexdigest()[:12]

# Build the index once at startup. If the embedding service is unreachable (e.g.
# no API key), keep serving /health and return a clean 503 from /ask rather than
# crashing the worker.
INDEX: rag.Index | None
INDEX_BUILT_AT: str | None = None
try:
    INDEX = rag.build_index(DOCUMENTS, llm.embed, MAX_CHUNK_CHARS, CHUNK_OVERLAP)
    INDEX_BUILT_AT = datetime.now(timezone.utc).isoformat()
    log.info("Indexed %d chunks from %d documents", len(INDEX.chunks), len(DOCUMENTS))
except Exception:
    INDEX = None
    log.exception("Failed to build index at startup; /ask will return 503")


class RateLimiter:
    """Fixed-window per-key limiter. In-memory only — per-process, not for a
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
            # Bound memory: silent IPs leave empty deques behind, so sweep stale
            # keys once the map grows large. ponytail: O(n) sweep gated on size;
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


limiter = RateLimiter(RATE_LIMIT_PER_MIN)


@app.route("/health")
def health():
    # Surface index/KB provenance so staleness and embedding drift are observable
    # by ops (no secrets — model *name* only, never the key).
    return jsonify({
        "ok": True,
        "index_ready": INDEX is not None,
        "documents_loaded": len(DOCUMENTS),
        "chunks_indexed": len(INDEX.chunks) if INDEX is not None else 0,
        "embed_model": llm.EMBED_MODEL,
        "embedding_dim": INDEX.dim if INDEX is not None else 0,
        "kb_fingerprint": KB_FINGERPRINT,
        "index_built_at": INDEX_BUILT_AT,
    })


@app.route("/ask", methods=["POST"])
def ask():
    # --- Input validation ---------------------------------------------------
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
    if len(question) > MAX_QUESTION_CHARS:
        return _err(413, f"'question' exceeds {MAX_QUESTION_CHARS} characters.")

    # --- Rate limiting ------------------------------------------------------
    if not limiter.allow(request.remote_addr or "unknown"):
        return _err(429, "Too many requests. Please slow down.")

    if INDEX is None:
        return _err(503, "The service is temporarily unavailable. Please try again later.")

    # --- Retrieve + guardrail + grounded generation -------------------------
    started = time.monotonic()
    try:
        answer, sources = rag.answer_question(
            question, INDEX, llm.embed, llm.complete,
            threshold=RELEVANCE_THRESHOLD, top_k=TOP_K, citation_ratio=CITATION_RATIO,
            max_context_chars=MAX_CONTEXT_CHARS,
        )
    except Exception:
        # Never leak provider errors / stack traces / secrets to the client.
        log.exception("answer_question failed")
        return _err(503, "The service is temporarily unavailable. Please try again later.")

    # Defence in depth: a citation may ONLY be a real KB filename. Sources are
    # already metadata-derived, so this should never drop anything — but it makes
    # a fabricated/renamed source impossible by construction.
    sources = [s for s in sources if s in KNOWN_SOURCES]

    # Observe latency without logging the (possibly sensitive) question text.
    elapsed_ms = (time.monotonic() - started) * 1000
    log.info("ask served in %.0fms (sources=%d)", elapsed_ms, len(sources))

    return jsonify({"answer": answer, "sources": sources})


def _err(status: int, message: str):
    return jsonify({"error": message}), status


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


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000)
