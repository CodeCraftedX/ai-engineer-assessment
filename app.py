"""
Lumen Audio — grounded Q&A over the policy knowledge base.

Flow (see rag.py for the retrieval/guardrail core):
    POST /ask -> validate -> retrieve -> relevance guardrail
      -> refuse (empty sources)  OR  answer only from retrieved context
      -> sources derived from retrieved chunk metadata (never from the model)

The index is built once at startup and is read-only afterwards, so request
handling touches no mutable shared state (see DECISIONS.md, race conditions).
"""

import logging
import os
import threading
import time
from collections import deque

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

# Build the index once at startup. If the embedding service is unreachable (e.g.
# no API key), keep serving /health and return a clean 503 from /ask rather than
# crashing the worker.
INDEX: rag.Index | None
try:
    INDEX = rag.build_index(DOCUMENTS, llm.embed)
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
    return jsonify({"ok": True, "documents_loaded": len(DOCUMENTS),
                    "index_ready": INDEX is not None})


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
    try:
        answer, sources = rag.answer_question(
            question, INDEX, llm.embed, llm.complete,
            threshold=RELEVANCE_THRESHOLD, top_k=TOP_K, citation_ratio=CITATION_RATIO,
        )
    except Exception:
        # Never leak provider errors / stack traces / secrets to the client.
        log.exception("answer_question failed")
        return _err(503, "The service is temporarily unavailable. Please try again later.")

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
