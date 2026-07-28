"""
Thin LLM wrapper used by app.py.

Use your own model and key — there's nothing to request from us. Config is read from
environment variables you set in your local .env (copy .env.example):
    LLM_API_BASE    e.g. https://api.openai.com/v1   (or your Azure OpenAI base URL)
    LLM_API_KEY     your API key
    LLM_EMBED_MODEL e.g. text-embedding-3-small
    LLM_CHAT_MODEL  e.g. gpt-4o-mini

The defaults below assume an OpenAI-compatible API, which also covers Azure OpenAI
once LLM_API_BASE is pointed at your deployment. If you'd rather use Anthropic's
Messages API, replace the body of complete() — the shape is different.

You're free to ignore this file entirely and do embeddings/generation your own way,
including a local/offline model if you prefer no hosted API at all.
"""

import os
import time

import requests

API_BASE = os.environ.get("LLM_API_BASE", "https://api.openai.com/v1")
API_KEY = os.environ.get("LLM_API_KEY", "")
EMBED_MODEL = os.environ.get("LLM_EMBED_MODEL", "text-embedding-3-small")
CHAT_MODEL = os.environ.get("LLM_CHAT_MODEL", "gpt-4o-mini")
# Retry transient provider failures (timeouts, 5xx, 429) with exponential backoff.
# Clamp ≥0: a negative value would empty the retry loop and turn the final raise
# into `raise None`, masking the real error.
MAX_RETRIES = max(0, int(os.environ.get("LLM_MAX_RETRIES", "2")))

_HEADERS = {"Authorization": f"Bearer {API_KEY}", "Content-Type": "application/json"}


def _post(path, body, timeout):
    """POST with bounded retries + backoff on transient errors only.

    Retries timeouts, connection errors, 5xx and 429; does NOT retry other 4xx
    (e.g. 401 bad key) — retrying those just wastes time and budget.
    ponytail: fixed backoff, no jitter; add jitter if thundering-herd shows up.
    """
    last_exc = None
    for attempt in range(MAX_RETRIES + 1):
        try:
            resp = requests.post(f"{API_BASE}{path}", headers=_HEADERS, json=body, timeout=timeout)
            resp.raise_for_status()
            return resp
        except requests.RequestException as exc:
            status = getattr(exc.response, "status_code", None)
            retryable = status is None or status >= 500 or status == 429
            if attempt >= MAX_RETRIES or not retryable:
                raise
            last_exc = exc
            time.sleep(0.5 * (2 ** attempt))
    raise last_exc  # unreachable, but keeps type checkers happy


def embed(texts):
    """Return a list of embedding vectors, one per input string."""
    resp = _post("/embeddings", {"model": EMBED_MODEL, "input": texts}, timeout=30)
    return [item["embedding"] for item in resp.json()["data"]]


def complete(system, user):
    """Return the model's text reply to a system + user prompt."""
    resp = _post(
        "/chat/completions",
        {
            "model": CHAT_MODEL,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": 0,
        },
        timeout=60,
    )
    return resp.json()["choices"][0]["message"]["content"]
