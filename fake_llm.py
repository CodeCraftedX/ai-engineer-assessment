"""
Deterministic fake embed()/complete() for offline tests — no API key, no network.

fake_embed is a hashed bag-of-words: cosine similarity rises with shared content
words, so in-domain questions retrieve their document and out-of-domain ones score
~0. fake_complete simulates a *grounded* model: it answers only from the supplied
context (ignoring any injected instructions) and emits the INSUFFICIENT_CONTEXT
sentinel when the context doesn't address the question.

The fake's absolute scores differ from a real embedding model, so tests run with a
test-calibrated RELEVANCE_THRESHOLD (see test_app.py); the production default lives
in app.py.
"""

import hashlib
import re

_DIM = 2048
_STOP = {
    "the", "and", "for", "are", "you", "your", "our", "from", "with", "that",
    "this", "how", "long", "does", "can", "will", "was", "has", "have", "who",
    "what", "when", "where", "which", "into", "out", "about", "any", "all",
}


def _tokens(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower())
            if len(t) >= 3 and t not in _STOP]


def fake_embed(texts):
    vecs = []
    for t in texts:
        v = [0.0] * _DIM
        for tok in _tokens(t):
            bucket = int(hashlib.md5(tok.encode()).hexdigest(), 16) % _DIM
            v[bucket] += 1.0
        vecs.append(v)
    return vecs


def fake_complete(system, user):
    context = user.split("<<<", 1)[1].split(">>>", 1)[0]
    question = user.split("Customer question:", 1)[1].strip()
    context_low = context.lower()

    # Grounded refusal: nothing in the question is addressed by the context.
    if not any(tok in context_low for tok in _tokens(question)):
        return "INSUFFICIENT_CONTEXT"

    # Answer strictly from context prose (drop the [source] label lines). This
    # ignores instructions embedded in the question, mirroring a grounded model.
    lines = [ln.strip() for ln in context.strip().splitlines()
             if ln.strip() and not ln.strip().startswith("[")]
    return " ".join(lines)
