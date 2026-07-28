"""Knowledge-base loading and fingerprinting.

Kept separate from the web layer so the KB can be loaded and hashed without a
Flask app — handy for tests and future re-index tooling.
"""

import glob
import hashlib
import os


def load_documents(data_dir: str) -> list[tuple[str, str]]:
    """Load every markdown article in data_dir as (source_name, text)."""
    docs = []
    for path in sorted(glob.glob(os.path.join(data_dir, "*.md"))):
        with open(path, "r", encoding="utf-8") as f:
            docs.append((os.path.basename(path), f.read().strip()))
    return docs


def fingerprint(documents: list[tuple[str, str]]) -> str:
    """Stable short hash of the KB content, so staleness is observable at /health:
    if the docs on disk change, this changes."""
    payload = "\n".join(f"{name}:{text}" for name, text in sorted(documents))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
