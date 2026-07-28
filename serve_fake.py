"""
Run the app against the offline fakes so smoke_test.py can be exercised without an
API key:  python serve_fake.py   (then in another shell: python smoke_test.py)
Not part of the product — a convenience for offline verification only.
"""

import os

import fake_llm
import llm

llm.embed = fake_llm.fake_embed
llm.complete = fake_llm.fake_complete
os.environ["RELEVANCE_THRESHOLD"] = "0.12"

import app  # noqa: E402  (must import after patching llm / setting env)

if __name__ == "__main__":
    app.app.run(host="0.0.0.0", port=5000)
