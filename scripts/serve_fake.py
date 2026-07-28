"""
Run the app against the offline fakes so smoke_test.py can be exercised without an
API key:  python scripts/serve_fake.py   (then in another shell: python smoke_test.py)
Not part of the product — a convenience for offline verification only.
"""

import dataclasses
import os
import sys

# Make the package (src/) and the fakes (tests/) importable without an install.
_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [os.path.join(_ROOT, "src"), os.path.join(_ROOT, "tests")]

import fake_llm  # noqa: E402
import lumen_qa.llm as llm  # noqa: E402
from lumen_qa import Config, create_app  # noqa: E402

llm.embed = fake_llm.fake_embed
llm.complete = fake_llm.fake_complete

if __name__ == "__main__":
    cfg = dataclasses.replace(Config.from_env(), relevance_threshold=0.12)
    create_app(cfg).run(host=cfg.host, port=cfg.port)
