"""Shared fixtures. The whole suite runs offline (no API key): llm.embed and
llm.complete are monkeypatched to the deterministic fakes, then a fresh app is
built via the factory with a threshold calibrated for the fake embedding."""

import dataclasses

import pytest

import fake_llm
import lumen_qa.llm as llm
from lumen_qa import Config, create_app


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setattr(llm, "embed", fake_llm.fake_embed)
    monkeypatch.setattr(llm, "complete", fake_llm.fake_complete)
    cfg = dataclasses.replace(Config.from_env(), relevance_threshold=0.12)
    app = create_app(cfg)
    app.config["TESTING"] = True
    return app.test_client()
