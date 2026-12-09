"""Shared fixtures: the committed public data and the default SYNTHETIC ledger (built once)."""

from __future__ import annotations

import pytest

from backcast.generator.config import GeneratorConfig
from backcast.llm.client import CACHE_DIR
from backcast.public import PublicData, load_public


def _llm_cache_state() -> list[tuple[str, int]] | None:
    if not CACHE_DIR.exists():
        return None
    return sorted((p.name, p.stat().st_size) for p in CACHE_DIR.iterdir())


@pytest.fixture(scope="session", autouse=True)
def llm_cache_untouched():
    """Tests replay or use temporary caches; none may write to cache/llm."""
    before = _llm_cache_state()
    yield
    assert _llm_cache_state() == before, "a test wrote to cache/llm"


@pytest.fixture(scope="session")
def pub() -> PublicData:
    return load_public()


@pytest.fixture(scope="session")
def run(pub):
    from backcast.pipeline import build_run

    return build_run(GeneratorConfig(), pub)


@pytest.fixture(scope="session")
def ledger(run):
    return run.led
