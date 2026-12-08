from __future__ import annotations

import json
from pathlib import Path

import pytest

FIXTURES = Path(__file__).parent / "fixtures"


def load(name: str) -> dict:
    return json.loads((FIXTURES / name).read_text("utf-8"))


@pytest.fixture
def pg_sub() -> dict:
    return load("submissions_CIK0000080424_trimmed.json")


@pytest.fixture
def pg_page() -> dict:
    return load("submissions_page_CIK0000080424-001_trimmed.json")


@pytest.fixture
def pg_facts() -> dict:
    return load("companyfacts_CIK0000080424_trimmed.json")


@pytest.fixture
def pep_sub() -> dict:
    return load("submissions_CIK0000077476_trimmed.json")


@pytest.fixture(autouse=True)
def _no_network_env(monkeypatch: pytest.MonkeyPatch) -> None:
    # Tests never touch the network: real clients in tests use MockTransport or offline mode.
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    monkeypatch.delenv("ASOFKIT_CACHE_DIR", raising=False)
