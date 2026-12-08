from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import httpx

from asofkit.edgar import EdgarClient
from asofkit.pipeline import fetch_company

FIXTURES = Path(__file__).parent / "fixtures"


class NoWait:
    def acquire(self) -> float:
        return 0.0


def fixture_transport(log: list[str]) -> httpx.MockTransport:
    routes = {
        "/submissions/CIK0000080424.json": "submissions_CIK0000080424_trimmed.json",
        "/submissions/CIK0000080424-submissions-001.json": (
            "submissions_page_CIK0000080424-001_trimmed.json"
        ),
        "/api/xbrl/companyfacts/CIK0000080424.json": "companyfacts_CIK0000080424_trimmed.json",
    }

    def handler(req: httpx.Request) -> httpx.Response:
        log.append(req.url.path)
        name = routes.get(req.url.path)
        if name is None:
            return httpx.Response(404)
        return httpx.Response(200, content=(FIXTURES / name).read_bytes())

    return httpx.MockTransport(handler)


def test_fetch_company_end_to_end(tmp_path: Path) -> None:
    log: list[str] = []
    client = EdgarClient(
        cache_dir=tmp_path / "cache",
        rate_limiter=NoWait(),  # type: ignore[arg-type]
        transport=fixture_transport(log),
        offline=False,
    )
    rec = fetch_company(client, 80424)
    assert rec.pages_fetched == ["CIK0000080424-submissions-001.json"]
    assert client.network_requests == 3
    assert rec.entity["entity_id"] == "cik:0000080424"
    assert set(rec.events["item_code"].dropna()) >= {"5.02", "2.02"}
    assert rec.events["known_at"].notna().all()
    assert not rec.facts.empty
    assert rec.facts["period_end"].min() >= dt.date(2022, 1, 1)
    assert len(rec.identity_facts) == 2

    # Second run: everything from the disk cache, nothing over the network.
    offline = EdgarClient(cache_dir=tmp_path / "cache", offline=True)
    again = fetch_company(offline, 80424)
    assert offline.network_requests == 0
    assert again.facts.equals(rec.facts)
    meta = next((tmp_path / "cache").rglob("*.meta.json"))
    assert json.loads(meta.read_text())["url"].startswith("https://data.sec.gov/")
