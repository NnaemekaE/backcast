from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from asofkit.edgar import (
    DisallowedUrlError,
    EdgarClient,
    OfflineCacheMiss,
    SecAccessError,
    SecHttpError,
    cik10,
    companyfacts_url,
    default_user_agent,
    submissions_page_url,
    submissions_url,
)

URL = "https://data.sec.gov/submissions/CIK0000080424.json"


class CountingLimiter:
    def __init__(self) -> None:
        self.calls = 0

    def acquire(self) -> float:
        self.calls += 1
        return 0.0


def make_client(tmp_path: Path, handler, **kw) -> tuple[EdgarClient, CountingLimiter, list]:
    limiter = CountingLimiter()
    sleeps: list[float] = []
    client = EdgarClient(
        app_name="testapp",
        cache_dir=tmp_path / "cache",
        rate_limiter=limiter,  # type: ignore[arg-type]
        transport=httpx.MockTransport(handler),
        sleep=sleeps.append,
        jitter=lambda: 0.0,
        offline=False,
        **kw,
    )
    return client, limiter, sleeps


def ok(payload: dict) -> httpx.Response:
    return httpx.Response(200, content=json.dumps(payload).encode())


def test_default_user_agent_is_generic(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SEC_USER_AGENT", raising=False)
    assert default_user_agent("backcast") == "backcast/0.1 (open-source research prototype)"
    assert "@" not in default_user_agent()
    monkeypatch.setenv("SEC_USER_AGENT", "Example Org ops@example.org")
    assert default_user_agent("backcast") == "Example Org ops@example.org"


def test_sends_declared_headers_and_caches(tmp_path: Path) -> None:
    seen: list[httpx.Request] = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(req)
        return ok({"cik": "80424"})

    client, limiter, _ = make_client(tmp_path, handler)
    data, retrieved = client.get_json(URL)
    assert data == {"cik": "80424"}
    assert seen[0].headers["User-Agent"] == "testapp/0.1 (open-source research prototype)"
    assert "gzip" in seen[0].headers["Accept-Encoding"]
    again, retrieved2 = client.get_json(URL)
    assert again == data and retrieved2 == retrieved
    assert len(seen) == 1 and limiter.calls == 1 and client.network_requests == 1


def test_refresh_refetches(tmp_path: Path) -> None:
    calls = []

    def handler(req: httpx.Request) -> httpx.Response:
        calls.append(1)
        return ok({"n": len(calls)})

    client, _, _ = make_client(tmp_path, handler)
    assert client.get_json(URL)[0] == {"n": 1}
    fresh, _, _ = make_client(tmp_path, handler, refresh=True)
    assert fresh.get_json(URL)[0] == {"n": 2}


def test_retries_429_with_retry_after(tmp_path: Path) -> None:
    responses = iter([httpx.Response(429, headers={"Retry-After": "2"}), ok({"x": 1})])
    client, limiter, sleeps = make_client(tmp_path, lambda req: next(responses))
    assert client.get_json(URL)[0] == {"x": 1}
    assert sleeps == [2.0]
    assert limiter.calls == 2


def test_backoff_is_exponential_on_5xx_then_gives_up(tmp_path: Path) -> None:
    client, limiter, sleeps = make_client(
        tmp_path, lambda req: httpx.Response(503), max_retries=3, backoff_base=0.5
    )
    with pytest.raises(SecHttpError):
        client.get_json(URL)
    assert sleeps == [0.5, 1.0, 2.0]
    assert limiter.calls == 4


def test_transport_errors_are_retried(tmp_path: Path) -> None:
    state = {"n": 0}

    def handler(req: httpx.Request) -> httpx.Response:
        state["n"] += 1
        if state["n"] == 1:
            raise httpx.ConnectError("boom", request=req)
        return ok({"ok": True})

    client, _, sleeps = make_client(tmp_path, handler)
    assert client.get_json(URL)[0] == {"ok": True}
    assert len(sleeps) == 1


def test_404_is_not_retried(tmp_path: Path) -> None:
    client, limiter, sleeps = make_client(tmp_path, lambda req: httpx.Response(404))
    with pytest.raises(SecHttpError) as err:
        client.get_json(URL)
    assert err.value.status == 404
    assert limiter.calls == 1 and sleeps == []


def test_undeclared_tool_page_raises_access_error(tmp_path: Path) -> None:
    body = b"<title>SEC.gov | Your Request Originates from an Undeclared Automated Tool</title>"
    client, _, _ = make_client(tmp_path, lambda req: httpx.Response(403, content=body))
    with pytest.raises(SecAccessError) as err:
        client.get("https://www.sec.gov/files/company_tickers.json")
    assert "SEC_USER_AGENT" in str(err.value)


def test_refuses_non_sec_and_plain_http(tmp_path: Path) -> None:
    client, limiter, _ = make_client(tmp_path, lambda req: ok({}))
    for bad in (
        "http://data.sec.gov/submissions/CIK0000080424.json",
        "https://example.org/x.json",
        "https://data.sec.gov.example.org/x.json",
    ):
        with pytest.raises(DisallowedUrlError):
            client.get(bad)
    assert limiter.calls == 0


def test_offline_mode_uses_cache_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    online, _, _ = make_client(tmp_path, lambda req: ok({"cached": True}))
    online.get_json(URL)
    monkeypatch.setenv("ASOFKIT_OFFLINE", "1")

    def fail(req: httpx.Request) -> httpx.Response:
        raise AssertionError("network used in offline mode")

    offline = EdgarClient(cache_dir=tmp_path / "cache", transport=httpx.MockTransport(fail))
    assert offline.offline
    assert offline.get_json(URL)[0] == {"cached": True}
    with pytest.raises(OfflineCacheMiss):
        offline.get_json(companyfacts_url(80424))


def test_does_not_follow_links_or_redirects(tmp_path: Path) -> None:
    seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        seen.append(str(req.url))
        return httpx.Response(301, headers={"Location": "https://data.sec.gov/other.json"})

    client, _, _ = make_client(tmp_path, handler)
    with pytest.raises(SecHttpError):
        client.get(URL)
    assert seen == [URL]


def test_url_builders() -> None:
    assert cik10(80424) == "0000080424"
    assert cik10("CIK0000080424") == "0000080424"
    with pytest.raises(ValueError):
        cik10("abc")
    assert submissions_url("80424") == URL
    assert companyfacts_url(80424).endswith("/api/xbrl/companyfacts/CIK0000080424.json")
    assert submissions_page_url("CIK0000080424-submissions-001.json").startswith(
        "https://data.sec.gov/submissions/"
    )
    with pytest.raises(ValueError):
        submissions_page_url("../x.json")
