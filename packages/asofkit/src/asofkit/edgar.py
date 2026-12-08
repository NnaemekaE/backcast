"""A polite SEC EDGAR client.

Rules it enforces:
- A declared User-Agent. It comes from the SEC_USER_AGENT environment variable, or a generic
  "<app>/0.1 (open-source research prototype)" default that carries no personal contact.
- At most 2 requests per second per process (the SEC's own ceiling is 10 per second across
  all machines, so this leaves room for other tools on the same network).
- Every raw response is cached on disk (gitignored) and reused, so a rebuild does not refetch.
- Retries with exponential backoff on 429 and 5xx, honoring Retry-After.
- It never crawls. It fetches only the exact URLs it is given, only on SEC hosts, and never
  follows links found in a response.
"""

from __future__ import annotations

import json
import os
import random
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

import httpx
import pandas as pd

from asofkit.cache import CachedResponse, DiskCache
from asofkit.ratelimit import DEFAULT_RATE_PER_SECOND, TokenBucket, shared_bucket
from asofkit.timeutil import utc_now

DATA_BASE = "https://data.sec.gov"
ALLOWED_HOSTS = frozenset({"data.sec.gov", "www.sec.gov"})
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})
OFFLINE_ENV = "ASOFKIT_OFFLINE"
CACHE_ENV = "ASOFKIT_CACHE_DIR"


class EdgarError(RuntimeError):
    """Base class for client errors."""


class SecHttpError(EdgarError):
    def __init__(self, url: str, status: int, message: str = "") -> None:
        super().__init__(f"HTTP {status} for {url}{': ' + message if message else ''}")
        self.url = url
        self.status = status


class SecAccessError(SecHttpError):
    """The SEC refused the request as an undeclared automated tool."""


class OfflineCacheMiss(EdgarError):
    """Offline mode is on and the URL is not in the disk cache."""


class DisallowedUrlError(EdgarError):
    """The URL is not an https URL on an SEC host."""


def default_user_agent(app_name: str = "asofkit") -> str:
    env = os.environ.get("SEC_USER_AGENT", "").strip()
    if env:
        return env
    return f"{app_name}/0.1 (open-source research prototype)"


def cik10(cik: int | str) -> str:
    """Zero-padded 10-digit CIK string."""
    digits = str(cik).strip().upper().removeprefix("CIK").lstrip("0") or "0"
    if not digits.isdigit():
        raise ValueError(f"not a CIK: {cik!r}")
    return digits.zfill(10)


def submissions_url(cik: int | str) -> str:
    return f"{DATA_BASE}/submissions/CIK{cik10(cik)}.json"


def submissions_page_url(name: str) -> str:
    if "/" in name or not name.endswith(".json"):
        raise ValueError(f"unexpected submissions page name: {name!r}")
    return f"{DATA_BASE}/submissions/{name}"


def companyfacts_url(cik: int | str) -> str:
    return f"{DATA_BASE}/api/xbrl/companyfacts/CIK{cik10(cik)}.json"


@dataclass(frozen=True)
class FetchResult:
    url: str
    body: bytes
    retrieved_at: pd.Timestamp
    from_cache: bool

    def json(self) -> Any:
        return json.loads(self.body)


def _check_url(url: str) -> None:
    parts = urlsplit(url)
    if parts.scheme != "https" or parts.hostname not in ALLOWED_HOSTS:
        raise DisallowedUrlError(f"refusing to fetch {url!r}: only https SEC hosts are allowed")


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


class EdgarClient:
    """Fetch SEC JSON with a limiter, a disk cache, and retries.

    Parameters
    ----------
    app_name: used only for the default User-Agent.
    user_agent: overrides SEC_USER_AGENT and the default.
    cache_dir: raw response cache (gitignored). Defaults to $ASOFKIT_CACHE_DIR or ./cache/sec.
    rate_limiter: defaults to a process-wide 2 requests per second bucket.
    offline: never touch the network; a cache miss raises OfflineCacheMiss.
        Defaults to the ASOFKIT_OFFLINE environment flag (CI sets it).
    refresh: ignore cached copies and refetch (the new copy replaces the cached one).
    """

    def __init__(
        self,
        *,
        app_name: str = "asofkit",
        user_agent: str | None = None,
        cache_dir: str | Path | None = None,
        rate_limiter: TokenBucket | None = None,
        max_retries: int = 5,
        backoff_base: float = 1.0,
        timeout: float = 60.0,
        transport: httpx.BaseTransport | None = None,
        offline: bool | None = None,
        refresh: bool = False,
        sleep: Callable[[float], None] = time.sleep,
        jitter: Callable[[], float] = random.random,
    ) -> None:
        self.user_agent = user_agent or default_user_agent(app_name)
        root = cache_dir or os.environ.get(CACHE_ENV) or Path("cache") / "sec"
        self.cache = DiskCache(root)
        self.limiter = rate_limiter or shared_bucket(DEFAULT_RATE_PER_SECOND)
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        self.offline = _env_flag(OFFLINE_ENV) if offline is None else offline
        self.refresh = refresh
        self._sleep = sleep
        self._jitter = jitter
        self.network_requests = 0
        self._http = httpx.Client(
            headers={"User-Agent": self.user_agent, "Accept-Encoding": "gzip, deflate"},
            timeout=timeout,
            transport=transport,
            follow_redirects=False,
        )

    def __enter__(self) -> EdgarClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        self._http.close()

    def get(self, url: str) -> FetchResult:
        """Fetch one URL, from the cache when possible."""
        _check_url(url)
        if not self.refresh:
            cached = self.cache.get(url)
            if cached is not None:
                return FetchResult(url, cached.body, cached.retrieved_at, True)
        if self.offline:
            raise OfflineCacheMiss(f"offline and not cached: {url}")
        fresh = self._fetch(url)
        return FetchResult(url, fresh.body, fresh.retrieved_at, False)

    def get_json(self, url: str) -> tuple[Any, pd.Timestamp]:
        res = self.get(url)
        return res.json(), res.retrieved_at

    def submissions(self, cik: int | str) -> tuple[dict, pd.Timestamp]:
        return self.get_json(submissions_url(cik))

    def submissions_page(self, name: str) -> tuple[dict, pd.Timestamp]:
        return self.get_json(submissions_page_url(name))

    def companyfacts(self, cik: int | str) -> tuple[dict, pd.Timestamp]:
        return self.get_json(companyfacts_url(cik))

    def _backoff(self, attempt: int, response: httpx.Response | None) -> float:
        if response is not None:
            retry_after = response.headers.get("Retry-After", "")
            if retry_after.strip().isdigit():
                return float(retry_after.strip())
        return self.backoff_base * (2**attempt) + self._jitter() * self.backoff_base

    def _fetch(self, url: str) -> CachedResponse:
        last_error: str = ""
        for attempt in range(self.max_retries + 1):
            self.limiter.acquire()
            self.network_requests += 1
            response: httpx.Response | None = None
            try:
                response = self._http.get(url)
            except httpx.TransportError as exc:
                last_error = f"transport error: {exc}"
            else:
                status = response.status_code
                if status == 200:
                    return self.cache.put(
                        url,
                        response.content,
                        retrieved_at=utc_now(),
                        status=status,
                        content_type=response.headers.get("Content-Type", ""),
                    )
                if status == 403 and b"Undeclared Automated Tool" in response.content:
                    raise SecAccessError(
                        url,
                        status,
                        "the SEC refused the User-Agent. www.sec.gov expects a contact in "
                        "SEC_USER_AGENT, for example 'Your Name your.address@example.org'.",
                    )
                if status not in RETRY_STATUSES:
                    raise SecHttpError(url, status)
                last_error = f"HTTP {status}"
            if attempt < self.max_retries:
                self._sleep(self._backoff(attempt, response))
        raise SecHttpError(url, 0, f"gave up after {self.max_retries + 1} attempts ({last_error})")
