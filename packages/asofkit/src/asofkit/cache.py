"""Disk cache for raw HTTP responses, keyed by URL.

Bodies are stored gzip-compressed next to a small JSON metadata file that keeps the URL,
the HTTP status, and `retrieved_at` (UTC). The cache directory must be gitignored: raw
filings and API responses are never committed.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True)
class CachedResponse:
    url: str
    body: bytes
    retrieved_at: pd.Timestamp
    status: int
    content_type: str


def url_key(url: str) -> str:
    return hashlib.sha256(url.encode("utf-8")).hexdigest()


def _atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp, path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


class DiskCache:
    def __init__(self, root: str | Path) -> None:
        self.root = Path(root)

    def _paths(self, url: str) -> tuple[Path, Path]:
        key = url_key(url)
        sub = self.root / key[:2]
        return sub / f"{key}.body.gz", sub / f"{key}.meta.json"

    def get(self, url: str) -> CachedResponse | None:
        body_path, meta_path = self._paths(url)
        if not (body_path.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text("utf-8"))
        if meta.get("url") != url:
            return None
        body = gzip.decompress(body_path.read_bytes())
        return CachedResponse(
            url=url,
            body=body,
            retrieved_at=pd.Timestamp(meta["retrieved_at"]).tz_convert("UTC"),
            status=int(meta.get("status", 200)),
            content_type=str(meta.get("content_type", "")),
        )

    def put(
        self,
        url: str,
        body: bytes,
        *,
        retrieved_at: pd.Timestamp,
        status: int = 200,
        content_type: str = "",
    ) -> CachedResponse:
        body_path, meta_path = self._paths(url)
        _atomic_write(body_path, gzip.compress(body, mtime=0))
        meta = {
            "url": url,
            "retrieved_at": retrieved_at.tz_convert("UTC").isoformat(),
            "status": status,
            "content_type": content_type,
            "bytes": len(body),
        }
        _atomic_write(meta_path, json.dumps(meta, sort_keys=True).encode("utf-8"))
        return CachedResponse(url, body, retrieved_at.tz_convert("UTC"), status, content_type)
