"""List the repository's text files (tracked or not ignored) for content checks."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
# Fallback walk only (when git is missing): skip tool caches, raw SEC responses, and local data,
# but keep committed caches such as cache/llm so they are still checked.
SKIP_PARTS = {".git", ".venv", "__pycache__", ".pytest_cache", ".ruff_cache", ".hypothesis"}
SKIP_PREFIXES = ("cache/sec/", "cache/tmp/", "data/user/", "data/private/", ".private/")


def repo_files() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
            cwd=REPO,
            capture_output=True,
            check=True,
        ).stdout
        names = [n for n in out.decode("utf-8").split("\0") if n]
        files = [REPO / n for n in names]
    except (OSError, subprocess.CalledProcessError):
        files = []
        for p in REPO.rglob("*"):
            rel = p.relative_to(REPO)
            if not p.is_file() or SKIP_PARTS & set(rel.parts):
                continue
            if rel.as_posix().startswith(SKIP_PREFIXES):
                continue
            files.append(p)
    return sorted(p for p in files if p.exists())


def text_files() -> list[tuple[Path, str]]:
    out = []
    for p in repo_files():
        data = p.read_bytes()
        if b"\0" in data[:8192]:
            continue  # binary (Parquet and similar)
        try:
            out.append((p, data.decode("utf-8")))
        except UnicodeDecodeError:
            continue
    return out
