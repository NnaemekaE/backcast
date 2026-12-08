"""List the repository's text files (tracked or not ignored) for content checks."""

from __future__ import annotations

import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "cache", "__pycache__", ".pytest_cache", ".ruff_cache", ".hypothesis"}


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
        files = [
            p
            for p in REPO.rglob("*")
            if p.is_file() and not (SKIP_DIRS & set(p.relative_to(REPO).parts))
        ]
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
