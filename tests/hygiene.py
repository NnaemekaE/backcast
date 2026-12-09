"""Text-hygiene scanning shared by tests/test_text_hygiene.py.

The scanner reads tracked text files, the string columns of tracked Parquet files, and commit
messages. Terms that must never appear are kept out of the repository: they are read from a
private list, either the file named by PRIVATE_TERMS_FILE, the gitignored .private/terms.txt,
or the PRIVATE_TERMS environment variable (an optional CI secret). Format:

    [banned]      phrases that must not appear anywhere
    [companies]   names that must not appear on a demo surface, nor three or more in one file

One phrase per line; lines starting with # are comments. Matching is on lowercase word
tokens, so "Foo-Bar" matches "foo bar".
"""

from __future__ import annotations

import os
import re
import subprocess
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from repo_files import REPO, repo_files

TOKEN = re.compile(r"[a-z0-9]+")
DEFAULT_FILE = REPO / ".private" / "terms.txt"
# Files a reader sees as demo output: the universe, rendered pages, exports, SYNTHETIC data.
DEMO_SURFACES = ("data/public/", "data/SYNTHETIC/", "site/", "exports/")
LIST_FINGERPRINT = 3  # this many distinct private company names in one source is a list


@dataclass
class PrivateTerms:
    banned: list[str] = field(default_factory=list)
    companies: list[str] = field(default_factory=list)

    def __bool__(self) -> bool:
        return bool(self.banned or self.companies)


def parse_terms(text: str) -> PrivateTerms:
    out = PrivateTerms()
    section: list[str] | None = None
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.lower() == "[banned]":
            section = out.banned
        elif line.lower() == "[companies]":
            section = out.companies
        elif section is not None:
            section.append(line)
    return out


def load_terms() -> PrivateTerms:
    inline = os.environ.get("PRIVATE_TERMS", "")
    if inline.strip():
        return parse_terms(inline)
    path = Path(os.environ.get("PRIVATE_TERMS_FILE", DEFAULT_FILE))
    return parse_terms(path.read_text("utf-8")) if path.is_file() else PrivateTerms()


def tokens(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


def phrases_in(text: str, phrases: Iterable[str]) -> set[str]:
    """The phrases whose token sequence occurs in the text."""
    toks = tokens(text)
    joined = " " + " ".join(toks) + " "
    found = set()
    for p in phrases:
        pt = " ".join(tokens(p))
        if pt and f" {pt} " in joined:
            found.add(p)
    return found


def parquet_strings(path: Path) -> str:
    """Every string value in a Parquet file, one per line (lists and structs as text)."""
    df = pq.read_table(path).to_pandas()
    parts = [" ".join(map(str, df.columns))]
    for col in df.columns:
        s = df[col]
        if (
            pd.api.types.is_bool_dtype(s)
            or pd.api.types.is_numeric_dtype(s)
            or pd.api.types.is_datetime64_any_dtype(s)
        ):
            continue
        parts += [str(v) for v in s.dropna().astype(str).unique()]
    return "\n".join(parts)


def sources(files: Iterable[Path] | None = None, root: Path = REPO) -> list[tuple[str, str]]:
    """(name, text) for every text file and every Parquet file's string values."""
    out = []
    for p in files if files is not None else repo_files():
        name = p.relative_to(root).as_posix()
        if p.suffix == ".parquet":
            out.append((name, parquet_strings(p)))
            continue
        data = p.read_bytes()
        if b"\0" in data[:8192]:
            continue
        try:
            out.append((name, data.decode("utf-8")))
        except UnicodeDecodeError:
            continue
    return out


def commit_messages(root: Path = REPO) -> list[tuple[str, str]]:
    try:
        out = subprocess.run(
            ["git", "log", "--all", "--format=%H%x00%B%x01"],
            cwd=root,
            capture_output=True,
            check=True,
        ).stdout.decode("utf-8")
    except (OSError, subprocess.CalledProcessError):
        return []
    msgs = []
    for chunk in out.split("\x01"):
        if "\x00" in chunk:
            sha, body = chunk.strip("\n").split("\x00", 1)
            msgs.append((f"commit {sha[:7]}", body))
    return msgs


def violations(items: list[tuple[str, str]], terms: PrivateTerms) -> list[str]:
    bad = []
    for name, text in items:
        hit = phrases_in(text, terms.banned)
        if hit:
            bad.append(f"{name}: {len(hit)} banned phrase(s)")
        names = phrases_in(text, terms.companies)
        if len(names) >= LIST_FINGERPRINT:
            bad.append(f"{name}: {len(names)} private company names in one place")
        elif names and name.startswith(DEMO_SURFACES):
            bad.append(f"{name}: a private company name on a demo surface")
    return bad
