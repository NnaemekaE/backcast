"""Repository-wide text rules: dashes, local paths, personal emails, and a private term list.

Every rule runs over tracked text files, the string columns of tracked Parquet files, and
commit messages. The private term list is never committed (see tests/hygiene.py); without it
that one check is skipped, and the scanner itself is still tested on neutral canary phrases.
"""

from __future__ import annotations

import re
import subprocess

import pandas as pd
import pytest

from hygiene import (
    PrivateTerms,
    commit_messages,
    load_terms,
    parse_terms,
    phrases_in,
    sources,
    violations,
)
from repo_files import REPO, text_files

DASHES = ("\u2014", "\u2013")  # em dash, en dash (written as escapes)
# Built from parts so this file does not match itself.
LOCAL_PATHS = ("/" + "Users" + "/", "/" + "home" + "/", "C:" + "\\" + "Users")
EMAIL = re.compile(r"[A-Za-z0-9._%+-]+@([A-Za-z0-9-]+\.)+[A-Za-z]{2,}")
ALLOWED_EMAIL_DOMAINS = ("example.org", "example.com", "example.invalid", "anthropic.com")


@pytest.fixture(scope="module")
def everything() -> list[tuple[str, str]]:
    return sources() + commit_messages()


def test_files_are_listed() -> None:
    names = {p.relative_to(REPO).as_posix() for p, _ in text_files()}
    assert "README.md" in names and "pyproject.toml" in names


def test_parquet_strings_are_scanned(everything) -> None:
    names = {n for n, _ in everything}
    assert "data/SYNTHETIC/deals_SYNTHETIC.parquet" in names
    assert "data/public/entities.parquet" in names


def test_no_em_or_en_dashes(everything) -> None:
    bad = []
    for name, text in everything:
        for lineno, line in enumerate(text.splitlines(), 1):
            if any(d in line for d in DASHES):
                bad.append(f"{name}:{lineno}")
    assert not bad, f"U+2014 or U+2013 found in: {bad[:20]}"


def test_no_local_paths_or_personal_emails(everything) -> None:
    bad = []
    for name, text in everything:
        if any(p in text for p in LOCAL_PATHS):
            bad.append(f"{name}: local path")
        for m in EMAIL.finditer(text):
            domain = m.group(0).rsplit("@", 1)[1].lower()
            if not domain.endswith(ALLOWED_EMAIL_DOMAINS):
                bad.append(f"{name}: email address")
    assert not bad, bad[:20]


def test_private_terms_never_appear(everything) -> None:
    terms = load_terms()
    if not terms:
        pytest.skip("no private term list: PRIVATE_TERMS_FILE, .private/terms.txt, PRIVATE_TERMS")
    bad = violations(everything, terms)
    assert not bad, bad[:20]


def test_private_list_is_ignored_by_git() -> None:
    r = subprocess.run(
        ["git", "check-ignore", "-q", ".private/terms.txt"], cwd=REPO, capture_output=True
    )
    assert r.returncode == 0, ".private/ must be gitignored"


# ---- the scanner itself, on neutral canary phrases ------------------------------------------

CANARY = parse_terms(
    """
    # neutral test phrases
    [banned]
    purple elephant
    [companies]
    Acme Widgets
    Globex
    Initech
    """
)


def test_terms_file_format() -> None:
    assert CANARY.banned == ["purple elephant"]
    assert CANARY.companies == ["Acme Widgets", "Globex", "Initech"]
    assert not PrivateTerms()


def test_phrase_matching_is_token_based() -> None:
    assert phrases_in("A Purple-Elephant walked", CANARY.banned) == {"purple elephant"}
    assert phrases_in("purple elephants", CANARY.banned) == set()
    assert phrases_in("ACME widgets and globex", CANARY.companies) == {"Acme Widgets", "Globex"}


def test_scanner_flags_planted_phrases(tmp_path) -> None:
    (tmp_path / "site").mkdir()
    (tmp_path / "docs").mkdir()
    (tmp_path / "site" / "page.html").write_text("<p>Globex renewal</p>", "utf-8")
    (tmp_path / "docs" / "notes.md").write_text("Globex is mentioned once.", "utf-8")
    (tmp_path / "docs" / "list.md").write_text("acme widgets, globex, initech", "utf-8")
    (tmp_path / "docs" / "clean.md").write_text("Nothing to see.", "utf-8")
    pd.DataFrame({"note": ["a purple elephant"]}).to_parquet(tmp_path / "t.parquet")
    files = sorted(p for p in tmp_path.rglob("*") if p.is_file())
    bad = violations(sources(files, root=tmp_path), CANARY)
    assert any(b.startswith("site/page.html") for b in bad)  # demo surface
    assert any(b.startswith("docs/list.md") for b in bad)  # three names in one place
    assert any(b.startswith("t.parquet") for b in bad)  # Parquet string column
    assert not any(b.startswith(("docs/notes.md", "docs/clean.md")) for b in bad)
    assert all("elephant" not in b and "globex" not in b.lower() for b in bad)
