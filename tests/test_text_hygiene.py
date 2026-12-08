"""Repository-wide text rules."""

from __future__ import annotations

from repo_files import REPO, text_files

DASHES = ("\u2014", "\u2013")  # em dash, en dash (written as escapes)


def test_files_are_listed() -> None:
    names = {p.relative_to(REPO).as_posix() for p, _ in text_files()}
    assert "README.md" in names and "pyproject.toml" in names


def test_no_em_or_en_dashes() -> None:
    bad = []
    for path, text in text_files():
        for lineno, line in enumerate(text.splitlines(), 1):
            if any(d in line for d in DASHES):
                bad.append(f"{path.relative_to(REPO)}:{lineno}")
    assert not bad, f"U+2014 or U+2013 found in: {bad[:20]}"
