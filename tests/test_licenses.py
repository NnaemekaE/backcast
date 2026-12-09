"""Installed dependencies carry permissive licenses only."""

from __future__ import annotations

import re
from importlib.metadata import distributions

FORBIDDEN = re.compile(
    r"\bA?GPL\b|General Public License|\bSSPL\b|Server Side Public|\bBUSL\b|Business Source"
    r"|\bODbL\b|Open Database License|NonCommercial|Non-Commercial|\bCC-BY-NC",
    re.IGNORECASE,
)
LESSER = re.compile(r"\bLGPL\b|Lesser General Public", re.IGNORECASE)


def _license_text(dist) -> str:
    m = dist.metadata
    parts = [m.get("License-Expression") or "", m.get("License") or ""]
    parts += [c for c in (m.get_all("Classifier") or []) if c.startswith("License ::")]
    return " | ".join(parts)


def test_no_copyleft_or_noncommercial_dependencies() -> None:
    bad = []
    for d in distributions():
        text = _license_text(d)
        if FORBIDDEN.search(LESSER.sub("", text)):
            bad.append(f"{d.metadata['Name']}: {text[:120]}")
    assert not bad, bad
