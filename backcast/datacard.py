"""The parameter block of DATA_CARD.md, written from the generator's defaults.

Every value is an ASSUMPTION (an input chosen for the SYNTHETIC generator, not a measurement).
`make results` rewrites the block between the markers; a test fails if it drifts.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

from backcast.generator.config import GeneratorConfig

REPO = Path(__file__).resolve().parents[1]
DOC = REPO / "DATA_CARD.md"
START, END = "<!-- params:start -->", "<!-- params:end -->"


def _fmt(v: object) -> str:
    if isinstance(v, tuple):
        return ", ".join(_fmt(x) for x in v)
    if isinstance(v, float):
        return f"{v:g}"
    return str(v)


def _table(title: str, obj: object, skip: tuple[str, ...] = ()) -> list[str]:
    lines = [f"**{title}** (ASSUMPTION)", "", "| Parameter | Value |", "|---|---|"]
    for f in dataclasses.fields(obj):
        if f.name in skip:
            continue
        lines.append(f"| `{f.name}` | {_fmt(getattr(obj, f.name))} |")
    return lines + [""]


def block(cfg: GeneratorConfig | None = None) -> str:
    cfg = cfg or GeneratorConfig()
    lines = [""]
    lines += _table("Generator", cfg, skip=("hazards", "effects"))
    lines += _table("Hazards (weekly, before rep actions)", cfg.hazards)
    lines += _table("Action effects (the hidden truth table)", cfg.effects)
    t = cfg.effects.table()
    lines += [
        "**Truth table as stored** (`data/SYNTHETIC/truth_table_SYNTHETIC.parquet`)",
        "",
        "| Action | Context | Effect | Value | Days |",
        "|---|---|---|---|---|",
    ]
    for r in t.itertuples(index=False):
        days = "until close" if r.duration_days < 0 else str(r.duration_days)
        lines.append(f"| {r.action} | {r.context} | {r.effect} | {r.value:g} | {days} |")
    return "\n".join(lines) + "\n"


def current(text: str) -> str:
    a, b = text.index(START) + len(START), text.index(END)
    return text[a:b]


def sync(doc: Path = DOC) -> bool:
    """Rewrite the block; True if the file changed."""
    text = doc.read_text("utf-8")
    a, b = text.index(START) + len(START), text.index(END)
    new = text[:a] + block() + text[b:]
    if new != text:
        doc.write_text(new, "utf-8")
        return True
    return False
