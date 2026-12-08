"""Compute the SEC verification numbers in docs/VERIFICATION.md from committed data.

    uv run python -m backcast.data.verify_sec          print the block
    uv run python -m backcast.data.verify_sec --write  rewrite the block in docs/VERIFICATION.md

Runs offline on data/public/filings.parquet and edgar_events.parquet. A test fails if the
block in docs/VERIFICATION.md drifts from what this module computes.
"""

from __future__ import annotations

import argparse
import datetime as dt
import re
from pathlib import Path

import numpy as np
import pandas as pd

from backcast.data.build import EVENTS_FROM, EVENTS_TO, FILES

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "public"
DOC = REPO / "docs" / "VERIFICATION.md"
START, END = "<!-- verify:start -->", "<!-- verify:end -->"
CUTOFF = dt.time(17, 30)
EASTERN = "America/New_York"
CUTOFF_FORMS = ("8-K", "10-K", "10-Q")


def _pct(n: int, d: int) -> str:
    return "n/a" if d == 0 else f"{100.0 * n / d:.1f}%"


def compute(data: Path = DATA) -> str:
    filings = pd.read_parquet(data / FILES["filings"])
    events = pd.read_parquet(data / FILES["events"])
    lines: list[str] = []

    # 1. Field presence and empty items on 8-Ks filed 2023 to 2025.
    eightk = filings[
        (filings["form"] == "8-K")
        & (filings["filing_date"] >= EVENTS_FROM)
        & (filings["filing_date"] <= EVENTS_TO)
    ]
    empty = int((eightk["items"].fillna("") == "").sum())
    has_accept = int((filings["acceptance_datetime_raw"].fillna("") != "").sum())
    lines += [
        "| Check | Result |",
        "|---|---|",
        f"| Filing-index rows (8-K, 10-K, 10-Q and amendments, filed 2022-01-01 or later) "
        f"| {len(filings)} |",
        f"| Rows with a non-empty `acceptanceDateTime` | {has_accept} of {len(filings)} |",
        f"| 8-K filings dated 2023-01-01 to 2025-12-31 | {len(eightk)} |",
        f"| ... of which `items` is empty | {empty} ({_pct(empty, len(eightk))}) |",
    ]

    # 2. Is the trailing Z in acceptanceDateTime really UTC? Test both readings against the
    #    5:30 p.m. ET filing-date cutoff for forms that follow it.
    sub = filings[filings["form"].isin(CUTOFF_FORMS)].copy()
    raw = pd.to_datetime(sub["acceptance_datetime_raw"].str.slice(0, 19))
    as_utc = raw.dt.tz_localize("UTC").dt.tz_convert(EASTERN)
    as_eastern = raw.dt.tz_localize(EASTERN, ambiguous="NaT", nonexistent="NaT")
    filing_date = sub["filing_date"]

    def agreement(local: pd.Series) -> tuple[int, int]:
        ok = local.notna()
        same_day = local[ok].dt.date == filing_date[ok]
        before_cutoff = local[ok].dt.time <= CUTOFF
        return int((same_day == before_cutoff).sum()), int(ok.sum())

    utc_ok, utc_n = agreement(as_utc)
    et_ok, et_n = agreement(as_eastern)
    lines += [
        f"| Reading the Z as UTC: filing date agrees with the 5:30 p.m. ET cutoff "
        f"| {utc_ok} of {utc_n} ({_pct(utc_ok, utc_n)}) |",
        f"| Reading the clock as Eastern time instead | {et_ok} of {et_n} ({_pct(et_ok, et_n)}) |",
    ]

    # 3. Acceptance after the cutoff: filing held to 6:00 a.m. ET on the next business day.
    shifted = filings[filings["known_at"] > filings["accepted_at"]]
    shift_h = (shifted["known_at"] - shifted["accepted_at"]).dt.total_seconds() / 3600.0
    by_form = shifted["form"].value_counts().sort_index()
    form_text = ", ".join(f"{k} {v}" for k, v in by_form.items())
    lines += [
        f"| Filings accepted after the cutoff (known_at moved to 6:00 a.m. ET on the filing date) "
        f"| {len(shifted)} of {len(filings)} ({_pct(len(shifted), len(filings))}); {form_text} |",
        f"| ... hours between acceptance and public availability: median, max "
        f"| {shift_h.median():.1f}, {shift_h.max():.1f} |",
    ]

    # 4. Event date versus known time on 8-K items.
    known_day = events["known_at"].dt.tz_convert(EASTERN).dt.date
    ev_day = pd.to_datetime(events["event_time"]).dt.date
    cal = np.array([(k - e).days for k, e in zip(known_day, ev_day, strict=True)])
    bus = np.busday_count(
        np.array(ev_day, dtype="datetime64[D]"), np.array(known_day, dtype="datetime64[D]")
    )
    lines += [
        f"| 8-K item rows: days from event date to known_at (calendar): median, 90th pct, max "
        f"| {np.median(cal):.0f}, {np.percentile(cal, 90):.0f}, {cal.max()} |",
        f"| ... rows known later than 4 business days after the event date "
        f"| {int((bus > 4).sum())} of {len(bus)} ({_pct(int((bus > 4).sum()), len(bus))}) |",
        f"| ... rows known on a later day than the event date "
        f"| {int((cal > 0).sum())} of {len(cal)} ({_pct(int((cal > 0).sum()), len(cal))}) |",
    ]
    return "\n".join(lines) + "\n"


def current_block(doc: Path = DOC) -> str:
    text = doc.read_text("utf-8")
    m = re.search(re.escape(START) + r"\n(.*?)" + re.escape(END), text, flags=re.S)
    if not m:
        raise ValueError(f"{doc} has no {START} ... {END} block")
    return m.group(1)


def write(doc: Path = DOC, data: Path = DATA) -> None:
    text = doc.read_text("utf-8")
    block = compute(data)
    new = re.sub(
        re.escape(START) + r"\n.*?" + re.escape(END),
        lambda _: f"{START}\n{block}{END}",
        text,
        flags=re.S,
    )
    doc.write_text(new, "utf-8")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SEC verification numbers from committed data.")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args(argv)
    if args.write:
        write()
    print(compute(), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
