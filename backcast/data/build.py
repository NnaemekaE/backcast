"""Rebuild data/public from SEC EDGAR (`make data`).

Fetches the submissions JSON (with paged history back to 2022) and companyfacts for each
company in the universe, through asofkit's polite client (2 requests per second, disk cache
in cache/sec, retries). Writes:

    data/public/universe.csv          the 30 companies
    data/public/entities.parquet      store table: entities
    data/public/edgar_events.parquet  store table: events (8-K items, filed 2023 to 2025)
    data/public/xbrl_facts.parquet    store table: facts (six concepts, periods 2022 to 2025)
    data/public/identity_facts.parquet store table: facts (undated identity, as_of_safe false)
    data/public/filings.parquet       filing index for 8-K, 10-K, 10-Q (and amendments)
    data/public/MANIFEST.json         row counts, sha256, windows, retrieval times

With a warm cache the output is byte-identical from run to run.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import pandas as pd

import asofkit
from asofkit import AsOfStore, EdgarClient, fetch_company
from asofkit.pipeline import CompanyRecord
from asofkit.store import write_parquet
from asofkit.submissions import filings_to_arrow
from backcast.data.universe import (
    SECTOR_LABELS,
    UNIVERSE,
    UNIVERSE_COLUMNS,
    Company,
)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "data" / "public"
CACHE = REPO / "cache" / "sec"

HISTORY_SINCE = dt.date(2022, 1, 1)
EVENTS_FROM = dt.date(2023, 1, 1)
EVENTS_TO = dt.date(2025, 12, 31)
PERIOD_FROM = dt.date(2022, 1, 1)
PERIOD_TO = dt.date(2025, 12, 31)
CONTINUITY_YEARS = (2023, 2024, 2025)
CONTINUITY_FORMS = ("10-K", "10-Q", "8-K")
INDEX_FORMS = ("8-K", "8-K/A", "10-K", "10-K/A", "10-Q", "10-Q/A")

FILES = {
    "universe": "universe.csv",
    "entities": "entities.parquet",
    "events": "edgar_events.parquet",
    "facts": "xbrl_facts.parquet",
    "identity": "identity_facts.parquet",
    "filings": "filings.parquet",
}


class UniverseError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def continuity_gaps(filings: pd.DataFrame) -> list[str]:
    gaps = []
    years = pd.to_datetime(filings["filing_date"]).dt.year
    for form in CONTINUITY_FORMS:
        for year in CONTINUITY_YEARS:
            if not ((filings["form"] == form) & (years == year)).any():
                gaps.append(f"no {form} filed in {year}")
    return gaps


def count_502(events: pd.DataFrame) -> int:
    return int(events.loc[events["item_code"] == "5.02", "accession"].nunique())


def selection_reason(co: Company, rec: CompanyRecord) -> str:
    category = rec.submissions.get("category") or "filer status not stated"
    return (
        f"{SECTOR_LABELS[co.sector_bucket]} sector; {category.lower()}; filed 10-K, 10-Q and "
        f"8-K in each of 2023, 2024 and 2025; {count_502(rec.events)} Item 5.02 8-K filings "
        f"from 2023 to 2025"
    )


def validate(co: Company, rec: CompanyRecord) -> None:
    sub = rec.submissions
    problems = []
    if co.ticker not in (sub.get("tickers") or []):
        problems.append(f"ticker {co.ticker} not in {sub.get('tickers')}")
    if sub.get("entityType") != "operating":
        problems.append(f"entityType is {sub.get('entityType')!r}")
    problems += continuity_gaps(rec.filings)
    if problems:
        raise UniverseError(f"CIK {co.cik} ({co.ticker}): " + "; ".join(problems))


def build(*, refresh: bool, offline: bool, out: Path, cache: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    client = EdgarClient(app_name="backcast", cache_dir=cache, refresh=refresh, offline=offline)
    records: list[tuple[Company, CompanyRecord]] = []
    for co in UNIVERSE:
        rec = fetch_company(
            client,
            co.cik,
            history_since=HISTORY_SINCE,
            events_from=EVENTS_FROM,
            events_to=EVENTS_TO,
            period_from=PERIOD_FROM,
            period_to=PERIOD_TO,
        )
        validate(co, rec)
        records.append((co, rec))
        print(
            f"{co.ticker:6} events={len(rec.events):4} facts={len(rec.facts):5} "
            f"pages={len(rec.pages_fetched)} 5.02={count_502(rec.events)} "
            f"filed_fallback={rec.facts_stats.known_at_filed_fallback}",
            file=sys.stderr,
        )
    client.close()

    # universe.csv
    universe_rows = []
    for co, rec in records:
        sub = rec.submissions
        universe_rows.append(
            {
                "cik": rec.entity["cik"],
                "ticker": co.ticker,
                "name": sub.get("name"),
                "sic": str(sub.get("sic") or ""),
                "sic_description": sub.get("sicDescription") or "",
                "sector_bucket": co.sector_bucket,
                "selection_reason": selection_reason(co, rec),
            }
        )
    with (out / FILES["universe"]).open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=UNIVERSE_COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(universe_rows)

    entities = pd.DataFrame([rec.entity for _, rec in records])
    events = pd.concat([rec.events for _, rec in records], ignore_index=True)
    facts = pd.concat([rec.facts for _, rec in records], ignore_index=True)
    identity = pd.concat([rec.identity_facts for _, rec in records], ignore_index=True)

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        store = AsOfStore(root / "store")
        store.append("entities", entities)
        store.append("events", events)
        store.append("facts", facts)
        store.verify()
        store.export("entities", out / FILES["entities"])
        store.export("events", out / FILES["events"])
        store.export("facts", out / FILES["facts"])
        store.close()
        # Identity facts live in their own file so xbrl_facts.parquet holds XBRL values only.
        id_store = AsOfStore(root / "identity")
        id_store.append("facts", identity)
        id_store.export("facts", out / FILES["identity"])
        id_store.close()

    filings = pd.concat([rec.filings for _, rec in records], ignore_index=True)
    filings = filings[
        filings["form"].isin(INDEX_FORMS) & (filings["filing_date"] >= HISTORY_SINCE)
    ].sort_values(["entity_id", "filing_date", "accession"], kind="stable")
    write_parquet(filings_to_arrow(filings.reset_index(drop=True)), out / FILES["filings"])

    retrieved = [ts for _, rec in records for ts in rec.retrieved_at.values()]
    manifest = {
        "generated_by": "make data (python -m backcast.data.build)",
        "asofkit_version": asofkit.__version__,
        "sources": {
            "submissions": "https://data.sec.gov/submissions/CIK##########.json",
            "submissions_pages": "https://data.sec.gov/submissions/<name from filings.files>",
            "companyfacts": "https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json",
        },
        "windows": {
            "filing_history_since": HISTORY_SINCE.isoformat(),
            "events_filing_date": [EVENTS_FROM.isoformat(), EVENTS_TO.isoformat()],
            "facts_period_end": [PERIOD_FROM.isoformat(), PERIOD_TO.isoformat()],
        },
        "retrieved_at": {
            "min": min(retrieved).isoformat(),
            "max": max(retrieved).isoformat(),
        },
        "paged_submissions_files": {
            co.ticker: rec.pages_fetched for co, rec in records if rec.pages_fetched
        },
        "files": {},
    }
    for name in FILES.values():
        path = out / name
        if name.endswith(".parquet"):
            rows = len(pd.read_parquet(path))
        else:
            rows = sum(1 for _ in path.open(encoding="utf-8")) - 1
        manifest["files"][name] = {"rows": rows, "sha256": sha256_file(path)}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refresh", action="store_true", help="refetch instead of using the cache")
    ap.add_argument("--offline", action="store_true", help="use only the disk cache")
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--cache", type=Path, default=CACHE)
    args = ap.parse_args(argv)
    manifest = build(refresh=args.refresh, offline=args.offline, out=args.out, cache=args.cache)
    for name, info in manifest["files"].items():
        print(f"{name}: {info['rows']} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
