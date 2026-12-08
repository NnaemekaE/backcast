"""Validate data/public offline (`make check-data`). No network access.

Exits 1 and lists every problem if any check fails.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections.abc import Callable
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from asofkit import AsOfStore, check_store_canaries, make_canaries
from asofkit.companyfacts import CONCEPTS, parse_method
from asofkit.form8k import ITEM_TITLES, event_type_for
from asofkit.schemas import NATURAL_KEYS, check_arrow_schema
from asofkit.submissions import FILINGS_SCHEMA, filing_index_url
from asofkit.timeutil import public_availability
from backcast.data.build import EVENTS_FROM, EVENTS_TO, FILES, PERIOD_FROM, PERIOD_TO
from backcast.data.universe import UNIVERSE, UNIVERSE_COLUMNS

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "public"
MIN_SECTOR_SIZE = 4
MIN_BIG_SECTORS = 2
MIN_COMPANIES_WITH_502 = 12
EASTERN = "America/New_York"


class Checker:
    def __init__(self) -> None:
        self.problems: list[str] = []
        self.passed: list[str] = []

    def check(self, name: str, ok: bool, detail: str = "") -> None:
        if ok:
            self.passed.append(name)
        else:
            self.problems.append(f"{name}: {detail}" if detail else name)

    def guard(self, name: str, fn: Callable[[], None]) -> None:
        try:
            fn()
        except Exception as exc:  # a crash in a check is a failed check
            self.problems.append(f"{name}: raised {type(exc).__name__}: {exc}")


def load(data: Path) -> dict:
    return {
        "universe": pd.read_csv(data / FILES["universe"], dtype=str, keep_default_na=False),
        "entities": pd.read_parquet(data / FILES["entities"]),
        "events": pd.read_parquet(data / FILES["events"]),
        "facts": pd.read_parquet(data / FILES["facts"]),
        "identity": pd.read_parquet(data / FILES["identity"]),
        "filings": pd.read_parquet(data / FILES["filings"]),
        "manifest": json.loads((data / "MANIFEST.json").read_text("utf-8")),
        "dir": data,
    }


def companies_with_502(events: pd.DataFrame) -> set[str]:
    return set(events.loc[events["item_code"] == "5.02", "entity_id"])


def sector_counts(universe: pd.DataFrame) -> dict[str, int]:
    return universe["sector_bucket"].value_counts().sort_index().to_dict()


def run_checks(data: Path = DATA) -> Checker:
    c = Checker()
    for name in [*FILES.values(), "MANIFEST.json"]:
        c.check(f"exists {name}", (data / name).exists(), "missing")
    if c.problems:
        return c
    d = load(data)

    # Manifest: hashes and row counts match the files on disk.
    for name, info in d["manifest"]["files"].items():
        digest = hashlib.sha256((data / name).read_bytes()).hexdigest()
        c.check(f"manifest sha256 {name}", digest == info["sha256"], "file changed after build")
    c.check("manifest lists every file", set(d["manifest"]["files"]) == set(FILES.values()))

    # Exact schemas.
    for table, name in (
        ("events", FILES["events"]),
        ("facts", FILES["facts"]),
        ("facts", FILES["identity"]),
        ("entities", FILES["entities"]),
    ):
        problems = check_arrow_schema(table, pq.read_schema(data / name))
        c.check(f"schema {name}", not problems, "; ".join(problems))
    fs = pq.read_schema(data / FILES["filings"])
    c.check("schema filings.parquet", fs.equals(FILINGS_SCHEMA, check_metadata=False))

    c.guard("universe", lambda: _universe(c, d))
    c.guard("entities", lambda: _entities(c, d))
    c.guard("filings", lambda: _filings(c, d))
    c.guard("events", lambda: _events(c, d))
    c.guard("facts", lambda: _facts(c, d))
    c.guard("identity facts", lambda: _identity(c, d))
    c.guard("canaries", lambda: _canaries(c, data))
    return c


def _universe(c: Checker, d: dict) -> None:
    u = d["universe"]
    with (d["dir"] / FILES["universe"]).open(encoding="utf-8") as fh:
        header = next(csv.reader(fh))
    c.check("universe columns", header == UNIVERSE_COLUMNS, f"{header}")
    c.check("universe has 30 companies", len(u) == 30, f"{len(u)}")
    c.check("universe CIKs unique", u["cik"].is_unique)
    c.check("universe tickers unique", u["ticker"].is_unique)
    expected = {f"{co.cik:010d}": co.ticker for co in UNIVERSE}
    c.check(
        "universe matches definition", dict(zip(u["cik"], u["ticker"], strict=True)) == expected
    )
    sizes = sector_counts(u)
    big = [s for s, n in sizes.items() if n >= MIN_SECTOR_SIZE]
    c.check(
        f"at least {MIN_BIG_SECTORS} sectors with {MIN_SECTOR_SIZE}+ companies",
        len(big) >= MIN_BIG_SECTORS,
        f"{sizes}",
    )
    with502 = companies_with_502(d["events"])
    c.check(
        f"at least {MIN_COMPANIES_WITH_502} companies with an Item 5.02 event",
        len(with502) >= MIN_COMPANIES_WITH_502,
        f"{len(with502)}",
    )
    ent = set(d["entities"]["cik"])
    c.check("universe CIKs equal entity CIKs", set(u["cik"]) == ent)


def _entities(c: Checker, d: dict) -> None:
    e = d["entities"]
    c.check("entity ids unique", e["entity_id"].is_unique)
    c.check("entity id is cik:<10 digits>", (e["entity_id"] == "cik:" + e["cik"]).all())
    c.check("entity cik is 10 digits", e["cik"].str.fullmatch(r"\d{10}").all())


def _filings(c: Checker, d: dict) -> None:
    f = d["filings"]
    c.check("filing accessions unique", f["accession"].is_unique)
    c.check("every filing has an acceptance time", f["accepted_at"].notna().all())
    c.check("known_at never before acceptance", (f["known_at"] >= f["accepted_at"]).all())
    expected = [
        public_availability(a, fd) for a, fd in zip(f["accepted_at"], f["filing_date"], strict=True)
    ]
    c.check("known_at is public availability", (f["known_at"] == pd.Series(expected)).all())


def _events(c: Checker, d: dict) -> None:
    ev, f = d["events"], d["filings"].set_index("accession")
    c.check("events are real (not synthetic)", not ev["is_synthetic"].any())
    c.check("every event has known_at", ev["known_at"].notna().all())
    c.check("event natural keys unique", not ev.duplicated(list(NATURAL_KEYS["events"])).any())
    missing = set(ev["accession"]) - set(f.index)
    c.check("event accessions are in the filing index", not missing, f"{sorted(missing)[:5]}")
    j = ev.merge(f, left_on="accession", right_index=True, how="left", suffixes=("", "_f"))
    c.check("events come from 8-K filings", (j["form"] == "8-K").all())
    in_window = (j["filing_date"] >= EVENTS_FROM) & (j["filing_date"] <= EVENTS_TO)
    c.check("event filing dates in 2023 to 2025", in_window.all())
    c.check("event known_at equals filing known_at", (j["known_at"] == j["known_at_f"]).all())
    c.check("event_time equals report date", (j["event_time"] == j["report_date"]).all())
    codes = ev["item_code"].dropna()
    c.check("item codes are Form 8-K items", codes.isin(list(ITEM_TITLES)).all())
    types = [event_type_for(x if isinstance(x, str) else None) for x in ev["item_code"]]
    c.check("event types match item codes", (ev["event_type"] == pd.Series(types)).all())
    urls = [filing_index_url(cik, a) for cik, a in zip(j["cik"], ev["accession"], strict=True)]
    c.check("event source_url is the sec.gov filing index", (ev["source_url"] == urls).all())
    known_day = ev["known_at"].dt.tz_convert(EASTERN).dt.date
    c.check("no event is known before its event date", (known_day >= ev["event_time"]).all())


def _facts(c: Checker, d: dict) -> None:
    fa, f = d["facts"], d["filings"].set_index("accession")
    c.check("facts are real (not synthetic)", not fa["is_synthetic"].any())
    c.check("xbrl facts are as-of safe", fa["as_of_safe"].all())
    c.check("every xbrl fact has known_at", fa["known_at"].notna().all())
    c.check("fact attributes are the six concepts", fa["attribute"].isin(list(CONCEPTS)).all())
    c.check("fact unit is USD", (fa["unit"] == "USD").all())
    c.check("fact values are finite", all(math.isfinite(v) for v in fa["value"]))
    window = (fa["period_end"] >= PERIOD_FROM) & (fa["period_end"] <= PERIOD_TO)
    c.check("fact period_end in 2022 to 2025", window.all())
    c.check("fact natural keys unique", not fa.duplicated(list(NATURAL_KEYS["facts"])).any())
    concept_ok = all(
        parse_method(m).get("concept", "").removeprefix("us-gaap:") in CONCEPTS[a]
        for m, a in zip(fa["method"], fa["attribute"], strict=True)
    )
    c.check("fact concept is in the attribute's fallback list", concept_ok)
    fallback = fa["method"].str.contains("filed_date_end_of_day_fallback")
    c.check("no fact needed the filed-date fallback", not fallback.any(), f"{int(fallback.sum())}")
    joined = fa.merge(
        f[["known_at", "form"]],
        left_on="accession",
        right_index=True,
        how="left",
        suffixes=("", "_f"),
    )
    c.check("fact accessions are in the filing index", joined["known_at_f"].notna().all())
    c.check(
        "fact known_at equals its filing's known_at",
        (joined["known_at"] == joined["known_at_f"]).all(),
    )
    after = fa["known_at"].dt.tz_convert(EASTERN).dt.date > fa["period_end"]
    c.check("every fact is known after its period ends", after.all())


def _identity(c: Checker, d: dict) -> None:
    idf = d["identity"]
    c.check("identity facts have no known_at", idf["known_at"].isna().all())
    c.check("identity facts are flagged as_of_safe = false", (~idf["as_of_safe"]).all())
    c.check("identity attributes", idf["attribute"].str.startswith("identity:").all())


def _canaries(c: Checker, data: Path) -> None:
    """Plant future-dated canaries over the real data and confirm none is visible early."""
    import tempfile

    pub = AsOfStore.from_parquet(
        events=data / FILES["events"],
        facts=[data / FILES["facts"], data / FILES["identity"]],
    )
    entity_ids = sorted(set(pub.read("events")["entity_id"]))[:5]
    mondays = pd.date_range("2024-01-08 09:00", "2025-12-29 09:00", freq="13W-MON", tz=EASTERN)
    with tempfile.TemporaryDirectory() as tmp:
        store = AsOfStore(Path(tmp))
        store.append("events", pub.read("events"))
        store.append("facts", pub.read("facts"))
        canaries, cf, ce = make_canaries(entity_ids, list(mondays), seed=0)
        store.append("facts", cf)
        store.append("events", ce)
        report = check_store_canaries(store, canaries)
        store.close()
    pub.close()
    c.check(
        "canaries planted over public data stay hidden",
        report.ok,
        f"planted={report.planted} leaked={len(report.leaked)} "
        f"reachable={report.reachable_after_known_at}",
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Validate data/public offline.")
    ap.add_argument("--data", type=Path, default=DATA)
    args = ap.parse_args(argv)
    c = run_checks(args.data)
    for p in c.problems:
        print(f"FAIL {p}")
    print(f"check-data: {len(c.passed)} passed, {len(c.problems)} failed")
    return 1 if c.problems else 0


if __name__ == "__main__":
    sys.exit(main())
