"""Parse EDGAR submissions JSON into a filings index, 8-K events, and identity rows.

The submissions JSON keeps the most recent filings in `filings.recent` as parallel arrays
(at least one year or 1,000 filings, whichever is more). Older filings live in paged files
listed under `filings.files`, each with `filingFrom` and `filingTo` dates. A paged file has
the same parallel-array layout at its top level.
"""

from __future__ import annotations

import datetime as dt
import json
from collections.abc import Iterable, Mapping
from typing import Any

import pandas as pd
import pyarrow as pa

from asofkit.edgar import cik10
from asofkit.form8k import event_type_for, split_items
from asofkit.schemas import COLUMNS
from asofkit.timeutil import parse_acceptance_datetime, public_availability

FILINGS_COLUMNS = [
    "entity_id",
    "cik",
    "accession",
    "form",
    "filing_date",
    "report_date",
    "acceptance_datetime_raw",
    "accepted_at",
    "known_at",
    "items",
    "primary_document",
    "is_xbrl",
    "is_inline_xbrl",
    "source_url",
]

FILINGS_SCHEMA = pa.schema(
    [
        ("entity_id", pa.string()),
        ("cik", pa.string()),
        ("accession", pa.string()),
        ("form", pa.string()),
        ("filing_date", pa.date32()),
        ("report_date", pa.date32()),
        ("acceptance_datetime_raw", pa.string()),
        ("accepted_at", pa.timestamp("us", tz="UTC")),
        ("known_at", pa.timestamp("us", tz="UTC")),
        ("items", pa.string()),
        ("primary_document", pa.string()),
        ("is_xbrl", pa.bool_()),
        ("is_inline_xbrl", pa.bool_()),
        ("source_url", pa.string()),
    ]
)
assert list(FILINGS_SCHEMA.names) == FILINGS_COLUMNS

US_STATES = frozenset(
    [
        "AL",
        "AK",
        "AZ",
        "AR",
        "CA",
        "CO",
        "CT",
        "DE",
        "DC",
        "FL",
        "GA",
        "HI",
        "ID",
        "IL",
        "IN",
        "IA",
        "KS",
        "KY",
        "LA",
        "ME",
        "MD",
        "MA",
        "MI",
        "MN",
        "MS",
        "MO",
        "MT",
        "NE",
        "NV",
        "NH",
        "NJ",
        "NM",
        "NY",
        "NC",
        "ND",
        "OH",
        "OK",
        "OR",
        "PA",
        "RI",
        "SC",
        "SD",
        "TN",
        "TX",
        "UT",
        "VT",
        "VA",
        "WA",
        "WV",
        "WI",
        "WY",
        "PR",
        "VI",
        "GU",
        "AS",
        "MP",
    ]
)


def entity_id_for_cik(cik: int | str) -> str:
    return f"cik:{cik10(cik)}"


def filing_index_url(cik: int | str, accession: str) -> str:
    """The sec.gov filing index page for one accession number."""
    acc = accession.strip()
    return (
        f"https://www.sec.gov/Archives/edgar/data/{int(cik10(cik))}/"
        f"{acc.replace('-', '')}/{acc}-index.htm"
    )


def _date_or_none(s: Any) -> dt.date | None:
    if s is None or s == "":
        return None
    return dt.date.fromisoformat(str(s)[:10])


def _columnar_rows(block: Mapping[str, list]) -> list[dict[str, Any]]:
    keys = list(block.keys())
    n = len(block.get("accessionNumber", []))
    for k in keys:
        if len(block[k]) != n:
            raise ValueError(f"submissions block column {k!r} has {len(block[k])} rows, not {n}")
    return [{k: block[k][i] for k in keys} for i in range(n)]


def recent_block(sub: Mapping[str, Any]) -> Mapping[str, list]:
    return sub["filings"]["recent"]


def pages_needed(sub: Mapping[str, Any], since: dt.date) -> list[str]:
    """Names of paged files to fetch so that filings back to `since` are covered.

    Returns [] when `recent` already reaches back to `since`.
    """
    dates = [d for d in recent_block(sub).get("filingDate", []) if d]
    if dates and min(dt.date.fromisoformat(d) for d in dates) <= since:
        return []
    names = []
    for f in sub["filings"].get("files", []):
        to = _date_or_none(f.get("filingTo"))
        if to is None or to >= since:
            names.append(f["name"])
    return names


def filings_frame(sub: Mapping[str, Any], pages: Iterable[Mapping[str, list]] = ()) -> pd.DataFrame:
    """All filings in `recent` plus any paged files, one row per accession.

    accepted_at is the raw acceptanceDateTime (UTC). known_at is when EDGAR made the filing
    public: the acceptance time, or 6:00 a.m. ET on the filing date for submissions that
    arrived after the 5:30 p.m. ET cutoff (see timeutil.public_availability).
    """
    cik = cik10(sub["cik"])
    entity_id = entity_id_for_cik(cik)
    rows = _columnar_rows(recent_block(sub))
    for page in pages:
        rows.extend(_columnar_rows(page))
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for r in rows:
        acc = r["accessionNumber"]
        if acc in seen:
            continue
        seen.add(acc)
        raw = r.get("acceptanceDateTime") or ""
        filing_date = _date_or_none(r.get("filingDate"))
        accepted = parse_acceptance_datetime(raw) if raw else pd.NaT
        if raw and filing_date is not None:
            known = public_availability(accepted, filing_date)
        else:
            known = pd.NaT
        out.append(
            {
                "entity_id": entity_id,
                "cik": cik,
                "accession": acc,
                "form": r.get("form", ""),
                "filing_date": filing_date,
                "report_date": _date_or_none(r.get("reportDate")),
                "acceptance_datetime_raw": raw,
                "accepted_at": accepted,
                "known_at": known,
                "items": r.get("items", "") or "",
                "primary_document": r.get("primaryDocument", "") or "",
                "is_xbrl": bool(r.get("isXBRL", 0)),
                "is_inline_xbrl": bool(r.get("isInlineXBRL", 0)),
                "source_url": filing_index_url(cik, acc),
            }
        )
    df = pd.DataFrame(out, columns=FILINGS_COLUMNS)
    df["accepted_at"] = pd.to_datetime(df["accepted_at"], utc=True)
    df["known_at"] = pd.to_datetime(df["known_at"], utc=True)
    return df.sort_values(["filing_date", "accession"], kind="stable").reset_index(drop=True)


def filings_to_arrow(df: pd.DataFrame) -> pa.Table:
    """A filings frame as an Arrow table with FILINGS_SCHEMA."""
    if list(df.columns) != FILINGS_COLUMNS:
        raise ValueError(f"filings columns must be {FILINGS_COLUMNS}")
    return (
        pa.Table.from_pandas(df, preserve_index=False)
        .select(FILINGS_COLUMNS)
        .cast(FILINGS_SCHEMA)
        .replace_schema_metadata(None)
    )


def events_from_filings(
    filings: pd.DataFrame,
    *,
    retrieved_at: pd.Timestamp,
    start: dt.date,
    end: dt.date,
    forms: Iterable[str] = ("8-K",),
) -> pd.DataFrame:
    """One event row per (8-K filing, item code), for filings dated start..end inclusive.

    event_time is the report date (the "date of earliest event reported" on the cover page).
    known_at is the filing's public availability time (filings_frame). An 8-K whose `items`
    field is empty yields one row with item_code null and event_type '8k_items_not_listed'.
    """
    forms = set(forms)
    sel = filings[
        filings["form"].isin(forms)
        & (filings["filing_date"] >= start)
        & (filings["filing_date"] <= end)
    ]
    rows: list[dict[str, Any]] = []
    for f in sel.itertuples(index=False):
        codes: list[str | None] = list(split_items(f.items)) or [None]
        for code in codes:
            rows.append(
                {
                    "entity_id": f.entity_id,
                    "event_type": event_type_for(code),
                    "item_code": code,
                    "event_time": f.report_date,
                    "known_at": f.known_at,
                    "accession": f.accession,
                    "source_url": f.source_url,
                    "retrieved_at": retrieved_at,
                    "is_synthetic": False,
                }
            )
    return pd.DataFrame(rows, columns=COLUMNS["events"])


def country_of(sub: Mapping[str, Any]) -> str | None:
    addr = (sub.get("addresses") or {}).get("business") or {}
    if addr.get("countryCode"):
        return str(addr["countryCode"])
    state = addr.get("stateOrCountry")
    if state in US_STATES and not addr.get("isForeignLocation"):
        return "US"
    return None


def entity_row(sub: Mapping[str, Any]) -> dict[str, Any]:
    """Current identity, as of retrieval. Not as-of safe: it has no known_at."""
    cik = cik10(sub["cik"])
    former = [
        {"name": f.get("name"), "from": (f.get("from") or "")[:10], "to": (f.get("to") or "")[:10]}
        for f in sub.get("formerNames") or []
    ]
    return {
        "entity_id": entity_id_for_cik(cik),
        "cik": cik,
        "lei": sub.get("lei") or None,
        "qid": None,
        "name": sub.get("name"),
        "former_names": json.dumps(former, sort_keys=True),
        "sic": str(sub.get("sic") or "") or None,
        "country": country_of(sub),
    }


def identity_facts(
    sub: Mapping[str, Any], *, retrieved_at: pd.Timestamp, source_url: str
) -> pd.DataFrame:
    """Undated identity values stored as facts with known_at null and as_of_safe false.

    The submissions JSON gives the current SIC code and fiscal year end with no date for
    when they took effect, so a backtest cannot know whether they held at time t.
    """
    cik = cik10(sub["cik"])
    entity_id = entity_id_for_cik(cik)
    rows = []
    sic = str(sub.get("sic") or "")
    if sic.isdigit():
        rows.append(("identity:sic", float(sic), "sic_code"))
    fye = str(sub.get("fiscalYearEnd") or "")
    if fye.isdigit():
        rows.append(("identity:fiscal_year_end", float(fye), "mmdd"))
    out = [
        {
            "entity_id": entity_id,
            "attribute": attr,
            "period_start": None,
            "period_end": None,
            "value": value,
            "unit": unit,
            "known_at": pd.NaT,
            "accession": None,
            "source_url": source_url,
            "retrieved_at": retrieved_at,
            "method": "submissions:identity (current value, effective date unknown)",
            "as_of_safe": False,
            "is_synthetic": False,
        }
        for attr, value, unit in rows
    ]
    return pd.DataFrame(out, columns=COLUMNS["facts"])
