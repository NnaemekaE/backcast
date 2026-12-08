from __future__ import annotations

import copy
import datetime as dt
import json

import pandas as pd
import pytest

from asofkit.form8k import EVENT_TYPES, ITEM_TITLES, event_type_for, split_items
from asofkit.schemas import COLUMNS
from asofkit.submissions import (
    FILINGS_COLUMNS,
    FILINGS_SCHEMA,
    entity_row,
    events_from_filings,
    filing_index_url,
    filings_frame,
    filings_to_arrow,
    identity_facts,
    pages_needed,
)

RETRIEVED = pd.Timestamp("2026-12-08T22:00:00Z")


def test_fixture_has_items_and_acceptance(pg_sub: dict, pg_page: dict) -> None:
    for block in (pg_sub["filings"]["recent"], pg_page):
        assert "items" in block and "acceptanceDateTime" in block and "reportDate" in block


def test_pages_needed_when_recent_stops_short(pg_sub: dict) -> None:
    # recent reaches back only to 2022-09-15; page 001 covers 2015-02-19..2022-08-29.
    assert pages_needed(pg_sub, dt.date(2022, 1, 1)) == ["CIK0000080424-submissions-001.json"]
    assert pages_needed(pg_sub, dt.date(2010, 1, 1)) == [
        "CIK0000080424-submissions-001.json",
        "CIK0000080424-submissions-002.json",
    ]
    assert pages_needed(pg_sub, dt.date(2022, 10, 1)) == []


def test_filings_frame_merges_pages_and_dedupes(pg_sub: dict, pg_page: dict) -> None:
    f = filings_frame(pg_sub, [pg_page, pg_page])
    assert list(f.columns) == FILINGS_COLUMNS
    assert f["accession"].is_unique
    n_recent = len(pg_sub["filings"]["recent"]["accessionNumber"])
    assert len(f) == n_recent + len(pg_page["accessionNumber"])
    assert (f["entity_id"] == "cik:0000080424").all()
    assert f["filing_date"].is_monotonic_increasing


def test_known_at_is_public_availability(pg_sub: dict) -> None:
    f = filings_frame(pg_sub).set_index("accession")
    late = f.loc["0000080424-26-000011"]  # 10-Q accepted 21:51 ET, filing date next day
    assert late["accepted_at"] == pd.Timestamp("2026-01-23T02:51:22Z")
    assert late["filing_date"] == dt.date(2026, 1, 23)
    assert late["known_at"] == pd.Timestamp("2026-01-23T11:00:00Z")
    normal = f.loc["0000080424-26-000250"]  # 8-K accepted 07:02 ET
    assert normal["known_at"] == normal["accepted_at"] == pd.Timestamp("2026-10-22T11:02:49Z")
    assert (f["known_at"] >= f["accepted_at"]).all()


def test_evening_8k_is_not_known_before_its_report_date(pep_sub: dict) -> None:
    f = filings_frame(pep_sub)
    row = f.iloc[0]
    assert row["accepted_at"] == pd.Timestamp("2023-02-08T23:10:52Z")
    assert row["report_date"] == dt.date(2023, 2, 9)
    assert row["known_at"] == pd.Timestamp("2023-02-09T11:00:00Z")
    ev = events_from_filings(
        f, retrieved_at=RETRIEVED, start=dt.date(2023, 1, 1), end=dt.date(2023, 12, 31)
    )
    eastern_day = ev["known_at"].dt.tz_convert("America/New_York").dt.date
    assert (eastern_day >= ev["event_time"]).all()


def test_events_one_row_per_item(pg_sub: dict, pg_page: dict) -> None:
    f = filings_frame(pg_sub, [pg_page])
    ev = events_from_filings(
        f, retrieved_at=RETRIEVED, start=dt.date(2023, 1, 1), end=dt.date(2025, 12, 31)
    )
    assert list(ev.columns) == COLUMNS["events"]
    rows = ev[ev["accession"] == "0000080424-25-000235"]
    assert rows["item_code"].tolist() == ["5.02", "5.07", "9.01"]
    assert rows["event_type"].tolist() == [
        "officer_or_director_change",
        "shareholder_vote",
        "financial_statements_and_exhibits",
    ]
    assert set(rows["event_time"]) == {dt.date(2025, 10, 16)}
    assert rows["source_url"].iloc[0] == (
        "https://www.sec.gov/Archives/edgar/data/80424/000008042425000235/"
        "0000080424-25-000235-index.htm"
    )
    assert not ev["is_synthetic"].any()
    # Only 8-Ks inside the filing-date window; Form 4, 10-Q and 2022 filings are out.
    assert set(ev["accession"]) == {
        "0000080424-25-000287",
        "0000080424-25-000240",
        "0000080424-25-000235",
    }
    ev22 = events_from_filings(
        f, retrieved_at=RETRIEVED, start=dt.date(2022, 1, 1), end=dt.date(2022, 12, 31)
    )
    assert "0000080424-22-000025" in set(ev22["accession"])  # 5.02, 7.01, 9.01


def test_empty_items_yield_one_flagged_row(pg_sub: dict) -> None:
    sub = copy.deepcopy(pg_sub)
    rec = sub["filings"]["recent"]
    i = rec["accessionNumber"].index("0000080424-25-000287")
    rec["items"][i] = ""
    ev = events_from_filings(
        filings_frame(sub),
        retrieved_at=RETRIEVED,
        start=dt.date(2025, 1, 1),
        end=dt.date(2025, 12, 31),
    )
    row = ev[ev["accession"] == "0000080424-25-000287"]
    assert len(row) == 1
    assert row["item_code"].isna().all()
    assert row["event_type"].iloc[0] == "8k_items_not_listed"


def test_entity_row_and_identity_facts(pg_sub: dict) -> None:
    e = entity_row(pg_sub)
    assert e["entity_id"] == "cik:0000080424"
    assert e["cik"] == "0000080424"
    assert e["sic"] == "2840"
    assert e["country"] == "US"
    assert e["qid"] is None
    assert isinstance(json.loads(e["former_names"]), list)
    assert list(e) == COLUMNS["entities"]
    ids = identity_facts(pg_sub, retrieved_at=RETRIEVED, source_url="https://data.sec.gov/x")
    assert list(ids.columns) == COLUMNS["facts"]
    assert set(ids["attribute"]) == {"identity:sic", "identity:fiscal_year_end"}
    assert ids["known_at"].isna().all()
    assert not ids["as_of_safe"].any()


def test_filings_to_arrow_schema(pg_sub: dict) -> None:
    t = filings_to_arrow(filings_frame(pg_sub))
    assert t.schema.equals(FILINGS_SCHEMA)


def test_filing_index_url() -> None:
    assert filing_index_url("0000050863", "0000050863-26-000191") == (
        "https://www.sec.gov/Archives/edgar/data/50863/000005086326000191/"
        "0000050863-26-000191-index.htm"
    )


def test_item_codes() -> None:
    assert split_items("2.02,9.01") == ["2.02", "9.01"]
    assert split_items(" 5.02, 5.02 ,") == ["5.02"]
    assert split_items("") == [] and split_items(None) == []
    assert event_type_for("5.02") == "officer_or_director_change"
    assert event_type_for("9.99") == "8k_item_unrecognized"
    assert set(ITEM_TITLES) == set(EVENT_TYPES)
    assert ITEM_TITLES["2.05"] == "Costs Associated with Exit or Disposal Activities"


@pytest.mark.parametrize(
    "code,title",
    [
        ("1.01", "Entry into a Material Definitive Agreement"),
        ("2.01", "Completion of Acquisition or Disposition of Assets"),
        ("2.02", "Results of Operations and Financial Condition"),
        ("2.05", "Costs Associated with Exit or Disposal Activities"),
    ],
)
def test_verified_titles(code: str, title: str) -> None:
    assert ITEM_TITLES[code] == title
    assert ITEM_TITLES["5.02"].startswith("Departure of Directors or Certain Officers;")
