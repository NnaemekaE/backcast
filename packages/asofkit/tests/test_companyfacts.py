from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest

from asofkit.companyfacts import CONCEPTS, facts_from_companyfacts, parse_method
from asofkit.schemas import COLUMNS
from asofkit.submissions import filings_frame

RETRIEVED = pd.Timestamp("2026-12-08T22:00:00Z")
WINDOW = {"period_from": dt.date(2022, 1, 1), "period_to": dt.date(2025, 12, 31)}


@pytest.fixture
def parsed(pg_sub: dict, pg_page: dict, pg_facts: dict):
    filings = filings_frame(pg_sub, [pg_page])
    df, stats = facts_from_companyfacts(pg_facts, filings, retrieved_at=RETRIEVED, **WINDOW)
    return filings, df, stats


def test_columns_and_window(parsed) -> None:
    _, df, stats = parsed
    assert list(df.columns) == COLUMNS["facts"]
    assert df["period_end"].between(dt.date(2022, 1, 1), dt.date(2025, 12, 31)).all()
    assert stats.skipped_period > 0
    assert stats.skipped_form > 0  # 8-K entries are dropped
    assert set(df["attribute"]) <= set(CONCEPTS)
    assert df["as_of_safe"].all() and not df["is_synthetic"].any()
    assert (df["unit"] == "USD").all()


def test_known_at_comes_from_the_reporting_filing(parsed) -> None:
    filings, df, _ = parsed
    known = dict(zip(filings["accession"], filings["known_at"], strict=True))
    row = df[
        (df["attribute"] == "revenue")
        & (df["period_start"] == dt.date(2022, 1, 1))
        & (df["period_end"] == dt.date(2022, 3, 31))
        & (df["accession"] == "0000080424-22-000035")
    ]
    assert len(row) == 1
    assert row["known_at"].iloc[0] == known["0000080424-22-000035"]
    assert row["value"].iloc[0] == 19381000000.0
    assert "us-gaap:Revenues" in row["method"].iloc[0]
    assert "known_at=public_availability" in row["method"].iloc[0]


def test_after_hours_filing_uses_public_availability(parsed) -> None:
    _, df, _ = parsed
    rows = df[df["accession"] == "0000080424-26-000011"]
    assert not rows.empty
    assert (rows["known_at"] == pd.Timestamp("2026-01-23T11:00:00Z")).all()


def test_same_period_reported_twice_is_kept_twice(parsed) -> None:
    _, df, stats = parsed
    q = df[
        (df["attribute"] == "revenue")
        & (df["period_start"] == dt.date(2022, 1, 1))
        & (df["period_end"] == dt.date(2022, 3, 31))
    ].sort_values("known_at")
    assert q["accession"].tolist() == ["0000080424-22-000035", "0000080424-23-000046"]
    # The 2023 filing is not in the trimmed submissions: known_at falls back to the end of
    # its filed date in New York, which is never earlier than the true acceptance.
    late = q.iloc[1]
    assert late["known_at"] == pd.Timestamp("2023-04-22T03:59:59.999999Z")
    assert "filed_date_end_of_day_fallback" in late["method"]
    assert stats.known_at_filed_fallback > 0


def test_known_at_after_period_end(parsed) -> None:
    _, df, _ = parsed
    eastern = df["known_at"].dt.tz_convert("America/New_York").dt.date
    assert (eastern > df["period_end"]).all()


def test_cash_falls_back_to_second_concept(parsed) -> None:
    _, df, stats = parsed
    cash = df[df["attribute"] == "cash"]
    assert not cash.empty
    assert cash["period_start"].isna().all()  # instants
    assert stats.concepts_used["cash"] == {
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents"
    }


def test_concept_priority_per_filing_and_period() -> None:
    # Constructed case: two concepts report the same filing and period.
    cf = {
        "cik": 1,
        "facts": {
            "us-gaap": {
                "RevenueFromContractWithCustomerExcludingAssessedTax": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-03-31",
                                "val": 90,
                                "accn": "A",
                                "form": "10-Q",
                                "filed": "2024-05-01",
                            },
                            {
                                "start": "2024-04-01",
                                "end": "2024-06-30",
                                "val": 95,
                                "accn": "B",
                                "form": "10-Q",
                                "filed": "2024-08-01",
                            },
                        ]
                    }
                },
                "Revenues": {
                    "units": {
                        "USD": [
                            {
                                "start": "2024-01-01",
                                "end": "2024-03-31",
                                "val": 100,
                                "accn": "A",
                                "form": "10-Q",
                                "filed": "2024-05-01",
                            },
                        ]
                    }
                },
            }
        },
    }
    filings = pd.DataFrame(
        {"accession": ["A", "B"], "known_at": pd.to_datetime(["2024-05-01T20:00Z"] * 2)}
    )
    df, _ = facts_from_companyfacts(
        cf, filings, retrieved_at=RETRIEVED, concepts={"revenue": CONCEPTS["revenue"]}, **WINDOW
    )
    by_acc = df.set_index("accession")
    assert by_acc.loc["A", "value"] == 100.0  # Revenues outranks the contract-revenue concept
    assert by_acc.loc["B", "value"] == 95.0  # fallback when Revenues is absent


def test_parse_method() -> None:
    m = parse_method(
        "companyfacts us-gaap:Revenues form=10-Q fy=2025 fp=Q2 known_at=public_availability"
    )
    assert m == {
        "source": "companyfacts",
        "concept": "us-gaap:Revenues",
        "form": "10-Q",
        "fy": "2025",
        "fp": "Q2",
        "known_at": "public_availability",
    }
