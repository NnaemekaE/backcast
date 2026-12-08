"""Turn an EDGAR companyfacts JSON into dated facts for six concepts.

companyfacts lists each value once per filing that reported it: a quarter's revenue shows up
in its own 10-Q and again as a comparative a year later. asofkit keeps every (period,
accession) row, because a later filing can restate a value, and the store must show what was
known at each time. known_at comes from the filing that reported the row, joined on the
accession number to the submissions filing list: its acceptance time, moved to 6:00 a.m. ET
on the filing date when EDGAR held the filing until the next business day (see
timeutil.public_availability). It is never the period end. The date-only `filed` field is
used only when no acceptance time exists, and then as the end of that day in New York, an
upper bound that is never early.
"""

from __future__ import annotations

import datetime as dt
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from asofkit.edgar import cik10
from asofkit.schemas import COLUMNS
from asofkit.submissions import entity_id_for_cik, filing_index_url
from asofkit.timeutil import end_of_day_eastern

# Concept fallbacks, in priority order. For each (filing, period) the first concept present
# wins, and the chosen concept is recorded in the `method` column.
CONCEPTS: dict[str, tuple[str, ...]] = {
    "revenue": (
        "Revenues",
        "RevenueFromContractWithCustomerExcludingAssessedTax",
        "RevenueFromContractWithCustomerIncludingAssessedTax",
        "SalesRevenueNet",
        "SalesRevenueGoodsNet",
        "RevenuesNetOfInterestExpense",
    ),
    "operating_income": ("OperatingIncomeLoss",),
    "sga": ("SellingGeneralAndAdministrativeExpense",),
    "rnd": (
        "ResearchAndDevelopmentExpense",
        "ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost",
    ),
    "cash": (
        "CashAndCashEquivalentsAtCarryingValue",
        "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    ),
    "capex": (
        "PaymentsToAcquirePropertyPlantAndEquipment",
        "PaymentsToAcquireProductiveAssets",
    ),
}

PERIODIC_FORMS = frozenset(
    {"10-K", "10-Q", "10-K/A", "10-Q/A", "10-KT", "10-QT", "10-KT/A", "10-QT/A"}
)
UNIT = "USD"
TAXONOMY = "us-gaap"


@dataclass
class FactsStats:
    rows: int = 0
    known_at_from_filing: int = 0
    known_at_filed_fallback: int = 0
    skipped_form: int = 0
    skipped_period: int = 0
    conflicting_duplicates: int = 0
    concepts_used: dict[str, set[str]] = field(default_factory=dict)


def _d(s: Any) -> dt.date | None:
    return dt.date.fromisoformat(s) if s else None


def facts_from_companyfacts(
    cf: Mapping[str, Any],
    filings: pd.DataFrame,
    *,
    retrieved_at: pd.Timestamp,
    period_from: dt.date,
    period_to: dt.date,
    concepts: Mapping[str, tuple[str, ...]] = CONCEPTS,
) -> tuple[pd.DataFrame, FactsStats]:
    """Facts for `concepts` whose period_end falls in [period_from, period_to].

    `filings` is the output of submissions.filings_frame for the same company. It supplies
    the known_at (public availability time) for each accession.
    """
    cik = cik10(cf["cik"])
    entity_id = entity_id_for_cik(cik)
    accepted = dict(zip(filings["accession"], filings["known_at"], strict=True))
    gaap = (cf.get("facts") or {}).get(TAXONOMY) or {}
    stats = FactsStats()
    rows: list[dict[str, Any]] = []

    for attribute, names in concepts.items():
        chosen: dict[tuple[str, str | None, str], dict[str, Any]] = {}
        for concept in names:
            entries = ((gaap.get(concept) or {}).get("units") or {}).get(UNIT) or []
            for e in entries:
                form = e.get("form", "")
                if form not in PERIODIC_FORMS:
                    stats.skipped_form += 1
                    continue
                end = _d(e.get("end"))
                if end is None or not (period_from <= end <= period_to):
                    stats.skipped_period += 1
                    continue
                key = (e["accn"], e.get("start"), e["end"])
                prior = chosen.get(key)
                if prior is None:
                    chosen[key] = {"concept": concept, **e}
                elif prior["concept"] == concept and prior["val"] != e["val"]:
                    stats.conflicting_duplicates += 1
        for (accn, start, end), e in chosen.items():
            known = accepted.get(accn)
            if known is not None and not pd.isna(known):
                known_at = known
                provenance = "known_at=public_availability"
                stats.known_at_from_filing += 1
            else:
                known_at = end_of_day_eastern(e["filed"])
                provenance = "known_at=filed_date_end_of_day_fallback"
                stats.known_at_filed_fallback += 1
            stats.concepts_used.setdefault(attribute, set()).add(e["concept"])
            rows.append(
                {
                    "entity_id": entity_id,
                    "attribute": attribute,
                    "period_start": _d(start),
                    "period_end": _d(end),
                    "value": float(e["val"]),
                    "unit": UNIT,
                    "known_at": known_at,
                    "accession": accn,
                    "source_url": filing_index_url(cik, accn),
                    "retrieved_at": retrieved_at,
                    "method": (
                        f"companyfacts {TAXONOMY}:{e['concept']} form={e.get('form', '')} "
                        f"fy={e.get('fy', '')} fp={e.get('fp', '')} {provenance}"
                    ),
                    "as_of_safe": True,
                    "is_synthetic": False,
                }
            )
    stats.rows = len(rows)
    df = pd.DataFrame(rows, columns=COLUMNS["facts"])
    if not df.empty:
        df["known_at"] = pd.to_datetime(df["known_at"], utc=True)
    return df, stats


def parse_method(method: str) -> dict[str, str]:
    """Split a companyfacts `method` string into its parts.

    'companyfacts us-gaap:Revenues form=10-Q fy=2025 fp=Q2 known_at=public_availability' ->
    {'source': 'companyfacts', 'concept': 'us-gaap:Revenues', 'form': '10-Q', ...}
    """
    parts = method.split()
    out: dict[str, str] = {}
    if parts:
        out["source"] = parts[0]
    if len(parts) > 1 and "=" not in parts[1]:
        out["concept"] = parts[1]
    for p in parts:
        if "=" in p:
            k, v = p.split("=", 1)
            out[k] = v
    return out
