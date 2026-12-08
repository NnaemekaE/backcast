"""One call per company: fetch submissions (with paged history) and companyfacts, then parse."""

from __future__ import annotations

import datetime as dt
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from asofkit.companyfacts import CONCEPTS, FactsStats, facts_from_companyfacts
from asofkit.edgar import EdgarClient, companyfacts_url, submissions_url
from asofkit.submissions import (
    entity_row,
    events_from_filings,
    filings_frame,
    identity_facts,
    pages_needed,
)


@dataclass
class CompanyRecord:
    entity: dict[str, Any]
    submissions: dict[str, Any]
    filings: pd.DataFrame
    events: pd.DataFrame
    facts: pd.DataFrame
    identity_facts: pd.DataFrame
    facts_stats: FactsStats
    pages_fetched: list[str] = field(default_factory=list)
    retrieved_at: dict[str, pd.Timestamp] = field(default_factory=dict)


def fetch_company(
    client: EdgarClient,
    cik: int | str,
    *,
    history_since: dt.date = dt.date(2022, 1, 1),
    events_from: dt.date = dt.date(2023, 1, 1),
    events_to: dt.date = dt.date(2025, 12, 31),
    period_from: dt.date = dt.date(2022, 1, 1),
    period_to: dt.date = dt.date(2025, 12, 31),
    concepts: dict[str, tuple[str, ...]] = CONCEPTS,
) -> CompanyRecord:
    """Fetch and parse one company.

    history_since controls how far back the filing list must reach. It must be early enough
    to cover every filing that reported a period in [period_from, period_to], or facts fall
    back to the date-only `filed` field.
    """
    sub, sub_at = client.submissions(cik)
    names = pages_needed(sub, history_since)
    pages = []
    retrieved = {submissions_url(cik): sub_at}
    for name in names:
        page, page_at = client.submissions_page(name)
        pages.append(page)
        retrieved[name] = page_at
    filings = filings_frame(sub, pages)
    events = events_from_filings(filings, retrieved_at=sub_at, start=events_from, end=events_to)
    cf, cf_at = client.companyfacts(cik)
    retrieved[companyfacts_url(cik)] = cf_at
    facts, stats = facts_from_companyfacts(
        cf,
        filings,
        retrieved_at=cf_at,
        period_from=period_from,
        period_to=period_to,
        concepts=concepts,
    )
    ident = identity_facts(sub, retrieved_at=sub_at, source_url=submissions_url(cik))
    return CompanyRecord(
        entity=entity_row(sub),
        submissions=sub,
        filings=filings,
        events=events,
        facts=facts,
        identity_facts=ident,
        facts_stats=stats,
        pages_fetched=names,
        retrieved_at=retrieved,
    )
