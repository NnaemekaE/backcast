"""asofkit: point-in-time data for honest backtests.

Public API (stable for v0.1):

- EdgarClient, default_user_agent, cik10: polite SEC client (2 req/s, disk cache, retries).
- filings_frame, pages_needed, events_from_filings, entity_row, identity_facts,
  filing_index_url, entity_id_for_cik: submissions JSON parsing.
- facts_from_companyfacts, CONCEPTS, parse_method: companyfacts parsing.
- fetch_company: the two above in one call.
- AsOfStore, AsOfView, row_id, with_row_ids: the append-only bitemporal store.
- make_canaries, plant_canaries, find_canary_leaks, check_store_canaries: leakage canaries.
- SCHEMAS, COLUMNS, NATURAL_KEYS: table schemas.
- ITEM_TITLES, EVENT_TYPES: Form 8-K items.
"""

from asofkit.canary import (
    Canary,
    CanaryLeak,
    CanaryReport,
    check_store_canaries,
    find_canary_leaks,
    make_canaries,
    plant_canaries,
)
from asofkit.companyfacts import CONCEPTS, FactsStats, facts_from_companyfacts, parse_method
from asofkit.edgar import (
    DisallowedUrlError,
    EdgarClient,
    EdgarError,
    OfflineCacheMiss,
    SecAccessError,
    SecHttpError,
    cik10,
    companyfacts_url,
    default_user_agent,
    submissions_url,
)
from asofkit.form8k import EVENT_TYPES, ITEM_TITLES, event_type_for, split_items
from asofkit.pipeline import CompanyRecord, fetch_company
from asofkit.ratelimit import TokenBucket
from asofkit.schemas import COLUMNS, NATURAL_KEYS, SCHEMAS, SchemaError
from asofkit.store import (
    AsOfStore,
    AsOfView,
    ReadOnlyStoreError,
    StoreIntegrityError,
    row_id,
    with_row_ids,
)
from asofkit.submissions import (
    FILINGS_COLUMNS,
    entity_id_for_cik,
    entity_row,
    events_from_filings,
    filing_index_url,
    filings_frame,
    identity_facts,
    pages_needed,
)
from asofkit.timeutil import NaiveDatetimeError, parse_acceptance_datetime, to_utc

__version__ = "0.1.0"

__all__ = [
    "COLUMNS",
    "CONCEPTS",
    "EVENT_TYPES",
    "FILINGS_COLUMNS",
    "ITEM_TITLES",
    "NATURAL_KEYS",
    "SCHEMAS",
    "AsOfStore",
    "AsOfView",
    "Canary",
    "CanaryLeak",
    "CanaryReport",
    "CompanyRecord",
    "DisallowedUrlError",
    "EdgarClient",
    "EdgarError",
    "FactsStats",
    "NaiveDatetimeError",
    "OfflineCacheMiss",
    "ReadOnlyStoreError",
    "SchemaError",
    "SecAccessError",
    "SecHttpError",
    "StoreIntegrityError",
    "TokenBucket",
    "__version__",
    "check_store_canaries",
    "cik10",
    "companyfacts_url",
    "default_user_agent",
    "entity_id_for_cik",
    "entity_row",
    "event_type_for",
    "events_from_filings",
    "facts_from_companyfacts",
    "fetch_company",
    "filing_index_url",
    "filings_frame",
    "find_canary_leaks",
    "identity_facts",
    "make_canaries",
    "pages_needed",
    "parse_acceptance_datetime",
    "parse_method",
    "plant_canaries",
    "row_id",
    "split_items",
    "submissions_url",
    "to_utc",
    "with_row_ids",
]
