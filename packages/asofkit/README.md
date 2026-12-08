# asofkit

Point-in-time data for honest backtests. A row is visible at time t only if the public could
have read it by t.

## The decision it supports

Can a policy, a model, or a grader use this fact at this date without seeing the future?
`asof(entity, t)` answers that for every row, and a property test holds it to the answer.

## Install

asofkit is a plain Python package (Python 3.12, MIT). Other repositories vendor a tagged
copy and depend on it as a path dependency:

```toml
[project]
dependencies = ["asofkit"]

[tool.uv.sources]
asofkit = { path = "vendor/asofkit" }
```

## Tables (exact columns)

| Table | Columns |
|---|---|
| events | entity_id, event_type, item_code, event_time, known_at, accession, source_url, retrieved_at, is_synthetic |
| facts | entity_id, attribute, period_start, period_end, value, unit, known_at, accession, source_url, retrieved_at, method, as_of_safe, is_synthetic |
| entities | entity_id, cik, lei, qid, name, former_names, sic, country |

Types: `known_at` and `retrieved_at` are UTC timestamps (microseconds). `event_time`,
`period_start`, and `period_end` are dates. `value` is a float. `former_names` is a JSON list
of `{name, from, to}`. `entity_id` is `cik:` plus the 10-digit CIK for SEC filers.

## Rules

- **known_at is public availability.** For SEC rows it is the filing's acceptance time, or
  6:00 a.m. ET on the filing date when EDGAR held an after-hours submission until the next
  business day. It is never the event date and never the period end. See
  `docs/VERIFICATION.md` in the source repository.
- **Append-only.** A Parquet part is written once and never rewritten. Re-appending a row
  with the same natural key is a no-op. A restated figure arrives with a new accession and
  is a new row.
- **Identity is not as-of safe.** Undated identity values (SIC code, fiscal year end) are
  facts with `known_at` null and `as_of_safe = false`. `asof` returns them only with
  `include_unsafe=True`. The `entities` table is current identity at retrieval time and must
  not be fed to a policy as if it were known in the past.
- **Every row carries a source URL** (the sec.gov filing index page for SEC rows).
- **Events come from original 8-K filings.** 8-K/A amendments stay in the filing index but
  are not turned into events, so an amended event is not counted twice.

## Notes for downstream repositories

- Add `cache/` to `.gitignore`. The client caches raw responses under `./cache/sec` unless
  `cache_dir` or `ASOFKIT_CACHE_DIR` says otherwise, and raw SEC responses are never
  committed.
- Set `ASOFKIT_OFFLINE=1` in CI so any uncached request fails instead of reaching the SEC.
- `data.sec.gov` accepts the generic User-Agent. `www.sec.gov` (filing documents, the ticker
  file) answers 403 to it; set `SEC_USER_AGENT` to a name and contact of your own to fetch
  from there. The client raises `SecAccessError` in that case.
- Pass `app_name` to `EdgarClient` so the default User-Agent names your tool.

## API

```python
from asofkit import AsOfStore, EdgarClient, fetch_company

# Read the committed public data (read-only view over Parquet files).
store = AsOfStore.from_parquet(
    events="data/public/edgar_events.parquet",
    facts=["data/public/xbrl_facts.parquet", "data/public/identity_facts.parquet"],
    entities="data/public/entities.parquet",
)
view = store.asof("cik:0000050863", "2024-06-03T13:00:00Z")  # tz-aware only
view.events  # 8-K item rows with known_at <= t
view.facts  # XBRL rows with known_at <= t
view.latest_facts()  # newest known value per (attribute, period, unit)
store.diff("cik:0000050863", t1, t2)  # rows that became known in (t1, t2]

# A writable store: a directory of immutable parts plus a hash manifest.
live = AsOfStore("build/store")
live.append("events", events_df)  # returns the number of new rows
live.verify()  # raises if a part was edited
```

| Function | What it does |
|---|---|
| `EdgarClient(app_name=..., cache_dir=..., offline=..., refresh=...)` | 2 req/s token bucket, disk cache, retry with backoff on 429 and 5xx, SEC hosts only, no crawling. User-Agent from `SEC_USER_AGENT` or `<app_name>/0.1 (open-source research prototype)`. |
| `fetch_company(client, cik, ...)` | Submissions (with paged history), 8-K events, six XBRL concepts, identity rows. |
| `filings_frame`, `pages_needed`, `events_from_filings`, `entity_row`, `identity_facts` | Submissions JSON parsing. |
| `facts_from_companyfacts`, `CONCEPTS`, `parse_method` | companyfacts parsing with concept fallbacks; the chosen concept is recorded in `method`. |
| `AsOfStore.asof`, `.diff`, `.append`, `.read`, `.export`, `.entity`, `.verify` | The bitemporal store. |
| `row_id`, `with_row_ids` | Stable ids for citing a row as evidence. |
| `make_canaries`, `plant_canaries`, `find_canary_leaks`, `check_store_canaries` | Future-dated canaries and a checker that reports any canary a consumer could see. |
| `ITEM_TITLES`, `EVENT_TYPES` | Official Form 8-K item titles and the event_type slug for each item. |

The six concepts and their fallbacks:

| attribute | us-gaap concepts, in priority order |
|---|---|
| revenue | Revenues, RevenueFromContractWithCustomerExcludingAssessedTax, RevenueFromContractWithCustomerIncludingAssessedTax, SalesRevenueNet, SalesRevenueGoodsNet, RevenuesNetOfInterestExpense |
| operating_income | OperatingIncomeLoss |
| sga | SellingGeneralAndAdministrativeExpense |
| rnd | ResearchAndDevelopmentExpense, ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost |
| cash | CashAndCashEquivalentsAtCarryingValue, CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents |
| capex | PaymentsToAcquirePropertyPlantAndEquipment, PaymentsToAcquireProductiveAssets |

Rows keep their reported periods: 10-Q income-statement values come as three-month and
year-to-date rows, cash-flow values as year-to-date rows, and the fourth quarter only inside
the fiscal-year row. Nothing is differenced or imputed.

## Tests

`pytest` runs unit tests on small fixtures trimmed from real SEC responses and a Hypothesis
property test: `asof` never returns a row with `known_at > t` and never drops one with
`known_at <= t`. Tests never use the network.

## License and data

Code: MIT. SEC data: public information; cite the U.S. Securities and Exchange Commission,
EDGAR, as the source.
