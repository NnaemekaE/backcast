# Data sources, terms, and attribution

## Code

All code in this repository, including `packages/asofkit`, is under the MIT License
(`LICENSE`).

## U.S. Securities and Exchange Commission, EDGAR

- **Used for.** Company identity (name, SIC code, fiscal year end), the filing index, Form 8-K
  item codes and dates, and six XBRL financial concepts for 30 US public companies.
- **Endpoints.** `https://data.sec.gov/submissions/CIK##########.json` (and the paged files it
  lists) and `https://data.sec.gov/api/xbrl/companyfacts/CIK##########.json`.
- **Terms.** The SEC privacy and security policy (https://www.sec.gov/about/privacy-information,
  "Last Reviewed or Updated: Dec. 7, 2026") says information presented on sec.gov "is
  considered public information and may be copied or further distributed by users of the web
  site" and asks users to consider citing the SEC as the source. It also asks that the SEC
  seal, logos and artwork not be used, and notes that "SEC" and EDGAR are registered
  trademarks of the SEC. This project uses no SEC seal, logo, or artwork.
- **Fair access.** The SEC asks automated tools to declare a User-Agent and states a maximum
  of 10 requests per second (https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data).
  This project sends a declared User-Agent (`SEC_USER_AGENT`, or a generic default with no
  personal contact), stays at or below 2 requests per second, caches every raw response on
  disk, and never crawls.
- **What is committed.** Derived values only: dates, acceptance times, accession numbers,
  form types, item codes, XBRL numeric values, and links to the sec.gov filing index. No
  filing text is committed. Raw API responses stay in the gitignored `cache/sec/` directory.
  The test fixtures in `packages/asofkit/tests/fixtures/` are small trimmed copies of API
  responses (structured metadata and numbers, no filing text).
- **Attribution.** Source: U.S. Securities and Exchange Commission, EDGAR,
  https://www.sec.gov/edgar. Retrieved December 2026.

## SYNTHETIC deal ledger (generated here)

- **Used for.** Every deal, rep, action, signal, and outcome. See `DATA_CARD.md`.
- **Terms.** Generator code MIT. Generated tables (`data/SYNTHETIC/`) and exports
  (`exports/`) are dedicated to the public domain under CC0 1.0
  (https://creativecommons.org/publicdomain/zero/1.0/). File names carry `SYNTHETIC` and every
  table has an `is_synthetic` column.

## LLM outputs

- **None committed.** Policy (c) and the contamination probe are pending run. `make llm`
  writes model responses to `cache/llm/*.jsonl` (prompt hash, provider, model id, settings,
  run date, response). Responses are subject to the terms of whichever provider the person
  running it chooses.

## A user's own CRM export

- Stays on the user's machine under `data/user/` (gitignored). The adapter reads it locally,
  prints a report, and writes nothing to the repository.

## Not used

GDELT, GLEIF, and Wikidata are allowed by the project's data rules but not used in this
version. No other dataset is used.

## Third-party software (not redistributed)

Every dependency is installed from PyPI by `uv sync` and pinned in `uv.lock`. None is copied
into this repository. `tests/test_licenses.py` fails if an installed package declares an AGPL,
GPL, SSPL, BUSL, ODbL, or non-commercial license.

- **Runtime.** anthropic (Apache-2.0), httpx and httpcore (BSD-3-Clause), DuckDB (MIT),
  pandas (BSD-3-Clause), NumPy (BSD-3-Clause and compatible permissive licenses), PyArrow
  (Apache-2.0), pydantic and pydantic-core (MIT), Jinja2 and MarkupSafe (BSD-3-Clause),
  tzdata (Apache-2.0), python-dateutil (BSD-3-Clause), and their small permissive
  dependencies (MIT, BSD, Apache-2.0, PSF-2.0). certifi (MPL-2.0) arrives through httpx and is
  used unmodified.
- **Development only.** pytest (MIT), ruff (MIT), jsonschema (MIT), and Hypothesis (MPL-2.0,
  used unmodified for property tests and never shipped). The build backend is hatchling
  (MIT).
