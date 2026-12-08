# Test fixtures

Small JSON files trimmed from real SEC EDGAR responses retrieved on 2026-12-08 from
data.sec.gov. Trimming only removes rows, keys, and concepts; no value was edited.
`scripts/trim_fixtures.py` in the backcast repository regenerates them from the local disk
cache.

| File | Source URL | What was kept |
|---|---|---|
| `submissions_CIK0000080424_trimmed.json` | https://data.sec.gov/submissions/CIK0000080424.json | Identity keys; 9 rows of `filings.recent` (8-K, 10-Q, 10-K, Form 4, including a 10-Q accepted after 5:30 p.m. ET); the full `filings.files` list |
| `submissions_page_CIK0000080424-001_trimmed.json` | https://data.sec.gov/submissions/CIK0000080424-submissions-001.json | 8-K, 10-Q and 10-K rows filed 2022-01-01 to 2022-08-29, plus the oldest row |
| `submissions_CIK0000077476_trimmed.json` | https://data.sec.gov/submissions/CIK0000077476.json | Identity keys; one 8-K accepted the evening before its filing date |
| `companyfacts_CIK0000080424_trimmed.json` | https://data.sec.gov/api/xbrl/companyfacts/CIK0000080424.json | Six us-gaap concepts; entries from the kept filings, two from other filings, two with old periods or 8-K forms |

Source: U.S. Securities and Exchange Commission, EDGAR. Public information; see
DATA_LICENSES.md in the repository root.
