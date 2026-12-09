# Verification log

Facts this build depends on, checked on 2026-12-08: SEC sources in sections 1 to 6, the CRM
export format in sections 7 and 8. Each entry gives the source, what was found, and what the
code does about it. Quotes are short and verbatim.

## Numbers from the committed data

Computed offline from `data/public/filings.parquet` and `data/public/edgar_events.parquet` by
`uv run python -m backcast.data.verify_sec --write`. A test fails if this block drifts from the
data.

<!-- verify:start -->
| Check | Result |
|---|---|
| Filing-index rows (8-K, 10-K, 10-Q and amendments, filed 2022-01-01 or later) | 2480 |
| Rows with a non-empty `acceptanceDateTime` | 2480 of 2480 |
| 8-K filings dated 2023-01-01 to 2025-12-31 | 1096 |
| ... of which `items` is empty | 0 (0.0%) |
| Reading the Z as UTC: filing date agrees with the 5:30 p.m. ET cutoff | 2434 of 2438 (99.8%) |
| Reading the clock as Eastern time instead | 1263 of 2438 (51.8%) |
| Filings accepted after the cutoff (known_at moved to 6:00 a.m. ET on the filing date) | 122 of 2480 (4.9%); 10-K 12, 10-Q 57, 10-Q/A 1, 8-K 51, 8-K/A 1 |
| ... hours between acceptance and public availability: median, max | 11.9, 83.1 |
| 8-K item rows: days from event date to known_at (calendar): median, 90th pct, max | 0, 4, 125 |
| ... rows known later than 4 business days after the event date | 26 of 2251 (1.2%) |
| ... rows known on a later day than the event date | 715 of 2251 (31.8%) |
<!-- verify:end -->

Business-day counts use weekdays only and ignore federal holidays.

## 1. `items` and `acceptanceDateTime` exist in the submissions JSON

- **Source.** Live responses from `https://data.sec.gov/submissions/CIK##########.json` and
  the paged files it lists. Trimmed copies are committed in
  `packages/asofkit/tests/fixtures/`. The API page
  https://www.sec.gov/search-filings/edgar-application-programming-interfaces ("Last
  Reviewed or Updated: April 8, 2025") documents the endpoint and the paged `files` array.
  It does not document individual fields such as `items` or `acceptanceDateTime`.
- **Found.** Both fields exist, as parallel arrays in `filings.recent` and at the top level of
  each paged file. The full column list is: accessionNumber, filingDate, reportDate,
  acceptanceDateTime, act, form, fileNumber, filmNumber, items, core_type, size, isXBRL,
  isInlineXBRL, isXBRLNumeric, primaryDocument, primaryDocDescription. `items` is a
  comma-separated string such as `2.02,9.01`. It was never empty on an 8-K in this universe
  (table above), so the fallback of parsing the 8-K header was not needed.
- **Paging.** The API page says `recent` holds at least one year of filings or the 1,000 most
  recent, whichever is more, and that `files` lists additional JSON files with the date range
  each covers. Four of the 30 companies needed one paged file to reach back to 2022-01-01
  (listed in `data/public/MANIFEST.json`).
- **Code.** `asofkit.submissions.pages_needed` fetches paged files only when `recent` stops
  short of the requested start date. An 8-K with an empty `items` field still yields one
  event row, with `item_code` null and `event_type` `8k_items_not_listed`.

## 2. What `acceptanceDateTime` means

**2a. The trailing Z is real UTC.** Values look like `2026-10-29T22:50:31.000Z`. If the clock
were Eastern time mislabeled as UTC, filings stamped 20:00 to 22:00 would fall after the
5:30 p.m. ET cutoff and carry the next day's filing date. They carry the same day's date. Read
as UTC, the stamp agrees with the cutoff rule on 99.8% of 8-K, 10-K and 10-Q filings; read as
Eastern, on about half (table above). The four disagreements are acceptances between 17:30:15
and 17:32:22 ET, consistent with a transmission that began before the cutoff.

**2b. Acceptance is not always public availability.** The SEC page
https://www.sec.gov/submit-filings/filer-support-resources/how-do-i-guides/determine-status-my-filing
(reached from https://www.sec.gov/page/edgar-how-do-i-determine-status-my-filing; "Last
Reviewed or Updated: Oct. 31, 2024") says most live submissions that begin transmission after
5:30 p.m. ET "will receive a filing date of 6:00 a.m. ET the next business day and will not be
disseminated by EDGAR until the next business day." Forms 3, 4, 5, 144 and a few
registration forms keep a same-day 10:00 p.m. cutoff. The same page gives EDGAR's hours as
6:00 a.m. to 10:00 p.m. ET on weekdays other than federal holidays. Example in the data: a PepsiCo 8-K (accession 0000077476-23-000009) was accepted
at 18:10:52 ET on 2023-02-08; its filing date and report date are both 2023-02-09.

- **Decision.** `known_at = max(acceptance time, 6:00 a.m. ET on the SEC filing date)`
  (`asofkit.timeutil.public_availability`). For a filing accepted during the business day this
  is the acceptance time itself, so the first draft of this rule (known_at = acceptance time)
  holds for about 95% of filings. For the
  rest it moves `known_at` later, never earlier. The raw stamp is kept in
  `data/public/filings.parquet` (`acceptance_datetime_raw`, `accepted_at`).
- **ASSUMPTION.** The SEC page gives a 6:00 a.m. ET filing time on the next business day and
  says dissemination waits until that day. It does not name the minute of dissemination.
  6:00 a.m. ET is used because that is the stated filing time and EDGAR's opening hour.
- **Change from the first draft.** The first draft of this rule set `known_at` to the
  acceptance time. This build uses
  the later of acceptance and public availability, because the stated purpose of `known_at`
  is when the public could know the row.

**2c. The date-only `filed` field.** companyfacts carries `filed` (a date) per value. It is not
used for `known_at`; `known_at` comes from the reporting filing's submissions row, joined on
accession. If an accession were missing from the submissions list, the code would fall back
to the end of the filed date in New York and say so in `method`. No committed fact needed the
fallback (`make check-data` enforces this).

## 3. Official Form 8-K item titles

- **Source.** https://www.sec.gov/files/form8-k.pdf, form revision "SEC 873 (02-25)", OMB
  approval expiring November 30, 2027. Retrieved 2026-12-08. PDF sha256:
  `730ab1de5550870134639fff1ccad3385186c3a08eafd8bd387db44b8bac5d70`.

| Item | Official title |
|---|---|
| 1.01 | Entry into a Material Definitive Agreement |
| 2.01 | Completion of Acquisition or Disposition of Assets |
| 2.02 | Results of Operations and Financial Condition |
| 2.05 | Costs Associated with Exit or Disposal Activities |
| 5.02 | Departure of Directors or Certain Officers; Election of Directors; Appointment of Certain Officers; Compensatory Arrangements of Certain Officers |

- Item 2.06 is "Material Impairments", a separate item from 2.05.
- All 33 item titles are in `asofkit/form8k.py`. One title (1.04) contains a dash character
  this repository does not allow in text files; it is written with a hyphen.
- General Instruction B.1: "Unless otherwise specified, a report is to be filed or furnished
  within four business days after occurrence of the event." The cover page labels the report
  date "Date of Report (Date of earliest event reported)", which is what the submissions
  `reportDate` holds and what asofkit stores as `event_time`.

## 4. 10-K and 10-Q deadlines by filer status

- **10-K source.** https://www.sec.gov/files/form10-k.pdf, form revision "SEC 1673 (02-25)",
  OMB approval expiring September 30, 2029. General Instruction A.(2) (sha256 of the PDF
  `65e8ce4f1364c7352124ed948c06826eed1e60520cd537310b2f858421d45307`).
- **10-Q source.** https://www.sec.gov/files/form10-q.pdf, form revision "SEC 1296 (02-25)",
  OMB approval expiring September 30, 2028. General Instruction A.1 (sha256 of the PDF
  `4bd820819fa80a13cc3ff18e98b83db79917083c99edb63e0a49bb086aaf2dd7`).

| Filer status | 10-K due after fiscal year end | 10-Q due after fiscal quarter end |
|---|---|---|
| Large accelerated filer | 60 days | 40 days |
| Accelerated filer | 75 days | 40 days |
| All other registrants | 90 days | 45 days |

- No 10-Q is filed for the fourth fiscal quarter ("no report need be filed for the fourth
  quarter of any fiscal year"). Fourth-quarter values appear only inside the annual figure.
- All 30 companies in the universe report `category` "Large accelerated filer" in their
  submissions JSON (see `data/public/universe.csv`).
- Downstream freshness checks can use these as expected cadences.

## 5. SEC fair access and the User-Agent

- **Source.** https://www.sec.gov/search-filings/edgar-search-assistance/accessing-edgar-data
  ("Last Reviewed or Updated: Nov. 20, 2026"): "Current max request rate: 10 requests/second."
  The sample User-Agent on that page names a company and a contact address.
- **Observed on 2026-12-08.** `data.sec.gov` answered HTTP 200 to the generic User-Agent
  `backcast/0.1 (open-source research prototype)`. `www.sec.gov` (filing index pages and
  `/files/company_tickers.json`) answered HTTP 403 with a page titled "Your Request
  Originates from an Undeclared Automated Tool".
- **Code.** The data pipeline uses only `data.sec.gov`. The universe is defined by CIK, and the
  ticker is checked against the `tickers` field of the submissions JSON instead of the
  `www.sec.gov` ticker file. The client raises `SecAccessError` with a hint when it sees the
  403 page; anyone who needs `www.sec.gov` documents sets `SEC_USER_AGENT` with their own
  contact. The repository default carries no contact address. The three form PDFs above were read once,
  by hand, for this log; they are not fetched by the pipeline.
- The client allows 2 requests per second per process, below the SEC ceiling, because other
  tools may share the same network address.

## 6. companyfacts behavior the code relies on

- The same value appears once per filing that reported it. A quarter's revenue shows up in its
  own 10-Q and again as the prior-year comparative a year later, each with its own accession.
  The store keeps both rows with their own `known_at`, so a restatement is visible as of the
  date it was filed. `AsOfView.latest_facts()` returns the most recently known value.
- Fourth-quarter flows are not reported as three-month values; only the fiscal-year value is.
  Deriving Q4 (year minus nine-month year-to-date) is left to consumers and is not done here.
- Cash-flow values such as capital expenditure are reported year to date in 10-Qs (3, 6, 9
  months). Rows keep their reported `period_start` and `period_end`; nothing is differenced.
- Some concepts are absent for some companies (for example, insurers do not report operating
  income or R&D under these concepts). Missing stays missing; nothing is imputed. Counts per
  attribute are in `RESULTS.md`.

## 7. Field history retention (the "cannot be reconstructed" list)

- **Source.** The Field Audit Trail implementation guide on developer.salesforce.com, for
  example https://developer.salesforce.com/docs/platform/field-history-retention/guide/field-audit-trail.html
  and https://developer.salesforce.com/docs/atlas.en-us.field_history_retention.meta/field_history_retention/field_audit_trail.htm.
- **How it was checked.** Those pages answered HTTP 403 to automated fetches on 2026-12-08, so
  the values below come from a web search of the same pages on that date. They are not
  quoted. **Recheck by hand before relying on them.**
- **Found.** Standard field history tracking covers up to 20 fields per object and keeps 18 to
  24 months of history. The paid Field Audit Trail add-on covers more fields (the current
  guide says up to 200 per object; older versions said 60) and keeps archived history until
  deleted, readable through the API only. The original design assumed 20 fields and 18 to 24
  months, which matches the standard feature. The adapter marks the window as an unverified
  ASSUMPTION in its code and its printed report.
- **Code.** The adapter counts deals created more than 18 and 24 months before the export and
  prints them under "history that may be cut off by retention". It cannot tell whether an org
  bought the add-on.

## 8. OpportunityHistory fields

- **Source.** The OpportunityHistory page of the Object Reference on developer.salesforce.com,
  https://developer.salesforce.com/docs/atlas.en-us.object_reference.meta/object_reference/sforce_api_objects_opportunityhistory.htm.
  Same 403 on 2026-12-08; values from a web search of that page on the same date. **Recheck by
  hand.**
- **Found.** The object holds the stage history of an opportunity: StageName, Amount,
  CloseDate, Probability, ForecastCategory, ExpectedRevenue (computed from Amount and
  Probability), CreatedDate, and OpportunityId. PrevAmount and PrevCloseDate were added in API
  version 50.0, and rows saved before that release return null for them. A history row is
  written when Amount, Probability, StageName, or CloseDate changes.
- **Differences from the original design.** The original design listed PrevAmount and
  PrevCloseDate as part of the stage log without the version caveat. It also treated
  ForecastCategory as tracked; it
  is stored on each row, but a change to it alone does not appear to write a row.
- **Code.** The SYNTHETIC ledger writes every column for every row. The adapter fills a blank
  PrevCloseDate or PrevAmount from the same deal's previous history row (saved earlier, so no
  later value is used) and says how many rows it filled. It reads ForecastCategory as of the
  latest history row, and its report notes that a category change shows up only with the
  next tracked change. ExpectedRevenue is listed as a computed field.
