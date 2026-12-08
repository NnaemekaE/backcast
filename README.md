# backcast

**Work in progress.** Nothing here is a finished result or a claim about any product.

## The decision this will support

Can a next-best-action workflow for enterprise deals be held to a bar built from closed deals,
and what must be logged for that to work? The project explores problems in GTM decision
systems.

## The 2-minute artifact

Not built yet. The scorecard page (deals SYNTHETIC, public events real) comes in a later
version. Until then every result below reads "pending run".

## What exists today

The shared as-of foundation:

- `packages/asofkit`: a polite SEC EDGAR client (2 requests per second, disk cache,
  retries), parsers for the submissions and companyfacts JSON, an append-only bitemporal
  store (DuckDB over Parquet) with `asof()` and `diff()`, and future-dated canaries. See
  `packages/asofkit/README.md`.
- `data/public`: 30 US public companies, their 8-K items filed 2023 to 2025, and six XBRL
  concepts for periods ending 2022 to 2025, each row with the time it became public
  (`known_at`) and a sec.gov link. Real public data, derived values only.
- `docs/VERIFICATION.md`: what was checked against SEC sources, and what changed as a result.

Labels used in this repository: MEASURED (produced by `make results`), SYNTHETIC (generated
data), ASSUMPTION (a documented default), ILLUSTRATIVE (example output), DRAFT v0.1 (not yet
validated by practitioners), NOT A CLAIM (nothing here describes any vendor's product, data,
terms, or methods).

## Results

<!-- results:start -->
<!-- results:end -->

## Reproduce

```sh
uv sync --locked        # Python 3.12
make ci                 # lint, format check, tests, offline data checks
make data               # refetch from SEC EDGAR (network; set SEC_USER_AGENT if you can)
make results            # rewrite RESULTS.md and the block above
```

## Data and license

Code: MIT (`LICENSE`). Data: U.S. Securities and Exchange Commission, EDGAR; see
`DATA_LICENSES.md`.
