# All targets run through uv with the locked environment (Python 3.12).
UV_RUN := uv run --frozen

.PHONY: sync lint format format-check test drift results-check check-data verify data results synthetic export site llm byo fixtures ci

sync:
	uv sync --locked

lint:
	$(UV_RUN) ruff check .

format:
	$(UV_RUN) ruff format .

format-check:
	$(UV_RUN) ruff format --check .

# Tests never touch the network: ASOFKIT_OFFLINE makes any uncached SEC request fail.
test:
	ASOFKIT_OFFLINE=1 $(UV_RUN) pytest

# README results block byte-identical to RESULTS.md; RESULTS.md, site/index.html, the
# README, exports, and DATA_CARD.md parameters match results/metrics.json and the code.
# Also part of `make test`.
drift:
	ASOFKIT_OFFLINE=1 $(UV_RUN) pytest -q tests/test_results_sync.py

# Offline, about three minutes: rerun the pipeline in memory (writes nothing) and compare
# every number and export with the committed results/metrics.json and exports/, ignoring
# provenance and last-bit float noise. Catches stale or hand-edited numbers.
results-check:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python -m backcast.results_check

check-data:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python -m backcast.data.check

# Offline: recompute the numbers in docs/VERIFICATION.md from committed data.
verify:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python -m backcast.data.verify_sec --write

# Network: rebuild data/public from SEC EDGAR (2 requests per second, cached in cache/sec).
# Add REFRESH=1 to refetch instead of reusing the cache.
data:
	$(UV_RUN) python -m backcast.data.build $(if $(REFRESH),--refresh,)

# Offline, no API key: every number, data/SYNTHETIC, exports/, RESULTS.md, the README block,
# and site/index.html. The LLM policy and the contamination probe replay from cache/llm.
results:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python -m backcast.results

# The seeded SYNTHETIC ledger only.
synthetic:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python -m backcast.synthetic

# exports/ is written by `make results`, together with results/metrics.json, which records
# the same numbers. Writing exports alone would leave the two out of step, so this target is
# an alias.
export: results

# Re-render site/index.html from results/metrics.json.
site:
	$(UV_RUN) python -m backcast.report.build

# PAID AND NETWORKED: runs policy (c) and the contamination probe against a model provider
# and appends responses to cache/llm. Needs `ant auth login` or ANTHROPIC_API_KEY (or
# BACKCAST_LLM_PROVIDER=openai_compatible with OPENAI_API_KEY and BACKCAST_OPENAI_MODEL).
# Then run `make results`.
llm:
	$(UV_RUN) python -m backcast.policies.llm --record

# Bring your own export (local only, warning score only):
#   make byo DIR=data/user/my_export
byo:
	$(UV_RUN) python -m backcast.adapters.salesforce_csv $(DIR) $(BYO_ARGS)

# Needs a warm cache from `make data`.
fixtures:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python scripts/trim_fixtures.py

ci: lint format-check test drift check-data results-check
