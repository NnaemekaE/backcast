# All targets run through uv with the locked environment (Python 3.12).
UV_RUN := uv run --frozen

.PHONY: sync lint format format-check test check-data verify data results fixtures ci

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

check-data:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python -m backcast.data.check

# Offline: recompute the numbers in docs/VERIFICATION.md from committed data.
verify:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python -m backcast.data.verify_sec --write

# Network: rebuild data/public from SEC EDGAR (2 requests per second, cached in cache/sec).
# Add REFRESH=1 to refetch instead of reusing the cache.
data:
	$(UV_RUN) python -m backcast.data.build $(if $(REFRESH),--refresh,)

results:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python -m backcast.results

# Needs a warm cache from `make data`.
fixtures:
	ASOFKIT_OFFLINE=1 $(UV_RUN) python scripts/trim_fixtures.py

ci: lint format-check test check-data
