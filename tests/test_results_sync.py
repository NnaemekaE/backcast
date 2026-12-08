"""The README results block must be byte-identical to the block in RESULTS.md."""

from __future__ import annotations

from backcast.results import END, START, extract

from repo_files import REPO


def test_readme_block_matches_results() -> None:
    readme = (REPO / "README.md").read_text("utf-8")
    results = (REPO / "RESULTS.md").read_text("utf-8")
    a, b = extract(readme), extract(results)
    assert a is not None, f"README.md is missing {START} ... {END}"
    assert b is not None, f"RESULTS.md is missing {START} ... {END}"
    assert a == b, "README results block drifted from RESULTS.md: run `make results`"


def test_results_header_has_provenance() -> None:
    results = (REPO / "RESULTS.md").read_text("utf-8")
    for field in ("git SHA", "seed:", "generated (UTC):", "command:", "tools:"):
        assert field in results


def test_results_block_matches_committed_data() -> None:
    from backcast.results import results_block

    results = (REPO / "RESULTS.md").read_text("utf-8")
    assert extract(results) == results_block(), "RESULTS.md is stale: run `make results`"
