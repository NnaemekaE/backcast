"""The README results block must be byte-identical to the block in RESULTS.md."""

from __future__ import annotations

import json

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


def test_results_md_is_rendered_from_committed_metrics() -> None:
    """RESULTS.md (header and block) is a pure function of results/metrics.json."""
    from backcast.results import render_results

    metrics = json.loads((REPO / "results" / "metrics.json").read_text("utf-8"))
    results = (REPO / "RESULTS.md").read_text("utf-8")
    assert results == render_results(metrics), "RESULTS.md is stale: run `make results`"


def test_metrics_reference_committed_exports() -> None:
    metrics = json.loads((REPO / "results" / "metrics.json").read_text("utf-8"))
    ne = json.loads((REPO / "exports" / "null_effect.json").read_text("utf-8"))
    assert metrics["exports"]["null_effect"] == ne
    n_cases = sum(1 for _ in (REPO / "exports" / "deal_risk_cases.jsonl").open(encoding="utf-8"))
    assert metrics["exports"]["cases"] == n_cases


def test_no_estimates_for_pending_runs() -> None:
    """LLM-dependent results print "pending run" with the command, never a number."""
    metrics = json.loads((REPO / "results" / "metrics.json").read_text("utf-8"))
    results = (REPO / "RESULTS.md").read_text("utf-8")
    if metrics["llm_policy"]["pending"]:
        assert "pending run (`make llm`)" in results
        assert "warning_on_sample" not in metrics["llm_policy"]
    if metrics["contamination_probe"]["pending"]:
        assert metrics["contamination_probe"]["identification"]["answered"] == 0
        assert metrics["contamination_probe"]["recall"]["answered"] == 0


def test_data_card_parameters_match_the_generator() -> None:
    from backcast import datacard

    text = (REPO / "DATA_CARD.md").read_text("utf-8")
    assert datacard.current(text) == datacard.block(), "DATA_CARD.md drifted: run `make results`"
