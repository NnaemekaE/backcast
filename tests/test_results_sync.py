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
    assert metrics["exports"]["null_effect"] == ne, (
        "exports/null_effect.json and results/metrics.json disagree: run `make results` "
        "(not a lone exports step) and commit both"
    )
    n_cases = sum(1 for _ in (REPO / "exports" / "deal_risk_cases.jsonl").open(encoding="utf-8"))
    assert metrics["exports"]["cases"] == n_cases, (
        "exports/deal_risk_cases.jsonl and results/metrics.json disagree: run `make results`"
    )


def test_site_is_rendered_from_committed_metrics() -> None:
    """site/index.html is a pure function of results/metrics.json."""
    from backcast.report.build import render

    metrics = json.loads((REPO / "results" / "metrics.json").read_text("utf-8"))
    site = (REPO / "site" / "index.html").read_text("utf-8")
    assert site == render(metrics), "site/index.html is stale or hand-edited: run `make results`"


def test_results_check_compares_with_tolerance() -> None:
    """`make results-check` ignores provenance and last-bit float noise, nothing else."""
    from backcast.results_check import diff

    a = {"x": 0.5174745254425733, "provenance": {"git_sha": "a"}, "n": [1, 2], "s": "ok"}
    b = {"x": 0.5174745254425732, "provenance": {"git_sha": "b"}, "n": [1, 2], "s": "ok"}
    assert diff(a, b) == []
    assert diff(a, {**b, "x": 0.52}) == ["/x: 0.5174745254425733 committed, 0.52 fresh"]
    assert diff(a, {**b, "n": [1, 3]}) == ["/n[1]: 2 committed, 3 fresh"]
    assert diff({"f": True}, {"f": 1}) == ["/f: True committed, 1 fresh"]
    assert diff({"generator_git_sha": "a"}, {"generator_git_sha": "b"}) == []


def test_metrics_floats_are_rounded() -> None:
    """Committed floats carry at most 12 significant digits (cross-platform stable bytes)."""
    from backcast.provenance import round_floats

    metrics = json.loads((REPO / "results" / "metrics.json").read_text("utf-8"))
    assert round_floats(metrics) == metrics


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
