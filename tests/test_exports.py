"""Exports for downstream tools: contract keys, schemas, regeneration, and the null effect."""

from __future__ import annotations

import json

import jsonschema
import pandas as pd
import pytest

from backcast import exports
from backcast.generator.config import GeneratorConfig
from backcast.generator.ledger import generate
from backcast.provenance import round_floats

from repo_files import REPO

EXPORTS = REPO / "exports"
CASE_KEYS = {
    "case_id",
    "as_of",
    "account_pseudonym",
    "cik",
    "facts",
    "expected_flags",
    "outcome",
    "is_synthetic",
}
FACT_KEYS = {"fact_id", "kind", "attribute_or_event", "value", "known_at", "source_url"}
NULL_KEYS = {
    "generator_git_sha",
    "seed",
    "params",
    "true_effect",
    "naive_touched_vs_untouched_lift",
    "ci_low",
    "ci_high",
    "n_accounts",
    "n_runs",
    "is_synthetic",
    "label",
}


@pytest.fixture(scope="module")
def cases() -> list[dict]:
    with (EXPORTS / "deal_risk_cases.jsonl").open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


@pytest.fixture(scope="module")
def null() -> dict:
    return json.loads((EXPORTS / "null_effect.json").read_text("utf-8"))


def test_committed_schemas_match_the_code() -> None:
    for name, schema in (
        ("deal_risk_case.schema.json", exports.CASE_SCHEMA),
        ("null_effect.schema.json", exports.NULL_SCHEMA),
    ):
        committed = json.loads((EXPORTS / "schemas" / name).read_text("utf-8"))
        assert committed == schema, f"{name}: run `make export`"
        jsonschema.Draft202012Validator.check_schema(committed)


def test_cases_follow_the_contract(cases) -> None:
    v = jsonschema.Draft202012Validator(exports.CASE_SCHEMA)
    assert len(cases) > 200
    assert len({c["case_id"] for c in cases}) == len(cases)
    for c in cases:
        v.validate(c)
        assert set(c) == CASE_KEYS
        assert c["is_synthetic"] is True
        assert all(set(f) == FACT_KEYS for f in c["facts"])
        # Every fact in a case was knowable at its as-of time (ISO UTC strings sort as times).
        assert all(f["known_at"] <= c["as_of"] for f in c["facts"]), c["case_id"]


def test_cases_regenerate_from_the_seeded_ledger(ledger, pub, cases) -> None:
    fresh = json.loads(json.dumps(round_floats(exports.deal_risk_cases(ledger, pub))))
    assert fresh == cases, "exports/deal_risk_cases.jsonl is stale: run `make export`"


def test_expected_flags_track_the_generator_hazards(ledger, pub) -> None:
    """The expected flags are a visible-condition proxy. Measure how often they agree with the
    generator's own hazard state at each case, per code."""
    pts = exports.case_points(ledger)
    cases = exports.deal_risk_cases(ledger, pub, pts)
    elevated = exports.hazard_elevated(ledger, pts["row"].to_numpy())
    agree = exports.flag_agreement([c["expected_flags"] for c in cases], elevated)
    for code in ("sponsor_left_or_absent", "budget_or_priority_shift", "no_decision"):
        a = agree[code]
        assert a["both"] > 0, code
        miss = a["expected_not_elevated"] + a["elevated_not_expected"]
        assert miss <= 0.25 * (a["both"] + miss), (code, a)
    # A push is recorded the moment it happens, so the proxy and the hazard agree exactly.
    ts = agree["timing_slip"]
    assert ts["expected_not_elevated"] == 0 and ts["elevated_not_expected"] == 0
    # competitor is hidden: never expected, though the generator raises it on some deals.
    assert agree["competitor"]["both"] == 0 and agree["competitor"]["expected_not_elevated"] == 0
    assert agree["competitor"]["elevated_not_expected"] > 0


def test_case_dates_do_not_depend_on_the_outcome(ledger) -> None:
    """Each case's Monday is drawn from the Mondays its deal was open, by seed alone: changing
    every outcome date leaves the draw unchanged, and the draw spreads over the deal's life."""
    pts = exports.case_points(ledger)
    assert pts["opportunity_id"].is_unique
    resolved = ledger.deals["outcome"].isin(exports.RESOLVED)
    has_decision = ledger.deals["opportunity_id"].isin(set(ledger.action_log["opportunity_id"]))
    assert len(pts) == int((resolved & has_decision).sum())
    moved = ledger.deals.assign(outcome_at=pd.Timestamp("2030-01-01", tz="UTC"))
    from dataclasses import replace

    again = exports.case_points(replace(ledger, deals=moved))
    assert again["decision_time"].tolist() == pts["decision_time"].tolist()
    out_at = pts["opportunity_id"].map(ledger.deals.set_index("opportunity_id")["outcome_at"])
    days = (
        pd.to_datetime(out_at, utc=True) - pd.to_datetime(pts["decision_time"], utc=True)
    ).dt.days
    assert days.min() < 30 and days.max() > 90


def test_null_lift_is_documented_as_relative(null) -> None:
    desc = exports.NULL_SCHEMA["properties"]["naive_touched_vs_untouched_lift"]["description"]
    assert "RELATIVE" in desc and "percentage points" in desc
    assert "RELATIVE" in null["params"]["lift_definition"]
    assert null["params"]["lift_unit"].startswith("relative")


def test_null_effect_follows_the_contract(null) -> None:
    jsonschema.Draft202012Validator(exports.NULL_SCHEMA).validate(null)
    assert set(null) == NULL_KEYS
    assert null["true_effect"] == 0
    assert null["label"] == "SYNTHETIC" and null["is_synthetic"] is True
    assert null["ci_low"] <= null["naive_touched_vs_untouched_lift"] <= null["ci_high"]
    assert null["params"]["tool_exposure_switch"] is False


def test_null_effect_builder_on_a_few_runs(pub) -> None:
    doc, detail = exports.null_effect(pub, n_runs=3)
    assert set(doc) == NULL_KEYS and doc["n_runs"] == 3 and doc["true_effect"] == 0
    assert 0 <= detail["runs_with_positive_lift"] <= 3


def test_switch_off_means_who_uses_the_tool_changes_no_outcome(pub) -> None:
    """With the switch off, reassigning tool use leaves every deal exactly as it was."""
    base = GeneratorConfig(seed=11, tool_exposure_switch=False)
    a = generate(base, pub)
    b = generate(base.with_(tool_dial_strength=-base.tool_dial_strength), pub)
    assert (a.accounts["tool_exposed"] != b.accounts["tool_exposed"]).any()
    pd.testing.assert_frame_equal(a.deals, b.deals)
    pd.testing.assert_frame_equal(a.stage_history, b.stage_history)
    # With the switch on, the same reassignment changes outcomes.
    on = GeneratorConfig(seed=11)
    c = generate(on, pub)
    d = generate(on.with_(tool_dial_strength=-on.tool_dial_strength), pub)
    assert not c.deals[["outcome", "outcome_at"]].equals(d.deals[["outcome", "outcome_at"]])
