"""Bring your own export: the Salesforce-style CSV adapter (local only, warning score only)."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from backcast.adapters.salesforce_csv import (
    ADVICE_BANNER,
    calendar_decisions,
    main,
    read_export,
    score_export,
    to_internal,
)
from backcast.adapters.selfcheck import REASON_COLUMN, selfcheck, write_export


def test_selfcheck_round_trip(run) -> None:
    res = selfcheck(run.led, run.pub)
    assert res["round_trip_identical"]
    assert res["decisions_match"]
    assert res["report"]["advice"] == ADVICE_BANNER
    assert res["report"]["match"] == "reason"


def test_cli_prints_what_cannot_be_reconstructed(run, tmp_path, capsys) -> None:
    rmap = write_export(run.led, tmp_path)
    (tmp_path / "map.json").write_text(json.dumps(rmap), "utf-8")
    rc = main(
        [
            str(tmp_path),
            "--reason-column",
            REASON_COLUMN,
            "--reason-map",
            str(tmp_path / "map.json"),
            "--json",
            str(tmp_path / "report.json"),
        ]
    )
    out = capsys.readouterr().out
    assert rc == 0
    assert "CANNOT BE RECONSTRUCTED AS OF t" in out
    assert out.rstrip().endswith(ADVICE_BANNER)
    rep = json.loads((tmp_path / "report.json").read_text("utf-8"))
    for f in ("ExpectedRevenue", "IsClosed", "IsWon", "FiscalQuarter", "LastActivityDate"):
        assert f in rep["formula_fields"], f
    for f in ("Type", "LeadSource", "NextStep"):
        assert f in rep["no_history_fields"], f
    assert REASON_COLUMN not in rep["no_history_fields"]
    assert set(rep["rules_used"]) <= {"R2b", "R3"}
    assert rep["warning"]["recall"]["60"]["All"]["n"] > 0


def test_without_a_reason_column_any_flag_counts(run, tmp_path) -> None:
    write_export(run.led, tmp_path)
    opp, hist, task = read_export(tmp_path)
    rep = score_export(opp, hist, task)
    assert rep.match == "any"
    assert any("any flag counts" in n for n in rep.notes)


def test_missing_history_columns_is_an_error(tmp_path) -> None:
    pd.DataFrame({"Id": ["o1"], "CreatedDate": ["2024-01-02T10:00:00Z"]}).to_csv(
        tmp_path / "Opportunity.csv", index=False
    )
    pd.DataFrame({"OpportunityId": ["o1"], "CreatedDate": ["2024-01-02T10:00:00Z"]}).to_csv(
        tmp_path / "OpportunityHistory.csv", index=False
    )
    with pytest.raises(SystemExit, match="StageName"):
        read_export(tmp_path)


def _tiny_export() -> tuple[pd.DataFrame, pd.DataFrame]:
    opp = pd.DataFrame({"Id": ["o1"], "AccountId": ["a1"], "CreatedDate": ["2024-01-03 10:00:00"]})
    hist = pd.DataFrame(
        {
            "OpportunityId": ["o1"] * 4,
            "CreatedDate": [
                "2024-01-03 10:00:00",
                "2024-02-14 11:00:00",
                "2024-03-20 15:00:00",
                "2024-05-02 12:00:00",
            ],
            "StageName": ["Qualification", "Qualification", "Qualification", "Closed Lost"],
            "CloseDate": ["2024-02-10", "2024-03-15", "2024-04-30", "2024-04-30"],
            "PrevCloseDate": ["", "2024-02-10", "2024-03-15", "2024-04-30"],
            "ForecastCategory": ["Pipeline", "Pipeline", "Pipeline", "Omitted"],
        }
    )
    return opp, hist


def test_decisions_are_mondays_between_creation_and_outcome() -> None:
    opp, hist = _tiny_export()
    deals, h = to_internal(opp, hist, tz="America/New_York")
    dec = calendar_decisions(deals, h)
    t = pd.to_datetime(dec["decision_time"], utc=True)
    local = t.dt.tz_convert("America/New_York")
    assert (local.dt.day_of_week == 0).all() and (local.dt.hour == 9).all()
    assert t.min() > pd.Timestamp("2024-01-03 15:00", tz="UTC")
    assert t.max() < pd.Timestamp(deals["outcome_at"].iloc[0])
    assert deals["outcome"].iloc[0] == "closed_lost"


def test_a_push_counts_only_after_it_was_saved() -> None:
    """The second push is saved on 2024-03-20; the push rule must not fire before then."""
    opp, hist = _tiny_export()
    rep = score_export(opp, hist, tz="America/New_York")
    assert rep.decisions > 0
    deals, h = to_internal(opp, hist, tz="America/New_York")
    from backcast.adapters.salesforce_csv import empty_public, empty_signals
    from backcast.policies import rules
    from backcast.snapshot import SnapshotBuilder

    dec = calendar_decisions(deals, h)
    feats = SnapshotBuilder(deals, h, empty_signals(), empty_public()).features(dec)
    recs = rules.decide(feats)
    second_push = pd.Timestamp("2024-03-20 15:00", tz="America/New_York").tz_convert("UTC")
    fired = dec.assign(r3=recs["rules_fired"].map(lambda r: "R3" in r))
    times = pd.to_datetime(fired["decision_time"], utc=True)
    assert not fired.loc[times < second_push, "r3"].any()
    assert fired.loc[times > second_push, "r3"].all()


def test_pushes_are_found_without_prev_close_date() -> None:
    """Older exports lack PrevCloseDate; the previous row of the same deal supplies it."""
    opp, hist = _tiny_export()
    with_prev = score_export(opp, hist, tz="America/New_York")
    without = score_export(opp, hist.drop(columns=["PrevCloseDate"]), tz="America/New_York")
    assert without.rules_used == with_prev.rules_used == ["R2b", "R3"]
    assert json.dumps(without.warning, sort_keys=True) == json.dumps(
        with_prev.warning, sort_keys=True
    )
    assert any("PrevCloseDate was blank on" in n for n in without.notes)
    assert not any("PrevCloseDate was blank on" in n for n in with_prev.notes)
    deals, h = to_internal(opp, hist.drop(columns=["PrevCloseDate"]), tz="America/New_York")
    assert h["prev_close_date"].iloc[0] is None or pd.isna(h["prev_close_date"].iloc[0])
    assert [str(d) for d in h["prev_close_date"].iloc[1:]] == [
        "2024-02-10",
        "2024-03-15",
        "2024-04-30",
    ]


def _one_deal(rows: list[tuple[str, str, str, str]], **opp_cols) -> tuple:
    """One opportunity; rows are (saved at, StageName, CloseDate, Amount)."""
    opp = pd.DataFrame(
        {"Id": ["o1"], "AccountId": ["a1"], "CreatedDate": ["2023-12-01 10:00:00"], **opp_cols}
    )
    hist = pd.DataFrame(
        {
            "OpportunityId": ["o1"] * len(rows),
            "CreatedDate": [r[0] for r in rows],
            "StageName": [r[1] for r in rows],
            "CloseDate": [r[2] for r in rows],
            "Amount": [r[3] for r in rows],
        }
    )
    return opp, hist


PUSHED_THEN_LOST = [
    ("2023-12-01 10:00:00", "Qualification", "2024-02-15", "50000"),
    ("2024-03-01 10:00:00", "Qualification", "2024-03-20", "50000"),
    ("2024-03-05 10:00:00", "Qualification", "2024-04-10", "50000"),
    ("2024-03-12 10:00:00", "Closed Lost", "2024-03-12", "50000"),
]


def test_an_edit_after_the_close_does_not_move_the_outcome() -> None:
    """Two pushes in March, lost on 2024-03-12, an Amount fix saved on 2024-06-20."""
    clean = score_export(*_one_deal(PUSHED_THEN_LOST))
    edited_rows = [*PUSHED_THEN_LOST, ("2024-06-20 10:00:00", "Closed Lost", "2024-03-12", "48000")]
    opp, hist = _one_deal(edited_rows)
    edited = score_export(opp, hist)
    for rep in (clean, edited):
        assert rep.warning["recall"]["60"]["All"]["k"] == 0
        assert rep.warning["recall"]["60"]["All"]["n"] == 1
    assert json.dumps(clean.warning, sort_keys=True) == json.dumps(edited.warning, sort_keys=True)
    deals, h = to_internal(opp, hist)
    assert str(pd.Timestamp(deals["outcome_at"].iloc[0]).date()) == "2024-03-12"
    assert any("saved after a deal had closed" in n for n in edited.notes)
    dec = calendar_decisions(deals, h)
    assert pd.to_datetime(dec["decision_time"], utc=True).max() < pd.Timestamp(
        "2024-03-12", tz="UTC"
    )


def test_a_reopened_deal_is_dated_from_its_final_close() -> None:
    rows = [
        ("2024-01-02 10:00:00", "Qualification", "2024-03-01", "10000"),
        ("2024-02-01 10:00:00", "Closed Lost", "2024-02-01", "10000"),
        ("2024-03-01 10:00:00", "Qualification", "2024-05-30", "10000"),
        ("2024-06-03 10:00:00", "Closed Won", "2024-06-03", "10000"),
    ]
    opp, hist = _one_deal(rows)
    opp["CreatedDate"] = "2024-01-02 10:00:00"
    deals, h = to_internal(opp, hist)
    assert deals["outcome"].iloc[0] == "closed_won"
    assert str(pd.Timestamp(deals["outcome_at"].iloc[0]).date()) == "2024-06-03"
    t = pd.to_datetime(calendar_decisions(deals, h)["decision_time"], utc=True)
    closed_gap = (t > pd.Timestamp("2024-02-01 10:00", tz="UTC")) & (
        t < pd.Timestamp("2024-03-01 10:00", tz="UTC")
    )
    assert not closed_gap.any(), "Mondays spent closed are not decision points"
    assert (t < pd.Timestamp("2024-02-01", tz="UTC")).any()
    assert (t > pd.Timestamp("2024-03-01", tz="UTC")).any()
    assert any("reopened" in n for n in score_export(opp, hist).notes)


def test_custom_closed_labels_come_from_is_closed_and_is_won() -> None:
    lost = [*PUSHED_THEN_LOST[:-1], ("2024-03-12 10:00:00", "Lost - no budget", "2024-03-12", "1")]
    opp, hist = _one_deal(lost, IsClosed=["true"], IsWon=["false"])
    deals, h = to_internal(opp, hist)
    assert deals["outcome"].iloc[0] == "closed_lost"
    assert h["stage_name"].iloc[-1] == "Closed Lost"
    rep = score_export(opp, hist)
    assert rep.outcomes == {"closed_lost": 1}
    assert any("Lost - no budget" in n for n in rep.notes)
    won = [*PUSHED_THEN_LOST[:-1], ("2024-03-12 10:00:00", "Signed", "2024-03-12", "1")]
    opp, hist = _one_deal(won, IsClosed=["1"], IsWon=["1"])
    assert to_internal(opp, hist)[0]["outcome"].iloc[0] == "closed_won"
    # Without IsClosed the custom label is not recognized: the deal reads as open, and the
    # report says nothing resolved.
    opp, hist = _one_deal(lost)
    rep = score_export(opp, hist)
    assert rep.outcomes == {"open_at_horizon": 1}
    assert any("No deal in this export is closed" in n for n in rep.notes)


def test_rules_never_flag_a_closed_stage() -> None:
    from backcast.policies import rules

    feats = pd.DataFrame(
        [
            {
                "stage": -1,
                "stage_name": "Closed Lost",
                "stage_fact": "h1",
                "days_in_stage": 400.0,
                "pushes": 5,
                "push_facts": ["h2", "h3"],
                "officer_unanswered": False,
                "officer_fact": None,
                "contacts_fact": None,
                "sponsor": True,
                "sponsor_fact": None,
                "plan": True,
                "plan_fact": None,
                "budget_fact": "e1",
                "revenue_decline": False,
                "revenue_fact": None,
                "revenue_prior_fact": None,
            }
        ]
    )
    out = rules.decide(feats)
    assert out["flags"].iloc[0] == [] and out["action"].iloc[0] == "no_action"
    open_row = feats.assign(stage=0, stage_name="Qualification")
    assert rules.decide(open_row)["flags"].iloc[0] != []
