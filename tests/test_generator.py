"""The SYNTHETIC generator: determinism, committed data in sync, labels, and invariants."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from backcast import synthetic
from backcast.generator.config import GeneratorConfig
from backcast.generator.ledger import generate
from backcast.taxonomy import ACTION_CODES, CLOSED_LOST, CLOSED_WON, OUTCOME_LOST

from repo_files import REPO


def test_same_seed_same_ledger(pub, ledger) -> None:
    again = generate(GeneratorConfig(), pub)
    for name, df in ledger.tables().items():
        assert synthetic.content_hash(df) == synthetic.content_hash(again.tables()[name]), name


def test_different_seed_different_ledger(pub, ledger) -> None:
    other = generate(GeneratorConfig(seed=7), pub)
    assert synthetic.content_hash(other.deals) != synthetic.content_hash(ledger.deals)


def test_committed_synthetic_data_matches_the_generator(ledger) -> None:
    """The committed Parquet files are what the seeded generator produces.

    Compared value by value with a 1e-9 relative tolerance on floats, so the check does not
    depend on the last bit of a platform's exp() or log(). The manifest's sha256 values are
    provenance for the files as written on the machine that ran `make results`.
    """
    man = json.loads((REPO / "data" / "SYNTHETIC" / synthetic.MANIFEST).read_text("utf-8"))
    assert man["label"] == "SYNTHETIC"
    assert man["seed"] == ledger.cfg.seed
    assert man["generator"] == ledger.cfg.summary()
    for name, df in ledger.tables().items():
        entry = man["tables"][name]
        path = REPO / "data" / "SYNTHETIC" / entry["file"]
        assert "SYNTHETIC" in path.name and path.exists()
        committed = pd.read_parquet(path)
        assert len(committed) == entry["rows"] == len(df), name
        pd.testing.assert_frame_equal(
            committed, df.reset_index(drop=True), check_exact=False, rtol=1e-9, atol=1e-12
        )


def test_every_table_is_labeled_synthetic(ledger) -> None:
    for name, df in ledger.tables().items():
        assert "is_synthetic" in df.columns, name
        assert df["is_synthetic"].all(), name


def test_accounts_are_pseudonymized(ledger) -> None:
    acc = ledger.accounts
    assert acc["account_pseudonym"].str.fullmatch(r"Acct-\d{2}").all()
    assert acc["account_pseudonym"].is_unique
    assert "name" not in acc.columns and "ticker" not in acc.columns


def test_logged_probabilities_are_proper(ledger) -> None:
    al = ledger.action_log
    p = al[[f"p_{a}" for a in ACTION_CODES]].to_numpy()
    assert np.allclose(p.sum(axis=1), 1.0)
    assert (p > 0).all()
    picked = p[np.arange(len(al)), [ACTION_CODES.index(a) for a in al["logged_action"]]]
    assert np.allclose(picked, al["propensity"].to_numpy())


def test_outcome_time_is_the_closing_record(ledger) -> None:
    h = ledger.stage_history
    closing = h[h["stage_name"].isin([CLOSED_WON, CLOSED_LOST])].set_index("opportunity_id")
    d = ledger.deals.set_index("opportunity_id")
    common = closing.index
    assert (d.loc[common, "outcome_at"] == closing["created_date"]).all()
    lost = d[d["outcome"] == OUTCOME_LOST]
    assert lost["loss_reason"].notna().all()


def test_reward_is_missing_exactly_when_censored(ledger) -> None:
    do = ledger.decision_outcomes
    assert (do["reward_stage_advance_30d"].isna() == do["censored"]).all()


def test_decisions_are_mondays_at_nine_new_york(ledger) -> None:
    t = pd.to_datetime(ledger.action_log["decision_time"], utc=True).dt.tz_convert(
        "America/New_York"
    )
    assert (t.dt.day_of_week == 0).all() and (t.dt.hour == 9).all() and (t.dt.minute == 0).all()


def test_tool_switch_sets_true_effect_to_zero() -> None:
    assert GeneratorConfig(tool_exposure_switch=False).tool_effect == 0.0
    assert GeneratorConfig().tool_effect > 0.0


def test_uniform_logging_policy_is_uniform(pub) -> None:
    led = generate(GeneratorConfig(logging_policy="uniform", n_opportunities=40), pub)
    p = led.action_log[[f"p_{a}" for a in ACTION_CODES]].to_numpy()
    assert np.allclose(p, 0.2)
