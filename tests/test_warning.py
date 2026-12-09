"""The warning score's intervals: Wilson score intervals over deals."""

from __future__ import annotations

import math

import pytest

from backcast.scoring.bootstrap import wilson
from backcast.scoring.warning import rate_of


def test_wilson_matches_a_hand_computed_value() -> None:
    # p = 36/101, z = 1.96: center 0.36170, half-width 0.09183.
    lo, hi = wilson(36, 101)
    assert lo == pytest.approx(0.26987, abs=1e-4)
    assert hi == pytest.approx(0.45353, abs=1e-4)


def test_all_hits_is_not_a_zero_width_interval() -> None:
    r = rate_of(11, 11)
    assert r["est"] == 1.0 and r["hi"] == 1.0
    assert r["lo"] == pytest.approx(0.7412, abs=1e-4)


def test_no_hits_is_not_a_zero_width_interval() -> None:
    r = rate_of(0, 12)
    assert r["est"] == 0.0 and r["lo"] == 0.0
    assert r["hi"] == pytest.approx(0.2425, abs=1e-4)


def test_one_deal_spans_most_of_the_range() -> None:
    lo, hi = wilson(1, 1)
    assert hi == 1.0 and lo < 0.25


def test_empty_cell_is_nan() -> None:
    r = rate_of(0, 0)
    assert r["n"] == 0 and math.isnan(r["est"]) and math.isnan(r["lo"])


def test_every_warning_cell_brackets_its_estimate(run) -> None:
    from backcast.pipeline import warning_panel

    w = warning_panel(run)
    for name, pol in w.items():
        for kind in ("recall", "false_alarm"):
            for lead, cats in pol["warning"][kind].items():
                for cat, r in cats.items():
                    if r["n"]:
                        assert r["lo"] <= r["est"] <= r["hi"], (name, kind, lead, cat)
                        if r["k"] in (0, r["n"]):
                            assert r["hi"] > r["lo"], (name, kind, lead, cat)
