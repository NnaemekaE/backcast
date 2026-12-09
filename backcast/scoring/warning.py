"""The warning score: did the policy say this deal was in trouble, early enough, for the right
reason? Gradable against history today, without logged probabilities.

For a lead time L (30 or 60 days):
- recall on lost or slipped deals: a flag matching the eventual reason (a slipped deal must
  get timing_slip) appeared at some decision point at least L days before the outcome;
- false-alarm rate on won deals: any flag appeared at a decision point at least L days before
  the win.

Only deals with a decision point at least L days before the outcome are eligible. Every rate
is split by the forecast category the deal carried at the cutoff (outcome minus L), Commit
first, so a CRO reads the deals in the forecast before the long tail. Each deal contributes
one yes or no, so intervals are 95% Wilson score intervals over deals (exact at 0 of n and n
of n, where a bootstrap of 0/1 values would collapse to a single point).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backcast.scoring.bootstrap import wilson
from backcast.taxonomy import (
    FORECAST_CATEGORIES,
    LOSS_CODES,
    OUTCOME_LOST,
    OUTCOME_SLIPPED,
    OUTCOME_WON,
    expected_flag,
)

LEADS = (30, 60)
ANY = "any"
CATEGORIES = (*FORECAST_CATEGORIES, "All")


@dataclass(frozen=True)
class Rate:
    k: int
    n: int
    est: float
    lo: float
    hi: float

    def as_dict(self) -> dict:
        return {"k": self.k, "n": self.n, "est": self.est, "lo": self.lo, "hi": self.hi}


def category_at(history: pd.DataFrame, opp: pd.Series, when: pd.Series) -> pd.Series:
    """Forecast category of each deal as recorded at the given time (as-of lookup)."""
    if len(opp) == 0:
        return pd.Series([], dtype=object)
    left = pd.DataFrame(
        {"opportunity_id": opp.to_numpy(), "when": pd.to_datetime(when, utc=True).to_numpy()}
    )
    left["i"] = np.arange(len(left))
    left = left.sort_values("when", kind="stable")
    right = history[["opportunity_id", "created_date", "forecast_category"]].sort_values(
        "created_date", kind="stable"
    )
    right = right.assign(created_date=pd.to_datetime(right["created_date"], utc=True))
    left["when"] = pd.to_datetime(left["when"], utc=True)
    m = pd.merge_asof(
        left,
        right,
        left_on="when",
        right_on="created_date",
        by="opportunity_id",
        direction="backward",
    )
    return m.sort_values("i")["forecast_category"].reset_index(drop=True)


def deal_hits(
    deals: pd.DataFrame,
    decisions: pd.DataFrame,
    recs: pd.DataFrame,
    lead_days: int,
    match: str = "reason",
) -> pd.DataFrame:
    """Per deal: eligible, hit (lost or slipped), alarm (won), first matching decision.

    match="reason" requires the flag to match the eventual reason. match="any" counts any
    flag on a lost deal (for exports without a usable loss reason).
    """
    d = deals[deals["outcome"].isin([OUTCOME_WON, OUTCOME_LOST, OUTCOME_SLIPPED])].copy()
    if match == "any":
        d["expected"] = np.where(d["outcome"] == OUTCOME_WON, None, ANY)
    else:
        d["expected"] = [
            expected_flag(o, r) for o, r in zip(d["outcome"], d["loss_reason"], strict=True)
        ]
    d["cutoff"] = pd.to_datetime(d["outcome_at"], utc=True) - pd.Timedelta(days=lead_days)
    dec = decisions[["opportunity_id", "decision_time"]].reset_index(drop=True).copy()
    dec["flags"] = recs["flags"].to_numpy()
    dec = dec.merge(d[["opportunity_id", "cutoff", "expected"]], on="opportunity_id")
    dec = dec[pd.to_datetime(dec["decision_time"], utc=True) <= dec["cutoff"]]
    dec["any"] = dec["flags"].map(len) > 0
    dec["match"] = np.array(
        [
            (len(f) > 0 if e == ANY else e in f) if isinstance(e, str) else False
            for e, f in zip(dec["expected"], dec["flags"], strict=True)
        ],
        dtype=bool,
    )
    agg = dec.groupby("opportunity_id").agg(
        n_points=("any", "size"), any_flag=("any", "max"), matched=("match", "max")
    )
    first = dec[dec["match"]].groupby("opportunity_id")["decision_time"].min()
    d = d.set_index("opportunity_id").join(agg, how="left")
    d["eligible"] = d["n_points"].fillna(0) > 0
    d["hit"] = d["matched"].fillna(False).astype(bool)
    d["alarm"] = d["any_flag"].fillna(False).astype(bool)
    d["first_match"] = first.reindex(d.index)
    return d.reset_index()


def warning_metrics(
    deals: pd.DataFrame,
    history: pd.DataFrame,
    decisions: pd.DataFrame,
    recs: pd.DataFrame,
    leads: tuple[int, ...] = LEADS,
    match: str = "reason",
) -> dict:
    out: dict = {"recall": {}, "false_alarm": {}, "recall_by_reason": {}}
    for lead in leads:
        h = deal_hits(deals, decisions, recs, lead, match)
        h["category"] = category_at(history, h["opportunity_id"], h["cutoff"])
        rec_rows, fa_rows = {}, {}
        bad = h[h["outcome"].isin([OUTCOME_LOST, OUTCOME_SLIPPED]) & h["eligible"]]
        good = h[(h["outcome"] == OUTCOME_WON) & h["eligible"]]
        for cat in CATEGORIES:
            b = bad if cat == "All" else bad[bad["category"] == cat]
            g = good if cat == "All" else good[good["category"] == cat]
            rec_rows[cat] = _rate(b["hit"])
            fa_rows[cat] = _rate(g["alarm"])
        out["recall"][str(lead)] = rec_rows
        out["false_alarm"][str(lead)] = fa_rows
        by_reason = {}
        for code in LOSS_CODES:
            b = bad[bad["expected"] == code]
            by_reason[code] = _rate(b["hit"])
        out["recall_by_reason"][str(lead)] = by_reason
    return out


def rate_of(k: int, n: int) -> dict:
    """k of n deals, the share, and its 95% Wilson interval."""
    if n == 0:
        return Rate(0, 0, float("nan"), float("nan"), float("nan")).as_dict()
    lo, hi = wilson(k, n)
    return Rate(int(k), int(n), k / n, lo, hi).as_dict()


def _rate(x: pd.Series) -> dict:
    v = x.astype(bool).to_numpy()
    return rate_of(int(v.sum()), int(v.size))
