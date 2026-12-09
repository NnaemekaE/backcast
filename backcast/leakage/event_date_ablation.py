"""Event-date versus acceptance-time ablation on the real 8-Ks.

A common shortcut keys an 8-K on its report date (the date of the event) instead of the time
the filing became public. Companies have up to four business days to file, so the shortcut
lets a backtest read some filings before anyone outside the company could. This module runs
the same rules policy twice on the same SYNTHETIC deals and the same real filings:

- correct: 8-K items keyed on known_at (acceptance time, never before 06:00 New York on the
  filing date);
- shortcut: 8-K items keyed on 00:00 New York on the report date.

It reports how far apart the two clocks are on the real filings, how many decisions and
recommendations change, how many shortcut citations were not knowable at decision time, and
how much the shortcut moves the warning score.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backcast.calendar import EASTERN
from backcast.generator.ledger import Ledger
from backcast.policies import rules
from backcast.policies.base import evidence_validity, fact_known_at_index
from backcast.public import BUDGET_ITEMS, SPONSOR_ITEMS, PublicData
from backcast.scoring.warning import warning_metrics
from backcast.snapshot import SnapshotBuilder

ITEMS = (*SPONSOR_ITEMS, *BUDGET_ITEMS)


def filing_gaps(pub: PublicData, decision_times: pd.Series) -> dict:
    """Gap between report-date start and known_at for the 8-K items the policies read."""
    ev = pub.events[pub.events["item_code"].isin(ITEMS)].copy()
    start = pd.to_datetime(ev["event_time"]).dt.tz_localize(EASTERN).dt.tz_convert("UTC")
    known = pd.to_datetime(ev["known_at"], utc=True)
    lo, hi = decision_times.min(), decision_times.max()
    in_window = (known >= lo) & (known <= hi)
    ev, start, known = ev[in_window], start[in_window], known[in_window]
    gap_days = ((known - start) / pd.Timedelta(days=1)).to_numpy()
    grid = np.sort(pd.to_datetime(decision_times.drop_duplicates(), utc=True).to_numpy())
    # A decision point falls strictly between the two clocks: the shortcut sees it earlier.
    a = np.searchsorted(grid, start.to_numpy(), side="left")
    b = np.searchsorted(grid, known.to_numpy(), side="left")
    early = b > a
    return {
        "items": int(len(ev)),
        "items_by_code": {
            k: int(v) for k, v in ev["item_code"].value_counts().sort_index().items()
        },
        "gap_days_median": float(np.median(gap_days)) if len(ev) else float("nan"),
        "gap_days_p90": float(np.quantile(gap_days, 0.9)) if len(ev) else float("nan"),
        "gap_days_max": float(gap_days.max()) if len(ev) else float("nan"),
        "items_seen_early_by_shortcut": int(early.sum()),
    }


def ablation(led: Ledger, pub: PublicData, seed: int) -> dict:
    al = led.action_log
    times = pd.to_datetime(al["decision_time"], utc=True)
    out: dict = {"filings": filing_gaps(pub, times)}
    known_idx = fact_known_at_index(led.stage_history, led.signals, pub, "known_at")
    res = {}
    for key in ("known_at", "event_time"):
        sb = SnapshotBuilder(led.deals, led.stage_history, led.signals, pub, time_key=key)
        f = sb.features(al)
        r = rules.decide(f)
        valid, total = evidence_validity(r, times, known_idx)
        res[key] = (f, r)
        out[key] = {
            "evidence_valid": valid,
            "evidence_total": total,
            "warning": warning_metrics(led.deals, led.stage_history, al, r, seed),
        }
    (f0, r0), (f1, r1) = res["known_at"], res["event_time"]
    feat_changed = (
        (f0["officer_fact"].fillna("") != f1["officer_fact"].fillna(""))
        | (f0["budget_fact"].fillna("") != f1["budget_fact"].fillna(""))
        | (f0["officer_unanswered"] != f1["officer_unanswered"])
    )
    flags_changed = r0["flags"].map(tuple) != r1["flags"].map(tuple)
    action_changed = r0["action"] != r1["action"]
    out["decisions"] = int(len(al))
    out["decisions_features_changed"] = int(feat_changed.sum())
    out["decisions_flags_changed"] = int(flags_changed.sum())
    out["decisions_action_changed"] = int(action_changed.sum())
    out["shortcut_unknowable_citations"] = (
        out["event_time"]["evidence_total"] - out["event_time"]["evidence_valid"]
    )
    return out
