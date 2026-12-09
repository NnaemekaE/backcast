"""Real public events turned into weekly account timelines for the simulator.

Week w runs from the decision time t_w (Monday 09:00 New York) to t_{w+1}. An 8-K that
became public inside that interval shifts hazards during week w and is visible to a policy
at t_{w+1}. Everything is keyed on known_at, never on the event date.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from backcast.calendar import decision_time, eastern_day, simulation_mondays
from backcast.generator.config import GeneratorConfig
from backcast.public import (
    BUDGET_ITEMS,
    BUDGET_WINDOW_DAYS,
    SPONSOR_ITEMS,
    PublicData,
    account_index,
    events_of,
)

PAD_WEEKS = 140  # weeks past the horizon, with no public data, for roll-forward runs


@dataclass
class Exogenous:
    mondays: np.ndarray  # (W,) day index of each Monday
    times: pd.DatetimeIndex  # (W,) decision times, UTC
    n_sim_weeks: int  # weeks up to the horizon; later weeks are padding
    shock_day: np.ndarray  # (A, W) ET day of the first Item 5.02 known in week w, or -1
    budget_hazard: np.ndarray  # (A, W) budget item known in (t_{w+1} - 90d, t_{w+1}]
    budget_known: np.ndarray  # (A, W) budget item known in (t_w - 90d, t_w]
    rev_hazard: np.ndarray  # (A, W) revenue decline known at t_{w+1}
    rev_known: np.ndarray  # (A, W) revenue decline known at t_w
    entity_ids: list[str]


def _ns(ts: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    return pd.DatetimeIndex(pd.to_datetime(ts, utc=True)).as_unit("ns").asi8


def build_exogenous(pub: PublicData, cfg: GeneratorConfig) -> Exogenous:
    sim = simulation_mondays(cfg.created_from, cfg.horizon)
    mondays = np.concatenate([sim, sim[-1] + 7 * np.arange(1, PAD_WEEKS + 1)])
    times = pd.DatetimeIndex([decision_time(int(d)) for d in mondays])
    t_ns = times.as_unit("ns").asi8
    n_w = len(mondays)
    idx = account_index(pub.universe)
    n_a = len(idx)
    shock = np.full((n_a, n_w), -1, dtype=np.int64)
    budget_known = np.zeros((n_a, n_w), dtype=bool)
    rev_known = np.zeros((n_a, n_w), dtype=bool)
    window = pd.Timedelta(days=BUDGET_WINDOW_DAYS).value

    s_ev = events_of(pub.events, SPONSOR_ITEMS)
    for eid, g in s_ev.groupby("entity_id"):
        if eid not in idx:
            continue
        a = idx[eid]
        k = _ns(g["known_at"])
        days = eastern_day(g["known_at"])
        w = np.searchsorted(t_ns, k, side="left") - 1  # t_w < k <= t_{w+1}
        for wi, d in zip(w, days, strict=True):
            if 0 <= wi < n_w and shock[a, wi] < 0:
                shock[a, wi] = d

    b_ev = events_of(pub.events, BUDGET_ITEMS)
    for eid, g in b_ev.groupby("entity_id"):
        if eid not in idx:
            continue
        k = np.sort(_ns(g["known_at"]))
        upto = np.searchsorted(k, t_ns, side="right")
        before = np.searchsorted(k, t_ns - window, side="right")
        budget_known[idx[eid]] = (upto - before) > 0

    rev = pub.revenue
    for eid, g in rev.groupby("entity_id"):
        if eid not in idx:
            continue
        k = _ns(g["known_at"])
        pos = np.searchsorted(k, t_ns, side="right") - 1
        dec = g["decline"].to_numpy()
        rev_known[idx[eid]] = np.where(pos >= 0, dec[np.clip(pos, 0, None)], False)

    def shift(x: np.ndarray) -> np.ndarray:
        out = np.zeros_like(x)
        out[:, :-1] = x[:, 1:]
        return out

    return Exogenous(
        mondays=mondays,
        times=times,
        n_sim_weeks=len(sim),
        shock_day=shock,
        budget_hazard=shift(budget_known),
        budget_known=budget_known,
        rev_hazard=shift(rev_known),
        rev_known=rev_known,
        entity_ids=sorted(idx, key=idx.get),
    )
