"""Time-shuffle check: does the warning score depend on when the real filings happened?

The SYNTHETIC deals were generated with hazards that move at the real known_at of each 8-K and
of each revenue report. If the rules policy catches sponsor and budget losses because it reads
those facts at the right time, then moving each account's public timeline in time (keeping the
facts, their mix, and their count) should cut recall on those two reasons. If recall holds up,
the score is coming from something static about the accounts, not from the timing.

Each shuffle shifts every 8-K item and every revenue status change of one account by the same
random offset of 120 to 600 days, wrapped around the data window, so the account keeps its
rhythm and volume. The deals and outcomes are never regenerated, so the eligible deals are the
same in every run and only the hit count k moves.

The verdict is a permutation test per reason: p = (1 + runs with k at least the real k) /
(1 + runs). With a few dozen eligible deals per reason the test has little power, and the
result says "inconclusive at this n" unless p is at most 0.05.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from backcast.generator.ledger import Ledger
from backcast.policies import rules
from backcast.public import PublicData
from backcast.scoring.warning import deal_hits
from backcast.snapshot import SnapshotBuilder

WINDOW_START = pd.Timestamp("2023-01-01", tz="UTC")
WINDOW_END = pd.Timestamp("2026-01-01", tz="UTC")
SHIFT_DAYS = (120, 600)
N_SHUFFLES = 100
LEAD_DAYS = 60
ALPHA = 0.05
REASONS = ("sponsor_left_or_absent", "budget_or_priority_shift")


def entity_shifts(entity_ids, seed: int) -> dict[str, pd.Timedelta]:
    """One random offset per account, drawn in sorted account order."""
    rng = np.random.default_rng(seed)
    return {
        e: pd.Timedelta(days=int(rng.integers(SHIFT_DAYS[0], SHIFT_DAYS[1] + 1)))
        for e in sorted(set(entity_ids))
    }


def _wrap(known: pd.Series, shift: pd.Timedelta) -> pd.Series:
    span = WINDOW_END - WINDOW_START
    return WINDOW_START + ((known - WINDOW_START + shift) % span)


def shuffle_events(
    events: pd.DataFrame, seed: int, shifts: dict[str, pd.Timedelta] | None = None
) -> pd.DataFrame:
    """Circular shift of each account's 8-K timeline by one random offset."""
    shifts = shifts if shifts is not None else entity_shifts(events["entity_id"], seed)
    out = events.copy()
    known = pd.to_datetime(out["known_at"], utc=True)
    ev_date = pd.to_datetime(out["event_time"])
    for entity_id in sorted(out["entity_id"].unique()):
        m = (out["entity_id"] == entity_id).to_numpy()
        new_known = _wrap(known[m], shifts[entity_id])
        delta = new_known - known[m]
        out.loc[m, "known_at"] = new_known.to_numpy()
        out.loc[m, "event_time"] = (ev_date[m] + delta.dt.floor("D")).dt.date.to_numpy()
    out["known_at"] = pd.to_datetime(out["known_at"], utc=True).dt.as_unit("us")
    return out


def shuffle_revenue(revenue: pd.DataFrame, shifts: dict[str, pd.Timedelta]) -> pd.DataFrame:
    """The same circular shift applied to each account's revenue status changes."""
    if revenue.empty:
        return revenue.copy()
    out = revenue.copy()
    known = pd.to_datetime(out["known_at"], utc=True)
    new = known.copy()
    for entity_id in sorted(out["entity_id"].unique()):
        m = (out["entity_id"] == entity_id).to_numpy()
        new[m] = _wrap(known[m], shifts.get(entity_id, pd.Timedelta(0)))
    out["known_at"] = pd.to_datetime(new, utc=True).dt.as_unit("us")
    return out.sort_values(["entity_id", "known_at"], kind="stable").reset_index(drop=True)


def shuffle_public(pub: PublicData, seed: int) -> PublicData:
    rev_ids = list(pub.revenue["entity_id"]) if "entity_id" in pub.revenue else []
    shifts = entity_shifts(list(pub.events["entity_id"]) + rev_ids, seed)
    return dataclasses.replace(
        pub,
        events=shuffle_events(pub.events, seed, shifts),
        revenue=shuffle_revenue(pub.revenue, shifts),
    )


def recall_by_reason(led: Ledger, pub: PublicData) -> dict:
    sb = SnapshotBuilder(led.deals, led.stage_history, led.signals, pub)
    f = sb.features(led.action_log)
    r = rules.decide(f)
    h = deal_hits(led.deals, led.action_log, r, LEAD_DAYS)
    h = h[h["eligible"]]
    out = {}
    for code in REASONS:
        b = h[h["expected"] == code]
        out[code] = {"k": int(b["hit"].sum()), "n": int(len(b))}
    return out


def permutation_p(real_k: int, shuffled_k: list[int]) -> float:
    """One-sided: how often a shuffle does at least as well as the real timing."""
    ge = sum(int(k >= real_k) for k in shuffled_k)
    return (1 + ge) / (1 + len(shuffled_k))


def verdict(p: float, alpha: float = ALPHA) -> str:
    if p <= alpha:
        return "real timing beats the shuffles"
    return "inconclusive at this n"


def time_shuffle(led: Ledger, pub: PublicData, seed: int, n: int = N_SHUFFLES) -> dict:
    real = recall_by_reason(led, pub)
    runs = [recall_by_reason(led, shuffle_public(pub, seed * 1000 + s)) for s in range(n)]
    shuffled = {}
    for code in REASONS:
        ks = [r[code]["k"] for r in runs]
        p = permutation_p(real[code]["k"], ks)
        shuffled[code] = {
            "n": runs[0][code]["n"] if runs else real[code]["n"],
            "k_mean": float(np.mean(ks)) if ks else float("nan"),
            "k_min": int(min(ks)) if ks else 0,
            "k_max": int(max(ks)) if ks else 0,
            "runs_at_least_real": int(sum(k >= real[code]["k"] for k in ks)),
            "p_value": p,
            "verdict": verdict(p),
        }
    return {
        "lead_days": LEAD_DAYS,
        "n_shuffles": n,
        "alpha": ALPHA,
        "shuffled_layers": ["8-K items", "revenue status"],
        "real": real,
        "shuffled": shuffled,
    }
