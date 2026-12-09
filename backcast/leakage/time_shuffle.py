"""Time-shuffle check: does the warning score depend on when the real filings happened?

The SYNTHETIC deals were generated with hazards that move at the real known_at of each 8-K.
If the rules policy catches sponsor and budget losses because it reads those filings at the
right time, then moving each account's filing timeline in time (keeping the filings, their
mix, and their count) should cut recall on those two reasons. If recall holds up, the score
is coming from something static about the accounts, not from the timing.

Each shuffle shifts every 8-K item of one account by the same random offset of 120 to 600
days, wrapped around the data window, so the account keeps its filing rhythm and volume.
Revenue facts are not shuffled. The deals and outcomes are never regenerated.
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
N_SHUFFLES = 5
LEAD_DAYS = 60
REASONS = ("sponsor_left_or_absent", "budget_or_priority_shift")


def shuffle_events(events: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Circular shift of each account's 8-K timeline by one random offset."""
    rng = np.random.default_rng(seed)
    span = WINDOW_END - WINDOW_START
    out = events.copy()
    known = pd.to_datetime(out["known_at"], utc=True)
    ev_date = pd.to_datetime(out["event_time"])
    for entity_id in sorted(out["entity_id"].unique()):
        m = (out["entity_id"] == entity_id).to_numpy()
        shift = pd.Timedelta(days=int(rng.integers(SHIFT_DAYS[0], SHIFT_DAYS[1] + 1)))
        new_known = WINDOW_START + ((known[m] - WINDOW_START + shift) % span)
        delta = new_known - known[m]
        out.loc[m, "known_at"] = new_known.to_numpy()
        out.loc[m, "event_time"] = (ev_date[m] + delta.dt.floor("D")).dt.date.to_numpy()
    out["known_at"] = pd.to_datetime(out["known_at"], utc=True).dt.as_unit("us")
    return out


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
    fires = r["flags"].map(lambda fl: [c for c in REASONS if c in fl])
    out["decisions_flagged"] = {
        code: int(fires.map(lambda x, c=code: c in x).sum()) for code in REASONS
    }
    return out


def time_shuffle(led: Ledger, pub: PublicData, seed: int, n: int = N_SHUFFLES) -> dict:
    real = recall_by_reason(led, pub)
    runs = []
    for s in range(n):
        ev = shuffle_events(pub.events, seed * 1000 + s)
        runs.append(recall_by_reason(led, dataclasses.replace(pub, events=ev)))
    shuffled = {}
    for code in REASONS:
        k = sum(r[code]["k"] for r in runs)
        nn = sum(r[code]["n"] for r in runs)
        shuffled[code] = {
            "k_total": k,
            "n_total": nn,
            "rate": k / nn if nn else float("nan"),
            "per_run": [r[code]["k"] for r in runs],
            "flagged_decisions_mean": float(np.mean([r["decisions_flagged"][code] for r in runs])),
        }
    return {"lead_days": LEAD_DAYS, "n_shuffles": n, "real": real, "shuffled": shuffled}
