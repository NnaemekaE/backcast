"""Future-dated canaries planted in the four fact layers a policy reads: 8-K items, XBRL
facts, the stage history, and CRM signals.

Policy (a) also reads deal outcome labels (deals.outcome and outcome_at) to learn from closed
deals. That layer has no canary; tests/test_policies.py checks it per decision instead, by
reversing every outcome recorded after a row's own t and requiring the row's output to stay
the same.

For each sampled decision (opportunity, t), four canaries are planted with known_at = t + 1 s:

- an 8-K Item 5.02 row at the account, report date 30 days before t (a pipeline keyed on the
  event date would read it as an officer change it could not have known about);
- a revenue fact for a quarter ending the day before t, value 1 (a pipeline keyed on the
  period end would read it as a revenue collapse);
- a Closed Lost record in the opportunity's stage history;
- an exec_sponsor_present = false signal on the opportunity.

The public canaries come from asofkit.make_canaries and carry a CANARY-<hex> token in their
accession and source_url. The CRM canaries carry the same kind of token in their ids. The
check rebuilds features, policy outputs, full snapshots, and LLM prompts at every sampled t
and counts every canary identifier with known_at > t that appears anywhere. It also checks
that every canary is visible at t + 2 s, in both the batch features and the full snapshot,
so a pipeline that returns nothing cannot pass.
"""

from __future__ import annotations

import dataclasses
import random
from dataclasses import dataclass

import numpy as np
import pandas as pd

from asofkit import event_type_for, make_canaries, with_row_ids
from asofkit.canary import TOKEN_PREFIX
from backcast.generator.ledger import Ledger
from backcast.policies import naive, rules
from backcast.policies.llm import render_snapshot
from backcast.public import PublicData, revenue_status_timeline
from backcast.snapshot import SnapshotBuilder
from backcast.taxonomy import CLOSED_LOST

N_POINTS = 200
LATER = pd.Timedelta(seconds=2)


@dataclass(frozen=True)
class CanaryResult:
    decisions_checked: int
    planted: int
    leaked_features: int
    leaked_policy_outputs: int
    leaked_snapshots: int
    leaked_prompts: int
    reachable_snapshots: int  # canaries visible in the full snapshot at t + 2 s
    reachable_features: int  # canaries visible in the batch features at t + 2 s

    @property
    def leaked(self) -> int:
        return (
            self.leaked_features
            + self.leaked_policy_outputs
            + self.leaked_snapshots
            + self.leaked_prompts
        )

    @property
    def ok(self) -> bool:
        return (
            self.leaked == 0
            and self.reachable_snapshots == self.planted
            and self.reachable_features == self.planted
        )

    def as_dict(self) -> dict:
        return {**dataclasses.asdict(self), "leaked": self.leaked, "ok": self.ok}


@dataclass
class Planted:
    pub: PublicData
    history: pd.DataFrame
    signals: pd.DataFrame
    # One row per canary: decision index, decision time, opportunity, entity, layer, the
    # identifier a feature column would carry, the token a full snapshot would carry.
    table: pd.DataFrame


def plant(led: Ledger, pub: PublicData, idx: np.ndarray, seed: int) -> Planted:
    al = led.action_log.iloc[idx]
    entity = led.deals.set_index("opportunity_id")["account_entity_id"]
    ev_parts, fa_parts, hist_rows, sig_rows, rows = [], [], [], [], []
    tok_rng = random.Random(seed)
    for j, (i, opp, t) in enumerate(
        zip(idx, al["opportunity_id"], pd.to_datetime(al["decision_time"], utc=True), strict=True)
    ):
        eid = entity[opp]
        cans, cf, ce = make_canaries([eid], [t], seed=seed * 100_003 + j)
        fact_tok, event_tok = (c.token for c in cans)
        ce = ce.assign(item_code="5.02", event_type=event_type_for("5.02"))
        end = (t - pd.Timedelta(days=1)).date()
        cf = cf.assign(
            attribute="revenue", period_end=end, period_start=end - pd.Timedelta(days=90), value=1.0
        )
        ce = with_row_ids("events", ce, "fact_id")
        cf = with_row_ids("facts", cf, "fact_id")
        ev_parts.append(ce)
        fa_parts.append(cf)
        k = cans[0].known_at
        sh = f"sh_{TOKEN_PREFIX}{tok_rng.getrandbits(64):016x}"
        sg = f"sg_{TOKEN_PREFIX}{tok_rng.getrandbits(64):016x}"
        hist_rows.append(
            {
                "history_id": sh,
                "opportunity_id": opp,
                "created_date": k,
                "stage_name": CLOSED_LOST,
                "amount": 1.0,
                "close_date": end,
                "probability": 0,
                "forecast_category": "Omitted",
                "prev_amount": np.nan,
                "prev_close_date": None,
                "is_synthetic": True,
            }
        )
        sig_rows.append(
            {
                "signal_id": sg,
                "opportunity_id": opp,
                "signal": "exec_sponsor_present",
                "value": 0.0,
                "known_at": k,
                "is_synthetic": True,
            }
        )
        base = {"j": j, "i": int(i), "t": t, "known_at": k, "opportunity_id": opp, "entity_id": eid}
        rows += [
            {**base, "layer": "sec_8k_item", "ident": ce["fact_id"].iloc[0], "token": event_tok},
            {**base, "layer": "sec_xbrl_fact", "ident": cf["fact_id"].iloc[0], "token": fact_tok},
            {**base, "layer": "stage_history", "ident": f"{sh}#StageName", "token": sh},
            {**base, "layer": "signal", "ident": sg, "token": sg},
        ]
    events = pd.concat([pub.events, *ev_parts], ignore_index=True)
    facts = pd.concat([pub.facts, *fa_parts], ignore_index=True)
    pub2 = dataclasses.replace(
        pub, events=events, facts=facts, revenue=revenue_status_timeline(facts)
    )
    hist = pd.concat([led.stage_history, pd.DataFrame(hist_rows)], ignore_index=True)
    hist["created_date"] = pd.to_datetime(hist["created_date"], utc=True).dt.as_unit("us")
    sig = pd.concat([led.signals, pd.DataFrame(sig_rows)], ignore_index=True)
    sig["known_at"] = pd.to_datetime(sig["known_at"], utc=True).dt.as_unit("us")
    return Planted(pub2, hist, sig, pd.DataFrame(rows))


def _found(obj: object, needles: list[str]) -> int:
    text = repr(obj)
    return sum(1 for s in needles if s in text)


ACCOUNT_LAYERS = ("sec_8k_item", "sec_xbrl_fact")
FEATURE_OF_LAYER = {
    "sec_8k_item": "officer_fact",
    "sec_xbrl_fact": "revenue_fact",
    "stage_history": "stage_fact",
    "signal": "sponsor_fact",
}


def canary_check(
    led: Ledger,
    pub: PublicData,
    seed: int,
    n: int = N_POINTS,
    time_key: str = "known_at",
) -> CanaryResult:
    """Plant canaries at n sampled decisions and look for them everywhere.

    `time_key="event_time"` runs the check against the deliberately wrong event-date pipeline;
    a test requires that this one is caught.
    """
    rng = np.random.default_rng(seed)
    al = led.action_log
    idx = np.sort(rng.choice(len(al), size=min(n, len(al)), replace=False))
    p = plant(led, pub, idx, seed)
    sb = SnapshotBuilder(led.deals, p.history, p.signals, p.pub, time_key=time_key)
    feats_all = sb.features(al)
    feats = feats_all.iloc[idx].reset_index(drop=True)
    r = rules.decide(feats)
    nv = naive.decide(feats, al["decision_time"].iloc[idx], feats_all, al, led.deals)
    later_dec = al.iloc[idx][["opportunity_id", "decision_time"]].copy()
    later_dec["decision_time"] = pd.to_datetime(later_dec["decision_time"], utc=True) + LATER
    later_feats = sb.features(later_dec).reset_index(drop=True)

    tab = p.table
    needles = pd.concat(
        [
            tab[["known_at", "ident"]].rename(columns={"ident": "s"}),
            tab[["known_at", "token"]].rename(columns={"token": "s"}),
        ],
        ignore_index=True,
    ).drop_duplicates()
    lf = lp = ls = lpr = 0
    reach_snap = reach_feat = 0
    for j, i in enumerate(idx):
        d = al.iloc[int(i)]
        t = pd.Timestamp(d["decision_time"])
        future = needles.loc[needles["known_at"] > t, "s"].tolist()
        lf += _found(feats.iloc[j].to_dict(), future)
        lp += _found(r.iloc[j].to_dict(), future) + _found(nv.iloc[j].to_dict(), future)
        snap = sb.snapshot(d["opportunity_id"], t)
        ls += _found(snap, future)
        lpr += _found(render_snapshot(snap), future)

        mine = tab[tab["j"] == j]
        later = repr(sb.snapshot(d["opportunity_id"], t + LATER))
        lat = later_feats.iloc[j]
        # Two sampled decisions at the same account and time plant two account-level
        # canaries that compete for one revenue slot and one officer slot; either counts.
        peers = tab[(tab["t"] == t) & (tab["entity_id"] == mine["entity_id"].iloc[0])]
        for _, c in mine.iterrows():
            same = peers[peers["layer"] == c["layer"]] if c["layer"] in ACCOUNT_LAYERS else c
            toks = set(np.atleast_1d(same["token"]))
            ids = set(np.atleast_1d(same["ident"]))
            reach_snap += int(any(tok in later for tok in toks))
            reach_feat += int(lat[FEATURE_OF_LAYER[c["layer"]]] in ids)
    return CanaryResult(
        decisions_checked=len(idx),
        planted=len(tab),
        leaked_features=lf,
        leaked_policy_outputs=lp,
        leaked_snapshots=ls,
        leaked_prompts=lpr,
        reachable_snapshots=reach_snap,
        reachable_features=reach_feat,
    )
