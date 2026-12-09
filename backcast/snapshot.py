"""As-of snapshots: what was knowable about one opportunity at decision time t.

A snapshot holds only rows with known_at <= t:
- the OpportunityHistory-shaped stage log (CreatedDate is when each record became known),
- deal signals (contacts engaged, executive sponsor, mutual action plan),
- the account's real 8-K items and revenue facts, keyed on when they became public.

It never reads outcomes, per-decision rewards, latent health, or the truth table.

Two paths compute the same features:
- `SnapshotBuilder.features(decisions)`: every decision at once, with DuckDB ASOF JOINs.
- `SnapshotBuilder.snapshot(opportunity_id, t)`: one full snapshot (the facts list a policy,
  a prompt, or an exported case sees), with features derived from that list.
A test holds the two paths to the same answer.

`time_key="event_time"` keys 8-K items on their event date (the report date at 00:00 New
York) instead of known_at. It exists only for the event-date ablation and is wrong on purpose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import duckdb
import numpy as np
import pandas as pd

from asofkit import ITEM_TITLES, to_utc
from backcast.calendar import EASTERN, iso
from backcast.generator.ledger import context_snapshot_id
from backcast.public import (
    BUDGET_ITEMS,
    BUDGET_WINDOW_DAYS,
    SPONSOR_ITEMS,
    PublicData,
    revenue_status,
)
from backcast.taxonomy import STAGES, stage_index

OFFICER_WINDOW_DAYS = 90  # an officer change older than this no longer counts
OFFICER_RESPONSE_DAYS = 14  # absence rule: no new contact within 14 days
EVENT_LOOKBACK_DAYS = 365  # 8-K items included in a full snapshot
SKIP_ITEMS = ("9.01",)  # exhibits only

FEATURE_COLUMNS = [
    "stage",
    "stage_name",
    "stage_fact",
    "forecast_category",
    "days_in_stage",
    "pushes",
    "push_facts",
    "contacts",
    "contacts_fact",
    "sponsor",
    "sponsor_fact",
    "plan",
    "plan_fact",
    "officer_fact",
    "officer_days",
    "officer_unanswered",
    "budget_fact",
    "budget_item",
    "budget_days",
    "revenue_decline",
    "revenue_yoy",
    "revenue_fact",
    "revenue_prior_fact",
]


@dataclass(frozen=True)
class Fact:
    fact_id: str
    kind: str
    attribute_or_event: str
    value: Any
    known_at: pd.Timestamp
    source_url: str

    def as_json(self) -> dict:
        v = self.value
        if isinstance(v, (np.floating, float)):
            v = float(v)
            v = int(v) if v.is_integer() else v
        elif isinstance(v, (np.integer,)):
            v = int(v)
        elif isinstance(v, (np.bool_,)):
            v = bool(v)
        return {
            "fact_id": self.fact_id,
            "kind": self.kind,
            "attribute_or_event": self.attribute_or_event,
            "value": v,
            "known_at": iso(self.known_at),
            "source_url": self.source_url,
        }


@dataclass
class Snapshot:
    opportunity_id: str
    as_of: pd.Timestamp
    context_snapshot_id: str
    account_pseudonym: str
    account_sic: str
    sic_description: str
    entity_id: str  # the real filer; shown only through sec.gov evidence links
    facts: list[Fact]
    features: dict[str, Any] = field(default_factory=dict)

    def fact_ids(self) -> set[str]:
        return {f.fact_id for f in self.facts}

    def by_id(self) -> dict[str, Fact]:
        return {f.fact_id: f for f in self.facts}


def _history_prepared(history: pd.DataFrame) -> pd.DataFrame:
    """Stage log with running push counts, the last two push ids, and the stage start time."""
    h = history.sort_values(["opportunity_id", "created_date"], kind="stable").copy()
    h["stage_idx"] = h["stage_name"].map(stage_index).astype("int64")
    pushed = h["prev_close_date"].notna() & (
        pd.to_datetime(h["close_date"]) > pd.to_datetime(h["prev_close_date"])
    )
    h["is_push"] = pushed
    h["pushes_cum"] = h.groupby("opportunity_id")["is_push"].cumsum().astype("int64")
    push_id = h["history_id"].where(pushed)
    last_push, prev_push = [], []
    for _, g in pd.DataFrame({"o": h["opportunity_id"], "p": push_id}).groupby("o", sort=False):
        seen: list[str] = []
        for v in g["p"]:
            if isinstance(v, str):
                seen.append(v)
            last_push.append(seen[-1] if seen else None)
            prev_push.append(seen[-2] if len(seen) >= 2 else None)
    h["last_push"] = last_push
    h["prev_push"] = prev_push
    changed = h["stage_name"] != h.groupby("opportunity_id")["stage_name"].shift(1)
    h["stage_since"] = h["created_date"].where(changed)
    h["stage_since"] = h.groupby("opportunity_id")["stage_since"].ffill()
    return h


def _push_facts(last_push: Any, prev_push: Any) -> list[str]:
    out = []
    for p in (prev_push, last_push):
        if isinstance(p, str):
            out.append(f"{p}#CloseDate")
    return out


def _event_key(events: pd.DataFrame, time_key: str) -> pd.Series:
    if time_key == "known_at":
        return events["known_at"]
    if time_key == "event_time":
        d = pd.to_datetime(events["event_time"])
        return d.dt.tz_localize(EASTERN).dt.tz_convert("UTC").dt.as_unit("us")
    raise ValueError(f"unknown time_key {time_key!r}")


class SnapshotBuilder:
    def __init__(
        self,
        deals: pd.DataFrame,
        stage_history: pd.DataFrame,
        signals: pd.DataFrame,
        pub: PublicData,
        time_key: str = "known_at",
    ) -> None:
        # Only identity and creation columns of the deals table are used; never outcomes.
        self.deals = deals[
            [
                "opportunity_id",
                "account_entity_id",
                "account_pseudonym",
                "account_sic",
                "created_at",
            ]
        ].set_index("opportunity_id")
        self.history = _history_prepared(stage_history)
        self.signals = signals.sort_values(["opportunity_id", "known_at"], kind="stable")
        self.pub = pub
        self.time_key = time_key
        ev = pub.events[~pub.events["item_code"].isin(SKIP_ITEMS)].copy()
        ev["key"] = _event_key(ev, time_key)
        self.events = ev.sort_values(["entity_id", "key", "accession"], kind="stable")
        sic = pub.universe.assign(entity_id=[f"cik:{int(c):010d}" for c in pub.universe["cik"]])
        self.sic_desc = dict(zip(sic["entity_id"], sic["sic_description"], strict=True))
        self._hist_by_opp = {o: g for o, g in self.history.groupby("opportunity_id", sort=False)}
        self._sig_by_opp = {o: g for o, g in self.signals.groupby("opportunity_id", sort=False)}
        self._ev_by_ent = {e: g for e, g in self.events.groupby("entity_id", sort=False)}
        rev = pub.facts[(pub.facts["attribute"] == "revenue") & pub.facts["as_of_safe"]]
        self._rev_by_ent = {e: g for e, g in rev.groupby("entity_id", sort=False)}

    # ---- batch path ------------------------------------------------------------------

    def features(self, decisions: pd.DataFrame) -> pd.DataFrame:
        """Features for many (opportunity_id, decision_time) rows, aligned with the input."""
        d = decisions[["opportunity_id", "decision_time"]].reset_index(drop=True).copy()
        d["i"] = np.arange(len(d))
        d["t"] = pd.to_datetime(d["decision_time"], utc=True).dt.as_unit("us")
        d["entity_id"] = self.deals.loc[d["opportunity_id"], "account_entity_id"].to_numpy()
        h = self.history[
            [
                "opportunity_id",
                "created_date",
                "history_id",
                "stage_name",
                "stage_idx",
                "forecast_category",
                "pushes_cum",
                "last_push",
                "prev_push",
                "stage_since",
            ]
        ]
        sig = self.signals[["opportunity_id", "signal", "known_at", "value", "signal_id"]]
        ev = self.events
        off = ev[ev["item_code"].isin(SPONSOR_ITEMS)][["entity_id", "key", "fact_id"]]
        bud = ev[ev["item_code"].isin(BUDGET_ITEMS)][["entity_id", "key", "fact_id", "item_code"]]
        rev = self.pub.revenue[
            ["entity_id", "known_at", "decline", "yoy", "cur_fact_id", "prior_fact_id"]
        ]
        con = duckdb.connect(":memory:")
        con.execute("SET TimeZone = 'UTC'")
        for name, df in {"d": d, "h": h, "sig": sig, "off": off, "bud": bud, "rev": rev}.items():
            con.register(name, df)
        sql = """
        WITH c AS (SELECT * FROM sig WHERE signal = 'contacts_engaged'),
             s AS (SELECT * FROM sig WHERE signal = 'exec_sponsor_present'),
             p AS (SELECT * FROM sig WHERE signal = 'mutual_action_plan_present'),
        base AS (
          SELECT d.i, d.t, d.opportunity_id,
                 h.history_id, h.stage_name, h.stage_idx, h.forecast_category, h.pushes_cum,
                 h.last_push, h.prev_push, h.stage_since,
                 c.value AS contacts, c.signal_id AS contacts_fact,
                 s.value AS sponsor, s.signal_id AS sponsor_fact,
                 p.value AS plan, p.signal_id AS plan_fact,
                 o.key AS off_key, o.fact_id AS officer_fact,
                 b.key AS bud_key, b.fact_id AS budget_fact, b.item_code AS budget_item,
                 r.decline AS revenue_decline, r.yoy AS revenue_yoy,
                 r.cur_fact_id AS revenue_fact, r.prior_fact_id AS revenue_prior_fact
          FROM d
          ASOF LEFT JOIN h ON d.opportunity_id = h.opportunity_id AND d.t >= h.created_date
          ASOF LEFT JOIN c ON d.opportunity_id = c.opportunity_id AND d.t >= c.known_at
          ASOF LEFT JOIN s ON d.opportunity_id = s.opportunity_id AND d.t >= s.known_at
          ASOF LEFT JOIN p ON d.opportunity_id = p.opportunity_id AND d.t >= p.known_at
          ASOF LEFT JOIN off o ON d.entity_id = o.entity_id AND d.t >= o.key
          ASOF LEFT JOIN bud b ON d.entity_id = b.entity_id AND d.t >= b.key
          ASOF LEFT JOIN rev r ON d.entity_id = r.entity_id AND d.t >= r.known_at
        ),
        c0 AS (
          SELECT base.i, c.value AS contacts_at_off
          FROM base ASOF LEFT JOIN c
            ON base.opportunity_id = c.opportunity_id AND base.off_key >= c.known_at
        ),
        c1 AS (
          SELECT base.i, c.value AS contacts_after_off
          FROM base ASOF LEFT JOIN c
            ON base.opportunity_id = c.opportunity_id
           AND base.off_key + INTERVAL 14 DAY >= c.known_at
        )
        SELECT base.*, c0.contacts_at_off, c1.contacts_after_off
        FROM base JOIN c0 USING (i) JOIN c1 USING (i)
        ORDER BY base.i
        """
        out = con.sql(sql).df()
        con.close()
        return self._finish(out)

    def _finish(self, out: pd.DataFrame) -> pd.DataFrame:
        t = pd.to_datetime(out["t"], utc=True)
        day = pd.Timedelta(days=1)
        res = pd.DataFrame(index=out.index)
        res["stage"] = out["stage_idx"].fillna(-1).astype("int64")
        res["stage_name"] = out["stage_name"]
        res["stage_fact"] = [
            f"{h}#StageName" if isinstance(h, str) else None for h in out["history_id"]
        ]
        res["forecast_category"] = out["forecast_category"]
        since = pd.to_datetime(out["stage_since"], utc=True)
        res["days_in_stage"] = ((t - since) / day).fillna(0).astype(float).apply(np.floor)
        res["pushes"] = out["pushes_cum"].fillna(0).astype("int64")
        res["push_facts"] = [
            _push_facts(a, b) for a, b in zip(out["last_push"], out["prev_push"], strict=True)
        ]
        res["contacts"] = out["contacts"].fillna(0).astype("int64")
        res["contacts_fact"] = out["contacts_fact"]
        res["sponsor"] = out["sponsor"].fillna(0).astype(float) > 0.5
        res["sponsor_fact"] = out["sponsor_fact"]
        res["plan"] = out["plan"].fillna(0).astype(float) > 0.5
        res["plan_fact"] = out["plan_fact"]

        # A snapshot holds 8-K items from the last EVENT_LOOKBACK_DAYS only, so an older item
        # has no day count here either (the single path never sees it).
        def _days(key: pd.Series) -> pd.Series:
            days = ((t - pd.to_datetime(key, utc=True)) / day).astype(float)
            return days.where(days < EVENT_LOOKBACK_DAYS)

        res["officer_days"] = _days(out["off_key"])
        recent = res["officer_days"] <= OFFICER_WINDOW_DAYS
        res["officer_fact"] = out["officer_fact"].where(recent)
        evaluable = recent & (res["officer_days"] >= OFFICER_RESPONSE_DAYS)
        evaluable &= out["contacts_at_off"].notna()
        no_new = out["contacts_after_off"].fillna(0) <= out["contacts_at_off"].fillna(0)
        res["officer_unanswered"] = (evaluable & no_new).astype(bool)
        res["budget_days"] = _days(out["bud_key"])
        b_recent = res["budget_days"] <= BUDGET_WINDOW_DAYS
        res["budget_fact"] = out["budget_fact"].where(b_recent)
        res["budget_item"] = out["budget_item"].where(b_recent)
        res["revenue_decline"] = out["revenue_decline"].fillna(False).astype(bool)
        res["revenue_yoy"] = out["revenue_yoy"].astype(float)
        res["revenue_fact"] = out["revenue_fact"]
        res["revenue_prior_fact"] = out["revenue_prior_fact"]
        for col in (
            "stage_fact",
            "contacts_fact",
            "sponsor_fact",
            "plan_fact",
            "officer_fact",
            "budget_fact",
            "budget_item",
            "revenue_fact",
            "revenue_prior_fact",
            "stage_name",
            "forecast_category",
        ):
            res[col] = res[col].astype(object).where(res[col].notna(), None)
        return res[FEATURE_COLUMNS]

    # ---- single path -----------------------------------------------------------------

    def snapshot(self, opportunity_id: str, t: object) -> Snapshot:
        ts = to_utc(t)
        deal = self.deals.loc[opportunity_id]
        eid = deal["account_entity_id"]
        h = self._hist_by_opp.get(opportunity_id, self.history.iloc[0:0])
        h = h[h["created_date"] <= ts]
        s = self._sig_by_opp.get(opportunity_id, self.signals.iloc[0:0])
        s = s[s["known_at"] <= ts]
        e = self._ev_by_ent.get(eid, self.events.iloc[0:0])
        e = e[(e["key"] <= ts) & (e["key"] > ts - pd.Timedelta(days=EVENT_LOOKBACK_DAYS))]
        r = self._rev_by_ent.get(eid, self.pub.facts.iloc[0:0])
        r = r[r["known_at"] <= ts]
        rs = revenue_status(r)

        facts: list[Fact] = []
        for _, rec in h.iterrows():
            src = f"synthetic://backcast/stage_history/{rec['history_id']}"
            for fld, val in (
                ("StageName", rec["stage_name"]),
                ("Amount", rec["amount"]),
                ("CloseDate", rec["close_date"].isoformat()),
                ("ForecastCategory", rec["forecast_category"]),
            ):
                facts.append(
                    Fact(
                        f"{rec['history_id']}#{fld}",
                        "crm_opportunity_history",
                        f"OpportunityHistory.{fld}",
                        val,
                        rec["created_date"],
                        src,
                    )
                )
        for _, rec in s.iterrows():
            v = rec["value"]
            val: Any = int(v) if rec["signal"] == "contacts_engaged" else bool(v > 0.5)
            facts.append(
                Fact(
                    rec["signal_id"],
                    "crm_signal",
                    rec["signal"],
                    val,
                    rec["known_at"],
                    f"synthetic://backcast/signals/{rec['signal_id']}",
                )
            )
        for _, rec in e.iterrows():
            code = rec["item_code"]
            facts.append(
                Fact(
                    rec["fact_id"],
                    "sec_8k_item",
                    f"8-K Item {code}: {ITEM_TITLES.get(code, 'unknown item')}",
                    f"report date {rec['event_time']}",
                    rec["known_at"] if self.time_key == "known_at" else rec["key"],
                    rec["source_url"],
                )
            )
        rev_ids = {rs["cur_fact_id"], rs["prior_fact_id"]} - {None}
        for _, rec in r[r["fact_id"].isin(rev_ids)].sort_values("period_end").iterrows():
            facts.append(
                Fact(
                    rec["fact_id"],
                    "sec_xbrl_fact",
                    f"revenue for {rec['period_start']} to {rec['period_end']}",
                    float(rec["value"]),
                    rec["known_at"],
                    rec["source_url"],
                )
            )
        snap = Snapshot(
            opportunity_id=opportunity_id,
            as_of=ts,
            context_snapshot_id=context_snapshot_id(opportunity_id, ts),
            account_pseudonym=deal["account_pseudonym"],
            account_sic=str(deal["account_sic"]),
            sic_description=self.sic_desc.get(eid, ""),
            entity_id=eid,
            facts=facts,
        )
        snap.features = features_from_snapshot(snap, h, s, e, rs)
        return snap


def features_from_snapshot(
    snap: Snapshot,
    hist: pd.DataFrame,
    sig: pd.DataFrame,
    events: pd.DataFrame,
    rev: dict,
) -> dict[str, Any]:
    """The same features as the batch path, from one snapshot's own rows."""
    t = snap.as_of
    day = pd.Timedelta(days=1)
    f: dict[str, Any] = dict.fromkeys(FEATURE_COLUMNS)
    if hist.empty:
        f.update(stage=-1, days_in_stage=0.0, pushes=0, push_facts=[])
    else:
        last = hist.iloc[-1]
        f["stage"] = int(stage_index(last["stage_name"]))
        f["stage_name"] = last["stage_name"]
        f["stage_fact"] = f"{last['history_id']}#StageName"
        f["forecast_category"] = last["forecast_category"]
        f["days_in_stage"] = float(np.floor((t - last["stage_since"]) / day))
        pushes = hist[hist["is_push"]]
        f["pushes"] = len(pushes)
        f["push_facts"] = [f"{p}#CloseDate" for p in pushes["history_id"].tolist()[-2:]]

    def latest(name: str, upto: pd.Timestamp) -> pd.Series | None:
        g = sig[(sig["signal"] == name) & (sig["known_at"] <= upto)]
        return None if g.empty else g.iloc[-1]

    c = latest("contacts_engaged", t)
    f["contacts"] = 0 if c is None else int(c["value"])
    f["contacts_fact"] = None if c is None else c["signal_id"]
    sp = latest("exec_sponsor_present", t)
    f["sponsor"] = bool(sp is not None and sp["value"] > 0.5)
    f["sponsor_fact"] = None if sp is None else sp["signal_id"]
    pl = latest("mutual_action_plan_present", t)
    f["plan"] = bool(pl is not None and pl["value"] > 0.5)
    f["plan_fact"] = None if pl is None else pl["signal_id"]

    off = events[events["item_code"].isin(SPONSOR_ITEMS)]
    f["officer_unanswered"] = False
    f["officer_days"] = float("nan")
    if not off.empty:
        o = off.iloc[-1]
        days = float((t - o["key"]) / day)
        f["officer_days"] = days
        if days <= OFFICER_WINDOW_DAYS:
            f["officer_fact"] = o["fact_id"]
            c0 = latest("contacts_engaged", o["key"])
            if days >= OFFICER_RESPONSE_DAYS and c0 is not None:
                c1 = latest("contacts_engaged", o["key"] + pd.Timedelta(days=OFFICER_RESPONSE_DAYS))
                f["officer_unanswered"] = bool(c1["value"] <= c0["value"])
    bud = events[events["item_code"].isin(BUDGET_ITEMS)]
    f["budget_days"] = float("nan")
    if not bud.empty:
        b = bud.iloc[-1]
        days = float((t - b["key"]) / day)
        f["budget_days"] = days
        if days <= BUDGET_WINDOW_DAYS:
            f["budget_fact"] = b["fact_id"]
            f["budget_item"] = b["item_code"]
    f["revenue_decline"] = bool(rev["decline"])
    f["revenue_yoy"] = float(rev["yoy"])
    f["revenue_fact"] = rev["cur_fact_id"]
    f["revenue_prior_fact"] = rev["prior_fact_id"]
    return f


def stage_label(i: int) -> str:
    return STAGES[i] if 0 <= i < len(STAGES) else "Closed"


def revenue_index_text(snap: Snapshot) -> dict[str, str]:
    """Revenue facts shown as an index (prior-year period = 100) instead of dollars.

    Dollar revenue identifies large companies, so prompts and rendered pages show only the
    index. A snapshot holds the current period and, when known, the same period a year
    earlier (sorted by period end, so the prior year comes first).
    """
    rev = [f for f in snap.facts if f.kind == "sec_xbrl_fact"]
    base = rev[0].value if len(rev) == 2 and rev[0].value else None
    out = {}
    for f in rev:
        out[f.fact_id] = (
            f"index {100.0 * f.value / base:.1f} (prior-year period = 100.0)"
            if base
            else "value withheld (no prior-year period known)"
        )
    return out
