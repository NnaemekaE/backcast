"""Generate the SYNTHETIC deal ledger: accounts, deals, an OpportunityHistory-shaped stage log,
deal signals, the logged rep policy, per-decision rewards, and the hidden truth.

Accounts are the 30 real universe companies, shown only as pseudonyms ("Acct-07, SIC 3674").
Every deal, rep, action, and outcome is SYNTHETIC.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from backcast.calendar import day_date, day_index, iso, local_times_to_utc
from backcast.generator.config import GeneratorConfig
from backcast.generator.exogenous import Exogenous, build_exogenous
from backcast.generator.sim import (
    LOST,
    NONE,
    OPEN,
    OPEN_AT_HORIZON,
    SLIPPED,
    WON,
    init_state,
    sigmoid,
    step,
    take,
)
from backcast.public import PublicData, load_public
from backcast.taxonomy import (
    ACTION_CODES,
    CLOSED_LOST,
    CLOSED_WON,
    LOSS_CODES,
    OUTCOME_LOST,
    OUTCOME_OPEN,
    OUTCOME_SLIPPED,
    OUTCOME_WON,
    STAGE_PROBABILITY,
    STAGES,
)

SECONDS_FROM, SECONDS_TO = 10 * 3600, 17 * 3600  # CRM activity between 10:00 and 17:00 ET


@dataclass
class Ledger:
    cfg: GeneratorConfig
    accounts: pd.DataFrame
    deals: pd.DataFrame
    stage_history: pd.DataFrame
    signals: pd.DataFrame
    action_log: pd.DataFrame
    decision_outcomes: pd.DataFrame
    latent: pd.DataFrame
    truth_table: pd.DataFrame
    exo: Exogenous
    last_day: int
    # In memory only: the full simulator state just before each logged decision, aligned
    # with action_log rows. Used to compute simulator truth by rolling forward.
    decision_states: dict[str, np.ndarray] = field(default_factory=dict)
    decision_weeks: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "accounts": self.accounts,
            "deals": self.deals,
            "stage_history": self.stage_history,
            "signals": self.signals,
            "action_log": self.action_log,
            "decision_outcomes": self.decision_outcomes,
            "latent_truth": self.latent,
            "truth_table": self.truth_table,
        }


def _hid(prefix: str, *parts: object) -> str:
    raw = "\x1f".join(str(p) for p in parts)
    return f"{prefix}_{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:16]}"


def context_snapshot_id(opportunity_id: str, t: pd.Timestamp) -> str:
    return _hid("cs", opportunity_id, iso(t))


def forecast_category(stage: int) -> str:
    return {4: "Commit", 3: "Best Case"}.get(stage, "Pipeline")


def population(
    cfg: GeneratorConfig, pub: PublicData, ex: Exogenous, rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Accounts, latent health, tool exposure, and deal creation times."""
    n_acc = len(pub.universe)
    acct_health = rng.normal(0.0, 1.0, n_acc)
    perm = rng.permutation(n_acc)
    p_tool = sigmoid(cfg.confounding_dial * cfg.tool_dial_strength * acct_health)
    tool = rng.random(n_acc) < p_tool
    n = cfg.n_opportunities
    acct = rng.integers(0, n_acc, n)
    deal_q = rng.normal(0.0, 1.0, n)
    comp = rng.random(n) < cfg.hazards.competitor_prob
    n_cw = int((ex.mondays <= day_index(cfg.created_to)).sum())
    created_week = rng.integers(0, n_cw, n)
    offset = rng.integers(0, 5, n)
    sec = rng.integers(SECONDS_FROM, SECONDS_TO, n)
    created_day = ex.mondays[created_week] + offset
    order = np.lexsort((sec, created_day))
    acct, deal_q, comp = acct[order], deal_q[order], comp[order]
    created_week, created_day, sec = created_week[order], created_day[order], sec[order]
    health = (acct_health[acct] + deal_q) / np.sqrt(2.0)
    return {
        "acct_health": acct_health,
        "perm": perm,
        "tool_acct": tool,
        "acct": acct,
        "deal_q": deal_q,
        "health": health,
        "comp": comp,
        "created_week": created_week,
        "created_day": created_day,
        "created_sec": sec,
    }


def run_weeks(ex: Exogenous, cfg: GeneratorConfig) -> int:
    """Number of whole simulated weeks that end on or before the horizon."""
    return int((ex.mondays + 6 <= day_index(cfg.horizon)).sum())


def generate(cfg: GeneratorConfig | None = None, pub: PublicData | None = None) -> Ledger:
    cfg = cfg or GeneratorConfig()
    pub = pub or load_public()
    ex = build_exogenous(pub, cfg)
    rng = np.random.default_rng(cfg.seed)
    pop = population(cfg, pub, ex, rng)
    st = init_state(
        pop["acct"],
        pop["health"],
        pop["comp"],
        pop["tool_acct"][pop["acct"]],
        pop["created_day"],
        pop["created_week"],
        cfg,
        rng,
    )
    init = take(st, np.arange(len(pop["acct"])))
    n_run = run_weeks(ex, cfg)
    last_day = int(ex.mondays[n_run - 1] + 6)

    dec_rows, dec_weeks, dec_actions, dec_probs, states = [], [], [], [], []
    events: list[pd.DataFrame] = []
    for w in range(n_run):
        active = np.flatnonzero((st["status"] == OPEN) & (st["created_week"] < w))
        if active.size:
            states.append(take(st, active))
        out = step(st, w, ex, cfg, rng)
        if not active.size:
            continue
        dec_rows.append(active)
        dec_weeks.append(np.full(active.size, w))
        dec_actions.append(out["action"][active])
        dec_probs.append(out["probs"][active])
        wk = _week_events(out, w)
        if len(wk):
            events.append(wk)
    st["status"] = np.where(st["status"] == OPEN, OPEN_AT_HORIZON, st["status"])

    rows = np.concatenate(dec_rows)
    weeks = np.concatenate(dec_weeks)
    decision_states = {k: np.concatenate([s[k] for s in states]) for k in states[0]}
    ev = pd.concat(events, ignore_index=True)
    rec_rng = np.random.default_rng([cfg.seed, 1])

    ids = np.array([f"OPP-{i + 1:04d}" for i in range(len(pop["acct"]))])
    accounts = _accounts(pub, pop, cfg)
    deals = _deals(ids, pop, init, st, accounts, ev, rec_rng)
    history = _stage_history(ids, pop, init, ev, deals, rec_rng)
    # A won or lost deal ends when its closing record is saved: one time for both tables.
    closing = history[history["stage_name"].isin([CLOSED_WON, CLOSED_LOST])]
    closed_at = closing.set_index("opportunity_id")["created_date"]
    has = deals["opportunity_id"].isin(closed_at.index)
    deals.loc[has, "outcome_at"] = closed_at.reindex(deals.loc[has, "opportunity_id"]).to_numpy()
    signals = _signals(ids, pop, init, ev, deals, last_day, rec_rng)
    action_log, outcomes = _decisions(
        ids,
        rows,
        weeks,
        np.concatenate(dec_actions),
        np.concatenate(dec_probs),
        ex,
        ev,
        last_day,
        cfg,
    )
    latent = pd.DataFrame(
        {
            "opportunity_id": ids,
            "deal_health": pop["health"],
            "deal_quality": pop["deal_q"],
            "account_health": pop["acct_health"][pop["acct"]],
            "competitor_present": pop["comp"],
            "is_synthetic": True,
        }
    )
    return Ledger(
        cfg=cfg,
        accounts=accounts,
        deals=deals,
        stage_history=history,
        signals=signals,
        action_log=action_log,
        decision_outcomes=outcomes,
        latent=latent,
        truth_table=cfg.effects.table(),
        exo=ex,
        last_day=last_day,
        decision_states=decision_states,
        decision_weeks=weeks,
    )


def _week_events(out: dict[str, np.ndarray], w: int) -> pd.DataFrame:
    """Everything that happened in one week, one row per (deal, kind)."""
    parts = []
    specs = [
        ("stage", "stage_adv_day"),
        ("push", "push_day"),
        ("contact", "contact_mt_day"),
        ("contact", "contact_org_day"),
        ("sponsor_true", "sponsor_true_day"),
        ("sponsor_false", "sponsor_false_day"),
        ("map", "map_day"),
        ("progress", "progress_day"),
    ]
    for kind, col in specs:
        idx = np.flatnonzero(out[col] != NONE)
        if idx.size:
            parts.append(
                pd.DataFrame(
                    {
                        "row": idx,
                        "week": w,
                        "kind": kind,
                        "day": out[col][idx],
                        "stage": out["new_stage"][idx],
                        "close": out["close_after"][idx],
                        "amount": out["amount_after"][idx],
                        "status": out["status"][idx],
                        "reason": out["reason"][idx],
                    }
                )
            )
    term = np.flatnonzero(out["terminal"])
    if term.size:
        parts.append(
            pd.DataFrame(
                {
                    "row": term,
                    "week": w,
                    "kind": "end",
                    "day": out["end_day"][term],
                    "stage": out["new_stage"][term],
                    "close": out["close_after"][term],
                    "amount": out["amount_after"][term],
                    "status": out["status"][term],
                    "reason": out["reason"][term],
                }
            )
        )
    if not parts:
        return EMPTY_WEEK.copy()
    return pd.concat(parts, ignore_index=True)


EMPTY_WEEK = pd.DataFrame(
    {
        "row": pd.Series(dtype="int64"),
        "week": pd.Series(dtype="int64"),
        "kind": pd.Series(dtype="str"),
        "day": pd.Series(dtype="int64"),
        "stage": pd.Series(dtype="int64"),
        "close": pd.Series(dtype="int64"),
        "amount": pd.Series(dtype="float64"),
        "status": pd.Series(dtype="int64"),
        "reason": pd.Series(dtype="int64"),
    }
)


def _accounts(pub: PublicData, pop: dict, cfg: GeneratorConfig) -> pd.DataFrame:
    u = pub.universe
    return pd.DataFrame(
        {
            "entity_id": [f"cik:{int(c):010d}" for c in u["cik"]],
            "cik": [f"{int(c):010d}" for c in u["cik"]],
            "account_pseudonym": [f"Acct-{p + 1:02d}" for p in pop["perm"]],
            "sic": u["sic"].to_numpy(),
            "sic_description": u["sic_description"].to_numpy(),
            "tool_exposed": pop["tool_acct"],
            "is_synthetic": True,
        }
    )


def _times(days: np.ndarray, rng: np.random.Generator) -> pd.DatetimeIndex:
    secs = rng.integers(SECONDS_FROM, SECONDS_TO, len(days))
    return local_times_to_utc(days, secs)


def _deals(ids, pop, init, st, accounts, ev, rng) -> pd.DataFrame:
    n = len(ids)
    created = local_times_to_utc(pop["created_day"], pop["created_sec"])
    status = st["status"]
    outcome = np.select(
        [status == WON, status == LOST, status == SLIPPED],
        [OUTCOME_WON, OUTCOME_LOST, OUTCOME_SLIPPED],
        default=OUTCOME_OPEN,
    )
    reason = np.where(status == LOST, np.array(LOSS_CODES, dtype=object)[st["reason"]], None)
    end = ev[ev["kind"] == "end"].drop_duplicates("row").set_index("row")["day"]
    end_days = np.array([end.get(i, NONE) for i in range(n)])
    secs = rng.integers(SECONDS_FROM, SECONDS_TO, n)
    outcome_at = local_times_to_utc(np.where(end_days >= 0, end_days, 0), secs)
    outcome_at = pd.Series(outcome_at).where(end_days >= 0)
    acc = accounts.iloc[pop["acct"]].reset_index(drop=True)
    return pd.DataFrame(
        {
            "opportunity_id": ids,
            "account_entity_id": acc["entity_id"],
            "account_pseudonym": acc["account_pseudonym"],
            "account_sic": acc["sic"],
            "created_at": created,
            "initial_amount": init["amount"],
            "initial_close_date": [day_date(d) for d in init["close_day"]],
            "outcome": outcome,
            "loss_reason": reason,
            "outcome_at": outcome_at.to_numpy(),
            "is_synthetic": True,
        }
    )


def _stage_history(ids, pop, init, ev, deals, rng) -> pd.DataFrame:
    kinds = ev[ev["kind"].isin(["stage", "push", "end"])].copy()
    kinds = kinds[~((kinds["kind"] == "end") & (kinds["status"] == SLIPPED))]
    kinds["t"] = _times(kinds["day"].to_numpy(), rng)
    order = {"push": 0, "stage": 1, "end": 2}
    kinds["o"] = kinds["kind"].map(order)
    kinds = kinds.sort_values(["row", "t", "o"], kind="stable")
    created = local_times_to_utc(pop["created_day"], pop["created_sec"])
    recs = []
    by_row = {r: g for r, g in kinds.groupby("row", sort=True)}
    for i, opp in enumerate(ids):
        stage, amount, close = 0, float(init["amount"][i]), int(init["close_day"][i])
        prev_amount, prev_close = None, None
        seq = 0

        def emit(t, name, prob, cat, amount=None, close=None, prev_a=None, prev_c=None, opp=opp):
            nonlocal seq
            recs.append(
                {
                    "history_id": _hid("sh", opp, seq),
                    "opportunity_id": opp,
                    "created_date": t,
                    "stage_name": name,
                    "amount": amount,
                    "close_date": day_date(close),
                    "probability": prob,
                    "forecast_category": cat,
                    "prev_amount": prev_a,
                    "prev_close_date": None if prev_c is None else day_date(prev_c),
                }
            )
            seq += 1

        emit(created[i], STAGES[0], STAGE_PROBABILITY[0], "Pipeline", amount, close)
        for _, e in by_row.get(i, pd.DataFrame()).iterrows():
            prev_amount, prev_close = amount, close
            if e["kind"] == "push":
                amount, close = float(e["amount"]), int(e["close"])
            elif e["kind"] == "stage":
                stage = int(e["stage"])
            if e["kind"] == "end" and e["status"] == WON:
                emit(e["t"], CLOSED_WON, 100, "Closed", amount, close, prev_amount, prev_close)
            elif e["kind"] == "end" and e["status"] == LOST:
                emit(e["t"], CLOSED_LOST, 0, "Omitted", amount, close, prev_amount, prev_close)
            else:
                emit(
                    e["t"],
                    STAGES[stage],
                    STAGE_PROBABILITY[stage],
                    forecast_category(stage),
                    amount,
                    close,
                    prev_amount,
                    prev_close,
                )
    df = pd.DataFrame(recs)
    df["created_date"] = pd.to_datetime(df["created_date"], utc=True).dt.as_unit("us")
    df["probability"] = df["probability"].astype("int64")
    df["is_synthetic"] = True
    return df.sort_values(["opportunity_id", "created_date"], kind="stable").reset_index(drop=True)


def _signals(ids, pop, init, ev, deals, last_day, rng) -> pd.DataFrame:
    created = local_times_to_utc(pop["created_day"], pop["created_sec"])
    base = []
    for i, opp in enumerate(ids):
        t0 = created[i] + pd.Timedelta(seconds=60)
        base += [
            (opp, t0, "contacts_engaged", float(init["contacts"][i]), "set"),
            (opp, t0, "exec_sponsor_present", float(init["sponsor"][i]), "set"),
            (opp, t0, "mutual_action_plan_present", 0.0, "set"),
        ]
    sig = ev[ev["kind"].isin(["contact", "sponsor_true", "sponsor_false", "map"])].copy()
    sig = sig[sig["day"] <= last_day]
    end = deals["outcome_at"]
    sig["t"] = _times(sig["day"].to_numpy(), rng)
    sig["opp"] = ids[sig["row"].to_numpy()]
    ends = pd.to_datetime(end.to_numpy()[sig["row"].to_numpy()], utc=True)
    sig = sig[~(pd.Series(ends, index=sig.index).notna() & (sig["t"] >= ends))]
    rows = []
    for _, e in sig.iterrows():
        if e["kind"] == "contact":
            rows.append((e["opp"], e["t"], "contacts_engaged", 1.0, "add"))
        elif e["kind"] == "sponsor_true":
            rows.append((e["opp"], e["t"], "exec_sponsor_present", 1.0, "set"))
        elif e["kind"] == "sponsor_false":
            rows.append((e["opp"], e["t"], "exec_sponsor_present", 0.0, "set"))
        else:
            rows.append((e["opp"], e["t"], "mutual_action_plan_present", 1.0, "set"))
    df = pd.DataFrame(base + rows, columns=["opportunity_id", "known_at", "signal", "v", "op"])
    df["known_at"] = pd.to_datetime(df["known_at"], utc=True).dt.as_unit("us")
    df = df.sort_values(["opportunity_id", "signal", "known_at"], kind="stable")
    # Contacts are logged as the running count after each new contact.
    is_c = df["signal"] == "contacts_engaged"
    df.loc[is_c, "v"] = df[is_c].groupby("opportunity_id")["v"].cumsum()
    df = df.rename(columns={"v": "value"}).drop(columns="op")
    df["seq"] = df.groupby(["opportunity_id", "signal"]).cumcount()
    df["signal_id"] = [
        _hid("sg", o, s, q)
        for o, s, q in zip(df["opportunity_id"], df["signal"], df["seq"], strict=True)
    ]
    df["is_synthetic"] = True
    cols = ["signal_id", "opportunity_id", "signal", "value", "known_at", "is_synthetic"]
    return df.sort_values(["opportunity_id", "known_at", "signal"], kind="stable")[
        cols
    ].reset_index(drop=True)


def _decisions(ids, rows, weeks, actions, probs, ex, ev, last_day, cfg):
    t = ex.times[weeks]
    opp = ids[rows]
    t_day = ex.mondays[weeks]
    prog = ev[ev["kind"] == "progress"].groupby("row")["day"].apply(np.array).to_dict()
    push = ev[ev["kind"] == "push"].groupby("row")["day"].apply(np.array).to_dict()
    ends = ev[ev["kind"] == "end"].drop_duplicates("row").set_index("row")
    rewards, censored = [], []
    empty = np.zeros(0, dtype=np.int64)
    for r, d in zip(rows, t_day, strict=True):
        hi = d + 29
        if hi > last_day:
            rewards.append(np.nan)
            censored.append(True)
            continue
        p = prog.get(r, empty)
        q = push.get(r, empty)
        adv = bool(((p >= d) & (p <= hi)).any())
        pushed = bool(((q >= d) & (q <= hi)).any())
        lost = r in ends.index and ends.at[r, "status"] == LOST and d <= ends.at[r, "day"] <= hi
        rewards.append(float(adv and not pushed and not lost))
        censored.append(False)
    chosen = probs[np.arange(len(actions)), actions]
    dec_ids = [f"D-{o}-{ts.strftime('%Y%m%d')}" for o, ts in zip(opp, t, strict=True)]
    log = pd.DataFrame(
        {
            "decision_id": dec_ids,
            "opportunity_id": opp,
            "decision_time": pd.DatetimeIndex(t).as_unit("us"),
            "logged_action": np.array(ACTION_CODES)[actions],
            "propensity": chosen,
            **{f"p_{a}": probs[:, i] for i, a in enumerate(ACTION_CODES)},
            "context_snapshot_id": [
                context_snapshot_id(o, ts) for o, ts in zip(opp, t, strict=True)
            ],
            "logging_policy": cfg.logging_policy,
            "confounding_dial": float(cfg.confounding_dial),
            "is_synthetic": True,
        }
    )
    outcomes = pd.DataFrame(
        {
            "decision_id": dec_ids,
            "reward_stage_advance_30d": rewards,
            "reward_known_at": (pd.DatetimeIndex(t) + pd.Timedelta(days=30)).as_unit("us"),
            "censored": censored,
            "is_synthetic": True,
        }
    )
    return log, outcomes
