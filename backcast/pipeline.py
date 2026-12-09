"""Compute every number the repository reports. `make results` runs this.

Output: one JSON-ready dict (results/metrics.json) from which RESULTS.md, the README results
block, and site/index.html are rendered. Nothing in this module calls a network service or
an LLM: the LLM policy and the contamination probe are replayed from cache/llm and read
"pending run" until `make llm` has filled it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from backcast.adapters.selfcheck import selfcheck
from backcast.generator.config import DEFAULT_SEED, GeneratorConfig
from backcast.generator.ledger import Ledger, generate
from backcast.generator.truth import QTable, policy_truth, q_values, win_values
from backcast.leakage.canaries import canary_check
from backcast.leakage.contamination_probe import run_probe
from backcast.leakage.event_date_ablation import ablation
from backcast.leakage.time_shuffle import time_shuffle
from backcast.llm.client import CACHE_DIR, CachedLLM, JsonlCache, provider_from_env
from backcast.policies import llm as llm_policy
from backcast.policies import naive, rules
from backcast.policies.base import POLICY_NAMES, evidence_validity, fact_known_at_index
from backcast.public import PublicData, load_public
from backcast.scoring.advice import action_indices, cells, contrast, estimate, fold_of, reward_model
from backcast.scoring.warning import deal_hits, warning_metrics
from backcast.snapshot import Snapshot, SnapshotBuilder
from backcast.taxonomy import (
    ACTION_CODES,
    ACTIONS,
    LOSS_CODES,
    LOSS_REASONS,
    NO_ACTION,
    OUTCOME_LOST,
    OUTCOME_SLIPPED,
    OUTCOME_WON,
    PROPOSAL,
    TAXONOMY_VERSION,
    expected_flag,
)

SEED = DEFAULT_SEED
DIALS = (0.0, 0.5, 1.0)
Q_REPLICAS = 48
CANARY_POINTS = 200
REWARD_SAMPLE = 300
WIN_REPLICAS = 32
CARD_LEAD_DAYS = 60
NONE_IDX = ACTION_CODES.index(NO_ACTION)


@dataclass
class Run:
    """One generated ledger with its snapshot builder, features, and policy outputs."""

    led: Ledger
    pub: PublicData
    sb: SnapshotBuilder
    feats: pd.DataFrame
    recs: dict[str, pd.DataFrame]


def build_run(cfg: GeneratorConfig, pub: PublicData) -> Run:
    led = generate(cfg, pub)
    sb = SnapshotBuilder(led.deals, led.stage_history, led.signals, pub)
    al = led.action_log
    feats = sb.features(al)
    recs = {
        "naive": naive.decide(feats, al["decision_time"], feats, al, led.deals),
        "rules": rules.decide(feats),
    }
    return Run(led, pub, sb, feats, recs)


def _clean(x):
    """JSON-safe: NaN becomes None, numpy scalars become Python scalars."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        v = float(x)
        return None if math.isnan(v) else v
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.bool_,)):
        return bool(x)
    return x


# ---- generator summary ---------------------------------------------------------------------


def generator_summary(run: Run) -> dict:
    led = run.led
    d = led.deals
    do = led.decision_outcomes
    return {
        "config": led.cfg.summary(),
        "accounts": int(len(led.accounts)),
        "tool_exposed_accounts": int(led.accounts["tool_exposed"].sum()),
        "opportunities": int(len(d)),
        "created_from": str(pd.to_datetime(d["created_at"]).min().date()),
        "created_to": str(pd.to_datetime(d["created_at"]).max().date()),
        "outcomes": {k: int(v) for k, v in d["outcome"].value_counts().sort_index().items()},
        "loss_reasons": {c: int((d["loss_reason"] == c).sum()) for c in LOSS_CODES},
        "stage_history_rows": int(len(led.stage_history)),
        "signal_rows": int(len(led.signals)),
        "decisions": int(len(led.action_log)),
        "decisions_censored": int(do["censored"].sum()),
        "logged_actions": {
            a: int((led.action_log["logged_action"] == a).sum()) for a in ACTION_CODES
        },
        "mean_reward_logged": float(do.loc[~do["censored"], "reward_stage_advance_30d"].mean()),
    }


SAMPLING_VIEWS = (30, 60, 180)  # days before the outcome; 180 is the six-month view


def sampling_views(run: Run) -> dict:
    """ADR-001: what a "L days before close" view keeps, read off calendar-sampled decisions.

    For each L: the resolved deals that have any decision point at least L days before their
    outcome, and their median cycle length (creation to outcome) next to all resolved deals.
    """
    d = run.led.deals
    d = d[d["outcome"].isin([OUTCOME_WON, OUTCOME_LOST, OUTCOME_SLIPPED])].copy()
    d["cycle"] = (
        pd.to_datetime(d["outcome_at"], utc=True) - pd.to_datetime(d["created_at"], utc=True)
    ).dt.days
    first = (
        run.led.action_log.assign(t=pd.to_datetime(run.led.action_log["decision_time"], utc=True))
        .groupby("opportunity_id")["t"]
        .min()
    )
    lead = (pd.to_datetime(d["outcome_at"], utc=True) - d["opportunity_id"].map(first)).dt.days
    out = {"resolved": int(len(d)), "median_cycle_days": float(d["cycle"].median()), "views": {}}
    for days in SAMPLING_VIEWS:
        keep = lead >= days
        out["views"][str(days)] = {
            "deals": int(keep.sum()),
            "lost_or_slipped": int((keep & (d["outcome"] != OUTCOME_WON)).sum()),
            "median_cycle_days": float(d.loc[keep, "cycle"].median()) if keep.any() else None,
        }
    return out


# ---- warning -------------------------------------------------------------------------------


def warning_panel(run: Run) -> dict:
    led = run.led
    known = fact_known_at_index(led.stage_history, led.signals, run.pub, "known_at")
    times = led.action_log["decision_time"]
    out = {}
    for name in ("naive", "rules"):
        recs = run.recs[name]
        valid, total = evidence_validity(recs, times, known)
        out[name] = {
            "label": POLICY_NAMES[name],
            "evidence_valid": valid,
            "evidence_total": total,
            "decisions_flagged": int((recs["flags"].map(len) > 0).sum()),
            "warning": warning_metrics(led.deals, led.stage_history, led.action_log, recs),
        }
    return out


# ---- advice --------------------------------------------------------------------------------


@dataclass
class AdviceInputs:
    e: np.ndarray
    r: np.ndarray
    logged: np.ndarray
    probs: np.ndarray
    q_hat: np.ndarray
    clusters: np.ndarray


def advice_inputs(run: Run) -> AdviceInputs:
    al, do = run.led.action_log, run.led.decision_outcomes
    e = ~do["censored"].to_numpy()
    r = do["reward_stage_advance_30d"].to_numpy()[e].astype(float)
    logged = action_indices(al["logged_action"])[e]
    probs = al[[f"p_{a}" for a in ACTION_CODES]].to_numpy()[e]
    q_hat = reward_model(cells(run.feats)[e], logged, r, fold_of(al["opportunity_id"])[e])
    return AdviceInputs(e, r, logged, probs, q_hat, al["opportunity_id"].to_numpy()[e])


def truth_contrast(q: QTable, target: np.ndarray) -> dict:
    """Simulator truth of the act-versus-no-action lift on decisions where the policy acts."""
    qq, se = q.q[q.eligible], q.se[q.eligible]
    t = target[q.eligible]
    m = t != NONE_IDX
    i = np.flatnonzero(m)
    diff = qq[i, t[i]] - qq[i, NONE_IDX]
    var = se[i, t[i]] ** 2 + se[i, NONE_IDX] ** 2
    return {"est": float(diff.mean()), "se": float(np.sqrt(var.sum()) / i.size), "n": int(i.size)}


def advice_for(run: Run, q: QTable, inp: AdviceInputs, name: str, seed: int) -> dict:
    target_all = action_indices(run.recs[name]["action"])
    target = target_all[inp.e]
    n = len(target)
    prop = inp.probs[np.arange(n), inp.logged]
    est = estimate(inp.r, inp.logged, prop, target, inp.q_hat, inp.clusters, seed)
    v, v_se = policy_truth(q, target_all)
    con = contrast(
        inp.r,
        inp.logged,
        inp.probs[np.arange(n), target],
        inp.probs[:, NONE_IDX],
        target,
        inp.q_hat,
        inp.clusters,
        seed,
        NONE_IDX,
    )
    return {
        "value": est,
        "value_truth": {"est": v, "se": v_se},
        "contrast": con,
        "contrast_truth": truth_contrast(q, target_all),
        "acts_share": float((target != NONE_IDX).mean()),
    }


def advice_panel(base: Run, pub: PublicData, seed: int) -> tuple[dict, dict[float, QTable]]:
    out: dict = {"dials": {}}
    qs: dict[float, QTable] = {}
    for dial in DIALS:
        run = (
            base
            if dial == base.led.cfg.confounding_dial
            else build_run(base.led.cfg.with_(confounding_dial=dial), pub)
        )
        q = q_values(run.led, k=Q_REPLICAS)
        qs[dial] = q
        inp = advice_inputs(run)
        out["dials"][str(dial)] = {
            name: advice_for(run, q, inp, name, seed) for name in ("naive", "rules")
        }
    # The estimator test: under uniform-random logging, IPS should recover the truth.
    uni = build_run(base.led.cfg.with_(logging_policy="uniform"), pub)
    qu = q_values(uni.led, k=Q_REPLICAS)
    inp = advice_inputs(uni)
    out["uniform_logging"] = {}
    for name in ("naive", "rules"):
        a = advice_for(uni, qu, inp, name, seed)
        t = a["value_truth"]["est"]
        out["uniform_logging"][name] = {
            "value": a["value"],
            "value_truth": a["value_truth"],
            "covered": {
                k: bool(a["value"][k]["lo"] <= t <= a["value"][k]["hi"])
                for k in ("ips", "snips", "dr")
            },
        }
    return out, qs


# ---- ADR-002: per-decision reward versus final win ----------------------------------------


def reward_horizon(run: Run, q: QTable, seed: int) -> dict:
    """Per action: lift in the 30-day reward and lift in the final win, both from the simulator.

    Two samples of eligible decisions: all decisions, and decisions where the deal had no
    sponsor and was before Proposal (where an early executive briefing backfires in the truth
    table). A row "disagrees" when the two lifts have opposite signs and both are more than
    1.96 Monte Carlo standard errors from zero.
    """
    f = run.feats
    contexts = {
        "all decisions": np.ones(len(f), dtype=bool),
        "sponsor absent, before Proposal": (~f["sponsor"] & (f["stage"] < PROPOSAL)).to_numpy(),
    }
    rows = []
    for c_i, (ctx, mask) in enumerate(contexts.items()):
        rng = np.random.default_rng([seed, 4, c_i])
        pool = np.flatnonzero(q.eligible & mask)
        idx = np.sort(rng.choice(pool, size=min(REWARD_SAMPLE, pool.size), replace=False))
        win = win_values(run.led, idx, k=WIN_REPLICAS, seed=seed + c_i)
        q30, se30 = q.q[idx], q.se[idx]
        win_se = np.sqrt(win * (1 - win) / WIN_REPLICAS)
        n = idx.size
        for j, a in enumerate(ACTION_CODES):
            if j == NONE_IDX:
                continue
            r30 = float((q30[:, j] - q30[:, NONE_IDX]).mean())
            rw = float((win[:, j] - win[:, NONE_IDX]).mean())
            s30 = float(np.sqrt((se30[:, j] ** 2 + se30[:, NONE_IDX] ** 2).sum()) / n)
            sw = float(np.sqrt((win_se[:, j] ** 2 + win_se[:, NONE_IDX] ** 2).sum()) / n)
            rows.append(
                {
                    "context": ctx,
                    "action": a,
                    "n": int(n),
                    "reward_30d_lift": r30,
                    "reward_30d_se": s30,
                    "final_win_lift": rw,
                    "final_win_se": sw,
                    "disagree": bool(
                        np.sign(r30) != np.sign(rw)
                        and abs(r30) > 1.96 * s30
                        and abs(rw) > 1.96 * sw
                    ),
                }
            )
    return {"per_context_sample": REWARD_SAMPLE, "win_replicas": WIN_REPLICAS, "rows": rows}


# ---- leakage -------------------------------------------------------------------------------


def leakage(run: Run, seed: int) -> dict:
    return {
        "canaries": canary_check(run.led, run.pub, seed, CANARY_POINTS).as_dict(),
        "canaries_event_date_pipeline": canary_check(
            run.led, run.pub, seed, CANARY_POINTS, time_key="event_time"
        ).as_dict(),
        "event_date_ablation": ablation(run.led, run.pub, seed),
        "time_shuffle": time_shuffle(run.led, run.pub, seed),
    }


# ---- LLM policy and contamination probe: replay only --------------------------------------


def split_by_probe(deals: pd.DataFrame, opp_ids: pd.Series, probe: dict) -> dict[str, np.ndarray]:
    """Masks over decisions: at accounts the model identified, at clean accounts (probed and
    not identified), and at accounts the probe has not answered."""
    acct = opp_ids.map(deals.set_index("opportunity_id")["account_entity_id"]).to_numpy()
    ident = np.isin(acct, probe.get("identified_entities", []))
    clean = np.isin(acct, probe.get("clean_entities", []))
    return {"identified": ident, "clean": clean, "unprobed": ~ident & ~clean}


def llm_replay(run: Run, seed: int, probe: dict | None = None) -> dict:
    provider = provider_from_env()
    cache = JsonlCache(CACHE_DIR / llm_policy.CACHE_FILE)
    idx = llm_policy.sample_decisions(run.led.action_log, run.led.deals)
    out = llm_policy.run(CachedLLM(provider, cache, record=False), run.sb, run.led.action_log, idx)
    status = {k: int(v) for k, v in out["status"].value_counts().sort_index().items()}
    res: dict = {
        "provider": provider.name,
        "model_id": provider.model,
        "sampled_decisions": int(len(idx)),
        "status": status,
        "pending": bool(status.get("pending", 0) == len(idx)),
        "command": "make llm",
    }
    ok = out["status"] == "ok"
    if ok.any():
        al = run.led.action_log.iloc[idx[ok.to_numpy()]].reset_index(drop=True)
        recs = out[ok].reset_index(drop=True)
        known = fact_known_at_index(run.led.stage_history, run.led.signals, run.pub, "known_at")
        valid, total = evidence_validity(recs, al["decision_time"], known)
        res["evidence_valid"], res["evidence_total"] = valid, total
        res["served_models"] = sorted(set(out.loc[ok, "served_model"].dropna()))
        res["warning_on_sample"] = {
            "llm": warning_metrics(run.led.deals, run.led.stage_history, al, recs),
        }
        for name in ("naive", "rules"):
            r = run.recs[name].iloc[idx[ok.to_numpy()]].reset_index(drop=True)
            res["warning_on_sample"][name] = warning_metrics(
                run.led.deals, run.led.stage_history, al, r
            )
        res["by_probe"] = llm_by_probe(run, al, recs, probe or {})
    probed = (probe or {}).get("clean_entities") or (probe or {}).get("identified_entities")
    res["clean_subset_pending"] = bool(not ok.any() or not probed)
    return res


def llm_by_probe(run: Run, al: pd.DataFrame, recs: pd.DataFrame, probe: dict) -> dict:
    """The LLM policy's warning score on the clean subset and on identified accounts."""
    masks = split_by_probe(run.led.deals, al["opportunity_id"], probe)
    out = {"decisions": {k: int(v.sum()) for k, v in masks.items()}}
    for part in ("clean", "identified"):
        m = masks[part]
        if m.any():
            out[part] = warning_metrics(
                run.led.deals,
                run.led.stage_history,
                al[m].reset_index(drop=True),
                recs[m].reset_index(drop=True),
            )
    return out


def probe_replay(run: Run) -> dict:
    provider = provider_from_env()
    res = run_probe(provider, run.pub, run.led.accounts, record=False)
    pend = res["identification"]["pending"] + res["recall"]["pending"]
    res.update(
        pending=bool(pend == 2 * res["accounts"]),
        command="make llm",
        provider=provider.name,
        model_id=provider.model,
    )
    return res


# ---- deal replay cards ---------------------------------------------------------------------


def _fact_rows(snap: Snapshot, cited: set[str]) -> list[dict]:
    """The facts a card shows: everything cited, the latest stage record, and current signals."""
    facts = snap.facts
    latest_hist = {}
    for f in facts:
        if f.kind == "crm_opportunity_history":
            latest_hist[f.attribute_or_event] = f
    latest_sig = {}
    for f in facts:
        if f.kind == "crm_signal":
            latest_sig[f.attribute_or_event] = f
    keep = {f.fact_id for f in facts if f.fact_id in cited}
    keep |= {f.fact_id for f in latest_hist.values()}
    keep |= {f.fact_id for f in latest_sig.values()}
    keep |= {
        f.fact_id for f in facts if f.kind == "sec_8k_item" and (snap.as_of - f.known_at).days <= 90
    }
    masked = revenue_change_text(snap)
    rows = []
    for f in sorted(facts, key=lambda x: (x.known_at, x.fact_id)):
        if f.fact_id not in keep:
            continue
        j = f.as_json()
        if f.fact_id in masked:
            j["value"] = masked[f.fact_id]
        j["cited"] = f.fact_id in cited
        j["real"] = f.kind.startswith("sec_")
        rows.append(j)
    return rows


def revenue_change_text(snap: Snapshot) -> dict[str, str]:
    """Revenue facts on a card as a year-over-year change, never in dollars (dollar revenue
    identifies large companies). The prior-year fact is the base of the change."""
    rev = [f for f in snap.facts if f.kind == "sec_xbrl_fact"]
    if len(rev) != 2 or not rev[0].value:
        return {f.fact_id: "value withheld (no prior-year period known)" for f in rev}
    change = 100.0 * (rev[1].value / rev[0].value - 1.0)
    word = "down" if change < 0 else "up"
    return {
        rev[0].fact_id: "prior-year period (the base for the change)",
        rev[1].fact_id: f"{word} {abs(change):.1f}% year over year",
    }


def card_verdict(kind: str, deal: pd.Series, strip: list[dict], t: pd.Timestamp) -> str:
    """One plain sentence: why this card is an early warning, a miss, or a false alarm."""
    out_at = pd.Timestamp(deal["outcome_at"])
    code = expected_flag(deal["outcome"], deal["loss_reason"])
    if kind == "false alarm":
        days = int((out_at - t).days)
        return f"Flagged {days} days before a win, so the flag was a false alarm."
    label = LOSS_REASONS.get(code, str(code))
    first = next((pd.Timestamp(s["t"], tz="UTC") for s in strip if code in s["flags"]), None)
    if kind == "early warning":
        days = int((out_at - t).days)
        return (
            f"{label} flagged {days} days before the loss, ahead of the "
            f"{CARD_LEAD_DAYS}-day cutoff."
        )
    if first is None:
        return f"{label} was never flagged before the loss."
    days = int((out_at.normalize() - first).days)
    return (
        f"{label} first flagged {days} days before the loss, after the "
        f"{CARD_LEAD_DAYS}-day cutoff, so it counts as a miss."
    )


def _card(run: Run, kind: str, opp: str, t: pd.Timestamp, name: str) -> dict:
    led = run.led
    al = led.action_log
    deal = led.deals.set_index("opportunity_id").loc[opp]
    rows = np.flatnonzero((al["opportunity_id"] == opp).to_numpy())
    recs = run.recs[name]
    strip = [
        {
            "t": pd.Timestamp(al.iloc[i]["decision_time"]).strftime("%Y-%m-%d"),
            "flags": list(recs.iloc[i]["flags"]),
            "selected": pd.Timestamp(al.iloc[i]["decision_time"]) == t,
        }
        for i in rows
    ]
    i = int(rows[np.flatnonzero((al.iloc[rows]["decision_time"] == t).to_numpy())[0]])
    rec = recs.iloc[i]
    snap = run.sb.snapshot(opp, t)
    reason = deal["loss_reason"]
    return {
        "kind": kind,
        "policy": name,
        "opportunity_id": opp,
        "account": f"{deal['account_pseudonym']}, SIC {deal['account_sic']}",
        "sic_description": snap.sic_description,
        "decision_time": pd.Timestamp(t).strftime("%Y-%m-%d %H:%M UTC"),
        "facts": _fact_rows(snap, set(c.split("#")[0] for c in rec["cited"]) | set(rec["cited"])),
        "flags": [LOSS_REASONS[c] for c in rec["flags"]],
        "action": ACTIONS[rec["action"]],
        "rep_did": ACTIONS[al.iloc[i]["logged_action"]],
        "rep_probability": float(al.iloc[i]["propensity"]),
        "outcome": deal["outcome"],
        "outcome_reason": LOSS_REASONS.get(reason, "") if isinstance(reason, str) else "",
        "outcome_at": pd.Timestamp(deal["outcome_at"]).strftime("%Y-%m-%d"),
        "days_before_outcome": int((pd.Timestamp(deal["outcome_at"]) - t).days),
        "cutoff": (pd.Timestamp(deal["outcome_at"]) - pd.Timedelta(days=CARD_LEAD_DAYS)).strftime(
            "%Y-%m-%d"
        ),
        "verdict": card_verdict(kind, deal, strip, pd.Timestamp(t)),
        "strip": strip,
    }


def replay_cards(run: Run) -> list[dict]:
    """An early warning, a miss, and a false alarm, chosen by fixed rules from the rules policy."""
    led, name = run.led, "rules"
    h = deal_hits(led.deals, led.action_log, run.recs[name], CARD_LEAD_DAYS)
    al = led.action_log.assign(
        flags=run.recs[name]["flags"].to_numpy(), cited=run.recs[name]["cited"].to_numpy()
    )
    al = al.merge(h[["opportunity_id", "cutoff", "expected", "outcome"]], on="opportunity_id")
    al = al[pd.to_datetime(al["decision_time"], utc=True) <= al["cutoff"]]
    cites_8k = al["cited"].map(lambda c: any(x.startswith("ev_") for x in c))
    cards = []

    # Early warning: a lost deal flagged with its real reason, citing a real filing if any.
    hit = al[
        [isinstance(e, str) and e in f for e, f in zip(al["expected"], al["flags"], strict=True)]
    ]
    hit = hit.assign(real=cites_8k.loc[hit.index]).sort_values(
        ["real", "decision_time"], ascending=[False, True], kind="stable"
    )
    if len(hit):
        r = hit.iloc[0]
        cards.append(_card(run, "early warning", r["opportunity_id"], r["decision_time"], name))

    # Miss: a lost deal never flagged with its reason; the last decision before the cutoff.
    missed = h[(h["outcome"] == OUTCOME_LOST) & h["eligible"] & ~h["hit"]]
    if len(missed):
        opp = missed.sort_values("opportunity_id").iloc[0]["opportunity_id"]
        r = al[al["opportunity_id"] == opp].sort_values("decision_time").iloc[-1]
        cards.append(_card(run, "miss", opp, r["decision_time"], name))

    # False alarm: a won deal flagged before the cutoff, citing a real filing if any.
    fa = al[(al["outcome"] == OUTCOME_WON) & (al["flags"].map(len) > 0)]
    fa = fa.assign(real=cites_8k.loc[fa.index]).sort_values(
        ["real", "decision_time"], ascending=[False, True], kind="stable"
    )
    if len(fa):
        r = fa.iloc[0]
        cards.append(_card(run, "false alarm", r["opportunity_id"], r["decision_time"], name))
    return cards


# ---- everything ----------------------------------------------------------------------------


def compute(seed: int = SEED, pub: PublicData | None = None) -> tuple[dict, Run]:
    pub = pub or load_public()
    cfg = GeneratorConfig(seed=seed)
    run = build_run(cfg, pub)
    advice, qs = advice_panel(run, pub, seed)
    q = qs[cfg.confounding_dial]
    metrics = {
        "seed": seed,
        "taxonomy_version": TAXONOMY_VERSION,
        "generator": generator_summary(run),
        "sampling": sampling_views(run),
        "warning": warning_panel(run),
        "advice": advice,
        "reward_horizon": reward_horizon(run, q, seed),
        "leakage": leakage(run, seed),
        "contamination_probe": probe_replay(run),
        "byo_selfcheck": selfcheck(run.led, pub),
        "cards": replay_cards(run),
    }
    metrics["llm_policy"] = llm_replay(run, seed, metrics["contamination_probe"])
    return _clean(metrics), run
