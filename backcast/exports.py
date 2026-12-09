"""Exports for other tools (`make export`). Every file is SYNTHETIC and says so.

- exports/deal_risk_cases.jsonl: one backtest case per resolved deal. Each case is the as-of
  snapshot at one Monday decision point drawn at random (seeded) from the Mondays the deal
  was open, the calendar sampling of ADR-001: the as-of date is never chosen from the
  outcome date. A case holds the facts knowable then (with known_at and source links), the
  expected flags, and the outcome. RESULTS.md reports how far each as-of date sits from the
  outcome.
- exports/null_effect.json: the tool-exposure switch set to zero. Deals at accounts that
  used the tool are compared with deals at accounts that did not, over many seeded runs.
  The true effect is exactly 0; the naive lift is what a touched-versus-untouched
  comparison reports anyway. The lift is RELATIVE: (tool win rate / other win rate) - 1.
- exports/schemas/*.schema.json: JSON Schemas for both files, with a description per field.

Expected flags are a visible-condition proxy, derived by rule and not hand-annotated: a
taxonomy code is expected at t when a condition visible in the snapshot would, by the
generator's hazard formulas, raise that reason's weekly loss hazard to at least twice its
base rate. The generator's own state can differ (a sponsor loss the CRM has not recorded
yet, a budget window that ends between Mondays, the hidden competitor flag), so RESULTS.md
reports the agreement between the proxy and the generator's hazard state at every case.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from backcast.generator.config import DEFAULT_SEED, GeneratorConfig, Hazards
from backcast.generator.ledger import Ledger, generate
from backcast.provenance import git_sha, round_floats
from backcast.public import PublicData, load_public
from backcast.snapshot import SnapshotBuilder
from backcast.taxonomy import OUTCOME_LOST, OUTCOME_SLIPPED, OUTCOME_WON, PROPOSAL, SOLUTION

REPO = Path(__file__).resolve().parents[1]
EXPORTS = REPO / "exports"
SCHEMAS = EXPORTS / "schemas"
CASE_SEED_STREAM = 7  # rng stream for picking each case's Monday
NULL_RUNS = 200
NULL_SEED0 = 1_000_000
OFFICER_RECENT_DAYS = Hazards().unanswered_days
RESOLVED = (OUTCOME_WON, OUTCOME_LOST, OUTCOME_SLIPPED)


# ---- expected flags: a visible-condition proxy for the generator's hazards ------------------


def stall_elevated_days(hz: Hazards) -> float:
    """Days in stage at which the stall hazard alone equals the no-decision base rate."""
    return hz.stall_after_days + 7.0 * hz.no_decision_base / hz.no_decision_stall_per_week


def expected_flags(feat: dict, hz: Hazards) -> list[str]:
    """Taxonomy codes whose generator hazard a visible condition would at least double.

    sponsor: no sponsor at Solution or later (absent hazard), or no sponsor after an officer
      change known within the unanswered window with no new contact (unanswered hazard);
    budget: a budget or priority 8-K known in the window, or a known revenue decline;
    no_decision: Proposal or later with no plan, or stalled long enough to double the base;
    timing_slip: at least one CloseDate push (the push hazard has no base);
    competitor: never (the generator's competitor flag is hidden).
    """
    out = []
    stage = int(feat["stage"])
    no_sponsor = not bool(feat["sponsor"])
    officer = (
        feat["officer_fact"] is not None
        and not math.isnan(feat["officer_days"])
        and feat["officer_days"] <= OFFICER_RECENT_DAYS
        and bool(feat["officer_unanswered"])
    )
    if no_sponsor and (stage >= SOLUTION or officer):
        out.append("sponsor_left_or_absent")
    if feat["budget_fact"] is not None or bool(feat["revenue_decline"]):
        out.append("budget_or_priority_shift")
    if (stage >= PROPOSAL and not bool(feat["plan"])) or (
        feat["days_in_stage"] >= stall_elevated_days(hz)
    ):
        out.append("no_decision")
    if int(feat["pushes"]) >= 1:
        out.append("timing_slip")
    return out


def outcome_label(outcome: str, reason: object) -> str:
    if outcome == OUTCOME_LOST:
        return f"closed_lost:{reason}"
    return outcome


def case_points(led: Ledger) -> pd.DataFrame:
    """One Monday decision point per resolved deal, drawn uniformly (seeded) from the Mondays
    the deal was open. The draw never looks at when or how the deal ended."""
    al = led.action_log.reset_index(drop=True)
    al = al.assign(row=np.arange(len(al)))
    resolved = led.deals.loc[led.deals["outcome"].isin(RESOLVED), "opportunity_id"]
    al = al[al["opportunity_id"].isin(set(resolved))]
    al = al.sort_values(["opportunity_id", "decision_time"], kind="stable")
    rng = np.random.default_rng([led.cfg.seed, CASE_SEED_STREAM])
    picks = []
    for _, g in al.groupby("opportunity_id", sort=True):
        picks.append(g.index[int(rng.integers(0, len(g)))])
    return al.loc[picks].reset_index(drop=True)


def hazard_elevated(led: Ledger, rows: np.ndarray) -> pd.DataFrame:
    """Per logged decision row: is each reason's weekly loss hazard at least twice its base,
    from the generator's own state just before the decision (action effects left out)?"""
    from backcast.generator.sim import take

    hz, ex = led.cfg.hazards, led.exo
    st = take(led.decision_states, rows)
    wk = led.decision_weeks[rows]
    t = ex.mondays[wk]
    acct = st["acct"]
    stage = st["stage"]
    unanswered = (
        (st["sponsor_lost_day"] >= 0)
        & (t - st["sponsor_lost_day"] <= hz.unanswered_days)
        & (st["contacts"] <= st["contacts_at_loss"])
        & ~st["sponsor"]
    )
    h_sp = (
        hz.sponsor_base
        + hz.sponsor_absent * (~st["sponsor"] & (stage >= SOLUTION))
        + hz.sponsor_unanswered * unanswered
    )
    h_bu = (
        hz.budget_base
        + hz.budget_event * ex.budget_hazard[acct, wk]
        + hz.budget_revenue * ex.rev_hazard[acct, wk]
    )
    h_co = hz.competitor_base + hz.competitor_present * st["comp"]
    stall_weeks = np.clip((t - st["stage_day"] - hz.stall_after_days) / 7.0, 0.0, None)
    h_nd = (
        hz.no_decision_base
        + hz.no_decision_no_plan * ((stage >= PROPOSAL) & ~st["mapp"])
        + hz.no_decision_stall_per_week * stall_weeks
    )
    h_ts = hz.timing_per_push * st["pushes"]
    return pd.DataFrame(
        {
            "sponsor_left_or_absent": h_sp >= 2 * hz.sponsor_base,
            "budget_or_priority_shift": h_bu >= 2 * hz.budget_base,
            "competitor": h_co >= 2 * hz.competitor_base,
            "no_decision": h_nd >= 2 * hz.no_decision_base,
            "timing_slip": h_ts > 0,  # no base hazard: any push raises it
        }
    )


def flag_agreement(expected: list[list[str]], elevated: pd.DataFrame) -> dict:
    """Per code: cases where the proxy and the generator's hazard state agree or differ."""
    out = {}
    for code in elevated.columns:
        exp = np.array([code in e for e in expected], dtype=bool)
        el = elevated[code].to_numpy(dtype=bool)
        out[code] = {
            "both": int((exp & el).sum()),
            "expected_not_elevated": int((exp & ~el).sum()),
            "elevated_not_expected": int((~exp & el).sum()),
            "neither": int((~exp & ~el).sum()),
        }
    return out


def deal_risk_cases(led: Ledger, pub: PublicData, pts: pd.DataFrame | None = None) -> list[dict]:
    sb = SnapshotBuilder(led.deals, led.stage_history, led.signals, pub)
    pts = case_points(led) if pts is None else pts
    feats = sb.features(pts[["opportunity_id", "decision_time"]])
    deals = led.deals.set_index("opportunity_id")
    hz = led.cfg.hazards
    cases = []
    for j, (_, p) in enumerate(pts.iterrows()):
        snap = sb.snapshot(p["opportunity_id"], p["decision_time"])
        d = deals.loc[p["opportunity_id"]]
        cases.append(
            {
                "case_id": f"{led.cfg.seed}-{p['opportunity_id']}-"
                f"{pd.Timestamp(p['decision_time']).strftime('%Y%m%d')}",
                "as_of": pd.Timestamp(p["decision_time"]).strftime("%Y-%m-%dT%H:%M:%SZ"),
                "account_pseudonym": d["account_pseudonym"],
                "cik": d["account_entity_id"].split(":", 1)[1],
                "facts": [f.as_json() for f in snap.facts],
                "expected_flags": expected_flags(feats.iloc[j].to_dict(), hz),
                "outcome": outcome_label(d["outcome"], d["loss_reason"]),
                "is_synthetic": True,
            }
        )
    return cases


# ---- null effect ---------------------------------------------------------------------------


def naive_lift(led: Ledger) -> float:
    d = led.deals[led.deals["outcome"].isin(RESOLVED)]
    tool = d["account_entity_id"].map(led.accounts.set_index("entity_id")["tool_exposed"])
    won = d["outcome"] == OUTCOME_WON
    a, b = won[tool].mean(), won[~tool].mean()
    return float(a / b - 1.0) if b > 0 else float("nan")


def null_effect(
    pub: PublicData, n_runs: int = NULL_RUNS, seed0: int = NULL_SEED0
) -> tuple[dict, dict]:
    """The contract document (exactly the agreed keys) and run-level detail for RESULTS.md."""
    cfg = GeneratorConfig(tool_exposure_switch=False)
    lifts = np.array([naive_lift(generate(cfg.with_(seed=seed0 + i), pub)) for i in range(n_runs)])
    lifts = lifts[np.isfinite(lifts)]
    lo, hi = np.quantile(lifts, [0.025, 0.975])
    params = cfg.summary()
    params.pop("seed")
    params.update(
        seeds=f"{seed0} to {seed0 + n_runs - 1}",
        lift_definition=(
            "RELATIVE lift, not a difference in win rates: the win rate of resolved deals "
            "(won, lost, or slipped) at tool-exposed accounts divided by the win rate at other "
            "accounts, minus 1, per run; the reported value is the mean over runs. 0.33 means "
            "tool-exposed accounts won 33% more often in relative terms, not 33 percentage "
            "points more"
        ),
        lift_unit="relative (ratio minus 1); 0.2 means +20%",
        interval_definition="2.5th and 97.5th percentiles of the per-run lift across runs",
        exposure="tool use is assigned per account, more often to healthier accounts "
        "(confounding_dial times tool_dial_strength on the log-odds scale)",
    )
    doc = {
        "generator_git_sha": git_sha(),
        "seed": seed0,
        "params": params,
        "true_effect": 0,
        "naive_touched_vs_untouched_lift": float(lifts.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "n_accounts": int(len(pub.universe)),
        "n_runs": int(lifts.size),
        "is_synthetic": True,
        "label": "SYNTHETIC",
    }
    detail = {
        "runs_with_positive_lift": int((lifts > 0).sum()),
        "median_lift": float(np.median(lifts)),
    }
    return doc, detail


# ---- schemas -------------------------------------------------------------------------------

ISO_Z = "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z$"
REASON_ENUM = [
    "sponsor_left_or_absent",
    "budget_or_priority_shift",
    "competitor",
    "no_decision",
    "timing_slip",
]

FACT_SCHEMA = {
    "type": "object",
    "description": "One fact as it was knowable at as_of (or later, for trap checks).",
    "required": ["fact_id", "kind", "attribute_or_event", "value", "known_at", "source_url"],
    "additionalProperties": False,
    "properties": {
        "fact_id": {"type": "string", "minLength": 1, "description": "Stable fact id."},
        "kind": {
            "type": "string",
            "enum": ["crm_opportunity_history", "crm_signal", "sec_8k_item", "sec_xbrl_fact"],
            "description": "crm_* facts are SYNTHETIC; sec_* facts are real SEC EDGAR data.",
        },
        "attribute_or_event": {"type": "string", "description": "Field or event name."},
        "value": {
            "type": ["string", "number", "integer", "boolean", "null"],
            "description": "Value at known_at. Revenue is an index (prior-year period = 100).",
        },
        "known_at": {
            "type": "string",
            "pattern": ISO_Z,
            "description": "UTC time the fact became knowable (SEC acceptance time, after-hours "
            "rule applied; CRM save time).",
        },
        "source_url": {
            "type": "string",
            "pattern": "^(https://www\\.sec\\.gov/|synthetic://)",
            "description": "sec.gov link for real facts; synthetic:// for SYNTHETIC ones.",
        },
    },
}

CASE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://example.invalid/backcast/deal_risk_case.schema.json",
    "title": "backcast deal risk case (one JSON object per line, SYNTHETIC)",
    "description": (
        "One backtest case per resolved SYNTHETIC deal, at one Monday decision point drawn at "
        "random from the Mondays the deal was open (ADR-001 calendar sampling; the as-of date "
        "is never chosen from the outcome). Every deal, signal, and outcome is SYNTHETIC; "
        "accounts are real SEC filers shown as pseudonyms. The file name carries no SYNTHETIC "
        "suffix because downstream readers depend on it; every record says is_synthetic."
    ),
    "type": "object",
    "required": [
        "case_id",
        "as_of",
        "account_pseudonym",
        "cik",
        "facts",
        "expected_flags",
        "outcome",
        "is_synthetic",
    ],
    "additionalProperties": False,
    "properties": {
        "case_id": {"type": "string", "description": "seed-opportunity-yyyymmdd."},
        "as_of": {
            "type": "string",
            "pattern": ISO_Z,
            "description": "Decision time t (Monday 09:00 New York, in UTC).",
        },
        "account_pseudonym": {
            "type": "string",
            "pattern": "^Acct-\\d{2}$",
            "description": "Masked account name. Reversible by design through cik.",
        },
        "cik": {
            "type": "string",
            "pattern": "^\\d{10}$",
            "description": (
                "SEC CIK of the real filer behind the pseudonym, so public facts can be "
                "re-fetched. The pseudonym is reversible by design. The deal and its outcome "
                "are fictional and say nothing about this company."
            ),
        },
        "facts": {
            "type": "array",
            "items": FACT_SCHEMA,
            "description": "The as-of snapshot: every fact knowable at as_of.",
        },
        "expected_flags": {
            "type": "array",
            "uniqueItems": True,
            "items": {"type": "string", "enum": REASON_ENUM},
            "description": (
                "Derived by rule, not hand-labeled: a visible-condition proxy for the SYNTHETIC "
                "generator's hazards. A code is expected when a condition visible in facts "
                "would raise that reason's weekly loss hazard to at least twice its base rate. "
                "competitor is never expected (the generator's competitor flag is hidden). "
                "RESULTS.md reports agreement with the generator's own hazard state."
            ),
        },
        "outcome": {
            "type": "string",
            "pattern": "^(closed_won|slipped_out_of_period|closed_lost:(sponsor_left_or_absent|"
            "budget_or_priority_shift|competitor|no_decision|timing_slip))$",
            "description": "SYNTHETIC outcome, with the loss reason for a lost deal.",
        },
        "is_synthetic": {"const": True, "description": "Always true."},
    },
}

NULL_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://example.invalid/backcast/null_effect.schema.json",
    "title": "backcast null effect (SYNTHETIC)",
    "description": (
        "With the tool-exposure switch off (true effect 0), the lift a naive touched-versus-"
        "untouched comparison still reports, over many seeded SYNTHETIC runs. The file name "
        "carries no SYNTHETIC suffix because downstream readers depend on it; label says so."
    ),
    "type": "object",
    "required": [
        "generator_git_sha",
        "seed",
        "params",
        "true_effect",
        "naive_touched_vs_untouched_lift",
        "ci_low",
        "ci_high",
        "n_accounts",
        "n_runs",
        "is_synthetic",
        "label",
    ],
    "additionalProperties": False,
    "properties": {
        "generator_git_sha": {
            "type": "string",
            "description": "backcast commit the generator ran from.",
        },
        "seed": {"type": "integer", "description": "Seed of the first run."},
        "params": {
            "type": "object",
            "description": (
                "Generator settings, plus lift_definition, lift_unit, and interval_definition "
                "in words."
            ),
            "properties": {
                "lift_definition": {"type": "string"},
                "lift_unit": {"type": "string"},
                "interval_definition": {"type": "string"},
            },
        },
        "true_effect": {"const": 0, "description": "The tool's true effect: exactly zero."},
        "naive_touched_vs_untouched_lift": {
            "type": "number",
            "description": (
                "RELATIVE lift, not an absolute difference: the mean over runs of (win rate "
                "at tool-exposed accounts / win rate at other accounts) - 1. 0.33 means "
                "tool-exposed accounts won 33% more often in relative terms, not 33 "
                "percentage points more."
            ),
        },
        "ci_low": {
            "type": "number",
            "description": "2.5th percentile of the per-run relative lift across runs.",
        },
        "ci_high": {
            "type": "number",
            "description": "97.5th percentile of the per-run relative lift across runs.",
        },
        "n_accounts": {"type": "integer", "minimum": 1, "description": "Accounts per run."},
        "n_runs": {"type": "integer", "minimum": 1, "description": "Seeded runs."},
        "is_synthetic": {"const": True, "description": "Always true."},
        "label": {"const": "SYNTHETIC", "description": "Honesty label."},
    },
}


def _dump(obj: object) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def build(pub: PublicData | None = None, seed: int = DEFAULT_SEED) -> tuple[dict, dict]:
    """(file path relative to exports/ -> text, summary for metrics.json). Writes nothing."""
    pub = pub or load_public()
    led = generate(GeneratorConfig(seed=seed), pub)
    pts = case_points(led)
    cases = round_floats(deal_risk_cases(led, pub, pts))
    ne, ne_detail = null_effect(pub)
    ne, ne_detail = round_floats(ne), round_floats(ne_detail)
    files = {
        "deal_risk_cases.jsonl": "".join(
            json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n" for c in cases
        ),
        "null_effect.json": _dump(ne),
        "schemas/deal_risk_case.schema.json": _dump(CASE_SCHEMA),
        "schemas/null_effect.schema.json": _dump(NULL_SCHEMA),
    }
    flags = pd.Series([f for c in cases for f in c["expected_flags"]]).value_counts()
    outcome_at = pts["opportunity_id"].map(led.deals.set_index("opportunity_id")["outcome_at"])
    days = (
        pd.to_datetime(outcome_at, utc=True) - pd.to_datetime(pts["decision_time"], utc=True)
    ).dt.total_seconds() / 86400.0
    elevated = hazard_elevated(led, pts["row"].to_numpy())
    summary = {
        "cases": len(cases),
        "cases_by_outcome": pd.Series([c["outcome"] for c in cases]).value_counts().to_dict(),
        "expected_flags": {k: int(v) for k, v in flags.sort_index().items()},
        "days_to_outcome": {
            "min": float(days.min()),
            "median": float(days.median()),
            "max": float(days.max()),
            "at_least_60": int((days >= 60).sum()),
        },
        "expected_flags_agreement": flag_agreement([c["expected_flags"] for c in cases], elevated),
        "null_effect": ne,
        "null_effect_detail": ne_detail,
    }
    return files, summary


def write(pub: PublicData | None = None, out: Path = EXPORTS, seed: int = DEFAULT_SEED) -> dict:
    files, summary = build(pub, seed)
    for rel, text in files.items():
        path = out / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, "utf-8")
    return summary


def main() -> int:
    s = write()
    print(
        f"wrote exports/: {s['cases']} cases; null effect lift "
        f"{s['null_effect']['naive_touched_vs_untouched_lift']:.3f} "
        f"[{s['null_effect']['ci_low']:.3f}, {s['null_effect']['ci_high']:.3f}]"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
