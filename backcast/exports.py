"""Exports for other tools (`make export`). Every file is SYNTHETIC and says so.

- exports/deal_risk_cases.jsonl: one backtest case per resolved deal. Each case is the as-of
  snapshot at the last Monday decision point at least 60 days before the outcome: the facts
  knowable then (with known_at and source links), the flags expected by construction, and
  the outcome.
- exports/null_effect.json: the tool-exposure switch set to zero. Deals at accounts that
  used the tool are compared with deals at accounts that did not, over many seeded runs.
  The true effect is exactly 0; the naive lift is what a touched-versus-untouched
  comparison reports anyway.
- exports/schemas/*.schema.json: JSON Schemas for both files.

Expected flags are known by construction, not hand-annotated: a taxonomy code is expected at
t when a condition visible in the snapshot raises that reason's weekly loss hazard in the
generator to at least twice its base rate (see DATA_CARD.md).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

from backcast.generator.config import DEFAULT_SEED, GeneratorConfig, Hazards
from backcast.generator.ledger import Ledger, generate
from backcast.provenance import git_sha
from backcast.public import PublicData, load_public
from backcast.snapshot import SnapshotBuilder
from backcast.taxonomy import OUTCOME_LOST, OUTCOME_SLIPPED, OUTCOME_WON, PROPOSAL, SOLUTION

REPO = Path(__file__).resolve().parents[1]
EXPORTS = REPO / "exports"
SCHEMAS = EXPORTS / "schemas"
CASE_LEAD_DAYS = 60
NULL_RUNS = 200
NULL_SEED0 = 1_000_000
OFFICER_RECENT_DAYS = Hazards().unanswered_days
RESOLVED = (OUTCOME_WON, OUTCOME_LOST, OUTCOME_SLIPPED)


# ---- expected flags, known by construction -------------------------------------------------


def stall_elevated_days(hz: Hazards) -> float:
    """Days in stage at which the stall hazard alone equals the no-decision base rate."""
    return hz.stall_after_days + 7.0 * hz.no_decision_base / hz.no_decision_stall_per_week


def expected_flags(feat: dict, hz: Hazards) -> list[str]:
    """Taxonomy codes whose generator hazard is at least doubled by a visible condition.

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


def case_points(led: Ledger, lead_days: int = CASE_LEAD_DAYS) -> pd.DataFrame:
    """The last decision at least lead_days before each resolved deal's outcome."""
    al = led.action_log.reset_index().rename(columns={"index": "row"})
    d = led.deals[led.deals["outcome"].isin(RESOLVED)][["opportunity_id", "outcome_at"]]
    al = al.merge(d, on="opportunity_id")
    cutoff = pd.to_datetime(al["outcome_at"], utc=True) - pd.Timedelta(days=lead_days)
    al = al[pd.to_datetime(al["decision_time"], utc=True) <= cutoff]
    return al.sort_values(["opportunity_id", "decision_time"]).groupby("opportunity_id").tail(1)


def deal_risk_cases(led: Ledger, pub: PublicData) -> list[dict]:
    sb = SnapshotBuilder(led.deals, led.stage_history, led.signals, pub)
    pts = case_points(led)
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
            "win rate of resolved deals (won, lost, or slipped) at tool-exposed accounts "
            "divided by the win rate at other accounts, minus 1, per run; the reported value "
            "is the mean over runs"
        ),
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

FACT_SCHEMA = {
    "type": "object",
    "required": ["fact_id", "kind", "attribute_or_event", "value", "known_at", "source_url"],
    "additionalProperties": False,
    "properties": {
        "fact_id": {"type": "string", "minLength": 1},
        "kind": {
            "type": "string",
            "enum": ["crm_opportunity_history", "crm_signal", "sec_8k_item", "sec_xbrl_fact"],
        },
        "attribute_or_event": {"type": "string"},
        "value": {"type": ["string", "number", "integer", "boolean", "null"]},
        "known_at": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z$"},
        "source_url": {"type": "string", "pattern": "^(https://www\\.sec\\.gov/|synthetic://)"},
    },
}

CASE_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://example.invalid/backcast/deal_risk_case.schema.json",
    "title": "backcast deal risk case (one JSON object per line, SYNTHETIC)",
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
        "case_id": {"type": "string"},
        "as_of": {"type": "string", "pattern": "^\\d{4}-\\d{2}-\\d{2}T\\d{2}:\\d{2}:\\d{2}Z$"},
        "account_pseudonym": {"type": "string", "pattern": "^Acct-\\d{2}$"},
        "cik": {"type": "string", "pattern": "^\\d{10}$"},
        "facts": {"type": "array", "items": FACT_SCHEMA},
        "expected_flags": {
            "type": "array",
            "uniqueItems": True,
            "items": {
                "type": "string",
                "enum": [
                    "sponsor_left_or_absent",
                    "budget_or_priority_shift",
                    "competitor",
                    "no_decision",
                    "timing_slip",
                ],
            },
        },
        "outcome": {
            "type": "string",
            "pattern": "^(closed_won|slipped_out_of_period|closed_lost:(sponsor_left_or_absent|"
            "budget_or_priority_shift|competitor|no_decision|timing_slip))$",
        },
        "is_synthetic": {"const": True},
    },
}

NULL_SCHEMA = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://example.invalid/backcast/null_effect.schema.json",
    "title": "backcast null effect (SYNTHETIC)",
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
        "generator_git_sha": {"type": "string"},
        "seed": {"type": "integer"},
        "params": {"type": "object"},
        "true_effect": {"const": 0},
        "naive_touched_vs_untouched_lift": {"type": "number"},
        "ci_low": {"type": "number"},
        "ci_high": {"type": "number"},
        "n_accounts": {"type": "integer", "minimum": 1},
        "n_runs": {"type": "integer", "minimum": 1},
        "is_synthetic": {"const": True},
        "label": {"const": "SYNTHETIC"},
    },
}


def _dump(obj: object) -> str:
    return json.dumps(obj, indent=2, ensure_ascii=False) + "\n"


def write(pub: PublicData | None = None, out: Path = EXPORTS, seed: int = DEFAULT_SEED) -> dict:
    pub = pub or load_public()
    led = generate(GeneratorConfig(seed=seed), pub)
    (out / "schemas").mkdir(parents=True, exist_ok=True)
    cases = deal_risk_cases(led, pub)
    with (out / "deal_risk_cases.jsonl").open("w", encoding="utf-8") as fh:
        for c in cases:
            fh.write(json.dumps(c, ensure_ascii=False, separators=(",", ":")) + "\n")
    ne, ne_detail = null_effect(pub)
    (out / "null_effect.json").write_text(_dump(ne), "utf-8")
    (out / "schemas" / "deal_risk_case.schema.json").write_text(_dump(CASE_SCHEMA), "utf-8")
    (out / "schemas" / "null_effect.schema.json").write_text(_dump(NULL_SCHEMA), "utf-8")
    flags = pd.Series([f for c in cases for f in c["expected_flags"]]).value_counts()
    return {
        "cases": len(cases),
        "cases_by_outcome": pd.Series([c["outcome"] for c in cases]).value_counts().to_dict(),
        "expected_flags": {k: int(v) for k, v in flags.sort_index().items()},
        "null_effect": ne,
        "null_effect_detail": ne_detail,
    }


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
