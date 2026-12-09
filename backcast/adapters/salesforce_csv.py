"""Bring your own export: a Salesforce-style CSV adapter. Local only. Warning score only.

Reads three CSV exports from a local folder:

- Opportunity.csv: Id, AccountId, CreatedDate, and current-value fields;
- OpportunityHistory.csv: OpportunityId, CreatedDate, StageName, Amount, CloseDate,
  Probability, ForecastCategory, PrevAmount, PrevCloseDate (the stage log);
- Task.csv (optional): WhatId, CreatedDate, ActivityDate.

What it does:
1. Rebuilds each opportunity's stage log as of every Monday 09:00 (New York) while it was open
   (ADR-001), keyed on each history row's CreatedDate. A deal's outcome time is the first
   history row of its final closed run, so an edit saved after the close (an Amount fix, say)
   does not move the outcome. Mondays on which the deal stood in a closed stage (before a
   reopen) are not decision points. Closed and won status come from IsClosed and IsWon when the
   export has them, so custom closed-stage labels work; otherwise from the stage names
   "Closed Won" and "Closed Lost".
2. Runs the rules that a stage log alone supports (stall in stage, repeated CloseDate pushes)
   and scores the warning: recall on lost deals at 30 and 60 days, false alarms on won deals,
   by forecast category. With a loss-reason column mapped to the taxonomy, a warning must
   match the reason; without one, any flag counts and the report says so.
3. Prints what cannot be reconstructed as of t: fields with no history (current value only),
   formula and system fields, and history that may be cut off by retention.

The advice score is disabled: an export has no logged recommendation probabilities, so no
estimator can separate the effect of an action from the reasons reps chose it.

Nothing is uploaded or written to the repository. Put exports under data/user/ (gitignored).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from asofkit.schemas import empty_frame
from backcast.calendar import DECISION_HOUR, decision_time, eastern_day, local_times_to_utc
from backcast.policies import rules
from backcast.public import PublicData, revenue_status_timeline
from backcast.scoring.warning import warning_metrics
from backcast.snapshot import SnapshotBuilder
from backcast.taxonomy import (
    CLOSED_LOST,
    CLOSED_WON,
    LOSS_CODES,
    OUTCOME_LOST,
    OUTCOME_OPEN,
    OUTCOME_WON,
)

# A deal the export marks closed (IsClosed) whose history has no closed stage row to date it.
OUTCOME_CLOSED_UNDATED = "closed_undated"

ADVICE_BANNER = "Advice score disabled: no logged recommendation probabilities."
HISTORY_TRACKED = (
    "StageName",
    "Amount",
    "CloseDate",
    "Probability",
    "ForecastCategory",
    "ForecastCategoryName",
)
# Computed by the CRM at read time, or maintained by the system: the export holds today's
# value, never the value at t.
FORMULA_OR_SYSTEM = (
    "ExpectedRevenue",
    "IsClosed",
    "IsWon",
    "FiscalQuarter",
    "FiscalYear",
    "Fiscal",
    "LastActivityDate",
    "LastModifiedDate",
    "LastModifiedById",
    "SystemModstamp",
    "LastViewedDate",
    "LastReferencedDate",
    "HasOpenActivity",
    "HasOverdueTask",
    "HasOpportunityLineItem",
    "LastStageChangeDate",
    "PushCount",
    "Age",
)
IDENTITY = ("Id", "AccountId", "CreatedDate", "CreatedById", "IsDeleted", "Name", "OwnerId")
# ASSUMPTION (unverified; see docs/VERIFICATION.md section 7): the standard field history
# retention window is reported to be 18 to 24 months. Recheck before relying on it.
RETENTION_MONTHS = (18, 24)
REQUIRED_HISTORY = ("OpportunityId", "CreatedDate", "StageName", "CloseDate")


@dataclass
class ByoReport:
    opportunities: int
    history_rows: int
    tasks: int | None
    decisions: int
    outcomes: dict[str, int]
    match: str  # "reason" or "any"
    warning: dict
    rules_used: list[str]
    rules_unavailable: list[str]
    no_history_fields: list[str]
    formula_fields: list[str]
    retention: dict
    notes: list[str] = field(default_factory=list)
    advice: str = ADVICE_BANNER

    def as_dict(self) -> dict:
        return dict(self.__dict__)


def _ts(s: pd.Series, tz: str) -> pd.Series:
    t = pd.to_datetime(s, utc=False, format="mixed")
    if getattr(t.dt, "tz", None) is None:
        t = t.dt.tz_localize(tz)
    return t.dt.tz_convert("UTC").dt.as_unit("us")


def _date(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, format="mixed").dt.date


def read_export(folder: Path) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame | None]:
    folder = Path(folder)
    opp = pd.read_csv(folder / "Opportunity.csv", dtype=str, keep_default_na=False)
    hist = pd.read_csv(folder / "OpportunityHistory.csv", dtype=str, keep_default_na=False)
    task_path = folder / "Task.csv"
    task = pd.read_csv(task_path, dtype=str, keep_default_na=False) if task_path.exists() else None
    missing = [c for c in REQUIRED_HISTORY if c not in hist.columns]
    if missing:
        raise SystemExit(f"OpportunityHistory.csv lacks columns: {', '.join(missing)}")
    for c in ("Id", "CreatedDate"):
        if c not in opp.columns:
            raise SystemExit(f"Opportunity.csv lacks column {c}")
    return opp, hist, task


def _flag(s: pd.Series) -> pd.Series:
    """IsClosed / IsWon as booleans ("true", "1", "yes" in any case)."""
    return s.astype(str).str.strip().str.lower().isin(("true", "1", "yes"))


def closed_labels(opp: pd.DataFrame, last_stage: pd.Series) -> tuple[set[str], set[str]]:
    """(closed stage labels, won stage labels) seen in this export.

    The standard labels always count. With IsClosed / IsWon, the final stage label of every
    deal they mark closed (or won) counts too, which covers custom closed stages.
    """
    closed, won = {CLOSED_WON, CLOSED_LOST}, {CLOSED_WON}
    ids = opp["Id"].to_numpy()
    if "IsClosed" in opp.columns:
        is_closed = _flag(opp["IsClosed"]).to_numpy()
        closed |= {str(x) for x in last_stage.reindex(ids[is_closed]).dropna()}
        if "IsWon" in opp.columns:
            is_won = _flag(opp["IsWon"]).to_numpy() & is_closed
            won |= {str(x) for x in last_stage.reindex(ids[is_won]).dropna()}
    return closed, won


def to_internal(
    opp: pd.DataFrame,
    hist: pd.DataFrame,
    tz: str = "UTC",
    reason_column: str | None = None,
    reason_map: dict[str, str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Map the export to the internal deals and stage_history tables."""

    def num(s: pd.Series) -> pd.Series:
        return pd.to_numeric(s.replace("", np.nan), errors="coerce")

    h = pd.DataFrame(
        {
            "history_id": [f"sfh_{i:07d}" for i in range(len(hist))]
            if "Id" not in hist.columns
            else hist["Id"].to_numpy(),
            "opportunity_id": hist["OpportunityId"].to_numpy(),
            "created_date": _ts(hist["CreatedDate"], tz).to_numpy(),
            "stage_name": hist["StageName"].to_numpy(),
            "amount": num(hist.get("Amount", pd.Series("", index=hist.index))).to_numpy(),
            "close_date": _date(hist["CloseDate"]).to_numpy(),
            "probability": num(hist.get("Probability", pd.Series("", index=hist.index))),
            "forecast_category": hist.get("ForecastCategory", pd.Series("", index=hist.index))
            .replace("", None)
            .to_numpy(),
            "prev_amount": num(hist.get("PrevAmount", pd.Series("", index=hist.index))),
            "prev_close_date": [
                None if not v else pd.Timestamp(v).date()
                for v in hist.get("PrevCloseDate", pd.Series("", index=hist.index))
            ],
            "is_synthetic": False,
        }
    )
    h["created_date"] = pd.to_datetime(h["created_date"], utc=True).dt.as_unit("us")
    h = h[h["opportunity_id"].isin(set(opp["Id"]))]
    h = h.sort_values(["opportunity_id", "created_date"], kind="stable").reset_index(drop=True)
    # PrevCloseDate and PrevAmount exist only from API version 50.0, and rows saved before
    # that release hold nulls (docs/VERIFICATION.md section 8). A blank is filled from the same
    # deal's previous history row, which was saved earlier, so no later value is used.
    g = h.groupby("opportunity_id", sort=False)
    blank = h["prev_close_date"].isna()
    h.loc[blank, "prev_close_date"] = g["close_date"].shift(1)[blank]
    h.loc[h["prev_amount"].isna(), "prev_amount"] = g["amount"].shift(1)[h["prev_amount"].isna()]
    h.attrs["prev_close_date_derived"] = int((blank & h["prev_close_date"].notna()).sum())

    last = h.groupby("opportunity_id").tail(1).set_index("opportunity_id")
    closed, won = closed_labels(opp, last["stage_name"])
    h["closed"] = h["stage_name"].isin(closed)
    h.attrs["custom_closed_labels"] = sorted(closed - {CLOSED_WON, CLOSED_LOST})
    # Custom closed labels are mapped to the standard ones, so the snapshot and the rules see
    # a closed deal as closed.
    custom = h["closed"] & ~h["stage_name"].isin([CLOSED_WON, CLOSED_LOST])
    h.loc[custom, "stage_name"] = np.where(
        h.loc[custom, "stage_name"].isin(won), CLOSED_WON, CLOSED_LOST
    )
    # The outcome time is the first row of the final run of closed rows: later rows in that
    # run are edits saved after the close.
    g = h.groupby("opportunity_id", sort=False)
    run_start = h["closed"] & ~g["closed"].shift(1, fill_value=False).astype(bool)
    run_id = run_start.astype(int).groupby(h["opportunity_id"]).cumsum()
    final_run = h["closed"] & (run_id == run_id.groupby(h["opportunity_id"]).transform("max"))
    deal_ends_closed = h["opportunity_id"].map(last["stage_name"].isin(closed))
    trailing = final_run & deal_ends_closed
    first_closed = h[trailing].groupby("opportunity_id").head(1).set_index("opportunity_id")
    n_runs = run_start.groupby(h["opportunity_id"]).sum()
    ends = last["stage_name"].isin(closed)
    h.attrs["post_close_rows"] = int((trailing & ~run_start).sum())
    h.attrs["reopened"] = int(((n_runs > 1) | ((n_runs >= 1) & ~ends.reindex(n_runs.index))).sum())

    created = _ts(opp["CreatedDate"], tz)
    ends_closed = ends.reindex(opp["Id"]).fillna(False).to_numpy(dtype=bool)
    is_closed = _flag(opp["IsClosed"]).to_numpy() if "IsClosed" in opp.columns else ends_closed
    if "IsWon" in opp.columns:
        is_won = _flag(opp["IsWon"]).to_numpy() & is_closed
    else:
        is_won = (last["stage_name"].reindex(opp["Id"]) == CLOSED_WON).to_numpy() & is_closed
    dated = is_closed & ends_closed
    outcome = np.select(
        [dated & is_won, dated & ~is_won, is_closed & ~ends_closed],
        [OUTCOME_WON, OUTCOME_LOST, OUTCOME_CLOSED_UNDATED],
        default=OUTCOME_OPEN,
    )
    at = pd.to_datetime(first_closed["created_date"].reindex(opp["Id"]).to_numpy(), utc=True)
    reason = np.full(len(opp), None, dtype=object)
    if reason_column:
        raw = opp[reason_column].to_numpy()
        mapped = [(reason_map or {}).get(v) for v in raw]
        reason = np.where(outcome == OUTCOME_LOST, np.array(mapped, dtype=object), None)
    deals = pd.DataFrame(
        {
            "opportunity_id": opp["Id"].to_numpy(),
            "account_entity_id": [f"crm:{a}" for a in opp.get("AccountId", opp["Id"])],
            "account_pseudonym": "Account",
            "account_sic": "",
            "created_at": created.to_numpy(),
            "outcome": outcome,
            "loss_reason": reason,
            "outcome_at": pd.Series(at)
            .where(np.isin(outcome, [OUTCOME_WON, OUTCOME_LOST]))
            .to_numpy(),
            "is_synthetic": False,
        }
    )
    return deals, h


def empty_public() -> PublicData:
    ev = empty_frame("events").assign(fact_id=pd.Series(dtype=str))
    fa = empty_frame("facts").assign(fact_id=pd.Series(dtype=str))
    uni = pd.DataFrame({"cik": pd.Series(dtype=str), "sic_description": pd.Series(dtype=str)})
    return PublicData(uni, empty_frame("entities"), ev, fa, revenue_status_timeline(fa))


def empty_signals() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "signal_id": pd.Series(dtype=str),
            "opportunity_id": pd.Series(dtype=str),
            "signal": pd.Series(dtype=str),
            "value": pd.Series(dtype=float),
            "known_at": pd.Series(dtype="datetime64[us, UTC]"),
            "is_synthetic": pd.Series(dtype=bool),
        }
    )


def calendar_decisions(deals: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Every Monday 09:00 New York after creation and before the outcome (ADR-001), on which
    the deal stood in an open stage.

    Open deals are sampled up to the last history row in the export. A deal that is closed
    but has no closed row to date it gets no decision points.
    """
    end_all = pd.to_datetime(history["created_date"], utc=True).max()
    opps, times = [], []
    for opp, created, out_at, outcome in zip(
        deals["opportunity_id"],
        pd.to_datetime(deals["created_at"], utc=True),
        pd.to_datetime(deals["outcome_at"], utc=True),
        deals["outcome"],
        strict=True,
    ):
        if outcome == OUTCOME_CLOSED_UNDATED:
            continue
        end = out_at if pd.notna(out_at) else end_all
        d0 = int(eastern_day(created))
        first = d0 + (-d0) % 7  # EPOCH is a Monday, so Mondays are multiples of 7
        if decision_time(first) <= created:
            first += 7
        days = np.arange(first, int(eastern_day(end)) + 1, 7)
        t = local_times_to_utc(days, np.full(days.size, DECISION_HOUR * 3600))
        t = t[t < end]
        opps += [opp] * len(t)
        times += list(t)
    out = pd.DataFrame({"opportunity_id": opps, "decision_time": times})
    out["decision_time"] = pd.to_datetime(out["decision_time"], utc=True).dt.as_unit("us")
    return out[~closed_at(out, history)].reset_index(drop=True)


def closed_at(decisions: pd.DataFrame, history: pd.DataFrame) -> np.ndarray:
    """True where the deal's latest stage-log row saved at or before t is a closed stage."""
    if decisions.empty:
        return np.zeros(0, dtype=bool)
    h = history[["opportunity_id", "created_date", "stage_name"]].copy()
    h["created_date"] = pd.to_datetime(h["created_date"], utc=True).dt.as_unit("us")
    left = decisions.reset_index(drop=True).assign(_row=lambda d: np.arange(len(d)))
    left = left.sort_values("decision_time", kind="stable")
    m = pd.merge_asof(
        left,
        h.sort_values("created_date", kind="stable"),
        left_on="decision_time",
        right_on="created_date",
        by="opportunity_id",
        direction="backward",
    ).sort_values("_row")
    return m["stage_name"].isin([CLOSED_WON, CLOSED_LOST]).to_numpy()


def retention_check(opp: pd.DataFrame, history: pd.DataFrame, deals: pd.DataFrame) -> dict:
    export_time = max(
        pd.to_datetime(deals["created_at"], utc=True).max(),
        pd.to_datetime(history["created_date"], utc=True).max(),
    )
    first = history.groupby("opportunity_id")["created_date"].min()
    created = deals.set_index("opportunity_id")["created_at"]
    gap = (first.reindex(created.index) - pd.to_datetime(created, utc=True)).dt.days
    out = {"export_time": export_time.strftime("%Y-%m-%dT%H:%M:%SZ")}
    for months in RETENTION_MONTHS:
        cutoff = export_time - pd.DateOffset(months=months)
        out[f"created_before_{months}m"] = int((pd.to_datetime(created, utc=True) < cutoff).sum())
    out["history_starts_late"] = int((gap > 1).sum())
    out["no_history"] = int(gap.isna().sum())
    return out


def score_export(
    opp: pd.DataFrame,
    hist: pd.DataFrame,
    task: pd.DataFrame | None = None,
    tz: str = "UTC",
    reason_column: str | None = None,
    reason_map: dict[str, str] | None = None,
    extra_formula_fields: tuple[str, ...] = (),
) -> ByoReport:
    deals, h = to_internal(opp, hist, tz, reason_column, reason_map)
    decisions = calendar_decisions(deals, h)
    sb = SnapshotBuilder(deals, h, empty_signals(), empty_public())
    feats = sb.features(decisions)
    recs = rules.decide(feats)
    match = "reason" if reason_column else "any"
    warn = warning_metrics(deals, h, decisions, recs, match=match)
    formula = [c for c in opp.columns if c in FORMULA_OR_SYSTEM or c in extra_formula_fields]
    no_hist = [
        c
        for c in opp.columns
        if c not in HISTORY_TRACKED
        and c not in IDENTITY
        and c not in formula
        and c != reason_column
    ]
    notes = [
        "History rows are keyed on CreatedDate, the time the change was saved.",
        "A history row is written when Amount, Probability, StageName, or CloseDate changes; a "
        "ForecastCategory change on its own shows up only with the next such change.",
        "Deleted and merged records are absent from exports; the backtest cannot see them.",
    ]
    custom = h.attrs.get("custom_closed_labels", [])
    if custom:
        notes.append(
            "Closed stage labels taken from IsClosed and IsWon: " + ", ".join(custom) + "."
        )
    post = h.attrs.get("post_close_rows", 0)
    if post:
        notes.append(
            f"{post} history rows were saved after a deal had closed (edits after the close); "
            "outcomes are dated from the first closed row, not the last row."
        )
    reopened = h.attrs.get("reopened", 0)
    if reopened:
        notes.append(
            f"{reopened} deals were closed and later reopened; Mondays spent closed are not "
            "decision points, and the outcome is the final close."
        )
    undated = int((deals["outcome"] == OUTCOME_CLOSED_UNDATED).sum())
    if undated:
        notes.append(
            f"{undated} deals are closed per IsClosed but no closed stage row is in the "
            "history, so the close cannot be dated; they are left out of the score."
        )
    resolved = int(deals["outcome"].isin([OUTCOME_WON, OUTCOME_LOST]).sum())
    if not resolved:
        notes.append(
            "No deal in this export is closed, so there is nothing to score. Check the "
            "StageName values or include IsClosed and IsWon."
        )
    derived = h.attrs.get("prev_close_date_derived", 0)
    if derived:
        notes.append(
            f"PrevCloseDate was blank on {derived} history rows; it was taken from the previous "
            "history row of the same deal."
        )
    if reason_column:
        notes.append(
            f"Loss reason '{reason_column}' holds today's value; it was usually entered at close."
        )
    else:
        notes.append("No loss-reason column mapped: any flag counts as a warning (match=any).")
    if task is not None:
        notes.append(
            "Task.csv read: tasks are keyed on CreatedDate, not ActivityDate, which can be "
            "backdated. No rule here uses tasks yet."
        )
    used = sorted({r for fired in recs["rules_fired"] for r in fired})
    unavailable = [f"{rid}: {text}" for rid, _, text in rules.RULES if rid not in ("R2b", "R3")]
    return ByoReport(
        opportunities=len(deals),
        history_rows=len(h),
        tasks=None if task is None else len(task),
        decisions=len(decisions),
        outcomes={k: int(v) for k, v in deals["outcome"].value_counts().sort_index().items()},
        match=match,
        warning=warn,
        rules_used=used,
        rules_unavailable=unavailable,
        no_history_fields=no_hist,
        formula_fields=formula,
        retention=retention_check(opp, h, deals),
        notes=notes,
    )


def render(rep: ByoReport) -> str:
    def pct(r: dict) -> str:
        if not r["n"]:
            return "n/a (0 deals)"
        return f"{r['est']:.0%} [{r['lo']:.0%}, {r['hi']:.0%}] ({r['k']}/{r['n']})"

    lines = [
        "backcast: bring your own export (local only)",
        "",
        f"Opportunities: {rep.opportunities}. History rows: {rep.history_rows}. "
        f"Decision points (Mondays 09:00 New York): {rep.decisions}.",
        "Outcomes: " + ", ".join(f"{k} {v}" for k, v in rep.outcomes.items()),
        "",
        f"WARNING SCORE (match={rep.match})",
    ]
    for lead in rep.warning["recall"]:
        lines.append(f"  {lead} days before close:")
        for cat, r in rep.warning["recall"][lead].items():
            fa = rep.warning["false_alarm"][lead][cat]
            lines.append(f"    {cat:<10} recall on lost {pct(r):<32} false alarm on won {pct(fa)}")
    lines += [
        "",
        "Rules that fired: " + (", ".join(rep.rules_used) or "none"),
        "Rules that need data an export does not carry:",
        *[f"  - {r}" for r in rep.rules_unavailable],
        "",
        "CANNOT BE RECONSTRUCTED AS OF t",
        "  Fields with no history (the export holds today's value only):",
        *[f"    - {c}" for c in rep.no_history_fields or ["none"]],
        "  Formula and system fields (computed now, not at t):",
        *[f"    - {c}" for c in rep.formula_fields or ["none"]],
        "  History that may be cut off by retention (standard field history is reported to "
        "keep 18 to 24 months; ASSUMPTION, unverified):",
        *[f"    - {k}: {v}" for k, v in rep.retention.items()],
        "",
        *[f"Note: {n}" for n in rep.notes],
        "",
        rep.advice,
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "folder",
        type=Path,
        help="folder with Opportunity.csv, "
        "OpportunityHistory.csv, optional Task.csv (keep it under data/user/)",
    )
    ap.add_argument("--tz", default="UTC", help="time zone of timestamps without an offset")
    ap.add_argument("--reason-column", default=None, help="Opportunity column with loss reason")
    ap.add_argument(
        "--reason-map",
        type=Path,
        default=None,
        help=f"JSON mapping reason values to taxonomy codes: {', '.join(LOSS_CODES)}",
    )
    ap.add_argument("--formula-fields", default="", help="comma-separated extra formula fields")
    ap.add_argument("--json", type=Path, default=None, help="also write the report as JSON")
    args = ap.parse_args(argv)
    opp, hist, task = read_export(args.folder)
    rmap = json.loads(args.reason_map.read_text("utf-8")) if args.reason_map else None
    rep = score_export(
        opp,
        hist,
        task,
        args.tz,
        args.reason_column,
        rmap,
        tuple(x.strip() for x in args.formula_fields.split(",") if x.strip()),
    )
    print(render(rep))
    if args.json:
        args.json.write_text(json.dumps(rep.as_dict(), indent=2, default=str) + "\n", "utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
