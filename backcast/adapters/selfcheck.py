"""Adapter self-check on a SYNTHETIC export written from the generated ledger.

The ledger is written out as Salesforce-style CSVs (with formula and current-value columns a
real export carries), read back through the adapter, and scored. Two comparisons:

- round trip: the adapter's warning score equals the in-memory score on the same stage log
  with the same (stage-log-only) inputs;
- what an export loses: the full rules policy (signals and real filings) against the
  stage-log-only rules on the same deals.

The files go to a temporary folder outside the repository and are deleted afterwards.
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import pandas as pd

from backcast.adapters.salesforce_csv import (
    calendar_decisions,
    empty_public,
    empty_signals,
    read_export,
    score_export,
)
from backcast.generator.ledger import Ledger
from backcast.policies import rules
from backcast.public import PublicData
from backcast.scoring.warning import warning_metrics
from backcast.snapshot import SnapshotBuilder
from backcast.taxonomy import LOSS_REASONS, OUTCOME_SLIPPED

REASON_COLUMN = "Loss_Reason__c"


def _z(ts: pd.Series) -> pd.Series:
    return pd.to_datetime(ts, utc=True).dt.strftime("%Y-%m-%dT%H:%M:%S.000Z")


def write_export(led: Ledger, folder: Path) -> dict[str, str]:
    """Write Opportunity.csv, OpportunityHistory.csv, Task.csv. Returns the reason map."""
    folder.mkdir(parents=True, exist_ok=True)
    h = led.stage_history
    last = h.groupby("opportunity_id").tail(1).set_index("opportunity_id")
    d = led.deals.set_index("opportunity_id")
    stage = last["stage_name"].reindex(d.index)
    opp = pd.DataFrame(
        {
            "Id": d.index,
            "AccountId": d["account_pseudonym"].to_numpy(),
            "Name": [f"SYNTHETIC deal {o}" for o in d.index],
            "CreatedDate": _z(d["created_at"]).to_numpy(),
            "StageName": stage.to_numpy(),
            "Amount": last["amount"].reindex(d.index).to_numpy(),
            "CloseDate": last["close_date"].reindex(d.index).astype(str).to_numpy(),
            "Probability": last["probability"].reindex(d.index).to_numpy(),
            "ForecastCategoryName": last["forecast_category"].reindex(d.index).to_numpy(),
            "IsClosed": stage.isin(["Closed Won", "Closed Lost"]).to_numpy(),
            "IsWon": (stage == "Closed Won").to_numpy(),
            "ExpectedRevenue": (last["amount"] * last["probability"] / 100.0)
            .reindex(d.index)
            .to_numpy(),
            "FiscalQuarter": pd.to_datetime(
                last["close_date"].reindex(d.index).astype(str)
            ).dt.quarter.to_numpy(),
            "LastActivityDate": "",
            "Type": "New Business",
            "LeadSource": "SYNTHETIC",
            "NextStep": "",
            REASON_COLUMN: [
                LOSS_REASONS.get(r, "") if isinstance(r, str) else "" for r in d["loss_reason"]
            ],
        }
    )
    hist = pd.DataFrame(
        {
            "Id": h["history_id"],
            "OpportunityId": h["opportunity_id"],
            "CreatedDate": _z(h["created_date"]),
            "StageName": h["stage_name"],
            "Amount": h["amount"],
            "CloseDate": h["close_date"].astype(str),
            "Probability": h["probability"],
            "ForecastCategory": h["forecast_category"],
            "PrevAmount": h["prev_amount"],
            "PrevCloseDate": [
                str(x) if x is not None and x == x else "" for x in h["prev_close_date"]
            ],
            "ExpectedRevenue": h["amount"] * h["probability"] / 100.0,
        }
    )
    sig = led.signals[led.signals["signal"] == "contacts_engaged"]
    task = pd.DataFrame(
        {
            "Id": [f"TSK-{i:06d}" for i in range(len(sig))],
            "WhatId": sig["opportunity_id"].to_numpy(),
            "Subject": "SYNTHETIC meeting",
            "CreatedDate": _z(sig["known_at"]).to_numpy(),
            "ActivityDate": pd.to_datetime(sig["known_at"], utc=True).dt.date.astype(str),
        }
    )
    opp.to_csv(folder / "Opportunity.csv", index=False)
    hist.to_csv(folder / "OpportunityHistory.csv", index=False)
    task.to_csv(folder / "Task.csv", index=False)
    return {label: code for code, label in LOSS_REASONS.items()}


def _counts(w: dict) -> dict:
    return {
        part: {
            lead: {c: (r["k"], r["n"]) for c, r in cats.items()} for lead, cats in w[part].items()
        }
        for part in ("recall", "false_alarm")
    }


def selfcheck(led: Ledger, pub: PublicData, seed: int) -> dict:
    with tempfile.TemporaryDirectory(prefix="backcast_byo_") as tmp:
        folder = Path(tmp)
        rmap = write_export(led, folder)
        opp, hist, task = read_export(folder)
        rep = score_export(opp, hist, task, "UTC", REASON_COLUMN, rmap, seed=seed)

    # In-memory reference on the same inputs. A slipped deal has no closing record in the
    # stage log, so an export shows it as open; the reference does the same.
    deals = led.deals.copy()
    slipped = deals["outcome"] == OUTCOME_SLIPPED
    deals.loc[slipped, ["outcome", "loss_reason"]] = ["open_at_horizon", None]
    deals.loc[slipped, "outcome_at"] = pd.NaT
    dec = calendar_decisions(deals, led.stage_history)
    sb = SnapshotBuilder(deals, led.stage_history, empty_signals(), empty_public())
    ref_recs = rules.decide(sb.features(dec))
    ref = warning_metrics(deals, led.stage_history, dec, ref_recs, seed)

    full_sb = SnapshotBuilder(deals, led.stage_history, led.signals, pub)
    full = warning_metrics(deals, led.stage_history, dec, rules.decide(full_sb.features(dec)), seed)
    return {
        "report": rep.as_dict(),
        "round_trip_identical": _counts(rep.warning) == _counts(ref),
        "decisions_match": int(rep.decisions) == len(dec),
        "export_only_recall_60": rep.warning["recall"]["60"]["All"],
        "full_rules_recall_60": full["recall"]["60"]["All"],
        "export_only_false_alarm_60": rep.warning["false_alarm"]["60"]["All"],
        "full_rules_false_alarm_60": full["false_alarm"]["60"]["All"],
    }
