"""The real public layer: SEC 8-K items and XBRL facts, and signals derived from them.

Everything here is keyed on known_at (when the public could first read the filing), never on
the event date or the period end. Derived signals:

- officer change: an 8-K Item 5.02 row. The item code alone cannot tell a departure from an
  appointment or a compensation change, so it is treated as a possible sponsor shock.
- budget or priority event: an 8-K Item 1.01 (material agreement), 2.01 (completed
  acquisition or disposition), or 2.05 (exit or disposal costs) known in the last 90 days.
- revenue decline: the most recently known revenue period is at least 5% below the same
  period a year earlier, both values as known at the time.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from asofkit import AsOfStore, with_row_ids
from backcast.data.build import FILES

REPO = Path(__file__).resolve().parents[1]
PUBLIC = REPO / "data" / "public"

SPONSOR_ITEMS: tuple[str, ...] = ("5.02",)
BUDGET_ITEMS: tuple[str, ...] = ("1.01", "2.01", "2.05")
BUDGET_WINDOW_DAYS = 90  # ASSUMPTION
REVENUE_DECLINE_THRESHOLD = -0.05  # ASSUMPTION: a 5% year-over-year drop
QUARTER_DAYS = (80, 100)
YEAR_DAYS = (350, 380)


@dataclass
class PublicData:
    universe: pd.DataFrame
    entities: pd.DataFrame
    events: pd.DataFrame  # asofkit events table plus fact_id
    facts: pd.DataFrame  # asofkit facts table (XBRL) plus fact_id
    revenue: pd.DataFrame = field(default_factory=pd.DataFrame)  # revenue status timeline
    data_dir: Path = PUBLIC

    def store(self) -> AsOfStore:
        return AsOfStore.from_parquet(
            events=self.data_dir / FILES["events"],
            facts=self.data_dir / FILES["facts"],
            entities=self.data_dir / FILES["entities"],
        )


def load_public(data_dir: Path = PUBLIC, events: pd.DataFrame | None = None) -> PublicData:
    """Load the committed public data. `events` replaces the 8-K table (time-shuffle check)."""
    universe = pd.read_csv(data_dir / FILES["universe"], dtype=str, keep_default_na=False)
    entities = pd.read_parquet(data_dir / FILES["entities"])
    ev = pd.read_parquet(data_dir / FILES["events"]) if events is None else events.copy()
    if "fact_id" not in ev.columns:
        ev = with_row_ids("events", ev, "fact_id")
    facts = with_row_ids("facts", pd.read_parquet(data_dir / FILES["facts"]), "fact_id")
    pub = PublicData(universe, entities, ev, facts, data_dir=data_dir)
    pub.revenue = revenue_status_timeline(facts)
    return pub


def _period_class(df: pd.DataFrame) -> pd.Series:
    start = pd.to_datetime(df["period_start"])
    end = pd.to_datetime(df["period_end"])
    days = (end - start).dt.days
    cls = pd.Series(pd.NA, index=df.index, dtype="string")
    cls[(days >= QUARTER_DAYS[0]) & (days <= QUARTER_DAYS[1])] = "Q"
    cls[(days >= YEAR_DAYS[0]) & (days <= YEAR_DAYS[1])] = "FY"
    return cls


def revenue_status(known: pd.DataFrame, threshold: float = REVENUE_DECLINE_THRESHOLD) -> dict:
    """Revenue trend from the revenue rows of one entity that are known at some time.

    `known` holds asofkit facts rows (attribute revenue) with fact_id, all with known_at at or
    before the time in question. Returns the most recent period, its year-ago comparison, and
    whether it is a decline.
    """
    empty = {
        "period_end": None,
        "period_class": None,
        "yoy": float("nan"),
        "decline": False,
        "cur_fact_id": None,
        "prior_fact_id": None,
    }
    if known.empty:
        return empty
    k = known.assign(cls=_period_class(known)).dropna(subset=["cls"])
    if k.empty:
        return empty
    k = k.sort_values(["known_at", "accession"], kind="stable")
    latest = k.groupby(["period_start", "period_end", "cls"], sort=False).tail(1).copy()
    latest["pe"] = pd.to_datetime(latest["period_end"])
    latest["q_first"] = (latest["cls"] != "Q").astype(int)
    cur = latest.sort_values(["pe", "q_first"], ascending=[False, True], kind="stable").iloc[0]
    same = latest[latest["cls"] == cur["cls"]]
    gap = (cur["pe"] - same["pe"]).dt.days
    prior = same[(gap >= 355) & (gap <= 375)]
    out = dict(empty)
    out.update(
        period_end=cur["period_end"],
        period_class=str(cur["cls"]),
        cur_fact_id=cur["fact_id"],
    )
    if not prior.empty:
        p = prior.assign(dist=(gap[prior.index] - 365).abs()).sort_values("dist").iloc[0]
        if p["value"] > 0:
            yoy = float(cur["value"]) / float(p["value"]) - 1.0
            out.update(yoy=yoy, decline=bool(yoy <= threshold), prior_fact_id=p["fact_id"])
    return out


def revenue_status_timeline(facts: pd.DataFrame) -> pd.DataFrame:
    """Revenue status per entity, recomputed at every known_at where revenue rows arrive.

    The status in force at time t is the last row with known_at <= t (an as-of lookup).
    """
    rev = facts[(facts["attribute"] == "revenue") & facts["as_of_safe"]]
    rev = rev[rev["known_at"].notna()]
    rows = []
    for entity_id, g in rev.groupby("entity_id", sort=True):
        g = g.sort_values(["known_at", "accession"], kind="stable")
        for k in g["known_at"].drop_duplicates():
            st = revenue_status(g[g["known_at"] <= k])
            rows.append({"entity_id": entity_id, "known_at": k, **st})
    cols = [
        "entity_id",
        "known_at",
        "period_end",
        "period_class",
        "yoy",
        "decline",
        "cur_fact_id",
        "prior_fact_id",
    ]
    out = pd.DataFrame(rows, columns=cols)
    out["decline"] = out["decline"].astype(bool)
    out["yoy"] = out["yoy"].astype(float)
    return out.sort_values(["entity_id", "known_at"], kind="stable").reset_index(drop=True)


def events_of(events: pd.DataFrame, items: tuple[str, ...]) -> pd.DataFrame:
    return events[events["item_code"].isin(items)].sort_values(
        ["entity_id", "known_at", "accession"], kind="stable"
    )


def account_index(universe: pd.DataFrame) -> dict[str, int]:
    """entity_id -> row index, in universe order."""
    return {f"cik:{int(c):010d}": i for i, c in enumerate(universe["cik"])}


def asof_lookup(times: np.ndarray, keys: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Index of the last key <= t for each t (keys sorted ascending); -1 when none."""
    return np.searchsorted(keys, t, side="right") - 1
