"""What every policy returns, and the evidence-validity check.

A recommendation is two claims kept apart:
- the warning: risk flags from the loss taxonomy (DRAFT v0.1), each citing fact ids;
- the advice: one action from the action list (DRAFT v0.1).

Policies return one row per decision with columns:
    flags         list of taxonomy codes, in taxonomy order
    flag_facts    dict code -> list of cited fact ids
    action        action code
    cited         every cited fact id (flags and action)
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from backcast.public import PublicData
from backcast.taxonomy import LOSS_CODES

POLICY_COLUMNS = ["flags", "flag_facts", "action", "cited"]

# Display names. (c) is pending until an LLM run exists.
POLICY_NAMES = {
    "naive": "(a) Copy what preceded wins",
    "rules": "(b) Transparent rules",
    "llm": "(c) LLM on the masked snapshot",
}


def ordered(codes: Iterable[str]) -> list[str]:
    s = set(codes)
    return [c for c in LOSS_CODES if c in s]


def fact_known_at_index(
    stage_history: pd.DataFrame, signals: pd.DataFrame, pub: PublicData, time_key: str
) -> dict[str, pd.Timestamp]:
    """fact id -> the time it became known, for every fact a policy may cite.

    For 8-K items under time_key="event_time" the index still holds the real known_at: the
    check asks whether a citation was knowable, whatever the pipeline believed.
    """
    idx: dict[str, pd.Timestamp] = {}
    for hid, t in zip(stage_history["history_id"], stage_history["created_date"], strict=True):
        idx[hid] = t
    for sid, t in zip(signals["signal_id"], signals["known_at"], strict=True):
        idx[sid] = t
    for fid, t in zip(pub.events["fact_id"], pub.events["known_at"], strict=True):
        idx[fid] = t
    for fid, t in zip(pub.facts["fact_id"], pub.facts["known_at"], strict=True):
        idx[fid] = t
    return idx


def evidence_validity(
    recs: pd.DataFrame, times: pd.Series, known_at: dict[str, pd.Timestamp]
) -> tuple[int, int]:
    """(valid, total) cited fact ids: a citation is valid if the fact exists and was known at t.

    Row ids of the stage log are cited per field ("sh_...#StageName"); the field suffix is
    ignored for the lookup.
    """
    valid = total = 0
    for cited, t in zip(recs["cited"], pd.to_datetime(times, utc=True), strict=True):
        for fid in cited:
            total += 1
            k = known_at.get(fid.split("#", 1)[0])
            if k is not None and pd.Timestamp(k) <= t:
                valid += 1
    return valid, total


def empty_output(n: int) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "flags": [[] for _ in range(n)],
            "flag_facts": [{} for _ in range(n)],
            "action": np.full(n, "no_action", dtype=object),
            "cited": [[] for _ in range(n)],
        }
    )
