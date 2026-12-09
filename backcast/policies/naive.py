"""Policy (a): copy what preceded wins. The method raw CRM logs invite.

At decision time t it looks only at deals whose outcome was recorded by t, and at the actions
reps logged on them. For the current deal's cell (stage, sponsor present, mutual action plan
present):
- advice: the action with the highest win rate among logged decisions in that cell;
- warning: if most logged decisions in the cell belonged to deals that did not win, flag the
  loss reason seen most often there.

It is associational by design. Under confounding (reps act more on healthy deals) the actions
that "preceded wins" look better than they are, which is what the advice panel measures.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from backcast.policies.base import POLICY_COLUMNS
from backcast.taxonomy import ACTION_CODES, OUTCOME_LOST, OUTCOME_SLIPPED, OUTCOME_WON

MIN_CELL = 20  # logged decisions in a cell before it is used for a warning
MIN_ACTION = 10  # logged decisions for an action in a cell before it is recommended
LOSS_RATE_FLAG = 0.5


def cell_of(features: pd.DataFrame) -> pd.Series:
    return (
        features["stage"].astype(str)
        + "|"
        + features["sponsor"].astype(int).astype(str)
        + "|"
        + features["plan"].astype(int).astype(str)
    )


def decide(
    features: pd.DataFrame,
    decision_times: pd.Series,
    train_features: pd.DataFrame,
    train_log: pd.DataFrame,
    deals: pd.DataFrame,
) -> pd.DataFrame:
    """Recommend for each row of `features`, learning only from deals closed by its time.

    train_features and train_log are aligned: the features and the logged action of every
    logged decision. deals supplies each deal's outcome and when it became known.
    """
    t_all = pd.to_datetime(decision_times, utc=True).reset_index(drop=True)
    cells = cell_of(features).reset_index(drop=True)
    d = deals.set_index("opportunity_id")
    tr = pd.DataFrame(
        {
            "cell": cell_of(train_features).to_numpy(),
            "action": train_log["logged_action"].to_numpy(),
            "opp": train_log["opportunity_id"].to_numpy(),
        }
    )
    tr["outcome"] = d.loc[tr["opp"], "outcome"].to_numpy()
    tr["reason"] = d.loc[tr["opp"], "loss_reason"].to_numpy()
    tr["reason"] = np.where(tr["outcome"] == OUTCOME_SLIPPED, "timing_slip", tr["reason"])
    tr["known"] = pd.to_datetime(d.loc[tr["opp"], "outcome_at"].to_numpy(), utc=True)
    tr = tr[tr["outcome"].isin([OUTCOME_WON, OUTCOME_LOST, OUTCOME_SLIPPED])]
    tr = tr.assign(won=(tr["outcome"] == OUTCOME_WON).astype(float))

    flags: list[list[str]] = [[] for _ in range(len(features))]
    facts: list[dict[str, list[str]]] = [{} for _ in range(len(features))]
    actions = np.full(len(features), "no_action", dtype=object)
    for t in sorted(t_all.unique()):
        rows = np.flatnonzero((t_all == t).to_numpy())
        seen = tr[tr["known"] <= t]  # outcomes recorded by t, nothing later
        if seen.empty:
            continue
        by_cell = seen.groupby("cell")
        n_cell = by_cell.size()
        win_cell = by_cell["won"].mean()
        reason_mode = (
            seen[seen["won"] == 0]
            .groupby("cell")["reason"]
            .agg(lambda s: s.value_counts().sort_index().idxmax())
        )
        by_ca = seen.groupby(["cell", "action"])["won"].agg(["mean", "size"])
        by_ca = by_ca[by_ca["size"] >= MIN_ACTION]
        for i in rows:
            c = cells[i]
            if c in by_ca.index.get_level_values(0):
                opts = by_ca.loc[c]
                best = opts["mean"].max()
                top = [a for a in ACTION_CODES if a in opts.index and opts.at[a, "mean"] == best]
                actions[i] = top[0]
            if n_cell.get(c, 0) >= MIN_CELL and 1.0 - win_cell[c] >= LOSS_RATE_FLAG:
                code = reason_mode.get(c)
                if isinstance(code, str):
                    f = features.iloc[i]
                    cited = [x for x in (f["stage_fact"], f["sponsor_fact"], f["plan_fact"]) if x]
                    flags[i] = [code]
                    facts[i] = {code: cited}
    cited = [sorted({c for v in fd.values() for c in v}) for fd in facts]
    return pd.DataFrame(
        {"flags": flags, "flag_facts": facts, "action": actions, "cited": cited},
        columns=POLICY_COLUMNS,
    )
