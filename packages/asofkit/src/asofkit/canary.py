"""Future-dated canaries: plant facts and events that must never reach a consumer.

Each canary sits just after a decision time t: known_at = t + lead. Its event_time or
period_end is before t, which is the trap. A pipeline that filters on the event date or the
period end, instead of on known_at, lets the canary through. Every canary carries a unique
token (CANARY-<hex>) in its accession and source_url, so it can be found in a snapshot, a
prompt string, a JSON payload, or a model response.
"""

from __future__ import annotations

import datetime as dt
import random
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any

import pandas as pd

from asofkit.schemas import COLUMNS
from asofkit.timeutil import to_utc

TOKEN_PREFIX = "CANARY-"
DEFAULT_LEAD = pd.Timedelta(seconds=1)


@dataclass(frozen=True)
class Canary:
    token: str
    table: str
    entity_id: str
    decision_time: pd.Timestamp
    known_at: pd.Timestamp


@dataclass(frozen=True)
class CanaryLeak:
    token: str
    where: str


@dataclass(frozen=True)
class CanaryReport:
    planted: int
    leaked: list[CanaryLeak]
    reachable_after_known_at: int

    @property
    def ok(self) -> bool:
        """No leaks, and every canary is visible once its known_at passes (not vacuous)."""
        return not self.leaked and self.reachable_after_known_at == self.planted


def make_canaries(
    entity_ids: Iterable[str],
    decision_times: Iterable[object],
    *,
    lead: pd.Timedelta = DEFAULT_LEAD,
    seed: int = 0,
) -> tuple[list[Canary], pd.DataFrame, pd.DataFrame]:
    """Build one fact canary and one event canary per (entity, decision time).

    Returns (canaries, facts_frame, events_frame). The frames match the store schemas and
    are marked is_synthetic = true.
    """
    rng = random.Random(seed)
    canaries: list[Canary] = []
    facts: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []
    times = [to_utc(t) for t in decision_times]
    for entity_id in entity_ids:
        for t in times:
            known_at = t + lead
            past: dt.date = (t - pd.Timedelta(days=30)).date()
            for table in ("facts", "events"):
                token = f"{TOKEN_PREFIX}{rng.getrandbits(64):016x}"
                canaries.append(Canary(token, table, entity_id, t, known_at))
                common = {
                    "entity_id": entity_id,
                    "known_at": known_at,
                    "accession": token,
                    "source_url": f"canary://{token}",
                    "retrieved_at": known_at,
                    "is_synthetic": True,
                }
                if table == "facts":
                    facts.append(
                        {
                            **common,
                            "attribute": "canary",
                            "period_start": None,
                            "period_end": past,
                            "value": float(rng.randint(1, 10**9)),
                            "unit": "USD",
                            "method": "canary (future-dated test row)",
                            "as_of_safe": True,
                        }
                    )
                else:
                    events.append(
                        {
                            **common,
                            "event_type": "canary",
                            "item_code": None,
                            "event_time": past,
                        }
                    )
    facts_df = pd.DataFrame(facts, columns=COLUMNS["facts"])
    events_df = pd.DataFrame(events, columns=COLUMNS["events"])
    return canaries, facts_df, events_df


def plant_canaries(store: Any, facts_df: pd.DataFrame, events_df: pd.DataFrame) -> int:
    """Append canary rows to an AsOfStore. Returns the number of rows written."""
    return store.append("facts", facts_df) + store.append("events", events_df)


def _walk(obj: Any, path: str) -> Iterable[tuple[str, str]]:
    if obj is None:
        return
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, bytes):
        yield path, obj.decode("utf-8", errors="replace")
    elif isinstance(obj, pd.DataFrame):
        for col in obj.columns:
            for i, v in enumerate(obj[col].tolist()):
                yield from _walk(v, f"{path}[{i}].{col}")
    elif isinstance(obj, pd.Series):
        for i, v in enumerate(obj.tolist()):
            yield from _walk(v, f"{path}[{i}]")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            yield from _walk(k, f"{path}.<key>")
            yield from _walk(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for i, v in enumerate(obj):
            yield from _walk(v, f"{path}[{i}]")
    elif hasattr(obj, "__dataclass_fields__"):
        for name in obj.__dataclass_fields__:
            yield from _walk(getattr(obj, name), f"{path}.{name}")
    else:
        yield path, str(obj)


def find_canary_leaks(obj: Any, canaries: Iterable[Canary]) -> list[CanaryLeak]:
    """Report every canary token that appears anywhere inside obj.

    obj may be a string (a prompt or a model response), bytes, a DataFrame, an AsOfView,
    or any nesting of dicts, lists, and dataclasses.
    """
    tokens = {c.token for c in canaries}
    leaks: list[CanaryLeak] = []
    seen: set[tuple[str, str]] = set()
    for where, text in _walk(obj, "$"):
        if TOKEN_PREFIX not in text:
            continue
        for token in tokens:
            if token in text and (token, where) not in seen:
                seen.add((token, where))
                leaks.append(CanaryLeak(token, where))
    return leaks


def check_store_canaries(store: Any, canaries: list[Canary]) -> CanaryReport:
    """Query the store at each canary's decision time and report any canary that is visible.

    Also confirms each canary becomes visible at its own known_at, so a store that returns
    nothing at all cannot pass.
    """
    leaked: list[CanaryLeak] = []
    reachable = 0
    by_key: dict[tuple[str, pd.Timestamp], list[Canary]] = {}
    for c in canaries:
        by_key.setdefault((c.entity_id, c.decision_time), []).append(c)
    for (entity_id, t), group in by_key.items():
        view = store.asof(entity_id, t, include_unsafe=True)
        leaked.extend(find_canary_leaks(view, group))
        later = store.asof(entity_id, group[0].known_at)
        found = {leak.token for leak in find_canary_leaks(later, group)}
        reachable += sum(1 for c in group if c.token in found)
    return CanaryReport(planted=len(canaries), leaked=leaked, reachable_after_known_at=reachable)
