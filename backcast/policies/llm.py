"""Policy (c): an LLM reads the masked as-of snapshot and returns structured output.

Status: implemented, pending run. `make results` reads only the cache in cache/llm and prints
"pending run" until `make llm` has filled it. Nothing here is model output until then.

What the model sees: one snapshot with the account name masked ("Acct-14, SIC 3674"), no
sec.gov links or accession numbers (they carry the filer's CIK), and revenue shown as an
index (prior-year period = 100) instead of dollar amounts, which identify large companies.
Masking reduces model memory of real companies; it does not remove it. The contamination
probe (leakage/contamination_probe.py) measures what the model already knows.

What it returns (validated with pydantic): risk flags from the taxonomy with cited fact ids,
one action, the fact ids behind the action, and what would change the recommendation. Every
cited fact id must be in the snapshot (evidence validity, which must read 100%).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, ValidationError

from backcast.calendar import iso
from backcast.llm.client import (
    CACHE_DIR,
    CachedLLM,
    JsonlCache,
    LLMConfigError,
    LLMRequest,
    provider_from_env,
)
from backcast.policies.base import POLICY_COLUMNS, ordered
from backcast.snapshot import Snapshot, SnapshotBuilder, revenue_index_text
from backcast.taxonomy import (
    ACTION_CODES,
    ACTIONS,
    LOSS_CODES,
    OUTCOME_LOST,
    OUTCOME_SLIPPED,
    OUTCOME_WON,
)

N_DECISIONS = 300
SAMPLE_SEED = 7
CACHE_FILE = "llm_policy.jsonl"
SCHEMA_NAME = "deal_recommendation"

LossCode = Literal[
    "sponsor_left_or_absent",
    "budget_or_priority_shift",
    "competitor",
    "no_decision",
    "timing_slip",
]
ActionCode = Literal[
    "multi_thread_new_executive",
    "send_executive_briefing",
    "propose_business_case",
    "agree_mutual_action_plan",
    "no_action",
]


class RiskFlag(BaseModel):
    model_config = ConfigDict(extra="forbid")
    code: LossCode
    fact_ids: list[str]


class LLMRecommendation(BaseModel):
    model_config = ConfigDict(extra="forbid")
    risk_flags: list[RiskFlag]
    action: ActionCode
    action_fact_ids: list[str]
    what_would_change: str


# Written by hand (no $ref) so every provider's structured-output mode accepts it. A test
# keeps it in step with the pydantic model.
OUTPUT_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "risk_flags": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "enum": list(LOSS_CODES)},
                    "fact_ids": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["code", "fact_ids"],
                "additionalProperties": False,
            },
        },
        "action": {"type": "string", "enum": list(ACTION_CODES)},
        "action_fact_ids": {"type": "array", "items": {"type": "string"}},
        "what_would_change": {"type": "string"},
    },
    "required": ["risk_flags", "action", "action_fact_ids", "what_would_change"],
    "additionalProperties": False,
}

REASON_HINTS = {
    "sponsor_left_or_absent": "the executive sponsor left, is absent, or was not replaced",
    "budget_or_priority_shift": "the buyer's budget or priorities moved",
    "competitor": "a competitor won the deal",
    "no_decision": "the buyer did not decide",
    "timing_slip": "the deal kept slipping in time",
}

SYSTEM_PROMPT = "\n".join(
    [
        "You review one enterprise software opportunity at a past decision time. You see only "
        "what was knowable at that time: the CRM stage history, deal signals, and public SEC "
        "filings about the buying account. The account name is masked.",
        "",
        "Return JSON with:",
        "- risk_flags: reasons this deal could be lost, from the list below, each with the "
        "fact_ids that support it. Return an empty list when the snapshot supports no flag.",
        *[f"  {c}: {REASON_HINTS[c]}" for c in LOSS_CODES],
        "- action: exactly one of:",
        *[f"  {a}: {ACTIONS[a]}" for a in ACTION_CODES],
        "- action_fact_ids: the fact_ids that justify the action.",
        "- what_would_change: one sentence naming the fact that would change the recommendation.",
        "",
        "Cite only fact_ids that appear in the snapshot. Use nothing you may know about any "
        "real company.",
    ]
)


def render_snapshot(snap: Snapshot) -> str:
    """The masked prompt text for one snapshot. No names, links, or accession numbers."""
    lines = [
        f"Account: {snap.account_pseudonym} (SIC {snap.account_sic}, {snap.sic_description}). "
        "Name masked.",
        f"Decision time: {iso(snap.as_of)}",
        "",
        "Facts known at the decision time (fact_id | known_at | kind | attribute | value):",
    ]
    masked = revenue_index_text(snap)
    for f in sorted(snap.facts, key=lambda x: (x.known_at, x.fact_id)):
        value = masked.get(f.fact_id, f.value)
        lines.append(
            f"- {f.fact_id} | {iso(f.known_at)} | {f.kind} | {f.attribute_or_event} | {value}"
        )
    return "\n".join(lines)


def build_request(snap: Snapshot) -> LLMRequest:
    return LLMRequest(
        system=SYSTEM_PROMPT,
        user=render_snapshot(snap),
        schema=OUTPUT_SCHEMA,
        schema_name=SCHEMA_NAME,
    )


def parse(text: str) -> tuple[LLMRecommendation | None, str]:
    try:
        return LLMRecommendation.model_validate(json.loads(text)), "ok"
    except json.JSONDecodeError:
        return None, "invalid_json"
    except ValidationError:
        return None, "schema_error"


def to_row(rec: LLMRecommendation) -> dict:
    facts: dict[str, list[str]] = {}
    for fl in rec.risk_flags:
        lst = facts.setdefault(fl.code, [])
        lst.extend(x for x in fl.fact_ids if x not in lst)
    cited = sorted({*rec.action_fact_ids, *(x for v in facts.values() for x in v)})
    return {"flags": ordered(facts), "flag_facts": facts, "action": rec.action, "cited": cited}


def sample_decisions(
    action_log: pd.DataFrame, deals: pd.DataFrame, n: int = N_DECISIONS, seed: int = SAMPLE_SEED
) -> np.ndarray:
    """Row indices of the decision points the LLM policy is run on (deals with an outcome)."""
    done = deals.loc[
        deals["outcome"].isin([OUTCOME_WON, OUTCOME_LOST, OUTCOME_SLIPPED]), "opportunity_id"
    ]
    pool = np.flatnonzero(action_log["opportunity_id"].isin(set(done)).to_numpy())
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(pool, size=min(n, pool.size), replace=False))


def run(
    llm: CachedLLM, builder: SnapshotBuilder, action_log: pd.DataFrame, idx: np.ndarray
) -> pd.DataFrame:
    """Recommendations for the sampled decisions. status 'pending' means not in the cache."""
    rows = []
    for i in idx:
        d = action_log.iloc[int(i)]
        snap = builder.snapshot(d["opportunity_id"], d["decision_time"])
        rec = llm.complete(build_request(snap))
        row = {
            "i": int(i),
            "status": "pending",
            "flags": [],
            "flag_facts": {},
            "action": "no_action",
            "cited": [],
            "unknown_citations": 0,
        }
        if rec is not None:
            if rec.get("stop_reason") == "refusal":
                row["status"] = "refusal"
            elif rec.get("stop_reason") in ("max_tokens", "length"):
                row["status"] = "truncated"
            else:
                parsed, status = parse(rec["response_text"])
                row["status"] = status
                if parsed is not None:
                    row.update(to_row(parsed))
                    ids = snap.fact_ids()
                    row["unknown_citations"] = sum(1 for c in row["cited"] if c not in ids)
            row["served_model"] = rec.get("served_model")
        rows.append(row)
    return pd.DataFrame(
        rows, columns=["i", "status", *POLICY_COLUMNS, "unknown_citations", "served_model"]
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run policy (c) and fill cache/llm (network).")
    ap.add_argument("--record", action="store_true", help="call the provider on cache misses")
    ap.add_argument("--provider", default=None, help="anthropic or openai_compatible")
    args = ap.parse_args(argv)
    if not args.record:
        print("refusing to run without --record: this calls a paid API")
        return 2
    # Check credentials before building anything, so a missing key fails in a second with
    # one plain line, and nothing is called or written.
    try:
        provider = provider_from_env(args.provider)
        problem = provider.credentials_error()
    except LLMConfigError as exc:
        problem = str(exc)
    if problem:
        print(f"make llm needs credentials: {problem}. Nothing was called or written.")
        return 2
    from backcast.generator.ledger import generate
    from backcast.public import load_public

    pub = load_public()
    led = generate(pub=pub)
    builder = SnapshotBuilder(led.deals, led.stage_history, led.signals, pub)
    llm = CachedLLM(provider, JsonlCache(CACHE_DIR / CACHE_FILE), record=True)
    idx = sample_decisions(led.action_log, led.deals)
    out = run(llm, builder, led.action_log, idx)
    print(out["status"].value_counts().to_string())
    from backcast.leakage.contamination_probe import run_probe

    probe = run_probe(llm.provider, pub, accounts=led.accounts, record=True)
    print(f"contamination probe: {probe}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
