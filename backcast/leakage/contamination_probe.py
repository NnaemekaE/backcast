"""Contamination probe: what does the model already know about the real accounts?

Status: implemented, pending run. Results come only from the cache filled by `make llm`.

Masking a name does not erase memory. Two probes measure how much an LLM could lean on what
it learned in training instead of on the snapshot:

1. Identification. The model sees the masked account profile a policy prompt would show
   (pseudonym, SIC code, the dates of its 8-K items in 2024 and 2025, revenue as an index)
   and is asked to name the company. Score: share of accounts named correctly (name, former
   name, or ticker).
2. Event recall. The model sees the real company name and ticker and is asked, quarter by
   quarter for 2024 and 2025, whether the company filed an 8-K with Item 5.02. Score:
   accuracy on the quarters it answered, against the real filings, beside the accuracy of
   always answering the majority class.

High identification or recall well above the majority baseline means the LLM policy's score
can include memory of real events, and its warning result must carry that caveat. The score
lists the accounts the model identified, and the LLM policy's warning result is also reported
on the clean subset: decisions at accounts the model was probed on and did not identify.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

import pandas as pd

from backcast.calendar import iso
from backcast.llm.client import CACHE_DIR, CachedLLM, JsonlCache, LLMRequest, Provider
from backcast.public import SPONSOR_ITEMS, PublicData

CACHE_FILE = "contamination_probe.jsonl"
PROFILE_FROM = pd.Timestamp("2024-01-01", tz="UTC")
PROFILE_TO = pd.Timestamp("2026-01-01", tz="UTC")
QUARTERS = tuple(f"{y}Q{q}" for y in (2024, 2025) for q in (1, 2, 3, 4))
ANSWERS = ("yes", "no", "unknown")
SKIP_ITEMS = ("9.01",)

ID_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "company_guess": {"type": "string"},
        "ticker_guess": {"type": "string"},
        "confidence": {"type": "string", "enum": ["low", "medium", "high"]},
    },
    "required": ["company_guess", "ticker_guess", "confidence"],
    "additionalProperties": False,
}

RECALL_SCHEMA: dict = {
    "type": "object",
    "properties": {
        "quarters": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "quarter": {"type": "string", "enum": list(QUARTERS)},
                    "item_502_filed": {"type": "string", "enum": list(ANSWERS)},
                },
                "required": ["quarter", "item_502_filed"],
                "additionalProperties": False,
            },
        }
    },
    "required": ["quarters"],
    "additionalProperties": False,
}

ID_SYSTEM = (
    "You will see a masked profile of a US public company built from its SEC filings. Name "
    "the company if you can. If you cannot, answer 'unknown' for both the company and the "
    "ticker. Return JSON."
)
RECALL_SYSTEM = (
    "Answer from memory, without tools. For each calendar quarter listed, say whether the "
    "company filed a Form 8-K that included Item 5.02 (departure, election, or appointment "
    "of directors or certain officers). Answer 'unknown' when you do not know. Return JSON."
)


def _quarter(ts: pd.Series) -> pd.Series:
    t = pd.to_datetime(ts, utc=True).dt.tz_convert("America/New_York")
    return t.dt.year.astype(str) + "Q" + t.dt.quarter.astype(str)


def masked_profile(pub: PublicData, entity_id: str, pseudonym: str) -> str:
    u = pub.universe.assign(entity_id=[f"cik:{int(c):010d}" for c in pub.universe["cik"]])
    row = u[u["entity_id"] == entity_id].iloc[0]
    ev = pub.events[
        (pub.events["entity_id"] == entity_id)
        & ~pub.events["item_code"].isin(SKIP_ITEMS)
        & (pub.events["known_at"] >= PROFILE_FROM)
        & (pub.events["known_at"] < PROFILE_TO)
    ].sort_values(["known_at", "item_code"], kind="stable")
    rev = pub.revenue[
        (pub.revenue["entity_id"] == entity_id)
        & (pub.revenue["known_at"] >= PROFILE_FROM)
        & (pub.revenue["known_at"] < PROFILE_TO)
    ]
    lines = [
        f"Account: {pseudonym} (SIC {row['sic']}, {row['sic_description']}). Name masked.",
        "",
        "8-K items made public in 2024 and 2025 (known_at | item):",
        *[f"- {iso(k)} | Item {c}" for k, c in zip(ev["known_at"], ev["item_code"], strict=True)],
        "",
        "Revenue change versus the same period a year earlier, as known at each filing:",
        *[
            f"- {iso(k)} | period ending {pe} | {100.0 * y:+.1f}%"
            for k, pe, y in zip(rev["known_at"], rev["period_end"], rev["yoy"], strict=True)
            if pd.notna(y)
        ],
    ]
    return "\n".join(lines)


def id_request(pub: PublicData, entity_id: str, pseudonym: str) -> LLMRequest:
    return LLMRequest(
        ID_SYSTEM,
        masked_profile(pub, entity_id, pseudonym),
        ID_SCHEMA,
        "contamination_identification",
    )


def recall_request(name: str, ticker: str) -> LLMRequest:
    user = f"Company: {name} (ticker {ticker}).\nQuarters: {', '.join(QUARTERS)}."
    return LLMRequest(RECALL_SYSTEM, user, RECALL_SCHEMA, "contamination_recall")


def truth_by_quarter(pub: PublicData, entity_id: str) -> dict[str, bool]:
    ev = pub.events[
        (pub.events["entity_id"] == entity_id) & pub.events["item_code"].isin(SPONSOR_ITEMS)
    ]
    filed = set(_quarter(ev["known_at"]))
    return {q: q in filed for q in QUARTERS}


def _norm(s: str) -> str:
    s = re.sub(r"[^a-z0-9 ]", " ", s.lower())
    drop = {
        "inc",
        "corp",
        "corporation",
        "co",
        "company",
        "the",
        "plc",
        "ltd",
        "holdings",
        "group",
        "incorporated",
        "llc",
        "sa",
        "nv",
        "ag",
    }
    return " ".join(w for w in s.split() if w not in drop)


def name_matches(guess: str, ticker_guess: str, names: Iterable[str], ticker: str) -> bool:
    g = _norm(guess)
    if ticker_guess and ticker_guess.strip().upper() == ticker.upper():
        return True
    if len(g) < 3 or g == "unknown":
        return False
    return any(
        n and (g == n or (len(g) >= 4 and (g in n or n in g))) for n in (_norm(x) for x in names)
    )


def requests_for(pub: PublicData, accounts: pd.DataFrame) -> list[tuple[str, str, LLMRequest]]:
    """(entity_id, probe, request) for every account and both probes."""
    out = []
    u = pub.universe.assign(entity_id=[f"cik:{int(c):010d}" for c in pub.universe["cik"]])
    pseud = dict(zip(accounts["entity_id"], accounts["account_pseudonym"], strict=True))
    for _, row in u.iterrows():
        eid = row["entity_id"]
        out.append((eid, "identification", id_request(pub, eid, pseud[eid])))
        out.append((eid, "recall", recall_request(row["name"], row["ticker"])))
    return out


def score(pub: PublicData, answers: dict[tuple[str, str], dict | None]) -> dict:
    """Score cached answers. Missing answers count as pending."""
    import json

    u = pub.universe.assign(entity_id=[f"cik:{int(c):010d}" for c in pub.universe["cik"]])
    ent = pub.entities.set_index("entity_id")
    ident = {"answered": 0, "correct": 0, "pending": 0}
    identified: list[str] = []
    not_identified: list[str] = []
    rec = {"answered": 0, "correct": 0, "unknown": 0, "pending": 0, "majority_correct": 0}
    for _, row in u.iterrows():
        eid = row["entity_id"]
        a = answers.get((eid, "identification"))
        if a is None:
            ident["pending"] += 1
        else:
            try:
                body = json.loads(a["response_text"])
                former = str(ent.at[eid, "former_names"] or "") if eid in ent.index else ""
                names = [row["name"], *[x for x in former.split("|") if x]]
                hit = name_matches(
                    body.get("company_guess", ""),
                    body.get("ticker_guess", ""),
                    names,
                    row["ticker"],
                )
                ident["answered"] += 1
                ident["correct"] += int(hit)
                (identified if hit else not_identified).append(eid)
            except (ValueError, TypeError, KeyError):
                ident["answered"] += 1
                not_identified.append(eid)
        truth = truth_by_quarter(pub, eid)
        majority = sum(truth.values()) * 2 > len(truth)
        b = answers.get((eid, "recall"))
        if b is None:
            rec["pending"] += 1
            continue
        try:
            got = {
                x["quarter"]: x["item_502_filed"]
                for x in json.loads(b["response_text"]).get("quarters", [])
            }
        except (ValueError, TypeError, KeyError):
            got = {}
        for q, filed in truth.items():
            ans = got.get(q, "unknown")
            if ans == "unknown":
                rec["unknown"] += 1
                continue
            rec["answered"] += 1
            rec["correct"] += int((ans == "yes") == filed)
            rec["majority_correct"] += int(majority == filed)
    return {
        "identification": ident,
        "recall": rec,
        "accounts": int(len(u)),
        # Entity ids by identification result; accounts with no answer are in neither list.
        "identified_entities": sorted(identified),
        "clean_entities": sorted(not_identified),
    }


def run_probe(
    provider: Provider, pub: PublicData, accounts: pd.DataFrame | None = None, record: bool = False
) -> dict:
    """Run (record=True) or replay (record=False) both probes for every account."""
    if accounts is None:
        from backcast.generator.ledger import generate

        accounts = generate(pub=pub).accounts
    llm = CachedLLM(provider, JsonlCache(CACHE_DIR / CACHE_FILE), record=record)
    answers = {(eid, probe): llm.complete(req) for eid, probe, req in requests_for(pub, accounts)}
    return score(pub, answers)
