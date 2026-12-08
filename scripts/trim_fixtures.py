"""Trim real cached SEC responses into the small JSON fixtures used by asofkit's tests.

Run after `make data` has filled cache/sec:

    uv run python scripts/trim_fixtures.py

Every value in a fixture is copied from a real response. Trimming only removes rows, keys,
and concepts. The selection below is explicit so the fixtures can be regenerated.
"""

from __future__ import annotations

import json
from pathlib import Path

from asofkit import EdgarClient

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "packages" / "asofkit" / "tests" / "fixtures"

KEEP_TOP = (
    "cik",
    "entityType",
    "sic",
    "sicDescription",
    "name",
    "tickers",
    "exchanges",
    "lei",
    "category",
    "fiscalYearEnd",
    "stateOfIncorporation",
    "addresses",
    "formerNames",
)

# Procter & Gamble (CIK 80424): `recent` does not reach 2022-01-01, so a paged file is needed.
PG_RECENT_ACCESSIONS = (
    "0000080424-26-000256",  # 10-Q accepted in business hours
    "0000080424-26-000250",  # 8-K items 2.02, 9.01
    "0000080424-26-000011",  # 10-Q accepted 21:51 ET, filing date next day
    "0000080424-25-000287",  # 8-K item 5.02
    "0000080424-25-000240",  # 8-K items 2.02, 9.01
    "0000080424-25-000235",  # 8-K items 5.02, 5.07, 9.01
    "0000080424-25-000076",  # 10-K
)
PG_PAGE = "CIK0000080424-submissions-001.json"
PG_PAGE_FORMS = ("10-Q", "10-K", "8-K")
PG_PAGE_FROM, PG_PAGE_TO = "2022-01-01", "2022-08-29"

# PepsiCo (CIK 77476): an earnings 8-K accepted the evening before its report date.
PEP_ACCESSIONS = (
    "0000077476-23-000009",  # 8-K accepted 2023-02-08 18:10 ET, filing and report date 02-09
)

PG_CONCEPTS = (
    "Revenues",
    "OperatingIncomeLoss",
    "SellingGeneralAndAdministrativeExpense",
    "CashAndCashEquivalentsAtCarryingValue",
    "CashCashEquivalentsRestrictedCashAndRestrictedCashEquivalents",
    "PaymentsToAcquirePropertyPlantAndEquipment",
)


def trim_block(block: dict, keep: list[int]) -> dict:
    return {k: [block[k][i] for i in keep] for k in block}


def main() -> None:
    client = EdgarClient(app_name="backcast", cache_dir=REPO / "cache" / "sec", offline=True)
    OUT.mkdir(parents=True, exist_ok=True)

    sub, _ = client.submissions(80424)
    recent = sub["filings"]["recent"]
    keep = [i for i, a in enumerate(recent["accessionNumber"]) if a in PG_RECENT_ACCESSIONS]
    # Keep one Form 4 and the oldest recent row, so `recent` still stops short of 2022.
    keep.append(recent["form"].index("4"))
    keep.append(len(recent["form"]) - 1)
    keep = sorted(set(keep))
    small = {k: sub[k] for k in KEEP_TOP}
    small["filings"] = {"recent": trim_block(recent, keep), "files": sub["filings"]["files"]}
    (OUT / "submissions_CIK0000080424_trimmed.json").write_text(json.dumps(small, indent=1))

    page, _ = client.submissions_page(PG_PAGE)
    pkeep = [
        i
        for i, (form, date) in enumerate(zip(page["form"], page["filingDate"], strict=True))
        if form in PG_PAGE_FORMS and PG_PAGE_FROM <= date <= PG_PAGE_TO
    ]
    pkeep.append(len(page["form"]) - 1)
    pkeep = sorted(set(pkeep))
    (OUT / "submissions_page_CIK0000080424-001_trimmed.json").write_text(
        json.dumps(trim_block(page, pkeep), indent=1)
    )

    pep, _ = client.submissions(77476)
    prec = pep["filings"]["recent"]
    kk = [i for i, a in enumerate(prec["accessionNumber"]) if a in PEP_ACCESSIONS]
    small_pep = {k: pep[k] for k in KEEP_TOP}
    small_pep["filings"] = {"recent": trim_block(prec, kk), "files": []}
    (OUT / "submissions_CIK0000077476_trimmed.json").write_text(json.dumps(small_pep, indent=1))

    accessions = {recent["accessionNumber"][i] for i in keep} | {
        page["accessionNumber"][i] for i in pkeep
    }
    cf, _ = client.companyfacts(80424)
    gaap = cf["facts"]["us-gaap"]
    out_gaap = {}
    for concept in PG_CONCEPTS:
        entries = gaap[concept]["units"]["USD"]
        inside = [e for e in entries if e["accn"] in accessions]
        inside = [e for e in inside if e["end"] >= "2022-01-01"][:8] + [
            e for e in inside if e["end"] < "2022-01-01"
        ][:2]
        # Two real entries whose filing is not in the trimmed submissions (known_at fallback)
        # and two whose period ends before 2022 (window filter).
        outside = [e for e in entries if e["accn"] not in accessions and e["end"] >= "2022-01-01"]
        old = [e for e in entries if e["end"] < "2022-01-01"]
        chosen = inside + outside[:2] + old[:2]
        out_gaap[concept] = {"label": gaap[concept]["label"], "units": {"USD": chosen}}
    small_cf = {"cik": cf["cik"], "entityName": cf["entityName"], "facts": {"us-gaap": out_gaap}}
    (OUT / "companyfacts_CIK0000080424_trimmed.json").write_text(json.dumps(small_cf, indent=1))
    for p in sorted(OUT.glob("*.json")):
        print(p.name, p.stat().st_size)


if __name__ == "__main__":
    main()
