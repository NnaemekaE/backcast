"""Render site/index.html from results/metrics.json (`make site`; `make results` calls it).

The page is a pure function of metrics.json: tests/test_results_sync.py re-renders it and
compares bytes. Every number on the page is also in RESULTS.md.
"""

from __future__ import annotations

import json
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined, select_autoescape
from markupsafe import Markup

from asofkit import ITEM_TITLES
from backcast.policies.base import POLICY_NAMES
from backcast.report.charts import dial_chart, pct, signed, strip_chart, warning_chart

REPO = Path(__file__).resolve().parents[2]
METRICS = REPO / "results" / "metrics.json"
SITE = REPO / "site" / "index.html"
TEMPLATES = Path(__file__).resolve().parent / "templates"

TITLE = "Backtest scorecard. Deals SYNTHETIC; public events real."
HEADER_LINE = (
    "A next best action makes two claims: this deal is in trouble, and here is what to do. "
    "History can grade the first today. The second needs one logging decision."
)
OUTCOME_TEXT = {
    "closed_won": "Closed Won",
    "closed_lost": "Closed Lost",
    "slipped_out_of_period": "Slipped out of period",
}
POLICIES = ("rules", "naive")
# Short display names for 8-K items (the full titles are in asofkit.ITEM_TITLES).
SHORT_ITEMS = {
    "1.01": "material agreement",
    "1.02": "material agreement ended",
    "1.05": "cybersecurity incident",
    "2.01": "acquisition or disposition completed",
    "2.02": "results of operations",
    "2.03": "direct financial obligation",
    "2.05": "exit or disposal costs",
    "2.06": "material impairment",
    "3.01": "listing notice",
    "3.02": "unregistered equity sale",
    "3.03": "change to security holder rights",
    "4.01": "auditor change",
    "4.02": "prior financials not to be relied on",
    "5.01": "change in control",
    "5.02": "officer or director change",
    "5.03": "articles or bylaws amended",
    "5.05": "code of ethics change",
    "5.07": "shareholder vote",
    "5.08": "shareholder director nominations",
    "7.01": "Regulation FD disclosure",
    "8.01": "other events",
}


def rate(r: dict) -> str:
    if not r["n"]:
        return "no eligible deals"
    return f"{pct(r['est'])} [{pct(r['lo'])}, {pct(r['hi'])}] ({r['k']} of {r['n']})"


def interval(c: dict) -> str:
    return f"{signed(c['est'])} [{signed(c['lo'])}, {signed(c['hi'])}]"


def commit_note(w: dict, fmt=rate) -> str:
    """One generated sentence on the Commit row, which is small by construction. RESULTS.md
    prints the same sentence with its own rate format."""
    r60 = w["rules"]["warning"]["recall"]["60"]["Commit"]
    r30 = w["rules"]["warning"]["recall"]["30"]["Commit"]
    f60 = w["rules"]["warning"]["false_alarm"]["60"]["Commit"]
    lead = (
        "No lost or slipped deal was in Commit 60 days before its outcome"
        if not r60["n"]
        else f"Only {r60['n']} lost or slipped deals were in Commit 60 days before the outcome"
    )
    return (
        f"Commit row: deals reach Commit (the Negotiation stage) late. {lead}; at 30 days "
        f"rules recall in Commit is {fmt(r30)}. The 60-day Commit false-alarm cell rests "
        f"on {f60['n']} won deals, so its interval is wide."
    )


def covers(dials: dict, policy: str = "rules") -> dict:
    """At how many dial settings each estimator's interval contains the simulator truth."""
    out = {"n": len(dials)}
    for key in ("naive", "ips", "dr"):
        hits = 0
        for d in dials.values():
            c, t = d[policy]["contrast"][key], d[policy]["contrast_truth"]["est"]
            hits += int(c["lo"] <= t <= c["hi"])
        out[key] = hits
    return out


def fact_view(f: dict) -> dict:
    kind = f["kind"]
    attr = f["attribute_or_event"]
    value = f["value"]
    if kind == "crm_opportunity_history":
        label = "Stage log: " + attr.split(".", 1)[1]
        if attr.endswith("Amount") and isinstance(value, (int, float)):
            value = f"${value:,.0f}"
    elif kind == "crm_signal":
        label = "Signal: " + attr.replace("_", " ")
        if isinstance(value, bool):
            value = "yes" if value else "no"
    elif kind == "sec_8k_item":
        code = attr.split("Item ", 1)[1].split(":", 1)[0]
        label = f"8-K Item {code}: {SHORT_ITEMS.get(code) or ITEM_TITLES.get(code, '')[:40]}"
    else:
        label = attr.capitalize()  # revenue, shown as a year-over-year change, never dollars
    return {
        "known": f["known_at"][:10],
        "label": label,
        "value": value,
        "real": f["real"],
        "url": f["source_url"] if f["real"] else None,
        "cited": f["cited"],
    }


def card_view(c: dict) -> dict:
    outcome = OUTCOME_TEXT.get(c["outcome"], c["outcome"])
    if c["outcome_reason"]:
        outcome += f": {c['outcome_reason']}"
    facts = [fact_view(f) for f in c["facts"]]
    return {
        **c,
        "outcome_text": outcome,
        "facts": facts,
        "any_cited": any(f["cited"] for f in facts),
        "strip_svg": Markup(
            strip_chart(c["strip"], OUTCOME_TEXT.get(c["outcome"], ""), c.get("cutoff"))
        ),
        "policy_label": POLICY_NAMES[c["policy"]],
    }


def view(m: dict) -> dict:
    w = m["warning"]
    labels = {p: POLICY_NAMES[p] for p in POLICIES}
    lk = m["leakage"]
    ab = lk["event_date_ablation"]
    dials = m["advice"]["dials"]
    dial_rows = []
    for k in sorted(dials, key=float):
        d = dials[k]["rules"]
        c = d["contrast"]
        dial_rows.append(
            {
                "dial": f"{float(k):g}",
                "naive": interval(c["naive"]),
                "dr": "inconclusive" if c["inconclusive"] else interval(c["dr"]),
                "ips": "inconclusive" if c["inconclusive"] else interval(c["ips"]),
                "truth": signed(d["contrast_truth"]["est"]),
                "ess": f"{c['ess']:,.0f}",
                "did_idle": f"{c['n_did']:,} / {c['n_idle']:,}",
            }
        )
    top = dials[max(dials, key=float)]["rules"]
    advice_takeaway = (
        f"At dial {float(max(dials, key=float)):g} the naive comparison says "
        f"{signed(top['contrast']['naive']['est'])}; the simulator truth is "
        f"{signed(top['contrast_truth']['est'])}; doubly robust says "
        f"{signed(top['contrast']['dr']['est'])}."
    )
    rr = w["rules"]["warning"]
    warn_takeaway = (
        f"Rules warned on {rr['recall']['60']['All']['k']} of {rr['recall']['60']['All']['n']} "
        "lost or slipped deals at least 60 days out, and flagged "
        f"{rr['false_alarm']['60']['All']['k']} of {rr['false_alarm']['60']['All']['n']} wins "
        "that early."
    )
    ex = m["exports"]
    byo = m["byo_selfcheck"]
    warn_rows = []
    for p in POLICIES:
        for cat in ("Commit", "Best Case", "Pipeline", "All"):
            warn_rows.append(
                {
                    "policy": labels[p],
                    "cat": cat,
                    "recall": rate(w[p]["warning"]["recall"]["60"][cat]),
                    "fa": rate(w[p]["warning"]["false_alarm"]["60"][cat]),
                }
            )
    return {
        "title": TITLE,
        "header_line": HEADER_LINE,
        "prov": m["provenance"],
        "labels": labels,
        "policies": POLICIES,
        "evidence": {
            p: {
                "valid": w[p]["evidence_valid"],
                "total": w[p]["evidence_total"],
                "pct": pct(w[p]["evidence_valid"] / w[p]["evidence_total"])
                if w[p]["evidence_total"]
                else "n/a",
            }
            for p in POLICIES
        },
        "recall_svg": Markup(
            warning_chart(
                w, "recall", "Recall on lost or slipped deals (SYNTHETIC)", POLICIES, labels
            )
        ),
        "fa_svg": Markup(
            warning_chart(
                w, "false_alarm", "False alarms on won deals (SYNTHETIC)", POLICIES, labels
            )
        ),
        "warn_rows": warn_rows,
        "warn_takeaway": warn_takeaway,
        "commit_note": commit_note(w),
        "dial_svg": Markup(dial_chart(dials)),
        "dial_rows": dial_rows,
        "advice_takeaway": advice_takeaway,
        "covers": covers(dials),
        "null": ex["null_effect"],
        "null_lift": f"{100 * ex['null_effect']['naive_touched_vs_untouched_lift']:+.0f}%",
        "null_positive": ex["null_effect_detail"]["runs_with_positive_lift"],
        "byo_export": rate(byo["export_only_recall_60"]),
        "byo_full": rate(byo["full_rules_recall_60"]),
        "llm": m["llm_policy"],
        "probe": m["contamination_probe"],
        "canary": lk["canaries"],
        "canary_shortcut": lk["canaries_event_date_pipeline"],
        "ablation": ab,
        "cards": [card_view(c) for c in m["cards"]],
        "uniform": m["advice"]["uniform_logging"],
    }


def render(metrics: dict) -> str:
    env = Environment(
        loader=FileSystemLoader(TEMPLATES),
        autoescape=select_autoescape(["html", "j2"]),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=True,
    )
    return env.get_template("index.html.j2").render(**view(metrics))


def write(metrics_path: Path = METRICS, site: Path = SITE) -> Path:
    metrics = json.loads(metrics_path.read_text("utf-8"))
    site.parent.mkdir(parents=True, exist_ok=True)
    site.write_text(render(metrics), "utf-8")
    return site


def main() -> int:
    print(f"wrote {write().relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
