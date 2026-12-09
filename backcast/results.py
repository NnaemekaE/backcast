"""Write every generated output (`make results`):

- results/metrics.json: every number, from backcast.pipeline;
- data/SYNTHETIC/: the seeded ledger and its manifest;
- exports/: the contract files and their schemas;
- RESULTS.md: the header (git SHA, seed, UTC time, command, tools, model ids) and the results
  block, rendered from metrics.json;
- README.md: the same results block, byte for byte, between the results markers;
- site/index.html: the scorecard, rendered from metrics.json.

No API key is needed. The LLM policy and the contamination probe are replayed from cache/llm
and print "pending run" until `make llm` has been run.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from backcast import datacard, exports, synthetic
from backcast.data.build import FILES
from backcast.data.check import companies_with_502, sector_counts
from backcast.policies.base import POLICY_NAMES
from backcast.provenance import END, START, git_sha, round_floats, tool_versions, utc_now
from backcast.public import load_public
from backcast.report import build as site
from backcast.report.build import OUTCOME_TEXT
from backcast.taxonomy import ACTIONS, LOSS_REASONS

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "data" / "public"
METRICS = REPO / "results" / "metrics.json"
COMMAND = "make results  (uv run python -m backcast.results)"
POLICIES = ("rules", "naive")
CATS = ("Commit", "Best Case", "Pipeline", "All")


# ---- public inventory ----------------------------------------------------------------------


def public_inventory(data: Path = DATA) -> list[list[str]]:
    universe = pd.read_csv(data / FILES["universe"], dtype=str, keep_default_na=False)
    events = pd.read_parquet(data / FILES["events"])
    facts = pd.read_parquet(data / FILES["facts"])
    filings = pd.read_parquet(data / FILES["filings"])
    sectors = sector_counts(universe)
    with502 = companies_with_502(events)
    n_8k = events["accession"].nunique()
    n_502 = events.loc[events["item_code"] == "5.02", "accession"].nunique()
    shifted = int((filings["known_at"] > filings["accepted_at"]).sum())
    rows = [
        ["Companies", str(len(universe))],
        ["Companies per sector", ", ".join(f"{k} {v}" for k, v in sectors.items())],
        ["8-K filings, filed 2023-01-01 to 2025-12-31", str(n_8k)],
        ["8-K item rows (events table)", str(len(events))],
        ["8-K filings with Item 5.02", str(n_502)],
        ["Companies with at least one Item 5.02 filing", f"{len(with502)} of {len(universe)}"],
        ["XBRL fact rows (six concepts, periods ending 2022 to 2025)", str(len(facts))],
    ]
    for attr, n in facts.groupby("attribute").size().sort_index().items():
        cos = facts.loc[facts["attribute"] == attr, "entity_id"].nunique()
        rows.append([f"... {attr}: rows, companies with any row", f"{n}, {cos}"])
    rows.append(
        [
            "Filings whose known_at moved past acceptance (after-hours rule)",
            f"{shifted} of {len(filings)}",
        ]
    )
    return rows


# ---- formatting ----------------------------------------------------------------------------


def pct(v: float | None) -> str:
    return "n/a" if v is None else f"{100 * v:.0f}%"


def rate(r: dict) -> str:
    if not r["n"]:
        return "no eligible deals"
    return f"{pct(r['est'])} [{pct(r['lo'])}, {pct(r['hi'])}] ({r['k']}/{r['n']})"


def sg(v: float | None, d: int = 3) -> str:
    return "n/a" if v is None else f"{v:+.{d}f}"


def ci(c: dict, d: int = 3) -> str:
    return f"{sg(c['est'], d)} [{sg(c['lo'], d)}, {sg(c['hi'], d)}]"


def ci_u(c: dict, d: int = 3) -> str:
    return f"{c['est']:.{d}f} [{c['lo']:.{d}f}, {c['hi']:.{d}f}]"


def table(head: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


# ---- the block -----------------------------------------------------------------------------


def _ledger(m: dict) -> list[str]:
    g = m["generator"]
    out = [
        "",
        "### The SYNTHETIC ledger",
        "",
        f"Seed {m['seed']}. Accounts are the {g['accounts']} real companies, shown as "
        "pseudonyms. Every deal, rep, action, and outcome is SYNTHETIC.",
        "",
    ]
    rows = [
        [
            f"Opportunities (created {g['created_from']} to {g['created_to']})",
            str(g["opportunities"]),
        ],
        ["Outcomes", ", ".join(f"{k} {v}" for k, v in g["outcomes"].items())],
        [
            f"Loss reasons (taxonomy {m['taxonomy_version']})",
            ", ".join(f"{k} {v}" for k, v in g["loss_reasons"].items()),
        ],
        ["Stage-log rows, signal rows", f"{g['stage_history_rows']}, {g['signal_rows']}"],
        [
            "Logged decisions (Mondays 09:00 New York), censored at the horizon",
            f"{g['decisions']}, {g['decisions_censored']}",
        ],
        ["Logged actions", ", ".join(f"{k} {v}" for k, v in g["logged_actions"].items())],
        [
            "Confounding dial, logging policy",
            f"{g['config']['confounding_dial']}, {g['config']['logging_policy']}",
        ],
    ]
    out += table(["Item", "Value"], rows)
    sm = m["sampling"]
    out += [
        "",
        "Decision sampling (ADR-001). Decisions are sampled every Monday a deal is open. A view "
        "of L days before the outcome keeps only deals that have a decision that early:",
        "",
    ]
    rows = [["all resolved deals", str(sm["resolved"]), "", f"{sm['median_cycle_days']:g}"]]
    for days, v in sm["views"].items():
        med = "n/a" if v["median_cycle_days"] is None else f"{v['median_cycle_days']:g}"
        label = f"{days} days before the outcome" + (" (six months)" if days == "180" else "")
        rows.append([label, str(v["deals"]), str(v["lost_or_slipped"]), med])
    return out + table(
        ["View", "Deals kept", "Lost or slipped kept", "Median days from creation to outcome"],
        rows,
    )


def _warning(m: dict) -> list[str]:
    w = m["warning"]
    out = [
        "",
        "### Warning score: did it warn in time? (MEASURED on SYNTHETIC deals)",
        "",
        "Recall: a flag matching the eventual reason at a decision point at least L days "
        "before the deal was lost or slipped. False alarm: any flag at least L days before a "
        "win. Split by forecast category at the cutoff. Each deal counts once, as a yes or "
        "no, so intervals are 95% Wilson score intervals over deals.",
        "",
    ]
    rows = []
    for p in POLICIES:
        for lead in ("60", "30"):
            for cat in CATS:
                rows.append(
                    [
                        POLICY_NAMES[p],
                        lead,
                        cat,
                        rate(w[p]["warning"]["recall"][lead][cat]),
                        rate(w[p]["warning"]["false_alarm"][lead][cat]),
                    ]
                )
    out += table(
        ["Policy", "Days", "Category", "Recall on lost or slipped", "False alarm on won"], rows
    )
    out += ["", site.commit_note(w, rate)]
    rows = []
    for p in POLICIES:
        rr = w[p]["warning"]["recall_by_reason"]["60"]
        rows.append([POLICY_NAMES[p]] + [rate(rr[c]) for c in LOSS_REASONS])
    out += ["", "Recall at 60 days by eventual reason:", ""]
    out += table(["Policy", *LOSS_REASONS.values()], rows)
    validity = "; ".join(
        f"{POLICY_NAMES[p]} {w[p]['evidence_valid']} of {w[p]['evidence_total']}" for p in POLICIES
    )
    out += ["", f"Evidence validity (cited facts knowable at the decision time): {validity}."]
    llm = m["llm_policy"]
    if llm["pending"]:
        out += [
            "",
            f"{POLICY_NAMES['llm']}: pending run (`{llm['command']}`). "
            f"{llm['sampled_decisions']} decision points are sampled; no model has been "
            "called.",
        ]
    else:
        out += [
            "",
            f"{POLICY_NAMES['llm']}: statuses {llm['status']}; evidence validity "
            f"{llm.get('evidence_valid')} of {llm.get('evidence_total')}.",
        ]
    out += ["", llm_clean_subset(llm)]
    return out


def llm_clean_subset(llm: dict) -> str:
    """The LLM policy's warning score split by the contamination probe."""
    head = (
        "Clean subset (decisions at accounts the model was probed on and did not identify; "
        "reported apart from identified accounts)"
    )
    if llm.get("clean_subset_pending", True) or "by_probe" not in llm:
        return f"{head}: pending run (`{llm['command']}`)."
    bp = llm["by_probe"]
    parts = []
    for part in ("clean", "identified"):
        if part in bp:
            parts.append(
                f"{part} {bp['decisions'][part]} decisions, recall at 60 days "
                f"{rate(bp[part]['recall']['60']['All'])}"
            )
        else:
            parts.append(f"{part} 0 decisions")
    return f"{head}: " + "; ".join(parts) + f"; unprobed {bp['decisions']['unprobed']} decisions."


def _advice(m: dict) -> list[str]:
    adv = m["advice"]
    out = [
        "",
        "### Advice score: can history tell you which advice works? (MEASURED on SYNTHETIC deals)",
        "",
        "Lift in the 30-day reward (ADR-002) from doing what the rules policy recommends "
        "instead of nothing, on the decisions where it recommends acting, in percentage points "
        "of decisions earning the reward (+0.10 means 10 more of every 100). The confounding "
        "dial sets how much more often reps act on deals that are already healthy (0: not at "
        "all). Estimators: naive (touched versus untouched), IPS (inverse propensity scoring), "
        "SNIPS (self-normalized IPS), and DR (doubly robust). Truth comes from rolling the "
        "simulator forward (MC se: Monte Carlo standard error). ESS is the effective sample "
        'size. Intervals are 95% cluster bootstraps over deals. "inconclusive" prints when '
        "the ESS is under 100 or either arm has under 30 decisions. Did it / did nothing: "
        "decisions where the rep took the recommended action, and where the rep did nothing.",
        "",
    ]
    rows = []
    for k in sorted(adv["dials"], key=float):
        d = adv["dials"][k]["rules"]
        c = d["contrast"]
        inc = c["inconclusive"]
        rows.append(
            [
                f"{float(k):g}",
                ci(c["naive"]),
                "inconclusive" if inc else ci(c["ips"]),
                "inconclusive" if inc else ci(c["dr"]),
                f"{sg(d['contrast_truth']['est'])} ({d['contrast_truth']['se']:.3f})",
                f"{c['ess']:.0f}",
                f"{c['n_did']} / {c['n_idle']}",
            ]
        )
    out += table(
        ["Dial", "Naive", "IPS", "Doubly robust", "Truth (MC se)", "ESS", "Did it / did nothing"],
        rows,
    )
    cv = site.covers(adv["dials"])
    out += [
        "",
        f"Interval check: the doubly robust interval contains the simulator truth at {cv['dr']} "
        f"of {cv['n']} dial settings, IPS at {cv['ips']} of {cv['n']}, and the naive interval "
        f"at {cv['naive']} of {cv['n']}.",
    ]
    out += [
        "",
        "Policy value: the mean 30-day reward when the policy's action replaces the rep's at "
        "one decision, with reps acting as logged afterwards. This is a one-step estimand; "
        "a policy that acts at every decision would also change which states later "
        "decisions see, and is not evaluated here.",
        "",
    ]
    rows = []
    for k in sorted(adv["dials"], key=float):
        for p in POLICIES:
            d = adv["dials"][k][p]
            v = d["value"]
            rows.append(
                [
                    f"{float(k):g}",
                    POLICY_NAMES[p],
                    ci_u(v["naive"]),
                    ci_u(v["ips"]),
                    ci_u(v["snips"]),
                    ci_u(v["dr"]),
                    f"{d['value_truth']['est']:.3f}",
                    f"{v['ess']:.0f}",
                    "inconclusive" if v["inconclusive"] else "ok",
                ]
            )
    out += table(["Dial", "Policy", "Naive", "IPS", "SNIPS", "DR", "Truth", "ESS", "Verdict"], rows)
    out += [
        "",
        "Estimator check under uniform-random logging (every action with probability 1/5): "
        "does each interval contain the truth?",
        "",
    ]
    rows = []
    for p in POLICIES:
        u = adv["uniform_logging"][p]
        covered = ", ".join(f"{k} {'yes' if v else 'NO'}" for k, v in u["covered"].items())
        rows.append(
            [POLICY_NAMES[p], ci_u(u["value"]["ips"]), f"{u['value_truth']['est']:.3f}", covered]
        )
    out += table(["Policy", "IPS", "Truth", "Interval contains truth"], rows)

    rh = m["reward_horizon"]
    out += [
        "",
        "### Reward horizon: 30-day reward versus final win (ADR-002, SYNTHETIC)",
        "",
        f"Simulator truth on {rh['per_context_sample']} sampled decisions per context, "
        f"{rh['win_replicas']} replicas per action for the final win. Lift of each action over "
        'no action. "disagree" marks opposite signs, both beyond 1.96 standard errors.',
        "",
    ]
    rows = [
        [
            r["context"],
            ACTIONS[r["action"]],
            f"{sg(r['reward_30d_lift'])} ({r['reward_30d_se']:.3f})",
            f"{sg(r['final_win_lift'])} ({r['final_win_se']:.3f})",
            "disagree" if r["disagree"] else "",
        ]
        for r in rh["rows"]
    ]
    out += table(
        ["Context", "Action", "30-day reward lift (se)", "Final win lift (se)", "Signs"], rows
    )
    return out


def _leakage(m: dict) -> list[str]:
    lk = m["leakage"]
    c, cs = lk["canaries"], lk["canaries_event_date_pipeline"]
    ab, ts = lk["event_date_ablation"], lk["time_shuffle"]
    fl = ab["filings"]
    out = ["", "### Leakage harness (MEASURED; real filings, SYNTHETIC decisions)", ""]
    rows = [
        [
            "Canaries planted (4 per decision point)",
            f"{c['planted']} at {c['decisions_checked']} decision points",
        ],
        [
            "Canaries that reached features, policy outputs, snapshots, prompts",
            f"{c['leaked_features']}, {c['leaked_policy_outputs']}, {c['leaked_snapshots']}, "
            f"{c['leaked_prompts']}",
        ],
        [
            "Canaries visible one second after known_at (snapshots, features)",
            f"{c['reachable_snapshots']}, {c['reachable_features']} of {c['planted']}",
        ],
        ["Same canaries against the event-date pipeline: leaks found", str(cs["leaked"])],
        [
            "Real 8-K items the policies read (5.02, 1.01, 2.01, 2.05) in the window",
            str(fl["items"]),
        ],
        [
            "Report date to known_at: median, 90th percentile, max (days)",
            f"{fl['gap_days_median']:.1f}, {fl['gap_days_p90']:.1f}, {fl['gap_days_max']:.1f}",
        ],
        [
            "Items the event-date shortcut reads at an earlier decision point",
            str(fl["items_seen_early_by_shortcut"]),
        ],
        [
            "Decisions whose features change under the shortcut",
            f"{ab['decisions_features_changed']} of {ab['decisions']}",
        ],
        [
            "Rules recommendations that change (flags, action)",
            f"{ab['decisions_flags_changed']}, {ab['decisions_action_changed']}",
        ],
        [
            "Shortcut citations not yet public at the decision time",
            f"{ab['shortcut_unknowable_citations']} of {ab['event_time']['evidence_total']}",
        ],
        [
            "Rules recall at 60 days, correct versus shortcut",
            f"{rate(ab['known_at']['warning']['recall']['60']['All'])} versus "
            f"{rate(ab['event_time']['warning']['recall']['60']['All'])}",
        ],
    ]
    for code in ("sponsor_left_or_absent", "budget_or_priority_shift"):
        real, sh = ts["real"][code], ts["shuffled"][code]
        rows.append(
            [
                f"Time shuffle ({ts['n_shuffles']} runs): rules recall at 60 days, "
                f"{LOSS_REASONS[code]}",
                f"real timing {real['k']}/{real['n']}; shuffled mean {sh['k_mean']:.1f}/"
                f"{sh['n']} (range {sh['k_min']} to {sh['k_max']}); "
                f"p = {sh['p_value']:.3f}: {sh['verdict']}",
            ]
        )
    out += table(["Check", "Result"], rows)
    out += [
        "",
        "Time shuffle: each account's 8-K items and revenue status changes move together by "
        "one random offset of 120 to 600 days, wrapped around the window; deals and outcomes "
        "stay fixed. p is the share of shuffles (plus one) that match or beat the real "
        f"timing; {ts['alpha']:g} or less reads as a timing effect, anything else as "
        "inconclusive at this n.",
    ]
    pr = m["contamination_probe"]
    if pr["pending"]:
        out += [
            "",
            f"Contamination probe ({pr['accounts']} accounts, identification and event "
            f"recall): pending run (`{pr['command']}`).",
        ]
    else:
        idn, rc = pr["identification"], pr["recall"]
        out += [
            "",
            f"Contamination probe: identified {idn['correct']} of {idn['answered']} masked "
            f"accounts; Item 5.02 recall {rc['correct']} of {rc['answered']} quarters "
            f"answered (majority baseline {rc['majority_correct']}).",
        ]
    return out


def _byo_and_exports(m: dict) -> list[str]:
    b = m["byo_selfcheck"]
    out = [
        "",
        "### Bring your own export: self-check on a SYNTHETIC export",
        "",
        "The ledger written as Salesforce-style CSVs and read back through the adapter. "
        "Round trip identical to the in-memory score on the same stage log (stall and push "
        f"rules only, slipped deals open): {'yes' if b['round_trip_identical'] else 'NO'}. "
        "With an export alone, only the stall and push rules can run:",
        "",
    ]
    out += table(
        ["Inputs", "Recall at 60 days", "False alarm at 60 days"],
        [
            [
                "Export only (stage log)",
                rate(b["export_only_recall_60"]),
                rate(b["export_only_false_alarm_60"]),
            ],
            [
                "Full rules (signals and real filings)",
                rate(b["full_rules_recall_60"]),
                rate(b["full_rules_false_alarm_60"]),
            ],
        ],
    )
    main_n = m["warning"]["rules"]["warning"]["recall"]["60"]["All"]["n"]
    byo_n = b["full_rules_recall_60"]["n"]
    out += [
        "",
        "An export has no slipped status, so a slipped deal reads as open. The 60-day recall "
        f"denominator is therefore {byo_n} here, against {main_n} in the warning table above "
        f"({main_n - byo_n} slipped deals fewer).",
        "",
        b["report"]["advice"],
    ]
    ex = m["exports"]
    ne = ex["null_effect"]
    out += [
        "",
        "### Null effect (SYNTHETIC)",
        "",
        f"Tool-exposure switch off: the tool's true effect is {ne['true_effect']}. Across "
        f"{ne['n_runs']} seeded runs of {ne['n_accounts']} accounts, the touched-versus-"
        "untouched comparison reports a relative win-rate lift (tool win rate / other win "
        "rate - 1, not a difference in percentage points) of "
        f"{sg(ne['naive_touched_vs_untouched_lift'])} on average (2.5th to 97.5th percentile "
        f"of runs: {sg(ne['ci_low'])} to {sg(ne['ci_high'])}; positive in "
        f"{ex['null_effect_detail']['runs_with_positive_lift']} of {ne['n_runs']} runs). See "
        "exports/null_effect.json.",
    ]
    by_outcome = ", ".join(f"{k} {v}" for k, v in sorted(ex["cases_by_outcome"].items()))
    dto = ex["days_to_outcome"]
    out += [
        "",
        f"Exports: {ex['cases']} deal risk cases in exports/deal_risk_cases.jsonl ({by_outcome}). "
        "Each case's as-of Monday is drawn at random (seeded) from the Mondays its deal was "
        "open, never from the outcome date (ADR-001). Days from as-of to outcome: min "
        f"{dto['min']:.0f}, median {dto['median']:.0f}, max {dto['max']:.0f}; "
        f"{dto['at_least_60']} of {ex['cases']} cases sit 60 or more days before the outcome.",
        "",
        "Expected flags are a visible-condition proxy, derived by rule (not hand-labeled). "
        "Agreement with the generator's own hazard state (at least twice the base rate) at "
        "each case:",
        "",
    ]
    rows = []
    for code, a in ex["expected_flags_agreement"].items():
        rows.append(
            [
                LOSS_REASONS[code],
                str(a["both"]),
                str(a["expected_not_elevated"]),
                str(a["elevated_not_expected"]),
                str(a["neither"]),
            ]
        )
    out += table(
        [
            "Reason",
            "Expected and elevated",
            "Expected, not elevated",
            "Elevated, not expected",
            "Neither",
        ],
        rows,
    )
    out += [
        "",
        "Competitor is never expected because its cause is hidden from every policy.",
        "",
    ]
    return out


def _cards(m: dict) -> list[str]:
    out = [
        "",
        "### Replay cards (ILLUSTRATIVE, SYNTHETIC deals)",
        "",
        "Example output, not a performance claim. Chosen by a fixed rule in code: the earliest "
        "qualifying decision for the early warning and the false alarm (preferring one that "
        "cites a real 8-K), and the lowest-numbered lost deal never flagged with its reason "
        "in time for the miss. Every fact shown on the cards is listed in the appendix of "
        "RESULTS.md.",
        "",
    ]
    rows = []
    for c in m["cards"]:
        cited = sorted({f["fact_id"] for f in c["facts"] if f["cited"]})
        outcome = OUTCOME_TEXT.get(c["outcome"], c["outcome"])
        if c["outcome_reason"]:
            outcome += f": {c['outcome_reason']}"
        rows.append(
            [
                c["kind"],
                c["opportunity_id"],
                c["account"],
                c["decision_time"],
                ", ".join(c["flags"]) or "none",
                c["action"],
                f"{c['rep_did']} ({c['rep_probability']:.2f})",
                f"{outcome}, {c['outcome_at']} ({c['days_before_outcome']} days after t)",
                ", ".join(cited) or "none",
            ]
        )
    out += table(
        [
            "Card",
            "Deal",
            "Account",
            "t",
            "Flags",
            "Action",
            "Rep did (logged probability)",
            "Outcome",
            "Cited facts",
        ],
        rows,
    )
    out += ["", "Verdicts: " + " ".join(f"{c['kind']}: {c['verdict']}" for c in m["cards"])]
    return out


def appendix(m: dict) -> str:
    """Every fact row shown on the replay cards, so each value on the page traces here."""
    out = [
        "",
        "## Appendix: facts shown on the replay cards (SYNTHETIC deals, real filings)",
        "",
        "Not copied into README.md. Rendered from results/metrics.json like the block above.",
        "",
    ]
    rows = []
    for c in m["cards"]:
        for f in c["facts"]:
            v = f["value"]
            if isinstance(v, float) and v.is_integer():
                v = int(v)
            rows.append(
                [
                    c["kind"],
                    f["known_at"][:10],
                    f["attribute_or_event"],
                    str(v),
                    "yes" if f["cited"] else "",
                    f["source_url"] if f["real"] else "SYNTHETIC",
                ]
            )
    out += table(["Card", "Known at", "Fact", "Value", "Cited", "Source"], rows)
    return "\n".join(out) + "\n"


def headlines(m: dict) -> list[str]:
    """Plain-English headlines, each with its label, from the same numbers as the tables."""
    rr = m["warning"]["rules"]["warning"]
    rec, fa = rr["recall"]["60"]["All"], rr["false_alarm"]["60"]["All"]
    dials = m["advice"]["dials"]
    top_key = max(dials, key=float)
    top = dials[top_key]["rules"]
    ne = m["exports"]["null_effect"]
    pos = m["exports"]["null_effect_detail"]["runs_with_positive_lift"]
    c = m["leakage"]["canaries"]
    llm = m["llm_policy"]
    lines = [
        f"- SYNTHETIC, MEASURED: the transparent rules warned on {rec['k']} of {rec['n']} lost "
        f"or slipped deals at least 60 days before the outcome, and flagged {fa['k']} of "
        f"{fa['n']} won deals that early (false alarms).",
        f"- SYNTHETIC, MEASURED: when reps act more on healthy deals (dial {float(top_key):g}), "
        f"the naive comparison says the recommended action adds "
        f"{100 * top['contrast']['naive']['est']:.1f} percentage points of 30-day reward; the "
        f"simulator truth is {100 * top['contrast_truth']['est']:.1f} and the doubly robust "
        + (
            "estimate is inconclusive (too little overlap)."
            if top["contrast"]["inconclusive"]
            else f"estimate {100 * top['contrast']['dr']['est']:.1f}."
        ),
        f"- SYNTHETIC, MEASURED: with a tool that does nothing, the touched-versus-untouched "
        f"comparison still reports a {100 * ne['naive_touched_vs_untouched_lift']:+.0f}% "
        f"relative win-rate lift on average (positive in {pos} of {ne['n_runs']} runs).",
        f"- MEASURED: {c['leaked']} of {c['planted']} future-dated canaries reached a feature, "
        "a policy output, a snapshot, or a rendered prompt.",
    ]
    if llm["pending"]:
        lines.append(
            f"- The LLM policy and the contamination probe: pending run (`{llm['command']}`); "
            "no model has been called."
        )
    return ["### Headlines", "", *lines, ""]


def results_block(m: dict) -> str:
    prov = m["provenance"]
    out = [
        f"Generated by `make results` from code at `{prov['git_sha']}`, seed {prov['seed']}, "
        f"{prov['generated_utc']}. Model ids: {prov['model_ids']}.",
        "",
        *headlines(m),
        "### Public data inventory (MEASURED)",
        "",
        "Counts of committed SEC-derived rows. These describe the data, not any model.",
        "",
    ]
    out += table(["Item", "Value"], m["public_inventory"])
    out += _ledger(m) + _warning(m) + _advice(m) + _leakage(m) + _cards(m)
    out += _byo_and_exports(m)
    return "\n".join(out)


def header(prov: dict) -> str:
    return "\n".join(
        [
            "# RESULTS",
            "",
            "Generated by `make results`. Do not edit by hand.",
            "",
            f"- git SHA (code the numbers were computed from): `{prov['git_sha']}`",
            f"- seed: {prov['seed']}",
            f"- generated (UTC): {prov['generated_utc']}",
            f"- command: `{prov['command']}`",
            f"- tools: {prov['tools']}",
            f"- model ids: {prov['model_ids']}",
            "",
        ]
    )


def wrap(block: str) -> str:
    return f"{START}\n{block}{END}"


def extract(text: str) -> str | None:
    m = re.search(re.escape(START) + r"\n(.*?)" + re.escape(END), text, flags=re.S)
    return m.group(1) if m else None


def render_results(m: dict) -> str:
    return header(m["provenance"]) + "\n" + wrap(results_block(m)) + "\n" + appendix(m)


def sync_readme(block: str, readme: Path) -> None:
    text = readme.read_text("utf-8")
    if extract(text) is None:
        raise SystemExit(f"README.md has no {START} ... {END} block")
    new = re.sub(
        re.escape(START) + r"\n.*?" + re.escape(END), lambda _: wrap(block), text, flags=re.S
    )
    readme.write_text(new, "utf-8")


def model_ids(m: dict) -> str:
    llm, pr = m["llm_policy"], m["contamination_probe"]
    if llm["pending"] and pr["pending"]:
        return (
            "none called (policy (c) and the contamination probe are pending run; "
            f"make llm would call {llm['provider']} {llm['model_id']})"
        )
    served = llm.get("served_models") or [llm["model_id"]]
    return f"{llm['provider']}: requested {llm['model_id']}, served {', '.join(served)}"


def build(repo: Path = REPO, write_files: bool = True) -> tuple[dict, dict[str, str]]:
    """Every number (metrics.json content) and the export files. With write_files, also
    writes data/SYNTHETIC and exports/; without, writes nothing (for `make results-check`)."""
    from backcast.generator.config import GeneratorConfig
    from backcast.generator.ledger import generate
    from backcast.pipeline import SEED, compute

    sha = git_sha()
    pub = load_public()
    metrics, _ = compute(SEED, pub)
    if write_files:
        man = synthetic.write(pub)
    else:
        man = synthetic.manifest(generate(GeneratorConfig(seed=SEED), pub))
    files, ex = exports.build(pub)
    if write_files:
        for rel, text in files.items():
            path = repo / "exports" / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, "utf-8")
    metrics["synthetic_manifest"] = {k: v["rows"] for k, v in man["tables"].items()}
    metrics["exports"] = ex
    metrics["public_inventory"] = public_inventory(repo / "data" / "public")
    metrics["provenance"] = {
        "git_sha": sha,
        "seed": SEED,
        "generated_utc": utc_now(),
        "command": COMMAND,
        "tools": tool_versions(),
        "model_ids": model_ids(metrics),
    }
    # Round once, before anything is written or rendered, so every output reads the same
    # numbers and a last-bit difference between platforms changes no committed byte.
    return round_floats(metrics), files


def write(repo: Path = REPO) -> dict:
    metrics, _ = build(repo, write_files=True)
    path = repo / "results" / "metrics.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(metrics, indent=1, ensure_ascii=False) + "\n", "utf-8")
    (repo / "RESULTS.md").write_text(render_results(metrics), "utf-8")
    sync_readme(results_block(metrics), repo / "README.md")
    datacard.sync(repo / "DATA_CARD.md")
    site.write(path, repo / "site" / "index.html")
    return metrics


def main() -> int:
    write()
    print(
        "wrote results/metrics.json, RESULTS.md, README block, site/index.html, "
        "data/SYNTHETIC, exports/"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
