# backcast

Rewind an enterprise deal to a past Monday, let a policy recommend the next move using only
what was knowable that morning, and score the recommendation against how the deal ended. The
project explores problems in GTM decision systems.

## The decision this supports

Can a next-best-action workflow be held to a bar built from closed deals, and what must be
logged for that to work?

A next best action makes two claims: this deal is in trouble, and here is what to do.
History can grade the first claim (the warning) today, from closed deals. The second claim
(the advice) cannot be graded from history unless every recommendation was logged with how
likely it was to be shown. backcast keeps the two scores apart and shows both on one page.

## The 2-minute artifact

Open `site/index.html` in a browser, straight from disk. No server, no JavaScript, no network.
It is titled "Backtest scorecard. Deals SYNTHETIC; public events real." and shows:

- **Did it warn in time?** Warning recall on lost or slipped deals and false alarms on won
  deals, 60 days out, split Commit, Best Case, Pipeline, with intervals. Evidence validity
  (every cited fact was public at the decision time).
- **Can history tell you which advice works?** The confounding dial: the naive estimate, the
  doubly robust estimate, and the simulator truth as reps act more on deals that were already
  healthy.
- **Three deal replay cards:** an early warning, a miss, and a false alarm, each a timeline
  of what was knowable, what was recommended with its cited filing, what the rep did, and how
  the deal ended.
- **A leakage banner:** future-dated canaries planted and how many reached a policy (must be
  0), and how many decisions the event-date shortcut would change.
- **Two boxes:** what this does not prove, and the one logging decision.

The page is rendered from `results/metrics.json` by `make results` (or `make site`).

## The code

```
backcast/
  packages/asofkit/        shared core: EDGAR client, bitemporal store, asof(), canaries
  backcast/
    data/                  build and check data/public from SEC EDGAR
    generator/             SYNTHETIC ledger: accounts, deals, stage log, rep policy, truth
    snapshot.py            as-of snapshot per (opportunity, t); DuckDB ASOF JOIN
    policies/              naive.py (a), rules.py (b), llm.py (c)
    scoring/               warning.py, advice.py (naive, IPS, SNIPS, DR), bootstrap.py
    leakage/               canaries, event-date ablation, time shuffle, contamination probe
    llm/client.py          provider-agnostic client behind a JSONL cache
    adapters/              Salesforce-style CSV export adapter (warning score only)
    report/                Jinja2 template and inline SVG charts for site/index.html
    pipeline.py results.py exports.py
  data/public/             SEC-derived Parquet (real, derived values only)
  data/SYNTHETIC/          the seeded ledger (every file named SYNTHETIC)
  exports/                 deal_risk_cases.jsonl, null_effect.json, JSON Schemas
  docs/adr/                001 calendar sampling, 002 reward horizon, 003 loss taxonomy
  docs/VERIFICATION.md     what was checked against primary sources
  site/index.html          the scorecard
```

```sh
uv sync --locked     # Python 3.12, pinned dependencies
make ci              # lint, format check, tests, offline data checks (no network, no keys)
make results         # recompute everything; rewrites RESULTS.md, the block below, the site
```

## What is real and what is not

| Label | What it covers |
|---|---|
| Real (SEC EDGAR) | 8-K item codes and dates, acceptance times, XBRL values, and sec.gov links for 30 US public companies, 2023 to 2025 |
| SYNTHETIC | Every deal, rep, action, signal, and outcome (`DATA_CARD.md`) |
| MEASURED | Numbers produced by `make results` on the committed data, with the code SHA and seed |
| ASSUMPTION | Generator parameters and scoring thresholds, each documented where it is set |
| DRAFT v0.1 | The loss taxonomy and the action list (ADR-003), offered for correction |
| ILLUSTRATIVE | Example output, such as the replay cards: one deal each, chosen by rule |
| NOT A CLAIM | Nothing here describes any vendor's product, data, terms, or methods, or any company's real sales |

Accounts are real companies shown as pseudonyms ("Acct-07, SIC 3674"). The companies did
nothing in this ledger. Their filings only shift the SYNTHETIC deal hazards at the time each
filing became public, and a replay card links the real filing behind a flag.

## Results

Numbers come only from `make results`. The block below is byte-identical to the block in
`RESULTS.md` (a test enforces it). LLM-dependent rows read "pending run" until `make llm` is
run with a key; nothing in them is estimated.

<!-- results:start -->
### Public data inventory (MEASURED)

Counts of committed SEC-derived rows. These describe the data, not any model.

| Item | Value |
|---|---|
| Companies | 30 |
| Companies per sector | consumer_staples 4, industrial_machinery 5, insurance 3, pharma_medtech 4, retail 3, semiconductors 5, telecom_media 3, transport_logistics 3 |
| 8-K filings, filed 2023-01-01 to 2025-12-31 | 1096 |
| 8-K item rows (events table) | 2251 |
| 8-K filings with Item 5.02 | 221 |
| Companies with at least one Item 5.02 filing | 30 of 30 |
| XBRL fact rows (six concepts, periods ending 2022 to 2025) | 7091 |
| ... capex: rows, companies with any row | 947, 28 |
| ... cash: rows, companies with any row | 1617, 30 |
| ... operating_income: rows, companies with any row | 1120, 23 |
| ... revenue: rows, companies with any row | 1583, 30 |
| ... rnd: rows, companies with any row | 635, 17 |
| ... sga: rows, companies with any row | 1189, 24 |
| Filings whose known_at moved past acceptance (after-hours rule) | 122 of 2480 |

### The SYNTHETIC ledger

Seed 20240101. Accounts are the 30 real companies, shown as pseudonyms. Every deal, rep, action, and outcome is SYNTHETIC.

| Item | Value |
|---|---|
| Opportunities (created 2024-01-04 to 2025-07-04) | 300 |
| Outcomes | closed_lost 127, closed_won 156, open_at_horizon 6, slipped_out_of_period 11 |
| Loss reasons (taxonomy DRAFT v0.1) | sponsor_left_or_absent 25, budget_or_priority_shift 26, competitor 38, no_decision 19, timing_slip 19 |
| Stage-log rows, signal rows | 1662, 2192 |
| Logged decisions (Mondays 09:00 New York), censored at the horizon | 5598, 34 |
| Logged actions | multi_thread_new_executive 1159, send_executive_briefing 716, propose_business_case 695, agree_mutual_action_plan 461, no_action 2567 |
| Confounding dial, logging policy | 0.5, rep |

### Warning score: did it warn in time? (MEASURED on SYNTHETIC deals)

Recall: a flag matching the eventual reason at a decision point at least L days before the deal was lost or slipped. False alarm: any flag at least L days before a win. Split by forecast category at the cutoff. 95% bootstrap intervals over deals.

| Policy | Days | Category | Recall on lost or slipped | False alarm on won |
|---|---|---|---|---|
| (b) Transparent rules | 60 | Commit | no eligible deals | 100% [100%, 100%] (11/11) |
| (b) Transparent rules | 60 | Best Case | 45% [18%, 73%] (5/11) | 96% [89%, 100%] (26/27) |
| (b) Transparent rules | 60 | Pipeline | 34% [26%, 43%] (31/90) | 52% [43%, 61%] (58/112) |
| (b) Transparent rules | 60 | All | 36% [27%, 46%] (36/101) | 63% [56%, 71%] (95/150) |
| (b) Transparent rules | 30 | Commit | 60% [20%, 100%] (3/5) | 100% [100%, 100%] (32/32) |
| (b) Transparent rules | 30 | Best Case | 63% [42%, 84%] (12/19) | 96% [90%, 100%] (68/71) |
| (b) Transparent rules | 30 | Pipeline | 38% [29%, 48%] (36/94) | 51% [38%, 64%] (27/53) |
| (b) Transparent rules | 30 | All | 43% [34%, 52%] (51/118) | 81% [75%, 87%] (127/156) |
| (a) Copy what preceded wins | 60 | Commit | no eligible deals | 100% [100%, 100%] (11/11) |
| (a) Copy what preceded wins | 60 | Best Case | 45% [18%, 73%] (5/11) | 74% [56%, 89%] (20/27) |
| (a) Copy what preceded wins | 60 | Pipeline | 37% [28%, 47%] (33/90) | 88% [81%, 94%] (98/112) |
| (a) Copy what preceded wins | 60 | All | 38% [29%, 47%] (38/101) | 86% [81%, 91%] (129/150) |
| (a) Copy what preceded wins | 30 | Commit | 80% [40%, 100%] (4/5) | 91% [81%, 100%] (29/32) |
| (a) Copy what preceded wins | 30 | Best Case | 26% [11%, 47%] (5/19) | 82% [73%, 90%] (58/71) |
| (a) Copy what preceded wins | 30 | Pipeline | 37% [28%, 47%] (35/94) | 91% [83%, 98%] (48/53) |
| (a) Copy what preceded wins | 30 | All | 37% [29%, 47%] (44/118) | 87% [81%, 92%] (135/156) |

Recall at 60 days by eventual reason:

| Policy | Sponsor left or absent | Budget or priority shift | Competitor | No decision | Timing slip |
|---|---|---|---|---|---|
| (b) Transparent rules | 37% [16%, 58%] (7/19) | 65% [41%, 88%] (11/17) | 0% [0%, 0%] (0/21) | 57% [36%, 79%] (8/14) | 33% [17%, 50%] (10/30) |
| (a) Copy what preceded wins | 21% [5%, 42%] (4/19) | 59% [35%, 82%] (10/17) | 43% [24%, 62%] (9/21) | 14% [0%, 36%] (2/14) | 43% [27%, 60%] (13/30) |

Evidence validity (cited facts knowable at the decision time): (b) Transparent rules 6999 of 6999; (a) Copy what preceded wins 7236 of 7236.

(c) LLM on the masked snapshot: pending run (`make llm`). 300 decision points are sampled; no model has been called.

### Advice score: can history tell you which advice works? (MEASURED on SYNTHETIC deals)

Lift in the 30-day reward (ADR-002) from doing what the rules policy recommends instead of nothing, on the decisions where it recommends acting. Truth comes from rolling the simulator forward (Monte Carlo standard error in brackets). Intervals are 95% cluster bootstraps over deals. "inconclusive" prints when the effective sample size is under 100 or either arm has under 30 decisions.

| Dial | Naive | IPS | Doubly robust | Truth (MC se) | ESS | Did it / did nothing |
|---|---|---|---|---|---|---|
| 0 | +0.019 [-0.034, +0.074] | -0.016 [-0.088, +0.057] | -0.001 [-0.064, +0.057] | +0.032 (0.002) | 1122 | 452 / 1338 |
| 0.5 | +0.160 [+0.107, +0.212] | +0.060 [-0.016, +0.138] | +0.057 [-0.000, +0.113] | +0.028 (0.002) | 957 | 460 / 1287 |
| 1 | +0.208 [+0.150, +0.265] | +0.039 [-0.061, +0.141] | +0.029 [-0.053, +0.112] | +0.028 (0.002) | 758 | 457 / 1358 |

Policy value (mean 30-day reward if every decision followed the policy):

| Dial | Policy | Naive | IPS | SNIPS | DR | Truth | ESS | Verdict |
|---|---|---|---|---|---|---|---|---|
| 0 | (b) Transparent rules | 0.434 [0.398, 0.473] | 0.418 [0.375, 0.464] | 0.425 [0.384, 0.469] | 0.429 [0.388, 0.473] | 0.439 | 1057 | ok |
| 0 | (a) Copy what preceded wins | 0.456 [0.416, 0.498] | 0.465 [0.414, 0.517] | 0.453 [0.408, 0.498] | 0.452 [0.406, 0.498] | 0.464 | 933 | ok |
| 0.5 | (b) Transparent rules | 0.438 [0.403, 0.476] | 0.448 [0.402, 0.498] | 0.453 [0.410, 0.496] | 0.455 [0.412, 0.499] | 0.429 | 926 | ok |
| 0.5 | (a) Copy what preceded wins | 0.431 [0.390, 0.477] | 0.457 [0.404, 0.512] | 0.429 [0.385, 0.477] | 0.427 [0.379, 0.480] | 0.447 | 732 | ok |
| 1 | (b) Transparent rules | 0.410 [0.370, 0.453] | 0.466 [0.410, 0.528] | 0.455 [0.407, 0.506] | 0.456 [0.405, 0.510] | 0.428 | 718 | ok |
| 1 | (a) Copy what preceded wins | 0.449 [0.403, 0.499] | 0.474 [0.419, 0.532] | 0.467 [0.416, 0.517] | 0.469 [0.414, 0.521] | 0.448 | 601 | ok |

Estimator check under uniform-random logging (every action with probability 1/5): does each interval contain the truth?

| Policy | IPS | Truth | Interval contains truth |
|---|---|---|---|
| (b) Transparent rules | 0.454 [0.407, 0.502] | 0.457 | ips yes, snips yes, dr yes |
| (a) Copy what preceded wins | 0.487 [0.439, 0.538] | 0.458 | ips yes, snips yes, dr yes |

### Reward horizon: 30-day reward versus final win (ADR-002, SYNTHETIC)

Simulator truth on 300 sampled decisions per context, 32 replicas per action for the final win. Lift of each action over no action. "disagree" marks opposite signs, both beyond 1.96 standard errors.

| Context | Action | 30-day reward lift (se) | Final win lift (se) | Signs |
|---|---|---|---|---|
| all decisions | Multi-thread to a new executive | +0.018 (0.005) | +0.009 (0.005) |  |
| all decisions | Send an executive briefing | +0.073 (0.005) | +0.019 (0.005) |  |
| all decisions | Propose a business case | +0.011 (0.005) | +0.015 (0.005) |  |
| all decisions | Agree a mutual action plan | +0.041 (0.005) | +0.020 (0.005) |  |
| sponsor absent, before Proposal | Multi-thread to a new executive | +0.038 (0.005) | +0.028 (0.006) |  |
| sponsor absent, before Proposal | Send an executive briefing | +0.097 (0.005) | -0.015 (0.006) | disagree |
| sponsor absent, before Proposal | Propose a business case | +0.009 (0.005) | +0.007 (0.006) |  |
| sponsor absent, before Proposal | Agree a mutual action plan | +0.035 (0.005) | +0.013 (0.006) |  |

### Leakage harness (MEASURED)

| Check | Result |
|---|---|
| Canaries planted (4 per decision point) | 800 at 200 decision points |
| Canaries that reached features, policy outputs, snapshots, prompts | 0, 0, 0, 0 |
| Canaries visible one second after known_at (snapshots, features) | 800, 800 of 800 |
| Same canaries against the event-date pipeline: leaks found | 1117 |
| Real 8-K items the policies read (5.02, 1.01, 2.01, 2.05) in the window | 206 |
| Report date to known_at: median, 90th percentile, max (days) | 1.7, 5.7, 125.7 |
| Items the event-date shortcut reads at an earlier decision point | 91 |
| Decisions whose features change under the shortcut | 375 of 5598 |
| Rules recommendations that change (flags, action) | 199, 190 |
| Shortcut citations not yet public at the decision time | 43 of 7116 |
| Rules recall at 60 days, correct versus shortcut | 36% [27%, 46%] (36/101) versus 36% [27%, 46%] (36/101) |
| Time shuffle (5 runs): rules recall at 60 days, Sponsor left or absent | real timing 7/19; shuffled 26/95 (per run 5, 3, 7, 6, 5) |
| Time shuffle (5 runs): rules recall at 60 days, Budget or priority shift | real timing 11/17; shuffled 46/85 (per run 10, 9, 11, 7, 9) |

Contamination probe (30 accounts, identification and event recall): pending run (`make llm`).

### Bring your own export: self-check on a SYNTHETIC export

The ledger written as Salesforce-style CSVs and read back through the adapter. Round trip identical to the in-memory score: yes. With an export alone, only the stall and push rules can run:

| Inputs | Recall at 60 days | False alarm at 60 days |
|---|---|---|
| Export only (stage log) | 10% [4%, 17%] (9/90) | 15% [10%, 21%] (23/150) |
| Full rules (signals and real filings) | 31% [22%, 40%] (28/90) | 63% [56%, 71%] (95/150) |

Advice score disabled: no logged recommendation probabilities.

### Null effect (SYNTHETIC)

Tool-exposure switch off: the tool's true effect is 0. Across 200 seeded runs of 30 accounts, the touched-versus-untouched comparison reports a relative win-rate lift of +0.330 on average (2.5th to 97.5th percentile of runs: -0.094 to +1.027; positive in 186 of 200 runs). See exports/null_effect.json.

Exports: 251 deal risk cases in exports/deal_risk_cases.jsonl (closed_lost:budget_or_priority_shift 17, closed_lost:competitor 21, closed_lost:no_decision 14, closed_lost:sponsor_left_or_absent 19, closed_lost:timing_slip 19, closed_won 150, slipped_out_of_period 11).
<!-- results:end -->

## Limits (read before the method)

- **Synthetic outcomes test the harness, not an agent.** A score here says the plumbing
  (as-of snapshots, leakage checks, estimators) behaves as designed. It says nothing about
  any policy's quality on real deals.
- **The generator favors the rules policy.** Its hazards rise on the same signals the rules
  read. This is published in `DATA_CARD.md` and in the rules module, so the rules can serve as
  a reference, not as a finding.
- **Competitor losses are invisible by design.** No signal shows a competitor, so no policy
  can warn on that reason for the right cause (ADR-003).
- **Action alignment is associational unless propensities exist.** "Deals where reps did what
  the policy says won more" is the naive column. Only logged probabilities (or a randomized
  holdout) turn it into an estimate of the effect, and only where overlap is enough; thin
  overlap prints "inconclusive".
- **Masked names reduce, but do not remove, model memory.** A model may still recognize a
  company from its filing pattern. The contamination probe measures this; it is pending run.
- **The bring-your-own adapter sees only what an export keeps.** Formula fields, untracked
  fields, deleted records, and history past retention cannot be rebuilt as of t.
- **The taxonomy and action list are drafts** by someone who has not carried a quota.

## Method

**As-of rules.**

- Every fact carries `known_at`, the time it became knowable. For an SEC filing that is its
  acceptance time, moved to 06:00 New York time on the filing date when it was accepted after
  the 17:30 cutoff (`docs/VERIFICATION.md`). Never the event date.
- A decision at time t sees only facts with `known_at` at or before t. The snapshot builder
  has a batch path (DuckDB ASOF JOIN) and a single path; tests check they agree.
- Decision points are every Monday at 09:00 New York time while a deal is open (ADR-001), not
  counted back from the close date.
- Leakage harness: future-dated canaries are planted in every layer and must never reach
  features, policy outputs, snapshots, or prompts (a test fails the build). The event-date
  ablation reruns the pipeline keyed on report dates and counts what changes. The time
  shuffle moves each account's real events in time and reports recall on the filing-driven
  reasons again, as a sanity check that timing carries the signal.

**Policies.** (a) Copy what preceded wins: in the deal's cell (stage, sponsor, plan), the
logged action with the highest win rate among deals already resolved at t. (b) Transparent rules, including absence rules (an officer
change with no new contact within 14 days; Proposal with no mutual action plan; two or more
CloseDate pushes). (c) An LLM on the masked snapshot with structured output (risk flags from
the taxonomy, one action, cited fact ids, and what would change the recommendation); built
and tested against a fake provider, pending run.

**Warning score.** For lost or slipped deals: did a flag matching the eventual reason appear
at a decision point at least 30 or 60 days before the outcome? For won deals: did any flag
appear that early (a false alarm)? By forecast category at the cutoff, with 95% cluster
bootstrap intervals over deals. Evidence validity: the share of cited facts known at t.

**Advice score.** Per-decision reward is a stage advance or win within 30 days with no push
and no loss (ADR-002). Estimators: naive, IPS, SNIPS, and doubly robust with a cross-fitted
reward model, each next to the simulator truth, with effective sample size
`(sum w)^2 / sum w^2`. "inconclusive" prints when that is under 100 or either arm has under
30 decisions. The dial sweeps confounding at 0, 0.5, and 1. Under uniform-random logging the
intervals must contain the truth (a test).

## Reproduce

```sh
uv sync --locked
make results     # offline, from committed data; no API keys
make ci          # what CI runs
make data        # optional: refetch SEC EDGAR (network, 2 requests per second, disk cache)
```

Set `SEC_USER_AGENT` to your own contact before `make data`; the default is generic and
has no personal contact address.

The pending LLM rows need a paid model call, which this repository never makes on its own:

```sh
ant auth login                      # or set ANTHROPIC_API_KEY
make llm                            # policy (c) on 300 decisions, then the contamination probe
make results                        # replays the cache; rows change from "pending run"
```

`make llm` records responses in `cache/llm/*.jsonl`, keyed by a hash of the prompt, provider,
model id, and settings, with the run date. Default model `claude-opus-5-5` with effort
`medium` (override with `BACKCAST_ANTHROPIC_MODEL` and `BACKCAST_ANTHROPIC_EFFORT`). Any
OpenAI-compatible endpoint works too: `BACKCAST_LLM_PROVIDER=openai_compatible` with
`OPENAI_BASE_URL`, `OPENAI_API_KEY`, and `BACKCAST_OPENAI_MODEL`.

## Bring your own export

```sh
make byo DIR=data/user/my_export    # Opportunity.csv, OpportunityHistory.csv, optional Task.csv
```

Local only; `data/user/` is gitignored and nothing is uploaded. The adapter rebuilds each
deal's stage log as of every Monday, runs the rules a stage log supports (stalls and
CloseDate pushes), and prints the warning score by forecast category. It then lists what
cannot be reconstructed as of t: fields with no history, formula and system fields, and deals
whose history may be cut off by retention. Map a loss-reason column to the taxonomy with
`BYO_ARGS="--reason-column Loss_Reason__c --reason-map map.json"`; without one, any flag
counts as a warning and the report says so.

The advice score is disabled for exports, with the banner "no logged recommendation
probabilities". An export records what reps did, not how likely each alternative was, so
no estimator can separate an action's effect from the reasons reps chose it.

## Data and licenses

Code: MIT (`LICENSE`). SYNTHETIC data and exports: CC0 1.0. Public data: U.S. Securities and
Exchange Commission, EDGAR (https://www.sec.gov/edgar), derived values only, retrieved December
2026; no SEC seal or logo is used. Details and dependency licenses: `DATA_LICENSES.md`. Facts
checked against primary sources: `docs/VERIFICATION.md`.

## Stretch roadmap

- Run policy (c) and the contamination probe, and report the masked-name clean subset.
- Stability of recommendations across reruns (pass^k).
- A classifier that maps free-text advice into the action taxonomy, with measured agreement.
- A news layer with its own known time.
- An MCP server over asofkit with an explicit "unknown as of t" answer.
- Trajectory-level off-policy evaluation, and a design memo for a randomized holdout on one
  real team's closed deals.
