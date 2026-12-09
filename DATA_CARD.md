# Data card: the SYNTHETIC deal ledger

Every deal, rep, action, signal, and outcome in `data/SYNTHETIC/` is SYNTHETIC. The public
events that shift deal hazards are real (SEC EDGAR, see `DATA_LICENSES.md`). Nothing here
describes any company's real sales, any real customer relationship, or any vendor's product
(NOT A CLAIM).

## What it is for

Testing the harness: the as-of snapshot builder, the leakage checks, the warning and advice
scores, and the estimators. Because the generator is known, the true value of every policy
is known too, so the scores can be checked against it.

It is not evidence about how real deals behave, how real sellers act, or how any agent
performs on real data.

## How it is made

- **Code.** `backcast/generator/` (`config.py`, `exogenous.py`, `sim.py`, `ledger.py`,
  `truth.py`). Seeded with NumPy's PCG64 generator. Default seed 20240101.
- **Command.** `make results` regenerates the committed tables with everything else;
  `make synthetic` writes only the tables. A test compares the committed tables with a fresh
  run of the generator. `data/SYNTHETIC/MANIFEST.json` records
  the seed, the top-level parameters, row counts, and a sha256 of each table.
- **Accounts.** The 30 public companies in `data/public/universe.csv`. Each is shown as a
  pseudonym with its SIC code ("Acct-14, SIC 3674") on the scorecard and in model prompts. The
  pseudonym-to-CIK mapping is in `accounts_SYNTHETIC.parquet`, and every exported case
  carries the CIK, because replay cards and cases link to the real filing behind a flag. The
  pseudonyms are therefore reversible by design: they keep real names out of the page and
  the prompts, not out of the repository. The companies did nothing in this ledger; every
  deal and every outcome next to a pseudonym is fictional. Only their public filing dates,
  item codes, and reported revenue are used.
- **Opportunities.** About 300, each created on a weekday in a week starting 2024-01-01 to
  2025-06-30, at a random account, for a fictional enterprise software seller. The simulation
  stops at 2025-12-31, the last day covered by the committed 8-K data.
- **Weekly step.** Every Monday at 09:00 New York time while a deal is open (ADR-001):
  1. The logged rep policy draws one of five actions, and the action takes effect.
  2. A real 8-K Item 5.02 that became public during the week may remove the deal's sponsor;
     the rep records it in the CRM after a lag.
  3. Loss hazards by reason (taxonomy DRAFT v0.1) apply, raised by deal signals and by real
     8-K items and XBRL revenue declines at their real `known_at`.
  4. The deal may advance a stage. An advance from Negotiation is a win.
  5. A CloseDate that has passed is pushed. A deal still open 120 days after its first
     CloseDate slips out of the period.
  6. Contacts and sponsors change on their own with small probabilities.
- **Truth.** `generator/truth.py` rolls any decision state forward under each action with
  the same step function, many times, to give the true 30-day reward and the true final win
  rate. The truth is the generator's own behavior, not a second model of it.

## Tables

All tables have an `is_synthetic` column set to true.

| File | Rows | What one row is |
|---|---|---|
| `accounts_SYNTHETIC.parquet` | 30 | An account: entity id, CIK, pseudonym, SIC, `tool_exposed` |
| `deals_SYNTHETIC.parquet` | about 300 | An opportunity: creation time, initial amount and CloseDate, outcome, loss reason, outcome time |
| `stage_history_SYNTHETIC.parquet` | one per saved change | A stage-log row shaped like OpportunityHistory: CreatedDate, StageName, Amount, CloseDate, Probability, ForecastCategory, PrevAmount, PrevCloseDate |
| `signals_SYNTHETIC.parquet` | one per change | A deal signal as recorded in the CRM, with its `known_at`: contacts engaged, executive sponsor present, mutual action plan present |
| `action_log_SYNTHETIC.parquet` | one per decision | A logged decision: time, action taken, its probability, the probability of every action, a context snapshot id, the logging policy, the dial |
| `decision_outcomes_SYNTHETIC.parquet` | one per decision | The 30-day reward (ADR-002), when it became known, and whether it is censored by the horizon |
| `latent_truth_SYNTHETIC.parquet` | one per deal | Hidden state no policy reads: deal health, deal quality, account health, competitor present |
| `truth_table_SYNTHETIC.parquet` | one per effect | The hidden action-effect table (below) |

Row counts for the committed seed are in `RESULTS.md`.

## The logged rep policy

Each Monday the rep picks one action with probabilities from a softmax over simple context
scores: multi-threading is likelier without a sponsor or with few contacts, a business case
in Solution or Proposal or after a budget event, a mutual action plan at Proposal or later
without one, a briefing from Solution on. Every action keeps a floor probability of
`epsilon / 5`, so overlap is never zero. The probability of the action taken and of every
alternative is logged. That is what makes the advice score gradable here and not on a plain
CRM export.

**Confounding dial.** At dial d, the log-odds of every non-null action rise by
`d * dial_strength * deal_health`. At 0, reps act regardless of how healthy the deal is. At 1,
they act much more often on deals that were going to do well anyway, so "deals where reps
acted won more" overstates every action. The advice panel sweeps the dial at 0, 0.5, and 1.

**Uniform logging.** `logging_policy="uniform"` makes every action equally likely. The test
suite uses it to check that the IPS (inverse propensity scoring), SNIPS (self-normalized
IPS), and DR (doubly robust) intervals contain the simulator truth.

## Tool-exposure switch and the null effect

Each account is "touched" by a tool with a probability that rises with account health under
the dial (reps use the tool more where things are going well). With the switch on, deals at
touched accounts get `tool_effect_logodds` added to their stage-advance log-odds and their loss
hazards multiplied by `exp(-tool_effect_logodds)`. With the switch off,
the tool's true effect is exactly zero: changing which accounts are touched changes no
outcome (a test checks this).

`exports/null_effect.json` runs the generator with the switch off over many seeds and reports
what a touched-versus-untouched win-rate comparison says anyway. The true effect is 0; the
reported lift is confounding.

`naive_touched_vs_untouched_lift` is a RELATIVE lift, not an absolute difference in win
rates. Per run it is (win rate of resolved deals at touched accounts) / (win rate at other
accounts) - 1; the file reports the mean over runs. A value of 0.33 means touched accounts
won 33% more often in relative terms (for example 0.40 against 0.30), not 33 percentage
points more. `ci_low` and `ci_high` are the 2.5th and 97.5th percentiles of the per-run lift.
The file's `params.lift_definition` and `params.lift_unit` and the schema's field
descriptions say the same.

## Labels

- **Loss reasons and outcomes** are generator output: the reason whose hazard fired.
- **Expected flags** in `exports/deal_risk_cases.jsonl` are derived by rule, not
  hand-annotated. They are a visible-condition proxy for the generator's hazards: a taxonomy
  code is expected at the case's as-of time when a condition visible in the snapshot would,
  by the generator's hazard formulas, raise that reason's weekly hazard to at least twice its
  base rate. The generator's own state can differ: the CRM records a sponsor loss days after
  it happens, and a budget window can end between Mondays. `RESULTS.md` reports, per code,
  how often the proxy agrees with the generator's hazard state at each case. `competitor` is
  never expected, because its cause is hidden, although the generator raises it on some
  deals.
- **Case dates.** Each case's as-of time is one Monday drawn at random (seeded) from the
  Mondays the deal was open (ADR-001). It is never chosen from the outcome date, so some
  cases sit days before the outcome and some many months before; `RESULTS.md` reports the
  spread.
- **No hand labels** exist in this version. Nothing in this repository was labeled by a
  person.

## Known biases (published on purpose)

- **The generator favors the rules policy.** Hazards rise on the same kinds of signals the
  rules read (no sponsor late, no mutual action plan at Proposal, pushes, stalls, officer
  changes, budget events). A rules policy scoring well here says the harness works, not that
  the rules work on real deals.
- **Competitor losses are invisible** to every policy by design (ADR-003).
- **One reason per lost deal**, and one action per week. Real deals have several causes and
  several touches.
- **The action effects are chosen**, not learned. Their signs and sizes are guesses for
  testing, listed below.
- **Weekly granularity.** Nothing happens between Mondays except public events and the lags
  that carry them into the CRM.
- **Real companies, fictional deals.** Account-level shocks come from real filings, but no
  company bought anything. Pseudonyms reduce, but do not remove, a model's ability to
  recognize a company from its filing pattern; the contamination probe measures this when run.

## Parameters

Written by `make results` from `backcast/generator/config.py`. Do not edit by hand.

<!-- params:start -->
**Generator** (ASSUMPTION)

| Parameter | Value |
|---|---|
| `seed` | 20240101 |
| `n_opportunities` | 300 |
| `created_from` | 2024-01-01 |
| `created_to` | 2025-06-30 |
| `horizon` | 2025-12-31 |
| `logging_policy` | rep |
| `confounding_dial` | 0.5 |
| `dial_strength` | 1.2 |
| `epsilon` | 0.05 |
| `tool_exposure_switch` | True |
| `tool_effect_logodds` | 0.25 |
| `tool_dial_strength` | 1.5 |

**Hazards (weekly, before rep actions)** (ASSUMPTION)

| Parameter | Value |
|---|---|
| `base_advance` | 0.1, 0.09, 0.08, 0.07, 0.08 |
| `adv_offset` | -0.4 |
| `adv_health` | 0.5 |
| `adv_sponsor` | 0.3 |
| `adv_plan_late` | 0.4 |
| `adv_per_contact` | 0.08 |
| `adv_contacts_cap` | 6 |
| `loss_health` | 0.4 |
| `sponsor_base` | 0.002 |
| `sponsor_absent` | 0.01 |
| `sponsor_unanswered` | 0.03 |
| `unanswered_days` | 56 |
| `budget_base` | 0.002 |
| `budget_event` | 0.015 |
| `budget_revenue` | 0.008 |
| `competitor_base` | 0.003 |
| `competitor_present` | 0.008 |
| `competitor_prob` | 0.3 |
| `no_decision_base` | 0.002 |
| `no_decision_no_plan` | 0.006 |
| `no_decision_stall_per_week` | 0.0006 |
| `stall_after_days` | 56 |
| `timing_per_push` | 0.004 |
| `sponsor_shock_prob` | 0.4 |
| `notice_lag_days` | 2, 10 |
| `organic_contact_prob` | 0.05 |
| `organic_sponsor_prob` | 0.02 |
| `push_days` | 21, 63 |
| `push_amount_cut_prob` | 0.3 |
| `push_amount_cut` | 0.85, 1 |
| `slip_after_days` | 120 |
| `cycle_median_days` | 150 |
| `cycle_sigma` | 0.35 |
| `amount_median` | 120000 |
| `amount_sigma` | 0.8 |
| `initial_sponsor` | 0.5 |
| `initial_sponsor_health` | 0.1 |
| `initial_contacts_mean` | 1 |

**Action effects (the hidden truth table)** (ASSUMPTION)

| Parameter | Value |
|---|---|
| `boost_days` | 28 |
| `mt_contact_prob` | 0.6 |
| `mt_sponsor_restore_prob` | 0.5 |
| `mt_advance` | 0.1 |
| `br_advance` | 0.6 |
| `br_premature_loss_mult` | 1.6 |
| `bc_days` | 56 |
| `bc_budget_mult_event` | 0.35 |
| `bc_budget_mult_other` | 0.8 |
| `bc_advance_mid` | 0.3 |
| `map_set_prob` | 0.6 |
| `map_advance` | 0.2 |

**Truth table as stored** (`data/SYNTHETIC/truth_table_SYNTHETIC.parquet`)

| Action | Context | Effect | Value | Days |
|---|---|---|---|---|
| multi_thread_new_executive | always | new contact engaged (probability) | 0.6 | 0 |
| multi_thread_new_executive | sponsor absent | sponsor restored (probability) | 0.5 | 0 |
| multi_thread_new_executive | always | advance log-odds | 0.1 | 28 |
| send_executive_briefing | always | advance log-odds | 0.6 | 28 |
| send_executive_briefing | sponsor absent and stage before Proposal | loss hazard multiplier until close | 1.6 | until close |
| propose_business_case | budget or priority event known in last 90 days | budget hazard multiplier | 0.35 | 56 |
| propose_business_case | otherwise | budget hazard multiplier | 0.8 | 56 |
| propose_business_case | stage Solution or Proposal | advance log-odds | 0.3 | 28 |
| agree_mutual_action_plan | stage Solution or later and no plan | plan agreed (probability) | 0.6 | 0 |
| agree_mutual_action_plan | always | advance log-odds | 0.2 | 28 |
| no_action | always | none | 0 | 0 |
<!-- params:end -->

## License

The generator code is MIT (`LICENSE`). The generated tables are dedicated to the public domain
under CC0 1.0 (https://creativecommons.org/publicdomain/zero/1.0/). The SEC-derived values they
are keyed on keep the SEC attribution in `DATA_LICENSES.md`.
