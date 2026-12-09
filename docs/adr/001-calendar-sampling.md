# ADR-001: Sample decision dates on the calendar, not back from the close date

Status: accepted (v0.1)

## Context

A common way to describe a deal backtest is "rebuild what was known about the account six
months before the deal closed, and ask what the next move should have been." That framing is
easy to say and easy to get wrong.

Counting back from the close date conditions on the future in two ways:

1. It picks the decision date with knowledge of when the deal ended. The harness knows the
   outcome is about six months away, so even a careful as-of snapshot leaks the deal's
   remaining length.
2. It only samples deals that lasted at least six months. Short deals, which win or die
   quickly, never appear. The sample is biased toward long cycles. ASSUMPTION (not measured
   on real pipelines here): long cycles already look different, with more pushes and stalls.
   In the SYNTHETIC ledger this holds by construction.

A live system never has this information. On any Monday, a seller looks at every open deal
without knowing which ones will close next week and which will drag on.

## Decision

Decision points are sampled on the calendar: every Monday at 09:00 New York time while an
opportunity is open, from its first Monday after creation until the week its outcome is
recorded (or the simulation horizon). This holds for the SYNTHETIC ledger, the warning score,
the advice score, and the bring-your-own-export adapter (`calendar_decisions`).

A snapshot at decision time t holds only facts whose `known_at` is at or before t. Public
filings use their acceptance-based `known_at`, never their event date (see the event-date
ablation in the leakage harness).

The "L days before the outcome" view stays, as a display slice. The warning score asks
whether a matching flag appeared at a calendar-sampled decision point at least 30 or 60 days
before the outcome. It reads the slice off decisions that were sampled without knowing the
outcome; it does not choose decision dates from the outcome.

## Consequences

- The sample covers short and long deals alike, at the rate a live system would see them.
- `RESULTS.md` (section "Decision sampling (ADR-001)") shows what a fixed look-back keeps:
  the number of resolved deals with any decision point 30, 60, or 180 days before their
  outcome, and the median cycle length of those deals next to all resolved deals. The
  six-month view keeps the long deals only.
- Weekly sampling weights long deals by their length in the advice score (one decision per
  open week). Intervals are cluster bootstraps over deals, so a long deal does not count as
  many independent observations.
- This is a refinement of the common "six months before close" framing, not a rejection of
  it: the six-month question is still answerable, as a slice, without biasing the sample.
- The exported cases (`exports/deal_risk_cases.jsonl`) follow the same rule: each resolved
  deal contributes one decision Monday drawn uniformly at random (seeded) from its open
  weeks, never chosen from the outcome. `RESULTS.md` reports how far those dates fall from
  the outcome, and a test checks that changing an outcome does not move the dates.
