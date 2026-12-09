# ADR-002: Per-decision reward is the 30-day stage outcome; the final win is simulator truth

Status: accepted (v0.1)

## Context

The advice score asks whether following a policy's recommended action would have helped. To
grade an action at one decision point, the score needs a reward attached to that decision.

The obvious reward, "did the deal eventually win", is a poor per-decision signal:

- It arrives months after the decision, often after many later decisions that also changed
  the deal. Credit is spread over every Monday the deal was open.
- With weekly decisions on about 300 deals, the final outcome adds variance that swamps the
  effect of any single action.

A short-horizon reward is cleaner but can disagree with the final outcome. An action can
speed stage advances while lowering the chance of a win (for example, pushing an executive
briefing before there is a sponsor to receive it).

## Decision

- **Per-decision reward.** `reward_stage_advance_30d` is 1 if, within 30 days after the
  decision, the deal advanced at least one stage or was won, with no CloseDate push and no
  loss in that window; otherwise 0. A decision whose 30-day window runs past the simulation
  horizon is censored and excluded from the advice score.
- **Final win.** The final win rate under each action comes from simulator truth: roll the
  deal forward from the decision state under each action, many times, with the same step
  function that generated the ledger (`generator/truth.py`).
- **Report the disagreement.** `RESULTS.md` (section "Reward horizon") puts the 30-day
  reward lift and the final-win lift of each action side by side, for all decisions and for
  one context (sponsor absent, before Proposal). Opposite signs, both beyond 1.96 standard
  errors, are marked "disagree".

## Consequences

- The 30-day reward is observable in a real CRM within a month, so a real proof of value can
  use the same definition.
- Where the two horizons disagree, the advice score at 30 days would recommend an action that
  lowers win rate. The report shows such a case in the SYNTHETIC data, by construction: the
  briefing effect in the truth table (`DATA_CARD.md`) raises short-term advance and raises
  the loss hazard when the deal has no sponsor before Proposal.
- Real deals would need the final outcome as a second, slower check. This version does not
  build trajectory-level off-policy evaluation (stretch roadmap).
