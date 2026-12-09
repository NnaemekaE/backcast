# ADR-003: Loss taxonomy and action list, DRAFT v0.1

Status: DRAFT v0.1, offered for correction by sales leaders

## Context

The warning score needs a closed list of reasons a deal is lost, so that a flag can be graded
against the eventual reason. The advice score needs a closed list of actions, so that logged
probabilities can be compared across policies. Free text cannot be scored without a
classifier, and a classifier adds its own error.

Neither list has been reviewed by people who carry a quota. Both are drafts.

## Decision

Loss reasons (`backcast/taxonomy.py`, codes are stable):

| Code | Label | What the SYNTHETIC generator ties it to |
|---|---|---|
| `sponsor_left_or_absent` | Sponsor left or absent | No executive sponsor at Solution or later; a sponsor lost to a real officer change (8-K Item 5.02) with no new contact afterwards |
| `budget_or_priority_shift` | Budget or priority shift | A real 8-K Item 1.01, 2.01, or 2.05 known in the last 90 days; a real revenue decline known from XBRL |
| `competitor` | Competitor | A hidden competitor flag that no CRM signal shows |
| `no_decision` | No decision | Proposal or later with no mutual action plan; long stalls in a stage |
| `timing_slip` | Timing slip | Repeated CloseDate pushes |

A deal that slips out of the period (still open 120 days after its first CloseDate) is graded
against `timing_slip`.

Actions:

| Code | Label |
|---|---|
| `multi_thread_new_executive` | Multi-thread to a new executive |
| `send_executive_briefing` | Send an executive briefing |
| `propose_business_case` | Propose a business case |
| `agree_mutual_action_plan` | Agree a mutual action plan |
| `no_action` | No action |

One reason per lost deal. One action per decision.

## Consequences

- `competitor` is deliberately unobservable. No policy that reads only CRM signals and public
  filings can warn on it for the right reason. The rules policy has no competitor rule, so its
  recall there is zero by construction; any other policy's recall there comes from flags that
  happened to fire. That is the intended reading: some losses are invisible to the data, and
  a warning score should say so instead of hiding it in an average.
- ASSUMPTION (from common CRM practice, not measured here): real loss reasons are entered at
  close, often by the person who lost the deal, and often as free text. The adapter takes an optional reason column and a mapping to these codes; without
  one, any flag counts as a warning and the report says so.
- The lists are short on purpose. Adding a reason or an action changes the score's meaning,
  so a change gets a new version number (v0.2) and a note in this file.
- Questions for reviewers: Is "no decision" one reason or several? Should "champion left"
  and "sponsor never engaged" be split? Which actions are missing (pricing concession,
  customer reference, executive dinner)? Which of these does a seller actually log?
