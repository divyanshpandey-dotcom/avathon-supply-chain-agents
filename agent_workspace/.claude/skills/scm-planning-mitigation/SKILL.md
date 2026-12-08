---
name: scm-planning-mitigation
description: How the Mitigation Planner chooses and justifies one response per at-risk order from the costed options, accounts for the options it rejects, writes the approval brief for the human reviewer, and commits validated actions. Load before calling get_mitigation_options or submit_action.
---

# Choosing, justifying and committing a mitigation

## Planning turn

1. For each order with `at_risk` true, call `get_mitigation_options` once
   with that `po_id` and exactly the scope you were handed. Make no call for
   orders that are not at risk.
2. The tool lists every option (expedite, each eligible alternate supplier,
   wait) with `action_cost`, `total_cost`, `arrival_date` and
   `residual_shortage_days`. The order of the list means nothing. **You
   choose.** Compare the options yourself under the desk's option rule:
   lowest `total_cost` (action cost plus the penalty for shortage that
   remains); if equal, earliest `arrival_date`; if still equal, expedite
   before alternate supplier before wait; if still equal, lowest supplier id.
   Waiting wins when a short shortage costs less than acting.
3. Recommend exactly one option per at-risk order. Copy `option`,
   `supplier_id`, `action_cost`, `total_cost`, `arrival_date` and
   `residual_shortage_days` from the chosen option and cite the result's
   `evidence_id`.
4. `rationale`: why this option, in figures: what it costs, when it arrives,
   what shortage remains.
5. `alternatives_considered`: one entry for EVERY other option the tool
   returned, with its `total_cost` copied from the tool and `why_not`: the
   concrete reason it loses (costs more by how much, arrives later, leaves
   more days short).
6. `approval_brief`: two to four sentences for the person who signs off the
   spend. Say what is at stake (which part, when it runs out, how many days
   short), what you propose and what it costs, and what happens if it is
   rejected. No jargon, no field names. If `recall_confirmed_facts` is
   available, look up `reviewer_override` for the SKU and mention a previous
   reviewer decision that bears on this one; it informs the brief, it does
   not change the rule.
7. `proposed_outcome`: `mitigate` if at least one order is at risk;
   `monitor` if orders are exposed but none is at risk; `no_exposure` if no
   order is exposed. `escalate` only together with status `escalate`.

Your plan is checked by plain code before anyone sees it: figures against the
tool results, the choice against the option rule, completeness of the
alternatives. If it is rejected you get the findings once; correct exactly
those.

## Commit turn

You are given your own validated plan. Call `submit_action` once per
recommendation with exactly its `po_id`, `option` and `supplier_id`. Nothing
else is accepted. A costly action pauses for a reviewer, who may approve it,
replace it with another offered option, or reject it.

- If a call is refused or rejected, do not retry it and do not submit a
  different option.
- Report per order what the tool result says: `recorded` (with the option
  and supplier actually recorded, which differ from yours if the reviewer
  replaced them), `rejected`, or `failed`.
- Say who decided exactly as the result's `decided_by` states: `human`,
  `scripted_policy` or `auto_approval_rule`. A scripted policy is not a
  person and must not be called a human reviewer.
