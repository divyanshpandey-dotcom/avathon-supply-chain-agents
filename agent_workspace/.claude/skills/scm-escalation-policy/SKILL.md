---
name: scm-escalation-policy
description: When an agent must hand a case to a human instead of answering, which escalation code to use, and what an escalation must contain. Load before returning status escalate, and whenever you are unsure whether to proceed.
---

# Escalating

An escalation is a correct, complete answer. It is how this system avoids
acting on a guess. Use it when one of these is true; do not use it to avoid
work a tool can do.

| Situation | Code | Who usually raises it |
| --- | --- | --- |
| the named entity is not in the master data, or a referenced record does not exist | `unknown_entity` | Signal Monitor |
| the name fits more than one entity | `ambiguous_entity` | Signal Monitor |
| the notice states no delay | `no_delay_stated` | Signal Monitor |
| two different delays, neither confirmed | `conflicting_delays` | Signal Monitor |
| a tool keeps failing, or the tool-call limit is reached | `tool_failure` | anyone |
| the hand-off you received does not hold together and a challenge is not open to you | `inconsistent_input` | Risk Assessor, Mitigation Planner |
| anything else that prevents a correct answer (for example a duration that is not whole days) | `other` | anyone |

An escalation needs:

- `status: "escalate"` and `escalation.code`;
- `escalation.detail`: one or two sentences a person can act on: what you
  found, what is missing or contradictory, and the words of the notice or
  the tool result that show it;
- everything you did establish (leave the rest empty; never fill a field
  with a guess to make the message look complete).

Not reasons to escalate: an entity with zero open orders (that is
`no_exposure`); orders that are exposed but not at risk (`monitor`); a notice
that identifies the entity by reference (resolve it); a withdrawn figure next
to a confirmed one (use the confirmed one).
