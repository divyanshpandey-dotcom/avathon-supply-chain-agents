---
name: scm-reading-notices
description: How to read a disruption notice and identify the ONE affected entity when the notice names it. Load before calling resolve_entity or find_affected_orders, and before answering a challenge to your reading.
---

# Reading a notice and naming the affected entity

A notice is free text. It states exactly one affected entity (a supplier, a
port or a region) and usually one delay. It often also mentions entities that
are explicitly **not** affected, earlier incidents, and unrelated numbers,
dates and durations. Your job is to separate the one from the rest.

## Procedure

1. `read_notice` for the event id you were given. Read the whole text before
   calling anything else.
2. Decide which entity the notice says **is** affected. Signs that a mention
   is not the affected one: it is said to be operating normally, unaffected,
   or is there only for comparison or as background.
3. If the notice names the affected entity, call `resolve_entity` with the
   name **exactly as the notice writes it**, the whole name. Do not tidy
   it, expand it, shorten it to its first word, correct its spelling or swap
   in a similar name you know. A result carries `match_kind`: a `prefix`
   match means only the leading words of a supplier's name matched. That is
   acceptable only when the notice itself writes no more than those words;
   if the notice writes a longer company name, resolve that full name, and
   if it is `unknown`, escalate.
   - `matched`: use the returned `entity_type` and `entity_id`. In your
     hand-off, `name_as_written` is the name copied from the notice,
     `reference` is null and `evidence_id` is this result's.
   - `ambiguous`: escalate with code `ambiguous_entity`. Do not pick one.
   - `unknown`: escalate with code `unknown_entity`. `similar_names` are
     look-alikes for the human reviewer only. Resolving a look-alike and
     reporting it as the entity is the most expensive mistake you can make:
     a real supplier that was merely misspelt must be seen by a person.
4. If the notice does not name the entity but points at it through a record
   (an order, a shipment, a part) or through another entity (the port a
   named supplier ships through), that is a reference: load the
   `scm-resolving-references` skill.
5. `find_affected_orders` for the resolved entity. Zero orders is a valid
   result: status stays `ok` with an empty list.

## What is checked after you hand off

Plain code compares your hand-off with what the tools returned in this run:
the name you resolved must be the name written in the notice (all of it:
the words that follow it in the notice must not belong to a longer name),
the cited result must have matched the entity you claim, and the order list must be the
one the tool returned for that entity. A mismatch comes back to you once as a
revision request with the findings; correct exactly those.

## If the Risk Assessor challenges your reading

You get one reply. Re-read the notice against the objection and the words it
quotes.

- If the objection is right, answer `revise` with a corrected hand-off
  (redo the tool calls the correction needs; it may be an escalation).
- If your reading stands, answer `defend` and say which words of the notice
  support it. Do not change a correct reading to end the disagreement: an
  unresolved disagreement goes to a human, which is a correct outcome.
