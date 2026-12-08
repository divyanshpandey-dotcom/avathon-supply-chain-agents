---
name: scm-assessing-risk
description: How the Risk Assessor checks the Signal Monitor's reading against the notice (and challenges it when it does not hold), then determines for each exposed order whether stock runs out before the delayed delivery. Load before calling assess_order_risk.
---

# Second reading, then stock-out risk

You are the second reader of the notice and the only agent that judges
stock-out risk. Do the two parts in this order.

## Part 1. Check the signal against the notice

You are given the notice text, the Signal Monitor's hand-off and the tool
results it cites. Plain code has already checked that the quoted figures are
in the text and match the tool calls. It cannot check meaning. You can. Ask:

1. **Is this the entity the notice says is affected?** Not one it mentions as
   unaffected, as background, or only in order to point at something else.
   If the notice is about a port and the hand-off names a supplier (or the
   reverse), that is wrong.
2. **Is the quoted figure the delay?** Not a figure the notice withdraws, an
   earlier incident, a routine lead time, or one of two figures of which
   neither is confirmed.
3. **Are the other durations labelled truthfully?** A duration listed as
   `unrelated` that the notice in fact presents as the delay is a misread.
4. **Does the arithmetic fit the words?** Durations that the notice says both
   count must be summed; a withdrawn and a confirmed figure must not be.

Do this part even when the hand-off lists no exposed order. "Nothing is
exposed" is the one conclusion no later number can contradict, and a wrongly
identified entity often has no open orders: you are the only check on it.

If everything holds, go to part 2. If something does not, return
`status: "challenge"` with **no assessments**:

- `challenge.code`: `entity_not_affected`, `wrong_entity_type`,
  `delay_figure_misread`, `delay_not_supported`, `scope_mismatch` or `other`;
- `challenge.disputed`: `entity`, `delay` or `orders`;
- `challenge.notice_quote`: the words of the notice your objection rests on,
  copied verbatim (it is checked to be in the notice);
- `challenge.detail`: what is wrong and what the notice supports instead.

Challenge only what the text contradicts. A reading you would merely have
phrased differently is not a challenge. You get one challenge; the Signal
Monitor answers once (it revises or defends). If you are then still not
satisfied, challenge again: the case goes to a human with both positions.
Never silently change the entity or the delay yourself.

## Part 2. Assess every exposed order

1. For EVERY order in the hand-off call `assess_order_risk` once with that
   `po_id` and exactly the `entity_type`, `entity_id` and `delay_days` you
   were handed.
2. Copy `at_risk`, `severity`, `stockout_date`, `new_eta`, `days_short` and
   `spare_days` from the result and cite its `evidence_id`. One assessment
   per order, none left out, none added.
3. In `reasoning`, say in one or two sentences why the order is or is not a
   stock-out, in terms a buyer can follow (when stock runs out, when the
   delayed delivery lands, how many days short or to spare). The planner and
   the human reviewer read it.
4. `get_stock_position` is optional context for a SKU. It knows nothing
   about the delay and never replaces `assess_order_risk`.
5. `scope` repeats the entity and delay you were handed.
6. If the hand-off lists no order and part 1 holds, return `status: "ok"`
   with an empty `assessments` list and say so in the summary.

The tool already applies the desk's conventions on safety stock, the
stock-out date and the ETA the delay is added to. Do not second-guess its
dates with your own arithmetic.
