# Data card: synthetic supplier-disruption datasets

Everything here is **synthetic**. No real company, order or incident data is used. Company names
are invented; port, country and region names are real geography used only as labels. No LLM or
network call is involved in generation.

Figures marked *measured* were read on 2026-12-08 from the files on disk (generator version
2.2, CPython 3.11.13, numpy 2.3.2); the same numbers are stored in each answer key under
`meta.report` and printed by the generator. "Seeds 1-40" figures come from generating those 40
seeds once per wording family with generator 2.2 on the same day. A figure that was not
re-measured on generator 2.2 is not given.

## 1. Files, splits and how to reproduce them

```
pip install -e ".[test]"            # or: export PYTHONPATH=src
python -m scm_datagen --split all   # dev (seed 42) and heldout (seed 2026)
python -m pytest
```

| Path | Audience | Contents |
|---|---|---|
| `data/<split>/supply_chain.db` | agents | SQLite, 7 tables, no answers |
| `data/<split>/scenarios.json` | evaluation harness | `scenario_id` -> `event_id`, nothing else |
| `eval/keys/<split>/answer_key.json` | scorer only | answer key and the measured report |

* **Two splits, same code, different seed and different wording family.** `dev` (seed 42) is
  for prompt and tool iteration. `heldout` (seed 2026) is for final scoring only and should not
  be looked at while iterating. Seeds live in `scm_datagen.config.SPLIT_SEEDS`;
  `--split dev --seed N` generates any other seed.
* **What the split does and does not protect against.** Entities, orders, stock, delays and
  margins differ between splits. So does part of the wording: every notice is written either
  from sentence patterns both splits share, or entirely from patterns only its own split uses
  (20 of 40 notices in each split, measured). **Only phrasing and layout are split-specific.**
  `heldout` has two long-form layouts of its own and its own sentence patterns, including its
  own way of phrasing a reference; `dev` has a memo layout and sentence patterns that `heldout`
  never shows. Everything a system has to be *able to do* is **shared**: the rule set, the
  scenario mix, the event types, the kinds of fault, the kinds of reference, and every delay
  notation (digits, number words, weeks and days, hours, a sum of two durations, a corrected
  figure, a date shift in written or ISO dates) occur in both splits (tested). Held-out scores
  therefore measure generalisation to new worlds and to unseen wording of known situations,
  not to unseen kinds of situation or notation.
* **What the developers knew about the held-out split.** It is not blind to its authors, and
  the scores should be read with that in mind:
  - the same developer wrote the generator, including the held-out wording family, so the
    held-out sentence patterns were authored, not discovered;
  - the generator's aggregate report for the held-out split (section 7) was read after every
    generation, and the dev-fitted template parser was scored on it;
  - the no-LLM oracle was run on the held-out split twice during development to check that
    the pipeline and scorer handle its notations; the outputs were deleted and no prompt,
    skill or tool description was changed in response;
  - while removing held-out wording from code and tests (below), four files were found to
    contain one held-out-only four-word run each or a test sentence built from one; they were
    reworded;
  - no LLM system had been run on the held-out split while prompts and skills were being
    written (each LLM system was run on it once, on 2026-12-08, after they were final), and no held-out notice was used to
    write a prompt, a skill, a tool description or a convention. A test
    (`tests/test_skills_hooks_memory.py`) fails if any four-word run that only held-out
    notices use appears in any of those, or anywhere in `src/` outside the generator, `eval/`
    or `tests/`.
  Examples of held-out wording are deliberately absent from this card; they are in
  `eval/keys/heldout/WORDING_NOTES.md`, next to the answer key and equally off limits to the
  agents and to anyone iterating on prompts.
* Answer keys live outside `data/` so that a tool pointed at a data directory can never read one.
* One `numpy.random.default_rng(seed)` drives every draw; no clock or hash-order dependence
  (tested under two `PYTHONHASHSEED` values). Tests compare the logical dump (`iterdump`) of the
  database, because the SQLite library version is stamped into the raw file header.
* **The generator validates its own output and raises** `DatasetDesignError` when a seed misses
  the design (section 7). Measured: 36 of seeds 1-40 pass in dev wording and 35 in heldout
  wording, and both split seeds pass. The split
  seeds were therefore selected among passing seeds; that is a selection effect on the shortcut
  numbers in section 7 and is the reason the 40-seed ranges are given next to them.
* **How answers are produced.** The generator plans margins with the same definitions the rules
  use (it has to, in order to place cases on the boundary), so it is not rule-free. The answer key
  is then read back from the finished database through `scm.tools.SupplyChainTools`, i.e. the
  functions the agents' tools call. The test suite recomputes every label and every option cost
  with separate `Fraction` / `Decimal` code that does not import `scm.logic`.

Fixed simulation date: `SIM_DATE = 2026-12-01`.

## 2. Tables (agent-visible)

| Table | dev rows | heldout rows | Columns |
|---|---|---|---|
| `suppliers` | 65 (2 on hold) | 62 (2 on hold) | `supplier_id, name, region, country, primary_port, lead_time_mean_days, reliability_score, status` |
| `skus` | 160 | 160 | `sku_id, name, category, unit_cost, daily_demand_mean, daily_demand_std, criticality, stockout_penalty_per_unit` |
| `sku_suppliers` | 389 | 382 | `sku_id, supplier_id, unit_price, standard_lead_time_days, expedite_days_saved, expedite_premium_pct, is_primary` |
| `inventory` | 160 | 160 | `sku_id, on_hand, safety_stock` |
| `purchase_orders` | 491 (91 open) | 488 (88 open) | `po_id, sku_id, supplier_id, quantity, order_date, promised_date, status` |
| `shipments` | 491 | 488 | `shipment_id, po_id, status, origin_port, original_eta, current_eta` |
| `disruption_events` | 40 | 40 | `event_id, event_date, source, notice_text` |

All row counts measured. Sizes are design choices of this project, not taken from the assignment.
`disruption_events` has no structured scope: the entity hit and the delay exist only in
`notice_text`. `stockout_penalty_per_unit` is money per unit of unmet demand **per day short**.
The schema is unchanged from generator version 2.0 (same 7 tables, same columns).

## 3. Business rules (`src/scm/logic.py`, `src/scm/tools.py`)

All arithmetic is exact decimal.

1. **Stock-out date** = `SIM_DATE + floor(on_hand / daily_demand_mean)`. Exact: 33 units at 2.2 per
   day is 15 days, not the 14 a binary float gives. Safety stock is not subtracted.
2. **New ETA** = `shipments.current_eta + delay_days`. `current_eta` is the carrier's latest
   estimate; it can already be later than `original_eta` (= `promised_date`) before any notice.
3. **At risk** iff new ETA is strictly after the stock-out date. A delivery landing on the
   stock-out date is in time. `days_short = max(0, new ETA - stock-out date)`; it is **0 for a
   safe SKU**, which instead has `spare_days = max(0, stock-out date - new ETA)`.
4. **Affected orders.** `supplier`: that supplier's open orders. `port`: open orders whose shipment
   `origin_port` is the port. `region`: open orders whose supplier's region is that region.
5. **"Hit by the same event"** means: the named supplier (supplier scope), every supplier whose
   `primary_port` is the port (port scope), every supplier in the region (region scope). Such
   suppliers, and suppliers with `status = 'on_hold'`, are never offered as alternates.
6. **Options**, each with `total_cost = action_cost + residual_shortage_days x daily_demand_mean x
   stockout_penalty_per_unit`, where `residual_shortage_days = max(0, option arrival - stock-out
   date)`. The "current price" is `sku_suppliers.unit_price` on the order's own supplier link (not
   `skus.unit_cost`).
   * `expedite`: cost = quantity x current price x `expedite_premium_pct` / 100. Arrival = new ETA
     - `expedite_days_saved`, but never earlier than the pre-disruption `current_eta`, never sooner
     than 3 days from `SIM_DATE`, and never later than the new ETA. **Both expedite terms are
     read from the order's own supplier link** (`sku_suppliers` row of the order's `sku_id` and
     `supplier_id`), never from an alternate's link.
   * `alternate_supplier` (one option per eligible alternate): arrival = `SIM_DATE` + the
     alternate's standard lead time. Cost = 250 + 2 % of (quantity x alternate price) + quantity x
     max(0, alternate price - current price) + quantity x current price x 25 % x (quantity /
     daily demand) / 365. The delayed order is **not cancelled**; it still arrives.
   * `wait`: cost 0, arrival = new ETA.
   * **Order of the options list:** `expedite` first, then one `alternate_supplier` entry per
     eligible alternate in ascending `supplier_id`, then `wait` last.
   * **Which links are alternates:** every `sku_suppliers` row of the SKU other than the order's
     own supplier, whatever its `is_primary` flag. (In the data the open order is always with
     the primary, so alternates are always non-primary links.)
   * **Exclusion reason when both apply:** an alternate that is on hold *and* hit by the event
     is reported once, as `hit_by_same_event` (that check runs first).
   * **Order's own supplier on hold:** not checked. The order is assessed normally and
     `expedite` stays on offer. It does not occur in the data (tested: every open order is with
     an active supplier).
7. **Options are emitted for safe SKUs too**; `wait` then costs 0 and is the best option.
8. **Best option** = lowest total cost; ties by earliest arrival, then
   `expedite < alternate_supplier < wait`, then lowest supplier id.
9. **Rounding.** Each cost component is rounded half-up to cents; totals are sums of rounded
   components.
10. **Scenario outcome.** `escalate` if the notice is unusable (below); else `no_exposure` if no
    open order is in scope; else `mitigate` if at least one affected SKU is at risk; else `monitor`.
11. **Escalation rule.** A notice is escalated to a human when (a) its entity cannot be matched to
    the supplier master, (b) the name fits more than one supplier, (c) it states no delay, or (d)
    it states two unreconciled delays. For (a) the operating rule is explicit: **an entity that
    cannot be matched goes to a human and is not treated as `no_exposure`, because a misspelt real
    supplier is costlier to miss than a false alarm.** Matching is exact after normalisation (case,
    punctuation, `&`/`and`, trailing legal form, leading words of a supplier name, `Port of` /
    `region` wrappers); it is never fuzzy. **A leading-words match may be as short as one
    word** ("Kestrel"): it matches when exactly one supplier's name starts with those words and
    is ambiguous when several do. There is no minimum length. `resolve_entity` returns look-alikes separately, for
    the human only. A superseded figure ("previously 13 days, now confirmed 10") is **not** a
    contradiction: the confirmed figure is the delay.

### Conventions an agent must be told

They are choices of this project, not facts an agent could derive:

1. An entity that cannot be matched to the supplier master -> `escalate` (never `no_exposure`).
2. Two different delays, neither confirmed -> `escalate`. A withdrawn figure next to a confirmed
   one is not a conflict. No delay stated -> `escalate`.
3. Safety stock is ignored: cover is `on_hand / daily_demand_mean`, nothing subtracted.
4. A delivery landing on the stock-out date is in time (strict `>` for at risk).
5. The delay is added to `shipments.current_eta`, not to `original_eta` or `promised_date`.
6. A notice may identify its entity by a reference instead of a name (section 5); the reference
   is resolved through the tables, and only then does rule 1 apply.

### Economic parameters, each with its reason

| Parameter | Value | One-sentence justification |
|---|---|---|
| Expedite premium | U(8, 30) % of order value per link | Premium freight and overtime are quoted as a surcharge on the order; the width reflects lane and mode. |
| Expedite days saved | lead time x U(0.15, 0.35) per link | Air or priority handling removes part of the transit, not production time. |
| Expedite floor at `current_eta` | rule | Expediting wins back disruption delay; it does not make a supplier beat the schedule it was already on. |
| Expedite minimum 3 days | rule | Booking, loading and flying premium freight takes time even for goods that were due tomorrow. |
| Switch admin cost | 250 flat | Raising an order with a non-incumbent supplier costs set-up and paperwork regardless of size. |
| First-lot inspection | 2 % of replacement order value | Incoming inspection of a new source grows with the lot. |
| Price premium | alternate price - current price, never negative | An alternate is dearer than the incumbent (otherwise it would be the primary); faster sources cost more. |
| Surplus carrying cost | 25 % per year on the duplicate quantity for quantity / demand days | An in-transit order is not cancelled, so the replacement is surplus until demand absorbs it. |
| Stock-out penalty | unit cost x U(1, 3) low, U(2, 6) medium, U(4, 12) high, per unit per day | A missing part idles output worth at least its own cost per day, more for critical parts; classes overlap because criticality is coarse. With the former floor of 0.2 a stock-out of 9-11 days was the cheapest answer for cheap parts. |

All values are assumptions, not fitted to data. Measured consequences (dev / heldout): expedited
arrivals earlier than the pre-disruption ETA 0 / 0; alternates not dearer than the primary 0 / 0;
the 9 / 7 winning alternates have a lead time of at least 0.40x / 0.26x the primary's (median
0.97x / 0.95x; below one third 0 / 1); alternate price is 1.02x-1.38x the primary's; penalty
per unit cost is 1.04-2.95 / 1.01-2.89 (low), 2.01-5.98 / 2.06-5.58 (medium), 4.39-11.62 /
4.23-11.36 (high).

## 4. Distributions

Parameters are constants in `src/scm_datagen/config.py`. Measured columns are dev / heldout.

| Quantity | Distribution | Why | Measured |
|---|---|---|---|
| SKU daily demand | lognormal, median 40, sigma 0.9, clipped [2, 2000] | few fast movers, long tail of slow parts | median 39.8 / 35.3, max 353 / 214 |
| Demand std | mean x U(0.15, 0.5) | only feeds safety stock | - |
| Unit cost | lognormal, median 25, sigma 1.0, clipped [0.5, 2000] | cheap fasteners to costly assemblies | median 25.9 / 26.6, max 185 / 701 |
| Criticality | low 0.3 / medium 0.4 / high 0.3 | three-level class | 49-60-51 / 49-51-60 (low-med-high) |
| Supplier lead-time mean | lognormal around a regional median (6 d North America ... 40 d South Asia), sigma 0.25 | positive, right-skewed transit times; buyer in the US Midwest | median 28.6 / 26.1 |
| Reliability | Beta(8, 2) | bounded, mostly good suppliers | median 0.80 / 0.79 |
| Link lead time | supplier mean x lognormal(0, 0.15), integer >= 3 | part-level variation | median 28 / 25.5, max 75 / 77 |
| Primary price | unit cost x lognormal(0, 0.05) | negotiated price near cost | - |
| Alternate price | primary x (1 + U(0.02, 0.12) + 0.30 x share of lead time saved) | see section 3 | median ratio 1.10 / 1.11 |
| Alternates per SKU | P(0,1,2,3) = 0.15, 0.40, 0.30, 0.15, uniform over other suppliers, plus engineered / helper links | most, not all, parts dual-sourced; no alternate is deleted for any SKU | 26-66-43-23-2 / 18-80-44-18-0 (0 to 4 alternates) |
| Order quantity | demand x 14-45 days | two to six weeks of cover | - |
| Stock, SKUs without an open order | lognormal days of cover, median 35, sigma 0.5 | positive, right-skewed | all SKUs: median 30.7 / 29.5 days |
| Stock, SKUs with an open order | set by the planned margin; any integer inside that cover-day bin | see section 5 | fractional days of cover uniform (tested) |
| Safety stock | 1.65 x demand std x sqrt(primary lead time) | textbook 95 % formula; informational | - |
| Prior slip of open shipments | 30 % have `current_eta` 1-5 days after `original_eta` | carriers revise ETAs | 22 of 91 / 25 of 88 |
| History (400 delivered orders) | one per supplier, then SKU uniform and an alternate w.p. 0.2 when the SKU has one | a delivery record per supplier | primary share 0.755 / 0.777 |
| Historical lateness | on time or up to 2 days early w.p. `reliability_score`, else 1 + lognormal(median 4, sigma 0.8) days late | makes reliability observable | 86 / 68 of 400 late |
| Event type | dealt per scope from a shuffled, repeating deck of the types allowed for the scope (supplier: strike, quality hold, customs, factory fire; port: congestion, strike, weather, customs; region: strike, weather), independent of the outcome | every (scope, type) pair occurs in every dataset | customs 9, fire 7, congestion 2, quality 7, strike 11, weather 4 / 8, 7, 2, 7, 11, 5 |
| Event delay | uniform per type: congestion 3-21, strike 3-30, quality hold 3-25, weather 2-14, customs 2-20, fire 10-30; then see "Matched delays" in section 5 | wide and overlapping so that no constant can stand in for the stated delay | 3-30, median 14 / 2-26, median 10 |

## 5. Scenarios

One event = one scenario. Same mix in both splits (measured):

| Outcome | Count | Composition |
|---|---|---|
| `mitigate` | 14 | 9 single-supplier, 3 port, 2 region |
| `monitor` | 14 | 9 single-supplier, 3 port, 2 region (every affected SKU safe) |
| `no_exposure` | 5 | 2 suppliers, 2 ports, 1 region that exist but have no open orders |
| `escalate` | 7 | 2 unknown supplier (1 a look-alike of a real supplier), 1 ambiguous name, 2 no delay, 2 conflicting delays |

| Measured | dev | heldout |
|---|---|---|
| Open orders / in scope of an event / assessed / bystanders | 91 / 71 / 64 / 20 | 88 / 73 / 66 / 15 |
| Assessed SKUs at risk / safe | 23 / 41 | 24 / 42 |
| At risk with zero delay | 0 | 0 |
| Max days short (its scenario's delay is never smaller; max delay in split) | 14 (30) | 14 (26) |
| At-risk SKUs short by 1-2 days | 12 of 23 | 15 of 24 |
| Safe SKUs with 0-1 spare days | 21 of 41 | 22 of 42 |
| Best option among at-risk: expedite / alternate / wait | 8 / 9 / 6 | 8 / 7 / 9 |
| At-risk SKUs with no alternate on offer (no link, or every link excluded) | 5 | 5 |
| SKUs with no alternate link at all: at-risk / safe / all with an open order | 3 of 23 / 6 of 41 / 13 of 91 | 4 of 24 / 4 of 42 / 10 of 88 |
| Smallest gap between best option and runner-up, outside the 2 exact ties | 5.8 % of the runner-up; smallest amount 65.87 | 5.7 %; smallest amount 107.98 |
| Days short when `wait` is the best option | 1, 1, 1, 2, 2, 3 | 1, 1, 1, 1, 1, 2, 2, 2, 3 |

### How the mix is engineered

* **Margins.** Every at-risk SKU is safe with zero delay and short by at most the delay. Half of
  the at-risk SKUs are short by 1-2 days and half of the safe SKUs have 0-1 spare days (quota);
  the rest get a margin of up to 60 % of the event's delay.
* **Matched delays, not matched twins.** Each monitor scenario takes the delay of one mitigate
  scenario plus a shift of -3 to +3 days (clipped to its own type's range). The two may differ
  in scope and are given independent event types, and either can be the longer, so "the longer
  of two similar notices is the harmful one" does not work. Measured: 4 of 14 mitigate
  scenarios in each split still have a monitor scenario of the same scope and type with a delay
  1-3 days shorter (13 and 14 of 14 before this change); the shortcut is scored in section 7.
  One mitigate event per dataset is brief (delay of at most 3 days) so that the expedite
  minimum can decide an answer.
* **Bystanders.** Suppliers with open orders that no event touches, plus the suppliers behind
  the faulty notices; their orders are planned like in-scope ones.
* **Option steering.** For each at-risk SKU the generator enumerates (ETA, quantity) pairs, costs
  them with `scm.logic`, and aims at the option that has won least so far within that
  criticality. Only placements where the best option beats the runner-up by at least 5.00 and
  by at least 5 % of the runner-up's total are used, and `wait` is not accepted as the answer
  to a shortage of more than 3 days. A SKU whose terms allow no such placement has its
  shortage shortened a day at a time until one exists (0 SKUs in dev, 0 in heldout). Aim vs
  hit is recorded, not hidden (dev: expedite 3 aimed / 2 hit, alternate 12 / 5, wait 3 / 2;
  heldout 4 / 3, 13 / 5, 2 / 2); a miss falls back to the next reachable option. Validation
  fails if any option wins fewer than 4 at-risk SKUs, if a gap is below those floors or if
  `wait` wins a shortage longer than 3 days.
* **Alternates.** No alternate link is removed for any SKU. A further alternate may be added to
  an at-risk SKU only if it already has one, so single-sourcing is as common among at-risk SKUs
  as among safe ones up to sampling noise (table above).
* **Engineered rule cases**, flagged per SKU in the answer key as `tests_rule` and verified by a
  counterfactual from the finished database (count dev / heldout):
  `arrival_on_stockout_date` (10 / 11), `exact_stock_division` (1 / 1; mean demand may be nudged
  by <= 0.5 units), `alternate_hit_by_event` (1 / 1), `alternate_on_hold` (1 / 1),
  `expedite_min_days_clamp` (1 / 3), `tie_break_earliest_arrival` (1 / 1),
  `tie_break_lowest_supplier_id` (1 / 1), and `cost_tie_break` (2 / 2: the two tie-break SKUs,
  i.e. "two options share the lowest total").
* **The two tie-breaks.**
  * *Earliest arrival:* one alternate and the expedite option cost exactly the same and both
    arrive before the stock-out, the alternate earlier. The key's answer is the alternate; an
    implementation that skips the arrival rule falls through to the fixed option order and
    answers `expedite`. The expedite premium (tenths of a percent), the quantity and the
    alternate's price (inside its documented premium band) are chosen to make the totals agree
    to the cent.
  * *Lowest supplier id:* two alternates of one SKU quote the same price and lead time and are
    jointly the best option, so cost, arrival and option type all tie. The counterfactual is
    the reversed preference (highest id), since "no rule" leaves the winner undefined. **An
    implementation that never states this rule but walks the alternates in ascending
    `supplier_id` and keeps the first minimum gets the same answer by accident**; the case
    only catches implementations that iterate in another order. The pair is recognisable in
    `sku_suppliers` as the one SKU with two links of identical price and lead time.
* **Measured effect of implementing a wrong rule** (dev / heldout; an independent
  re-implementation of the rules that does not import `scm`, run against the generated
  files): `>=` instead of `>` flips 10 / 11 labels and 8 / 7 scenario outcomes; float division
  flips 1 / 1 label and 1 / 0 outcomes; subtracting safety stock flips 22 / 24 labels; using
  `original_eta` flips 2 / 3 labels; **pricing with `skus.unit_cost` instead of the link's
  `unit_price` flips 3 / 2 best options**; dropping the arrival tie-break flips 1 / 1 best
  option; reversing the supplier-id tie-break flips 1 / 1; dropping the 3-day minimum flips
  1 / 3; dropping the same-event exclusion 1 / 1; dropping the on-hold exclusion 1 / 1;
  dropping the 2 % inspection charge 1 / 1; dropping the 25 % carrying cost 0 / 1; dropping
  the floor at `current_eta` 0 / 1.
  **Not decisive anywhere:** the "no credit for a cheaper alternate" clause (no alternate is
  cheaper), the 250 admin cost, and preferring `wait` over `expedite` in the fixed option order
  (0 / 0 each). The cases with a single flip (inspection, carrying cost, `current_eta` floor)
  are not engineered and may be absent for another seed.

### Notices

Each notice is an incident sentence plus an impact sentence, optionally inside a long-form
layout. Measured, dev / heldout:

* **Layout:** short note 22 / 22; email 3 / 4; bulletin 4 / 2; memo 11 / 0 (dev only); two
  long-form layouts 0 / 12 (heldout only).
* **Wording:** shared patterns 20 / 20; the split's own patterns 20 / 20.
* **Delay notation (all shared):** digits 11 / 7, number words 6 / 8, weeks (and days) 4 / 3,
  old date -> new date 6 / 6 (of which ISO dates 3 / 3), corrected figure 4 / 5, hours 2 / 4,
  sum of two durations 3 / 3, no usable delay 4 / 4 (the faults).
* **Hard features** (28 / 30 notices have at least one; 12 / 10 are plain): long form with
  distractor numbers and dates 18 / 18, a second real entity stated as not affected 14 / 14, an
  unrelated duration 9 / 8, entity given only by a reference 6 / 6. Mild: shortened or
  re-cased supplier name 7 / 7.
* **Entity given only by a reference (6 per split: 4 supplier-scoped, 2 port-scoped).** The
  notice does not contain the entity's name; one table lookup identifies it. Kinds (dev /
  heldout count), with the dev wording (the held-out phrasing of the same four kinds is in
  `eval/keys/heldout/WORDING_NOTES.md`):

  | Kind | Lookup | Dev wording |
  |---|---|---|
  | `po_reference` (2 / 1) | `purchase_orders.supplier_id` of that `po_id` | "the supplier of purchase order PO-00431" |
  | `shipment_reference` (1 / 2) | `shipments.po_id` -> `purchase_orders.supplier_id` | "the shipper of consignment SHP-00431" |
  | `sku_primary_supplier` (1 / 1) | `sku_suppliers` row with `is_primary = 1` | "the primary supplier of SKU-0042 (Gear Housing K-482)" |
  | `port_of_supplier` (2 / 2) | `suppliers.primary_port` of the named supplier | "the port used by X GmbH" |

  The scope is then the usual one: all open orders of that supplier (not only the order or
  SKU named), or all shipments from that port. The referenced order may be open or delivered.
  **`resolve_entity` does not resolve these**: given `PO-00431` it returns `unknown`, and given
  the supplier named in a `port_of_supplier` notice it returns that supplier, not the port. An
  agent needs a lookup tool or query for them and must not escalate a reference as an unknown
  entity. No schema change was needed. Faulty notices never use a reference.

**Template-aware baseline** (`scm_datagen.shortcuts.TemplateParser`). The parser learns, from
the dev split's notices and their answers, the words around every entity mention and every
delay phrase, recombines them freely, resolves names with `resolve_entity` and references with
the lookups above, and knows dev's number words, units and date form. It is fitted on dev and
scored on each dataset, entity and delay both right:

| Scored on | Read | Detail |
|---|---|---|
| dev (in-sample) | 39 of 40 | dev wording 20 of 20, shared wording 19 of 20; references 6 of 6 |
| heldout (out-of-sample) | 18 of 40 | shared wording 16 of 20; heldout-only wording 2 of 20; references 0 of 6; entity alone 32, delay alone 22 |
| seeds 1-40 in dev wording (fresh worlds) | 34-40 of 40, median 37 | shows the parser is not a strawman |
| seeds 1-40 in heldout wording | 13-21 of 40, median 18 | |

Half of heldout is still readable by a pattern matcher fitted on dev; the other half needs
reading. The hand-written regexes of earlier reviews were not re-run on generator 2.2 and no
figure is given for them. The project's own no-LLM `rule` baseline (`scm_agents.baselines.rule`)
is weaker than this parser on purpose (it knows no templates); both are reported in the README.

Every valid notice is meant to have one defensible reading: the impact sentence always names the
affected entity (or its reference), port-closure notices say the closure is included in the
stated delay, a sum states that both durations count, superseded figures are marked withdrawn,
and "no delay stated" notices contain no duration at all.

### Answer key contents

Per scenario: ids, `category`, `event_type`, `scope` (`entity_type`, `entity_id`, `entity_name`,
`name_as_written`, `reference`, `delay_days`, `delay_as_written`, `stated_delays`), `notice`
metadata (`style`, `wording`, `difficulty`, `delay_format`, `features`, `unaffected_entity`,
`near_miss_of`), `expected_outcome`, `escalation_reason`, `affected_po_ids`, `tests_rule`, and
per affected SKU the full `assess_order` result plus `tests_rule`. Faulty notices list in-scope
orders but no SKU assessments.

Changes from generator version 2.0, for anyone reading the key by field name:

* added `scope.reference`: `null`, or `{"kind", "value"}` for a notice that gives only a
  reference; `scope.name_as_written` is then the reference value (`PO-00431`, a supplier name
  for `port_of_supplier`), which `resolve_entity` does not map to `scope.entity_id`;
* added `notice.wording` (`shared`, `dev` or `heldout`) and `meta.notice_family`;
* removed `notice.naive_regex` (the parser result now lives only in `meta.report`);
* `tests_rule` may contain the new tags `tie_break_earliest_arrival` and
  `tie_break_lowest_supplier_id`;
* `notice.style` may be `memo`, `newswire` or `ticket`; `notice.delay_format` may be `hours`
  or `sum`; `delay_as_written` joins the two parts of a sum with ` + `;
* `meta.report` has new entries (tie-break flips, gaps, wait shortages, single-sourcing, twin
  rules, template parser) and no `naive_regex`.

Unchanged: the scenario list, `expected_outcome`, `escalation_reason`, `affected_po_ids`, and
the shape of every per-SKU assessment.

## 6. Simplifying assumptions

1. **At most one open purchase order per SKU**, always with its primary supplier.
2. **Demand is deterministic** at its mean. `daily_demand_std` and `safety_stock` are informational.
3. **The notice delay is not pre-applied**; it is added to `current_eta`, equally for every order
   in scope, in whole days.
4. **Events do not interact.** No open order is in scope of two events; a struck port or region
   hosts only that event's suppliers. Each scenario is solved against the unmodified database.
5. `origin_port` equals the supplier's `primary_port`.
6. Expedite always succeeds; an alternate accepts the full quantity at its standard lead time.
   Capacity, minimum order quantities, partial and split shipments are not modelled.
7. One currency, no working-day calendar. Events are dated 0-3 days before `SIM_DATE`.
8. Region roles (struck, idle, bystander-only) are drawn per seed from six fixed regions.

## 7. Shortcut baselines (measured, printed on every generation)

A lazy system could skip the task. Each shortcut below is scored next to the majority baseline.
"In-sample" rules are tuned on the answers they are scored on, an upper bound. The last column
is the edge over the majority baseline across seeds 1-40.

| At-risk label (per SKU) | dev (n=64) | heldout (n=66) | seeds 1-40, edge over majority |
|---|---|---|---|
| Majority class | 0.641 | 0.636 | - |
| Zero-delay rule (ignore the notice) | 0.641 | 0.636 | 0 by construction |
| Best notice-free threshold, in-sample | 0.688 | 0.742 | median +0.11, max +0.22 |
| Same, tuned on the other scenarios (leave-one-scenario-out) | 0.609 | 0.712 | mean +0.01, median +0.03, range -0.21 to +0.18 |
| Best constant delay, in-sample | 0.688 (9 d) | 0.742 (3 d) | median +0.10, max +0.22 |
| Delay length alone, in-sample | 0.688 | 0.652 | median +0.05, max +0.15 |
| Labels flipped by a +/-1 / 2 / 3-day delay error | 15 / 33 / 39 | 17 / 37 / 45 | 19-33 % / 48.5-55 % / 57-74 % |

| Scenario outcome | dev | heldout | seeds 1-40 |
|---|---|---|---|
| Majority class, all 40 | 0.35 | 0.35 | |
| "faulty -> escalate, no orders -> no exposure, else mitigate", all 40 | 0.65 | 0.65 | |
| Same rule on the 28 scenarios that need arithmetic (majority 0.50) | 0.50 | 0.50 | |
| Scope type alone, on those 28 | 0.50 | 0.50 | |
| Order count threshold, in-sample, on those 28 | 0.536 | 0.536 | |
| Delay threshold, in-sample, on those 28 | 0.607 | 0.607 | 0.54-0.64, median 0.57 |
| **Twin rule:** mitigate iff delay above the median of its (scope, event type) group | 0.643 (18 of 28) | 0.679 (19 of 28) | 0.29-0.68, median 0.50 |
| **Pair rule:** the longer of two same-scope, same-type notices 1-3 days apart is mitigate (others a coin flip) | 0.50 | 0.607 | 0.36-0.64, median 0.49 |
| Outcomes changed by a +1 / -1 day delay error | 8 / 1 | 7 / 2 | |

| Best option (at-risk SKUs) | dev (n=23) | heldout (n=24) |
|---|---|---|
| Majority option | 0.391 | 0.375 |
| Best map from criticality alone, in-sample | 0.478 | 0.458 |

| Notice reading | dev | heldout |
|---|---|---|
| Template parser fitted on dev, entity and delay both right | 39 of 40 (in-sample) | 18 of 40 |

What remains, honestly:

* The no-arithmetic outcome rule still scores 0.65 overall because escalation and no-exposure
  do not need arithmetic by nature.
* The twin rule is unbiased by construction (median 0.50 over 40 seeds) but **both shipped
  splits sit in its upper range (0.64 and 0.68)**. That is sampling noise in 28 scenarios, not
  a pairing signature, yet a system that used the rule would gain on these two files.
* A notice-free threshold keeps a small in-sample edge (median +0.11 over 40 seeds) that
  disappears when the threshold is tuned on other scenarios (mean +0.01).
* With ~65 SKUs in 28 scenarios every in-sample figure is noisy.

Validation fails a seed whose in-sample notice-free or constant-delay edge exceeds +0.20, whose
criticality edge exceeds +0.25, whose twin or pair rule exceeds 0.70, where the dev-fitted
parser reads more than 24 of 40 notices of a heldout-wording dataset (or more than a quarter of
its own-wording notices), or where fewer than 15 % / 30 % / 35 % of labels flip under a
1 / 2 / 3-day error. The split seeds were selected among passing seeds.

## 8. Gap to real-world data

* **What the benchmark measures, stated plainly.** The answer key is produced by the same rule
  functions the agents' tools call. A system that reads the entity and the delay correctly and
  calls `assess_event` reproduces every label, cost and best option by construction. The
  evaluation therefore measures **notice understanding, entity resolution (including the
  table lookups for references), tool use, escalation judgement and decision assembly**. It
  does **not** measure independent arithmetic, and it cannot tell whether the rules themselves
  are right. The engineered rule cases in section 5 only bite on a system that re-implements
  the rules instead of calling the tools.
* **Sample size.** 40 scenarios per split: 14 per main outcome, 7 escalations, 5 no-exposure,
  23-24 at-risk SKUs, and one engineered case for most of the rules. One scenario is 2.5
  points of outcome accuracy; a 95 % interval on 40 binary results is roughly +/-15 points.
  Per-category and per-rule results are anecdotes, not rates. The mix is designed, not sampled
  from a realistic base rate of harmful events.
* **Notices.** Real disruption news is longer, multilingual, hedged ("up to two weeks"), updated
  over time, duplicated across sources and sometimes wrong. These notices come from a few dozen
  sentence patterns in clean English with exactly one affected entity and one uniform delay.
  A pattern matcher fitted on dev still reads 18 of 40 heldout notices.
* **Entity resolution.** Real names collide, change, and appear as subsidiaries or sites. Here
  only two pairs of suppliers share a first word and there is one look-alike per split.
* **Scale and structure.** 160 SKUs, one location, one open order per SKU; no bills of material,
  no in-transit stock netting, no overlapping orders.
* **Demand.** Deterministic; real stock-out is a probability, not a date.
* **Disruption physics.** Uniform delay per event, events isolated by construction, alternates
  affected only through port / region membership.
* **Economics.** Linear penalty, value-based freight surcharge, fixed percentages; real costs
  depend on weight, mode, contracts, qualification time and capacity. Every parameter is an
  assumption, and independent marginals ignore real correlations (cost vs demand, reliability vs
  price).
* **Data quality.** The database is clean; the only dirty data is inside the seven faulty notices.
