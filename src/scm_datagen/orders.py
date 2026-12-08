"""Open orders, stock and order history.

Open orders are placed so that the planned margins come out exactly, the
intended option wins where the SKU's terms allow it, and a handful of
engineered cases make each documented rule decide an answer. All option
costing goes through ``scm.logic``; whether an engineered case really is
decisive is re-checked from the finished database in ``answer_key``.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass, field, replace
from datetime import timedelta
from fractions import Fraction

import numpy as np

from scm import logic
from scm.logic import SIM_DATE
from scm_datagen import config as cfg
from scm_datagen.plan import RISK
from scm_datagen.world import ACTIVE, Row, make_link, pick, shuffled, uniform_int

#: Coarser quantity grid used when searching for an engineered case.
ENGINEERING_COVER_STEP = 4
#: Search budget of the exact-tie search, per candidate alternate.
TIE_ETAS_TRIED, TIE_QUANTITIES_TRIED = 6, 250
#: A cloned alternate should come from a supplier whose mean lead time is
#: within this ratio of the lead time it copies.
CLONE_LEAD_RATIO = (0.7, 1.3)
TAG_CLAMP = "expedite_min_days_clamp"
TAG_TIE = "cost_tie_break"
TAG_TIE_ARRIVAL = "tie_break_earliest_arrival"
TAG_TIE_SUPPLIER = "tie_break_lowest_supplier_id"
TAG_HIT = "alternate_hit_by_event"
TAG_HOLD = "alternate_on_hold"
TAG_EXACT = "exact_stock_division"
TAG_BOUNDARY = "arrival_on_stockout_date"


@dataclass
class Context:
    """Shared state of the order-placement step."""

    rng: np.random.Generator
    links: dict[str, list[Row]]
    suppliers: dict[str, Row]
    wins: dict[str, Counter] = field(default_factory=lambda: {"all": Counter()})


def days(n: int) -> timedelta:
    return timedelta(days=int(n))


def terms(link: Row) -> logic.SupplyTerms:
    return logic.SupplyTerms(link["supplier_id"], link["unit_price"],
                             link["standard_lead_time_days"], link["expedite_days_saved"],
                             link["expedite_premium_pct"])


def eta_offsets(link: Row) -> list[int]:
    """Days until the current ETA: the order is somewhere inside its lead time."""
    last = min(link["standard_lead_time_days"] - 1, cfg.MAX_ETA_OFFSET_DAYS)
    return list(range(1, last + 1))


def quantity(sku: Row, cover: int) -> int:
    return max(1, int(round(sku["daily_demand_mean"] * cover)))


def cover_grid(step: int = 1) -> list[int]:
    return list(range(cfg.ORDER_COVER_DAYS[0], cfg.ORDER_COVER_DAYS[1] + 1, step))


def eligible(ctx: Context, slot: Row) -> list[logic.SupplyTerms]:
    """Alternates the rules allow: active and not hit by the same event."""
    return [terms(l) for l in ctx.links[slot["sku"]["sku_id"]][1:]
            if ctx.suppliers[l["supplier_id"]]["status"] == ACTIVE
            and l["supplier_id"] not in slot["event_suppliers"]]


def evaluate(ctx: Context, slot: Row, eta: int, qty: int, margin: int,
             current: logic.SupplyTerms | None = None,
             alternates: list[logic.SupplyTerms] | None = None) -> list[logic.MitigationOption]:
    """Cost every option for a candidate placement of the slot's order."""
    sku = slot["sku"]
    primary = ctx.links[sku["sku_id"]][0]
    return logic.mitigation_options(
        quantity=qty,
        current=current or terms(primary),
        alternates=eligible(ctx, slot) if alternates is None else alternates,
        current_eta=SIM_DATE + days(eta),
        new_eta=SIM_DATE + days(eta + slot["delay"]),
        stockout=SIM_DATE + days(eta + slot["delay"] + margin),
        daily_demand=sku["daily_demand_mean"],
        stockout_penalty=sku["stockout_penalty_per_unit"],
    )


def runner_up_gap(options: list[logic.MitigationOption]) -> tuple[float, float]:
    """(best total, runner-up total) over distinct options."""
    best = logic.best_option(options)
    others = [o.total_cost for o in options if o is not best]
    return best.total_cost, min(others)


def acceptable(options: list[logic.MitigationOption], short: int) -> bool:
    """A placement whose answer is robust and economically sensible.

    The best option beats the runner-up by ``MIN_BEST_GAP_ABS`` and by
    ``MIN_BEST_GAP_SHARE`` of the runner-up's total, and "wait" is not the
    answer to a shortage longer than ``WAIT_TARGET_MAX_DAYS_SHORT`` days.
    """
    best, runner = runner_up_gap(options)
    if runner - best < max(cfg.MIN_BEST_GAP_ABS, cfg.MIN_BEST_GAP_SHARE * runner):
        return False
    return not (logic.best_option(options).option == logic.WAIT
                and short > cfg.WAIT_TARGET_MAX_DAYS_SHORT)


def _place(slot: Row, eta: int, qty: int, margin: int, tag: str | None = None) -> None:
    slot.update(eta_offset=eta, quantity=qty, margin=margin)
    if tag:
        slot["engineered"] = tag


# --------------------------------------------------------------------------
# Engineered cases (one slot each)
# --------------------------------------------------------------------------


def engineer_clamp(ctx: Context, slots: list[Row]) -> bool:
    """An order due within days whose stock runs out before an expedited
    delivery can physically land, so the clamp (not the days saved) decides."""
    for slot in slots:
        sku, primary = slot["sku"], ctx.links[slot["sku"]["sku_id"]][0]
        lead = primary["standard_lead_time_days"]
        saved_cap = min(lead - 1, int(lead * cfg.EXPEDITE_SAVED_SHARE[1]))
        for eta in (1, 2):
            for cover in range(eta, logic.EXPEDITE_MIN_DAYS):
                short = eta + slot["delay"] - cover
                if eta not in eta_offsets(primary) or saved_cap < short:
                    continue
                saved = max(primary["expedite_days_saved"], short)
                for pct in _premium_candidates(ctx, primary):
                    current = replace(terms(primary), expedite_days_saved=saved,
                                      expedite_premium_pct=pct)
                    for k in shuffled(ctx.rng, cover_grid(ENGINEERING_COVER_STEP)):
                        qty = quantity(sku, k)
                        options = evaluate(ctx, slot, eta, qty, -short, current)
                        if (_clamp_decides(options, current, slot, eta, short)
                                and acceptable(options, short)):
                            primary.update(expedite_days_saved=saved, expedite_premium_pct=pct)
                            _place(slot, eta, qty, -short, TAG_CLAMP)
                            return True
    return False


def _premium_candidates(ctx: Context, primary: Row) -> list[float]:
    lo, hi = cfg.EXPEDITE_PREMIUM_PCT
    grid = [float(p) for p in range(int(lo), int(hi) + 1, 2)]
    return [primary["expedite_premium_pct"]] + shuffled(ctx.rng, grid)


def _clamp_decides(options: list[logic.MitigationOption], current: logic.SupplyTerms,
                   slot: Row, eta: int, short: int) -> bool:
    """True if expedite would win without the minimum-days clamp but loses with it."""
    expedite, sku = options[0], slot["sku"]
    current_eta = SIM_DATE + days(eta)
    new_eta = current_eta + days(slot["delay"])
    free = max(new_eta - days(current.expedite_days_saved), current_eta)
    if free == expedite.arrival_date or logic.best_option(options).option == logic.EXPEDITE:
        return False
    unclamped = logic.price_option(
        logic.EXPEDITE, expedite.supplier_id, expedite.action_cost, free,
        new_eta - days(short), sku["daily_demand_mean"], sku["stockout_penalty_per_unit"])
    return logic.best_option([unclamped] + options[1:]).option == logic.EXPEDITE


def _alternate_candidates(ctx: Context, slot: Row) -> list[tuple[Row, bool]]:
    """Eligible alternate links of the slot's SKU as ``(link, is_new)``, plus
    one further helper link when the SKU is already multi-sourced (a SKU
    without any alternate keeps none, so that the share of single-sourced
    SKUs is the same among at-risk and safe SKUs)."""
    sku_links = ctx.links[slot["sku"]["sku_id"]]
    found = [(l, False) for l in sku_links[1:]
             if ctx.suppliers[l["supplier_id"]]["status"] == ACTIVE
             and l["supplier_id"] not in slot["event_suppliers"]]
    if len(sku_links) > 1:
        helper = _helper_alternate(ctx, slot)
        if helper is not None:
            found.append((helper, True))
    return found


def _with(ctx: Context, slot: Row, link: Row, **changes: float) -> list[logic.SupplyTerms]:
    """Eligible alternates with ``link`` added or replaced (and changed)."""
    others = [t for t in eligible(ctx, slot) if t.supplier_id != link["supplier_id"]]
    return others + [replace(terms(link), **changes)]


def engineer_arrival_tie(ctx: Context, slots: list[Row]) -> bool:
    """An alternate and the expedite option cost exactly the same and both
    arrive before the stock-out, the alternate earlier.

    Only the earliest-arrival rule picks the alternate: the next rule (fixed
    option order) would pick expedite. The order quantity, the primary
    link's expedite premium (in tenths of a percent) and the alternate's
    unit price (inside its documented premium band) are chosen so that the
    two totals agree to the cent.
    """
    lo_pct, hi_pct = (int(10 * p) for p in cfg.EXPEDITE_PREMIUM_PCT)
    for slot in slots:
        sku, sku_links = slot["sku"], ctx.links[slot["sku"]["sku_id"]]
        primary = sku_links[0]
        price, demand = primary["unit_price"], sku["daily_demand_mean"]
        quantities = list(range(quantity(sku, cfg.ORDER_COVER_DAYS[0]),
                                quantity(sku, cfg.ORDER_COVER_DAYS[1]) + 1))
        for link, is_new in _alternate_candidates(ctx, slot):
            lead = link["standard_lead_time_days"]
            faster = max(0.0, 1.0 - lead / primary["standard_lead_time_days"])
            band = [round(price * (1.0 + base + cfg.NEARSHORE_PREMIUM * faster), 2)
                    for base in cfg.ALTERNATE_BASE_PREMIUM]
            band[0] = max(band[0], round(price + 0.01, 2))
            etas = []
            for eta in shuffled(ctx.rng, eta_offsets(primary)):
                new_eta = eta + slot["delay"]
                arrival = min(new_eta, max(new_eta - primary["expedite_days_saved"], eta,
                                           logic.EXPEDITE_MIN_DAYS))
                if lead < arrival <= new_eta + slot["margin"]:
                    etas.append(eta)
            for eta in etas[:TIE_ETAS_TRIED]:
                for qty in shuffled(ctx.rng, quantities)[:TIE_QUANTITIES_TRIED]:
                    costs = [logic.alternate_cost(qty, price, p, demand) for p in band]
                    fixed = logic.alternate_cost(qty, price, price, demand) - 0.02 * qty * price
                    first = max(lo_pct, math.ceil(1000 * costs[0] / (qty * price)))
                    last = min(hi_pct, math.floor(1000 * costs[1] / (qty * price)))
                    for tenths in range(first, last + 1):
                        pct = tenths / 10
                        target = logic.expedite_cost(qty, price, pct)
                        guess = (target - fixed + qty * price) / (1.02 * qty)
                        for cents in (-1, 0, 1):
                            alt_price = round(guess + cents / 100, 2)
                            if (not band[0] <= alt_price <= band[1] or logic.alternate_cost(
                                    qty, price, alt_price, demand) != target):
                                continue
                            current = replace(terms(primary), expedite_premium_pct=pct)
                            options = evaluate(ctx, slot, eta, qty, slot["margin"], current,
                                               _with(ctx, slot, link, unit_price=alt_price))
                            if _arrival_decides(options, link["supplier_id"]):
                                primary["expedite_premium_pct"] = pct
                                link["unit_price"] = alt_price
                                if is_new:
                                    sku_links.append(link)
                                _place(slot, eta, qty, slot["margin"], TAG_TIE_ARRIVAL)
                                return True
    return False


def _arrival_decides(options: list[logic.MitigationOption], supplier_id: str) -> bool:
    """Expedite and the alternate ``supplier_id`` alone share the lowest
    total, and the alternate arrives strictly earlier."""
    lowest = min(o.total_cost for o in options)
    tied = [o for o in options if o.total_cost == lowest]
    best = logic.best_option(options)
    return (len(tied) == 2 and tied[0].option == logic.EXPEDITE
            and (best.option, best.supplier_id) == (logic.ALTERNATE, supplier_id)
            and best.arrival_date < tied[0].arrival_date)


def engineer_supplier_tie(ctx: Context, slots: list[Row]) -> bool:
    """Two alternates quote the same price and lead time, and that offer is
    the best option: cost, arrival date and option type are all equal, so
    only the lowest-supplier-id rule names the winner."""
    for slot in slots:
        sku, sku_links = slot["sku"], ctx.links[slot["sku"]["sku_id"]]
        short = -slot["margin"]
        linked = {l["supplier_id"] for l in sku_links}
        for link, is_new in _alternate_candidates(ctx, slot):
            lead = link["standard_lead_time_days"]
            pool = [s for i, s in sorted(ctx.suppliers.items())
                    if s["status"] == ACTIVE and i not in linked | {link["supplier_id"]}
                    and i not in slot["event_suppliers"]]
            close = [s for s in pool if CLONE_LEAD_RATIO[0] * lead
                     <= s["lead_time_mean_days"] <= CLONE_LEAD_RATIO[1] * lead]
            if not (close or pool):
                continue
            alternates = _with(ctx, slot, link)
            grid = [(e, k) for e in eta_offsets(sku_links[0])
                    for k in cover_grid(ENGINEERING_COVER_STEP)]
            for eta, k in shuffled(ctx.rng, grid):
                qty = quantity(sku, k)
                options = evaluate(ctx, slot, eta, qty, slot["margin"], alternates=alternates)
                best = logic.best_option(options)
                if ((best.option, best.supplier_id) != (logic.ALTERNATE, link["supplier_id"])
                        or not acceptable(options, short)):
                    continue
                clone = make_link(ctx.rng, sku, pick(ctx.rng, close or pool), sku_links[0])
                clone.update(unit_price=link["unit_price"], standard_lead_time_days=lead,
                             expedite_days_saved=min(lead - 1, clone["expedite_days_saved"]))
                sku_links.extend([link, clone] if is_new else [clone])
                _place(slot, eta, qty, slot["margin"], TAG_TIE_SUPPLIER)
                return True
    return False


def engineer_blocked_alternate(ctx: Context, slots: list[Row], tag: str) -> bool:
    """Link an ineligible supplier (hit by the same event, or on hold) that
    would be the cheapest option if the eligibility rule were ignored."""
    for slot in slots:
        sku = slot["sku"]
        sku_links = ctx.links[sku["sku_id"]]
        if tag == TAG_HIT:
            blocked = [s for s in slot["event_suppliers"] if s != sku_links[0]["supplier_id"]]
        else:
            blocked = sorted(i for i, s in ctx.suppliers.items() if s["status"] != ACTIVE)
        for supplier_id in [b for b in blocked for _ in range(cfg.BLOCKED_LINK_DRAWS)]:
            existing = next((l for l in sku_links if l["supplier_id"] == supplier_id), None)
            link = existing or make_link(ctx.rng, sku, ctx.suppliers[supplier_id], sku_links[0],
                                         base_premium=cfg.ALTERNATE_BASE_PREMIUM[0])
            with_blocked = eligible(ctx, slot) + [terms(link)]
            grid = [(e, k) for e in eta_offsets(sku_links[0])
                    for k in cover_grid(ENGINEERING_COVER_STEP)]
            for eta, k in shuffled(ctx.rng, grid):
                qty = quantity(sku, k)
                best = logic.best_option(evaluate(ctx, slot, eta, qty, slot["margin"],
                                                  alternates=with_blocked))
                if (best.option == logic.ALTERNATE and best.supplier_id == supplier_id
                        and acceptable(evaluate(ctx, slot, eta, qty, slot["margin"]),
                                       -slot["margin"])):
                    if existing is None:
                        sku_links.append(link)
                    _place(slot, eta, qty, slot["margin"], tag)
                    return True
    return False


def engineer_exact_division(ctx: Context, slots: list[Row]) -> bool:
    """Stock that is an exact multiple of demand where binary floats lose a
    day, on a SKU whose delivery lands exactly on the stock-out date.

    Such (stock, demand) pairs are rare, so the SKU's mean demand may be
    nudged by up to ``MAX_DEMAND_NUDGE_TENTHS`` tenths of a unit to find one.
    """
    nudges = sorted(range(-cfg.MAX_DEMAND_NUDGE_TENTHS, cfg.MAX_DEMAND_NUDGE_TENTHS + 1),
                    key=abs)
    for slot in slots:
        sku, primary = slot["sku"], ctx.links[slot["sku"]["sku_id"]][0]
        for nudge in nudges:
            demand = round(sku["daily_demand_mean"] + nudge / 10, 1)
            if demand < cfg.DEMAND_CLIP[0]:
                continue
            for eta in shuffled(ctx.rng, eta_offsets(primary)):
                cover = eta + slot["delay"]
                stock = Fraction(str(demand)) * cover
                if stock.denominator == 1 and math.floor(int(stock) / demand) != cover:
                    sku["daily_demand_mean"] = demand
                    qty = quantity(sku, uniform_int(ctx.rng, cfg.ORDER_COVER_DAYS))
                    _place(slot, eta, qty, 0, TAG_EXACT)
                    slot["exact_on_hand"] = True
                    return True
    return False


# --------------------------------------------------------------------------
# Ordinary placement
# --------------------------------------------------------------------------


def tune_risk(ctx: Context, slot: Row) -> None:
    """Pick (ETA, quantity) so that an under-represented option wins clearly.

    Options are ranked by how rarely they have won so far (within the SKU's
    criticality first, so that criticality does not decide the option, then
    overall); "wait" goes last when the SKU is short by more than
    ``WAIT_TARGET_MAX_DAYS_SHORT`` days. ``slot['target']`` is the first of
    that ranking; the placement uses the first option this SKU's terms can
    reach with a clear gap to the runner-up (see :func:`acceptable`).

    Some SKUs cannot offer that at the planned shortage (for instance no
    alternate and an expedite that wins back a single day of a long
    shortage: every answer would be a near-tie or a long wait). Their
    shortage is then shortened a day at a time until an acceptable placement
    exists; the SKU stays at risk.
    """
    sku, sku_links = slot["sku"], ctx.links[slot["sku"]["sku_id"]]
    level = ctx.wins.setdefault(sku["criticality"], Counter())
    by_rarity = sorted(logic.OPTION_ORDER,
                       key=lambda o: (level[o], ctx.wins["all"][o], logic.OPTION_ORDER.index(o)))

    def ranking(short: int) -> list[str]:
        late = [logic.WAIT] if short > cfg.WAIT_TARGET_MAX_DAYS_SHORT else []
        return [o for o in by_rarity if o not in late] + late

    def reachable(short: int) -> dict[str, list[tuple[int, int]]]:
        found: dict[str, list[tuple[int, int]]] = {}
        for eta in eta_offsets(sku_links[0]):
            for k in cover_grid():
                options = evaluate(ctx, slot, eta, quantity(sku, k), -short)
                if acceptable(options, short):
                    found.setdefault(logic.best_option(options).option, []).append((eta, k))
        return found

    planned = -slot["margin"]
    slot["target"] = ranking(planned)[0]
    for short in range(planned, 0, -1):
        found = reachable(short)
        for option in ranking(short):
            if option == logic.ALTERNATE and option not in found and len(sku_links) > 1:
                helper = _helper_alternate(ctx, slot)
                if helper is not None:
                    sku_links.append(helper)
                    found = reachable(short)
                    if option not in found:
                        sku_links.remove(helper)
                        found = reachable(short)
            if option in found:
                eta, k = pick(ctx.rng, found[option])
                _place(slot, eta, quantity(sku, k), -short)
                slot["shortage_shortened_by"] = planned - short
                level[option] += 1
                ctx.wins["all"][option] += 1
                return
    # Nothing acceptable at any shortage: keep the plan and take the placement
    # with the widest relative gap. ``validate`` then rejects the dataset.
    def gap_share(placement: tuple[int, int]) -> float:
        best, runner = runner_up_gap(evaluate(ctx, slot, placement[0],
                                              quantity(sku, placement[1]), -planned))
        return (runner - best) / runner if runner else 0.0

    eta, k = max(((e, k) for e in eta_offsets(sku_links[0]) for k in cover_grid()),
                 key=gap_share)
    _place(slot, eta, quantity(sku, k), -planned)


def _helper_alternate(ctx: Context, slot: Row) -> Row | None:
    """A further eligible alternate with a lead time comparable to the primary's."""
    sku_links = ctx.links[slot["sku"]["sku_id"]]
    linked = {l["supplier_id"] for l in sku_links}
    mean = ctx.suppliers[sku_links[0]["supplier_id"]]["lead_time_mean_days"]
    pool = [s for i, s in sorted(ctx.suppliers.items())
            if s["status"] == ACTIVE and i not in linked and i not in slot["event_suppliers"]
            and cfg.HELPER_ALTERNATE_MIN_LEAD_RATIO * mean <= s["lead_time_mean_days"] <= mean]
    if not pool:
        return None
    return make_link(ctx.rng, slot["sku"], pick(ctx.rng, pool), sku_links[0])


def place_orders(rng: np.random.Generator, events: list[Row], pseudo_slots: list[Row],
                 links: dict[str, list[Row]], suppliers: list[Row]) -> Row:
    """Fix ETA, quantity and margin of every open-order slot.

    Returns the steering record: which engineered cases were placed and
    which option each ordinary at-risk slot was aimed at.
    """
    ctx = Context(rng, links, {s["supplier_id"]: s for s in suppliers})
    assessed = [s for e in events for s in e["slots"] if s["assessed"]]
    risk = shuffled(rng, [s for s in assessed if s["label"] == RISK])
    safe = shuffled(rng, [s for s in assessed if s["label"] != RISK])

    def free(slots: list[Row]) -> list[Row]:
        return [s for s in slots if "eta_offset" not in s]

    engineered = {
        TAG_EXACT: engineer_exact_division(ctx, safe),
        TAG_CLAMP: engineer_clamp(ctx, sorted(risk, key=lambda s: s["delay"])),
        TAG_HIT: engineer_blocked_alternate(ctx, free(risk), TAG_HIT),
        TAG_HOLD: engineer_blocked_alternate(ctx, free(risk), TAG_HOLD),
        TAG_TIE_ARRIVAL: engineer_arrival_tie(ctx, free(risk)),
        TAG_TIE_SUPPLIER: engineer_supplier_tie(ctx, free(risk)),
    }
    # One SKU that lands exactly on its stock-out date inside a monitor scenario.
    monitor = [s for e in events if e["plan"] == logic.MONITOR for s in e["slots"]]
    if free(monitor):
        free(monitor)[0]["margin"] = 0

    ordinary = free(risk)
    for slot in ordinary:
        tune_risk(ctx, slot)
    for slot in free(safe) + free(pseudo_slots):
        primary = links[slot["sku"]["sku_id"]][0]
        cover = uniform_int(rng, cfg.ORDER_COVER_DAYS)
        _place(slot, pick(rng, eta_offsets(primary)), quantity(slot["sku"], cover),
               slot["margin"])
    return {
        "engineered_cases_placed": engineered,
        "option_targets": {s["sku"]["sku_id"]: s["target"] for s in ordinary},
        "shortage_shortened": {s["sku"]["sku_id"]: s["shortage_shortened_by"]
                               for s in ordinary if s["shortage_shortened_by"]},
    }


# --------------------------------------------------------------------------
# Rows
# --------------------------------------------------------------------------


def open_order_rows(rng: np.random.Generator, slots: list[Row],
                    links: dict[str, list[Row]]) -> tuple[list[Row], dict[str, int]]:
    """Purchase-order rows for the placed slots and the stock of their SKUs."""
    orders: list[Row] = []
    on_hand: dict[str, int] = {}
    for slot in slots:
        sku = slot["sku"]
        lead = links[sku["sku_id"]][0]["standard_lead_time_days"]
        cover = slot["eta_offset"] + slot["delay"] + slot["margin"]
        demand = Fraction(str(sku["daily_demand_mean"]))
        # Any stock level inside the cover-day bin, so that the fractional
        # days of cover look the same as for SKUs outside the scenarios.
        low, high = math.ceil(cover * demand), math.ceil((cover + 1) * demand) - 1
        stock = low if slot["exact_on_hand"] else uniform_int(rng, (low, high))
        if logic.cover_days(stock, sku["daily_demand_mean"]) != cover:
            raise AssertionError(f"stock of {sku['sku_id']} does not give {cover} days of cover")
        on_hand[sku["sku_id"]] = stock

        current_eta = SIM_DATE + days(slot["eta_offset"])
        slip = 0
        if slot["eta_offset"] > 1 and rng.random() < cfg.P_PRIOR_SLIP:
            slip = min(uniform_int(rng, cfg.PRIOR_SLIP_DAYS), slot["eta_offset"] - 1)
        original_eta = current_eta - days(slip)
        orders.append({
            "sku_id": sku["sku_id"], "supplier_id": slot["supplier"]["supplier_id"],
            "quantity": slot["quantity"], "order_date": original_eta - days(lead),
            "promised_date": original_eta, "status": "open",
            "_original_eta": original_eta, "_current_eta": current_eta,
            "_origin_port": slot["supplier"]["primary_port"],
        })
    return orders, on_hand


def make_inventory(rng: np.random.Generator, skus: list[Row], links: dict[str, list[Row]],
                   on_hand: dict[str, int]) -> list[Row]:
    """Stock (set by the open order, or lognormal days of cover) and safety stock."""
    rows: list[Row] = []
    for sku in skus:
        if sku["sku_id"] not in on_hand:
            cover = rng.lognormal(math.log(cfg.NATURAL_COVER_MEDIAN), cfg.NATURAL_COVER_SIGMA)
            on_hand[sku["sku_id"]] = int(round(cover * sku["daily_demand_mean"]))
        lead = links[sku["sku_id"]][0]["standard_lead_time_days"]
        safety = cfg.SAFETY_STOCK_Z * sku["daily_demand_std"] * math.sqrt(lead)
        rows.append({"sku_id": sku["sku_id"], "on_hand": on_hand[sku["sku_id"]],
                     "safety_stock": int(round(safety))})
    return rows


def make_history(rng: np.random.Generator, skus: list[Row], links: dict[str, list[Row]],
                 suppliers: list[Row]) -> list[Row]:
    """Delivered purchase orders; lateness is driven by supplier reliability."""
    by_id = {s["supplier_id"]: s for s in suppliers}
    sku_by_id = {s["sku_id"]: s for s in skus}
    all_links = [l for sku in skus for l in links[sku["sku_id"]]]
    # One guaranteed delivered order per supplier, so each has a track record.
    forced = [next(l for l in all_links if l["supplier_id"] == s["supplier_id"])
              for s in suppliers]
    orders: list[Row] = []
    for n in range(cfg.N_HISTORICAL_POS):
        if n < len(forced):
            link = forced[n]
        else:
            sku_links = links[pick(rng, skus)["sku_id"]]
            use_alt = len(sku_links) > 1 and rng.random() < cfg.P_HISTORY_ALTERNATE
            link = pick(rng, sku_links[1:]) if use_alt else sku_links[0]
        sku, sup = sku_by_id[link["sku_id"]], by_id[link["supplier_id"]]
        lead = link["standard_lead_time_days"]
        if rng.random() < sup["reliability_score"]:
            # Early or on time, but a delivery never arrives on its order date.
            slip = max(int(pick(rng, cfg.EARLY_SLIPS)), 1 - lead)
        else:
            late = int(rng.lognormal(math.log(cfg.LATE_SLIP_MEDIAN), cfg.LATE_SLIP_SIGMA))
            slip = 1 + min(cfg.LATE_SLIP_CAP - 1, late)
        earliest = lead + max(slip, 0) + cfg.MAX_EVENT_AGE_DAYS
        order_date = SIM_DATE - days(rng.integers(earliest, cfg.HISTORY_WINDOW_DAYS + 1))
        promised = order_date + days(lead)
        cover = rng.uniform(*cfg.ORDER_COVER_DAYS)
        orders.append({
            "sku_id": sku["sku_id"], "supplier_id": sup["supplier_id"],
            "quantity": max(1, int(round(sku["daily_demand_mean"] * cover))),
            "order_date": order_date, "promised_date": promised, "status": "delivered",
            "_original_eta": promised, "_current_eta": promised + days(slip),
            "_origin_port": sup["primary_port"],
        })
    return orders


def number_orders(rng: np.random.Generator, orders: list[Row]) -> tuple[list[Row], list[Row]]:
    """Assign PO / shipment ids in order-date order and split out shipment rows."""
    tie_break = rng.permutation(len(orders)).tolist()
    keyed = sorted(zip([o["order_date"] for o in orders], tie_break, range(len(orders))))
    pos: list[Row] = []
    shipments: list[Row] = []
    for n, (_, _, idx) in enumerate(keyed, start=1):
        order = orders[idx]
        order["po_id"] = f"PO-{n:05d}"
        pos.append({**order, "order_date": order["order_date"].isoformat(),
                    "promised_date": order["promised_date"].isoformat()})
        shipments.append({
            "shipment_id": f"SHP-{n:05d}", "po_id": order["po_id"],
            "status": "in_transit" if order["status"] == "open" else "delivered",
            "origin_port": order["_origin_port"],
            "original_eta": order["_original_eta"].isoformat(),
            "current_eta": order["_current_eta"].isoformat(),
        })
    return pos, shipments
