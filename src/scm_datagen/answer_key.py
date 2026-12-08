"""Answer key: every label is read back from the finished database through
``scm.tools`` (the functions the agents' tools call), never copied from the
generator's plan. ``tests_rule`` tags mark SKUs where one documented rule
decides the answer; each tag is verified here by a counterfactual.
"""

from __future__ import annotations

import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from scm import logic
from scm.logic import SIM_DATE
from scm.tools import REASON_ON_HOLD, REASON_SAME_EVENT, SupplyChainTools
from scm_datagen import config as cfg
from scm_datagen import orders as tags

Row = dict[str, Any]


def option_from_row(row: Row) -> logic.MitigationOption:
    return logic.MitigationOption(
        row["option"], row["supplier_id"], row["action_cost"],
        date.fromisoformat(row["arrival_date"]), row["residual_shortage_days"],
        row["shortage_penalty"], row["total_cost"])


def without_arrival_rule(options: list[logic.MitigationOption]) -> logic.MitigationOption:
    """Best option if ties on total cost skipped the earliest-arrival rule."""
    return min(options, key=lambda o: (o.total_cost, logic.OPTION_ORDER.index(o.option),
                                       o.supplier_id))


def with_reversed_supplier_rule(
        options: list[logic.MitigationOption]) -> logic.MitigationOption:
    """Best option if the last tie-break preferred the highest supplier id.

    Dropping the rule altogether leaves the winner undefined, so the
    counterfactual is the opposite preference: the answer changes exactly
    when cost, arrival and option type all tie between two suppliers.
    """
    best = logic.best_option(options)
    tied = [o for o in options if (o.total_cost, o.arrival_date, o.option)
            == (best.total_cost, best.arrival_date, best.option)]
    return max(tied, key=lambda o: o.supplier_id)


def rule_tags(conn: sqlite3.Connection, order: Row) -> list[str]:
    """Rules that decide this SKU's label or best option (see the data card)."""
    found: list[str] = []
    stockout = date.fromisoformat(order["stockout_date"])
    current_eta = date.fromisoformat(order["current_eta"])
    new_eta = date.fromisoformat(order["new_eta"])
    demand = order["daily_demand_mean"]
    penalty = conn.execute("SELECT stockout_penalty_per_unit FROM skus WHERE sku_id = ?",
                           (order["sku_id"],)).fetchone()[0]
    link = {r[0]: r[1:] for r in conn.execute(
        "SELECT supplier_id, unit_price, standard_lead_time_days, expedite_days_saved "
        "FROM sku_suppliers WHERE sku_id = ?", (order["sku_id"],))}
    options = [option_from_row(o) for o in order["options"]]
    best = logic.best_option(options)

    # A delivery landing exactly on the stock-out date counts as in time.
    if new_eta == stockout:
        found.append(tags.TAG_BOUNDARY)
    # Binary-float division would lose a day of cover and flip the label.
    float_cover = math.floor(order["on_hand"] / demand)
    float_risk = new_eta > SIM_DATE + timedelta(days=float_cover)
    if float_cover != order["cover_days"] and float_risk != order["at_risk"]:
        found.append(tags.TAG_EXACT)
    # Two options share the lowest total cost; a tie-break picks the winner.
    totals = sorted(o.total_cost for o in options)
    if order["at_risk"] and totals[0] == totals[1]:
        found.append(tags.TAG_TIE)
    # Each tie-break is decisive only if the answer changes without it.
    if without_arrival_rule(options) is not best:
        found.append(tags.TAG_TIE_ARRIVAL)
    if with_reversed_supplier_rule(options) is not best:
        found.append(tags.TAG_TIE_SUPPLIER)
    # An ineligible alternate would win if the eligibility rule were ignored.
    for excluded in order["excluded_alternates"]:
        price, lead, _ = link[excluded["supplier_id"]]
        cost = logic.alternate_cost(order["quantity"], link[order["supplier_id"]][0], price,
                                    demand)
        blocked = logic.price_option(logic.ALTERNATE, excluded["supplier_id"], cost,
                                     SIM_DATE + timedelta(days=lead), stockout, demand, penalty)
        if logic.best_option(options + [blocked]) is blocked:
            found.append({REASON_SAME_EVENT: tags.TAG_HIT,
                          REASON_ON_HOLD: tags.TAG_HOLD}[excluded["reason"]])
    # Without the minimum-days clamp expedite would have been the best option.
    expedite = options[0]
    free = max(new_eta - timedelta(days=link[order["supplier_id"]][2]), current_eta)
    if free != expedite.arrival_date:
        unclamped = logic.price_option(logic.EXPEDITE, expedite.supplier_id,
                                       expedite.action_cost, free, stockout, demand, penalty)
        other = logic.best_option([unclamped] + options[1:])
        if (other.option, other.supplier_id) != (best.option, best.supplier_id):
            found.append(tags.TAG_CLAMP)
    return sorted(set(found))


def build_answer_key(db_path: Path, events: list[Row], seed: int, split: str,
                     family: str) -> Row:
    """Assemble the answer key for every scenario from the database."""
    scenarios: list[Row] = []
    with SupplyChainTools(db_path) as tools:
        conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
        try:
            for event in events:
                scenarios.append(_scenario(tools, conn, event))
        finally:
            conn.close()
    return {
        "meta": {
            "split": split,
            "seed": seed,
            "notice_family": family,
            "generator_version": cfg.GENERATOR_VERSION,
            "sim_date": SIM_DATE.isoformat(),
            "expected_outcomes": list(logic.OUTCOMES),
            "option_tie_break_order": list(logic.OPTION_ORDER),
            "rule_constants": {
                "expedite_min_days": logic.EXPEDITE_MIN_DAYS,
                "switch_admin_cost": float(logic.SWITCH_ADMIN_COST),
                "first_lot_inspection_pct": float(logic.FIRST_LOT_INSPECTION_PCT),
                "annual_holding_rate_pct": float(logic.ANNUAL_HOLDING_RATE_PCT),
            },
        },
        "scenarios": scenarios,
    }


def _scenario(tools: SupplyChainTools, conn: sqlite3.Connection, event: Row) -> Row:
    record: Row = {
        "scenario_id": event["scenario_id"],
        "event_id": event["event_id"],
        "category": event["category"],
        "event_type": event["event_type"],
        "scope": {
            "entity_type": event["scope_type"],
            "entity_id": event["entity_id"],
            "entity_name": event["entity_name"],
            "name_as_written": event["name_as_written"],
            "reference": event["reference"],
            "delay_days": event["delay_days"],
            "delay_as_written": event["delay_as_written"],
            "stated_delays": event["stated_delays"],
            # every duration in the notice that is NOT the delay, with its role
            "other_durations": event.get("other_durations", []),
        },
        "notice": {
            "style": event["notice_style"],
            "wording": event["notice_wording"],
            "difficulty": event["notice_difficulty"],
            "delay_format": event["delay_format"],
            "features": event["notice_features"],
            "unaffected_entity": event["unaffected_entity"],
            "near_miss_of": event.get("near_miss_of"),
        },
    }
    if event["category"] == "data_fault":
        in_scope: list[str] = []
        if event["entity_id"] is not None:
            found = tools.find_affected_orders(event["scope_type"], event["entity_id"])
            in_scope = [o["po_id"] for o in found["orders"]]
        record.update(expected_outcome=logic.ESCALATE, escalation_reason=event["fault"],
                      affected_po_ids=in_scope, tests_rule=[], skus=[])
        return record
    result = tools.assess_event(event["scope_type"], event["entity_id"], event["delay_days"])
    skus = [{**order, "tests_rule": rule_tags(conn, order)} for order in result["orders"]]
    record.update(
        expected_outcome=result["outcome"], escalation_reason=None,
        affected_po_ids=result["affected_po_ids"],
        tests_rule=sorted({t for s in skus for t in s["tests_rule"]}), skus=skus)
    return record
