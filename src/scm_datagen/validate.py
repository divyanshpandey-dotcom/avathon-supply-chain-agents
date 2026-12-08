"""Measure a generated dataset and fail loudly if it misses its design.

``report`` reads only the finished database and answer key (plus the
steering record) and returns the numbers printed by the CLI. ``validate``
turns the design promises into checks over that report.
"""

from __future__ import annotations

import sqlite3
import statistics
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from scm import logic
from scm.tools import AMBIGUOUS, MATCHED, UNKNOWN, SupplyChainTools
from scm_datagen import answer_key, shortcuts
from scm_datagen import config as cfg

Row = dict[str, Any]


class DatasetDesignError(RuntimeError):
    """The generated data does not satisfy the documented scenario design."""


def _count(items: list[Any]) -> dict[str, int]:
    return dict(sorted(Counter(str(i) for i in items).items()))


def reference_entity(conn: sqlite3.Connection, tools: SupplyChainTools, name: str,
                     kind: str | None) -> tuple[str, str] | None:
    """The entity a notice names: by exact name resolution (``kind`` None) or
    by the table lookup that a reference of ``kind`` calls for."""
    queries = {
        "po_reference": "SELECT supplier_id FROM purchase_orders WHERE po_id = ?",
        "shipment_reference": "SELECT po.supplier_id FROM shipments sh JOIN purchase_orders po "
                              "USING (po_id) WHERE sh.shipment_id = ?",
        "sku_primary_supplier": "SELECT supplier_id FROM sku_suppliers WHERE sku_id = ? "
                                "AND is_primary = 1",
    }
    if kind in queries:
        rows = conn.execute(queries[kind], (name,)).fetchall()
        return ("supplier", rows[0][0]) if len(rows) == 1 else None
    found = tools.resolve_entity(name, "supplier" if kind else None)
    if found["status"] != MATCHED:
        return None
    if kind == "port_of_supplier":
        port = conn.execute("SELECT primary_port FROM suppliers WHERE supplier_id = ?",
                            (found["entity_id"],)).fetchone()[0]
        return ("port", port)
    return (found["entity_type"], found["entity_id"])


def parser_readings(conn: sqlite3.Connection, tools: SupplyChainTools, key: Row,
                    parser: shortcuts.TemplateParser) -> dict[str, Row]:
    """Per scenario: did the fitted template parser read entity and delay?"""
    texts = dict(conn.execute("SELECT event_id, notice_text FROM disruption_events"))
    sim = date.fromisoformat(key["meta"]["sim_date"])
    readings: dict[str, Row] = {}
    cache: dict[tuple[str, str | None], tuple[str, str] | None] = {}

    def resolve(name: str, kind: str | None) -> tuple[str, str] | None:
        if (name, kind) not in cache:
            cache[(name, kind)] = reference_entity(conn, tools, name, kind) if name else None
        return cache[(name, kind)]

    for sc in key["scenarios"]:
        scope = sc["scope"]
        entity, delay = parser.read(texts[sc["event_id"]], resolve, sim)
        wanted = (scope["entity_type"], scope["entity_id"]) if scope["entity_id"] else None
        readings[sc["scenario_id"]] = {"entity": entity == wanted,
                                       "delay": delay == scope["delay_days"]}
    return readings


def _tally(scenarios: list[Row], readings: dict[str, Row]) -> Row:
    got = [readings[sc["scenario_id"]] for sc in scenarios]
    return {"n": len(got), "entity": sum(r["entity"] for r in got),
            "delay": sum(r["delay"] for r in got),
            "both": sum(r["entity"] and r["delay"] for r in got)}


def _notice_report(conn: sqlite3.Connection, tools: SupplyChainTools, key: Row,
                   parser: shortcuts.TemplateParser, fitted_on: str) -> Row:
    sources = dict(conn.execute("SELECT event_id, source FROM disruption_events"))
    scenarios = key["scenarios"]
    readings = parser_readings(conn, tools, key, parser)
    resolution_errors, fault_sources, clean_sources = [], set(), set()
    for sc in scenarios:
        source = sources[sc["event_id"]]
        (fault_sources if sc["category"] == "data_fault" else clean_sources).add(source)
        scope, reason = sc["scope"], sc["escalation_reason"]
        if scope["reference"]:
            # The reference must lead to the labelled entity through the tables.
            found = reference_entity(conn, tools, scope["reference"]["value"],
                                     scope["reference"]["kind"])
            if found != (scope["entity_type"], scope["entity_id"]):
                resolution_errors.append(sc["scenario_id"] + " (reference)")
        else:
            found = tools.resolve_entity(scope["name_as_written"])
            expected = {"unknown_supplier": UNKNOWN, "ambiguous_supplier": AMBIGUOUS}.get(
                reason, MATCHED)
            if found["status"] != expected or found["entity_id"] != scope["entity_id"]:
                resolution_errors.append(sc["scenario_id"])
            if sc["notice"]["near_miss_of"] and sc["notice"]["near_miss_of"] not in [
                    s["entity_id"] for s in found["similar_names"]]:
                resolution_errors.append(sc["scenario_id"] + " (near miss not similar)")
        other = sc["notice"]["unaffected_entity"]
        if other and tools.resolve_entity(other["name_as_written"], other["entity_type"])[
                "entity_id"] != other["entity_id"]:
            resolution_errors.append(sc["scenario_id"] + " (unaffected entity)")
    notices = [sc["notice"] for sc in scenarios]

    def split_by(label) -> Row:
        groups: dict[str, list[Row]] = {}
        for sc in scenarios:
            groups.setdefault(label(sc), []).append(sc)
        return {k: _tally(v, readings) for k, v in sorted(groups.items())}

    return {
        "difficulty": _count([n["difficulty"] for n in notices]),
        "style": _count([n["style"] for n in notices]),
        "wording": _count([n["wording"] for n in notices]),
        "delay_format": _count([n["delay_format"] for n in notices]),
        "features": _count([f for n in notices for f in n["features"]]),
        "reference_kinds": _count([sc["scope"]["reference"]["kind"] for sc in scenarios
                                   if sc["scope"]["reference"]]),
        "event_types": _count([sc["event_type"] for sc in scenarios]),
        "template_parser": {
            "fitted_on": fitted_on,
            "all": _tally(scenarios, readings),
            "by_wording": split_by(lambda sc: sc["notice"]["wording"]),
            "by_reference": split_by(
                lambda sc: "indirect" if sc["scope"]["reference"] else "direct"),
            "by_difficulty": split_by(lambda sc: sc["notice"]["difficulty"]),
            "not_read": sorted(k for k, r in readings.items()
                               if not (r["entity"] and r["delay"])),
        },
        "sources_used_only_by_faults": sorted(fault_sources - clean_sources),
        "entity_resolution_errors": resolution_errors,
        "escalation_reasons": _count([sc["escalation_reason"] for sc in scenarios
                                      if sc["escalation_reason"]]),
    }


def _best_option_report(conn: sqlite3.Connection, key: Row) -> Row:
    """Robustness of the best option of at-risk SKUs: gap to the runner-up,
    when "wait" wins, and how many answers each wrong tie-break flips."""
    alternates = dict(conn.execute(
        "SELECT sku_id, SUM(1 - is_primary) FROM sku_suppliers GROUP BY sku_id"))
    with_open = [r[0] for r in conn.execute(
        "SELECT sku_id FROM purchase_orders WHERE status = 'open'")]
    gaps, waits, ties = [], [], 0
    flips = {"earliest_arrival_dropped": 0, "supplier_id_reversed": 0}
    single = {"at_risk": [0, 0], "safe": [0, 0]}
    for sc in key["scenarios"]:
        for sku in sc["skus"]:
            group = single["at_risk" if sku["at_risk"] else "safe"]
            group[0] += alternates[sku["sku_id"]] == 0
            group[1] += 1
            if not sku["at_risk"]:
                continue
            options = [answer_key.option_from_row(o) for o in sku["options"]]
            best = logic.best_option(options)
            flips["earliest_arrival_dropped"] += answer_key.without_arrival_rule(
                options) is not best
            flips["supplier_id_reversed"] += answer_key.with_reversed_supplier_rule(
                options) is not best
            runner = min(o.total_cost for o in options if o is not best)
            if runner == best.total_cost:
                ties += 1
            else:
                gaps.append((round(runner - best.total_cost, 2),
                             round((runner - best.total_cost) / runner, 4), sku["sku_id"]))
            if best.option == logic.WAIT:
                waits.append({
                    "sku_id": sku["sku_id"], "days_short": sku["days_short"],
                    "alternates_on_offer": sum(o.option == logic.ALTERNATE for o in options),
                    "expedite_residual_shortage_days": options[0].residual_shortage_days,
                })
    smallest = min(gaps, default=(None, None, None))
    longest = max((w["days_short"] for w in waits), default=0)
    return {
        "exact_ties_for_best": ties,
        "smallest_gap_to_runner_up": {"amount": smallest[0], "share_of_runner_up": smallest[1],
                                      "sku_id": smallest[2]},
        "smallest_gap_share_of_runner_up": min((g[1] for g in gaps), default=None),
        "wait_wins_days_short": sorted(w["days_short"] for w in waits),
        "wait_wins_longest_shortage": longest,
        "wait_wins_beyond_target_limit": [
            w for w in waits if w["days_short"] > cfg.WAIT_TARGET_MAX_DAYS_SHORT],
        "wrong_tie_break_flips": flips,
        "skus_without_an_alternate_link": {
            **{k: {"without": v[0], "n": v[1], "share": shortcuts.share(*v)}
               for k, v in single.items()},
            "all_with_open_order": {
                "without": sum(alternates[s] == 0 for s in with_open), "n": len(with_open),
                "share": shortcuts.share(sum(alternates[s] == 0 for s in with_open),
                                         len(with_open))},
        },
    }


def _economics(conn: sqlite3.Connection, key: Row) -> Row:
    lead = {(r[0], r[1]): r[2] for r in conn.execute(
        "SELECT sku_id, supplier_id, standard_lead_time_days FROM sku_suppliers")}
    early, ratios, with_alt = 0, [], 0
    for sc in key["scenarios"]:
        for sku in sc["skus"]:
            early += sku["options"][0]["arrival_date"] < sku["current_eta"]
            best = sku["best_option"]
            if sku["at_risk"]:
                with_alt += any(o["option"] == logic.ALTERNATE for o in sku["options"])
            if sku["at_risk"] and best["option"] == logic.ALTERNATE:
                ratios.append(lead[(sku["sku_id"], best["supplier_id"])]
                              / lead[(sku["sku_id"], sku["supplier_id"])])
    cheaper = conn.execute(
        "SELECT COUNT(*) FROM sku_suppliers a JOIN sku_suppliers p ON p.sku_id = a.sku_id "
        "AND p.is_primary = 1 WHERE a.is_primary = 0 AND a.unit_price <= p.unit_price"
    ).fetchone()[0]
    return {
        "expedite_arrivals_before_current_eta": early,
        "alternates_not_dearer_than_primary": cheaper,
        "at_risk_with_an_alternate_option": with_alt,
        "winning_alternate_lead_ratio": {
            "n": len(ratios),
            "min": round(min(ratios), 2) if ratios else None,
            "median": round(statistics.median(ratios), 2) if ratios else None,
            "below_one_third": sum(r < 1 / 3 for r in ratios),
        },
    }


def report(db_path: Path, key: Row, steering: Row, parser: shortcuts.TemplateParser,
           fitted_on: str) -> Row:
    """Everything worth knowing about one generated dataset, measured.

    Nothing is written back into ``key``. ``parser`` is the template parser
    fitted on the dev split's notices (``fitted_on`` says so in the report).
    """
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        with SupplyChainTools(conn) as tools:
            notice = _notice_report(conn, tools, key, parser, fitted_on)
        tables = [r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' ORDER BY name")]
        row_counts = {t: conn.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in tables}
        n_open = conn.execute(
            "SELECT COUNT(*) FROM purchase_orders WHERE status = 'open'").fetchone()[0]
        slipped = conn.execute(
            "SELECT COUNT(*) FROM shipments WHERE status = 'in_transit' "
            "AND current_eta > original_eta").fetchone()[0]
        bad_delivery = conn.execute(
            "SELECT COUNT(*) FROM purchase_orders po JOIN shipments sh USING (po_id) "
            "WHERE po.status = 'delivered' AND sh.current_eta <= po.order_date").fetchone()[0]
        economics = _economics(conn, key)
        best_options = _best_option_report(conn, key)
    finally:
        conn.close()

    scenarios = key["scenarios"]
    rows = shortcuts.sku_rows(key)
    risky = [r for r in rows if r["at_risk"]]
    safe = [r for r in rows if not r["at_risk"]]
    in_scope = [po for sc in scenarios for po in sc["affected_po_ids"]]
    skus = [s for sc in scenarios for s in sc["skus"]]
    targets = steering["option_targets"]
    winners = {s["sku_id"]: s["best_option"]["option"] for s in skus}
    aimed = Counter(targets.values())
    achieved = Counter(t for sku_id, t in targets.items() if winners[sku_id] == t)
    return {
        "rows": row_counts,
        "scenarios": {
            "total": len(scenarios),
            "by_category": _count([sc["category"] for sc in scenarios]),
            "by_outcome": _count([sc["expected_outcome"] for sc in scenarios]),
            "by_scope_and_outcome": _count(
                [f"{sc['scope']['entity_type']}/{sc['expected_outcome']}" for sc in scenarios]),
            "planned_outcome_mismatches": steering.get("plan_mismatches", []),
        },
        "orders": {
            "open": n_open,
            "in_scope_of_an_event": len(in_scope),
            "in_scope_of_two_events": len(in_scope) - len(set(in_scope)),
            "assessed": len(skus),
            "bystanders": n_open - len(set(in_scope)),
            "open_shipments_already_slipped": slipped,
            "delivered_on_or_before_order_date": bad_delivery,
        },
        "skus": {
            "assessed": len(rows),
            "at_risk": len(risky),
            "safe": len(safe),
            "at_risk_with_zero_delay": sum(r["slack"] < 0 for r in rows),
            "max_days_short": max((r["days_short"] for r in risky), default=0),
            "max_delay": max((r["delay"] for r in rows), default=0),
            "max_days_short_minus_delay": max((r["days_short"] - r["delay"] for r in risky),
                                              default=0),
            "at_risk_days_short": _count([r["days_short"] for r in risky]),
            "safe_spare_days": _count([r["spare_days"] for r in safe]),
            "near_boundary_share_at_risk": shortcuts.share(
                sum(r["days_short"] <= cfg.NEAR_DAYS for r in risky), len(risky)),
            "near_boundary_share_safe": shortcuts.share(
                sum(r["spare_days"] < cfg.NEAR_DAYS for r in safe), len(safe)),
        },
        "options": {
            "winners_at_risk": _count([r["best"] for r in risky]),
            "at_risk_without_alternate_option": len(risky) - economics.pop(
                "at_risk_with_an_alternate_option"),
            "steering": {o: {"aimed": aimed[o], "achieved": achieved[o]}
                         for o in logic.OPTION_ORDER},
            "engineered_cases_placed": steering["engineered_cases_placed"],
            "shortage_shortened_days_by_sku": steering["shortage_shortened"],
            **best_options,
            **shortcuts.option_shortcuts(rows),
        },
        "economics": economics,
        "rule_tags": {t: sum(t in s["tests_rule"] for s in skus)
                      for t in cfg.REQUIRED_RULE_TAGS},
        "shortcuts": {
            "at_risk_label": shortcuts.label_shortcuts(rows),
            "outcome": {**shortcuts.outcome_shortcuts(scenarios),
                        "delay_error_outcome_flips": shortcuts.outcome_flips(key, rows)},
        },
        "notices": notice,
    }


def validate(rep: Row) -> None:
    """Raise ``DatasetDesignError`` listing every design promise that is broken."""
    problems: list[str] = []

    def need(ok: bool, message: str) -> None:
        if not ok:
            problems.append(message)

    sc, orders, skus, options = rep["scenarios"], rep["orders"], rep["skus"], rep["options"]
    planned = {
        logic.MITIGATE: sum(n[logic.MITIGATE] for n in (
            cfg.N_SINGLE_SUPPLIER, cfg.N_PORT_EVENTS, cfg.N_REGION_EVENTS)),
        logic.MONITOR: sum(n[logic.MONITOR] for n in (
            cfg.N_SINGLE_SUPPLIER, cfg.N_PORT_EVENTS, cfg.N_REGION_EVENTS)),
    }
    for outcome, count in planned.items():
        need(sc["by_outcome"].get(outcome) == count, f"expected {count} {outcome} scenarios")
    need(not sc["planned_outcome_mismatches"],
         f"scenarios off their planned outcome: {sc['planned_outcome_mismatches']}")
    need(orders["in_scope_of_two_events"] == 0, "an open order is in scope of two events")
    need(orders["bystanders"] >= cfg.MIN_BYSTANDER_ORDERS, "too few bystander open orders")
    need(orders["delivered_on_or_before_order_date"] == 0,
         "a delivered order arrives on or before its order date")

    need(skus["at_risk_with_zero_delay"] == 0, "an assessed SKU is short even with zero delay")
    need(skus["max_days_short_minus_delay"] <= 0, "a SKU is short by more than the delay")
    need(skus["near_boundary_share_at_risk"] >= cfg.MIN_NEAR_SHARE,
         "too few at-risk SKUs near the boundary")
    need(skus["near_boundary_share_safe"] >= cfg.MIN_NEAR_SHARE,
         "too few safe SKUs near the boundary")

    for option in logic.OPTION_ORDER:
        need(options["winners_at_risk"].get(option, 0) >= cfg.MIN_OPTION_WINS,
             f"option '{option}' wins fewer than {cfg.MIN_OPTION_WINS} at-risk SKUs")
    need(options["at_risk_without_alternate_option"] >= cfg.MIN_AT_RISK_WITHOUT_ALTERNATE,
         "too few at-risk SKUs without an alternate option")
    need(options["criticality_only_rule"] - options["majority_baseline"]
         <= cfg.MAX_CRITICALITY_OPTION_EDGE, "criticality alone predicts the best option")
    gap = options["smallest_gap_to_runner_up"]
    need(gap["amount"] is not None and gap["amount"] >= cfg.MIN_BEST_GAP_ABS
         and options["smallest_gap_share_of_runner_up"] >= cfg.MIN_BEST_GAP_SHARE,
         f"a best option beats its runner-up by too little: {gap}")
    need(options["wait_wins_longest_shortage"] <= cfg.WAIT_TARGET_MAX_DAYS_SHORT,
         f"'wait' is the best option for a shortage of "
         f"{options['wait_wins_longest_shortage']} days")
    for rule, count in options["wrong_tie_break_flips"].items():
        need(count >= 1, f"tie-break '{rule}' changes no best option")
    for tag, count in rep["rule_tags"].items():
        need(count >= 1, f"no SKU where rule '{tag}' decides the answer")

    econ = rep["economics"]
    need(econ["expedite_arrivals_before_current_eta"] == 0,
         "an expedited order beats its pre-disruption ETA")
    need(econ["alternates_not_dearer_than_primary"] == 0,
         "an alternate is not dearer than the primary")
    ratio = econ["winning_alternate_lead_ratio"]["median"]
    need(ratio is not None and ratio >= cfg.MIN_WINNING_ALTERNATE_LEAD_RATIO,
         "winning alternates are implausibly fast")

    label = rep["shortcuts"]["at_risk_label"]
    base = label["majority_baseline"]
    need(label["notice_free_best"] - base <= cfg.MAX_NOTICE_FREE_EDGE,
         f"notice-free threshold rule scores {label['notice_free_best']} vs majority {base}")
    need(label["constant_delay_best"]["accuracy"] - base <= cfg.MAX_CONSTANT_DELAY_EDGE,
         f"constant-delay rule scores {label['constant_delay_best']} vs majority {base}")
    for k, floor in cfg.MIN_FLIP_SHARE.items():
        flipped = label["delay_error_label_flips"][f"either_{k}"]
        need(flipped >= floor * label["n_skus"],
             f"only {flipped} labels flip under a +/-{k}-day delay error")
    arithmetic = rep["shortcuts"]["outcome"]["needing_arithmetic"]
    for rule in ("group_median_delay_rule", "longer_of_similar_pair_rule"):
        need(arithmetic[rule] - arithmetic["majority_baseline"] <= cfg.MAX_TWIN_RULE_EDGE,
             f"{rule} scores {arithmetic[rule]} vs majority {arithmetic['majority_baseline']}")
    need(arithmetic["no_arithmetic_rule"] - arithmetic["majority_baseline"]
         <= cfg.MAX_OUTCOME_NO_ARITHMETIC_EDGE,
         "the outcome can be guessed without arithmetic")

    notices = rep["notices"]
    need(not notices["sources_used_only_by_faults"],
         f"sources used only by faults: {notices['sources_used_only_by_faults']}")
    need(not notices["entity_resolution_errors"],
         f"notice names do not resolve as labelled: {notices['entity_resolution_errors']}")
    need(notices["difficulty"].get("plain", 0) >= cfg.MIN_PLAIN_NOTICES, "too few plain notices")
    for feature, floor in cfg.MIN_NOTICE_FEATURES.items():
        need(notices["features"].get(feature, 0) >= floor,
             f"fewer than {floor} notices with feature '{feature}'")
    need("near_miss_name" in notices["features"], "no near-miss unknown supplier")
    for scope, count in cfg.N_INDIRECT_REFERENCES.items():
        kinds = notices["reference_kinds"]
        have = kinds.get("port_of_supplier", 0) if scope == "port" else sum(
            n for k, n in kinds.items() if k != "port_of_supplier")
        need(have == count, f"expected {count} indirect references of scope {scope}")
    need(set(notices["event_types"]) == set(cfg.DELAY_RANGE), "an event type never occurs")
    if notices["family"] != "dev":
        parser = notices["template_parser"]
        own = parser["by_wording"].get(notices["family"], {"both": 0, "n": 0})
        need(parser["all"]["both"] <= cfg.MAX_DEV_PARSER_SHARE_HELDOUT * parser["all"]["n"],
             f"a parser fitted on dev wording reads {parser['all']['both']} of "
             f"{parser['all']['n']} notices")
        need(own["both"] <= cfg.MAX_DEV_PARSER_SHARE_OTHER_FAMILY * own["n"],
             f"a parser fitted on dev wording reads {own['both']} of {own['n']} notices "
             f"written in this split's own wording")
    need(notices["wording"].get(notices["family"], 0)
         >= cfg.FAMILY_ONLY_SHARE * sum(notices["wording"].values()) - 1,
         "too few notices in the split's own wording")
    if problems:
        raise DatasetDesignError(
            "generated data violates the scenario design:\n  " + "\n  ".join(problems))
