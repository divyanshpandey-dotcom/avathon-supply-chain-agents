"""Invariants of the generated datasets, checked on several seeds.

Each seed is generated fresh into a temp directory. Labels and costs are
recomputed here with plain ``Fraction`` / ``Decimal`` arithmetic that does not
import ``scm.logic``, so a wrong rule and a wrong answer key cannot agree by
construction.
"""

from __future__ import annotations

import json
import os
import re
import sqlite3
import subprocess
import sys
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from fractions import Fraction
from pathlib import Path

import pytest

from scm.tools import SupplyChainTools
from scm_datagen import config as cfg
from scm_datagen import notices as notice_tables
from scm_datagen.build import DB_NAME, KEY_NAME, SCENARIOS_NAME, generate
from scm_datagen.validate import validate

ROOT = Path(__file__).resolve().parents[1]
SIM = date(2026, 12, 1)
#: Seed -> notice wording family: the two split seeds with their own family,
#: plus one further seed per family.
FAMILY = {cfg.SPLIT_SEEDS["dev"]: "dev", cfg.SPLIT_SEEDS["heldout"]: "heldout",
          123: "dev", 2027: "heldout"}
SEEDS = sorted(FAMILY)
OPTION_ORDER = ["expedite", "alternate_supplier", "wait"]
REFERENCE_SQL = {
    "po_reference": "SELECT supplier_id FROM purchase_orders WHERE po_id = ?",
    "shipment_reference": "SELECT po.supplier_id FROM shipments sh JOIN purchase_orders po "
                          "USING (po_id) WHERE sh.shipment_id = ?",
    "sku_primary_supplier": "SELECT supplier_id FROM sku_suppliers WHERE sku_id = ? "
                            "AND is_primary = 1",
    "port_of_supplier": "SELECT primary_port FROM suppliers WHERE name = ?",
}
EXPECTED_SCHEMA = {
    "suppliers": {"supplier_id", "name", "region", "country", "primary_port",
                  "lead_time_mean_days", "reliability_score", "status"},
    "skus": {"sku_id", "name", "category", "unit_cost", "daily_demand_mean",
             "daily_demand_std", "criticality", "stockout_penalty_per_unit"},
    "sku_suppliers": {"sku_id", "supplier_id", "unit_price", "standard_lead_time_days",
                      "expedite_days_saved", "expedite_premium_pct", "is_primary"},
    "inventory": {"sku_id", "on_hand", "safety_stock"},
    "purchase_orders": {"po_id", "sku_id", "supplier_id", "quantity", "order_date",
                        "promised_date", "status"},
    "shipments": {"shipment_id", "po_id", "status", "origin_port", "original_eta",
                  "current_eta"},
    "disruption_events": {"event_id", "event_date", "source", "notice_text"},
}
ANSWER_TOKENS = ("at_risk", "days_short", "delay", "scope", "scenario", "truth", "affected",
                 "best", "option", "answer", "label", "stockout_date", "new_eta", "entity",
                 "expected", "fault", "outcome", "event_type", "tests_rule", "difficulty")
SCOPE_SQL = {"supplier": "po.supplier_id = ?", "port": "sh.origin_port = ?",
             "region": "su.region = ?"}
SCOPE_COLUMN = {"supplier": "supplier_id", "port": "primary_port", "region": "region"}


class Dataset:
    def __init__(self, seed: int, root: Path) -> None:
        self.seed, self.data, self.keys = seed, root / "data", root / "keys"
        self.family = FAMILY[seed]
        self.report = generate(seed, self.data, self.keys, family=self.family)
        self.key = json.loads((self.keys / KEY_NAME).read_text())
        self.scenarios = self.key["scenarios"]

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(f"file:{self.data / DB_NAME}?mode=ro", uri=True)


def dump(db_path: Path) -> list[str]:
    """Logical content of a database; independent of the SQLite file format."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        return list(conn.iterdump())
    finally:
        conn.close()


@pytest.fixture(scope="session", params=SEEDS)
def ds(request, tmp_path_factory) -> Dataset:
    return Dataset(request.param, tmp_path_factory.mktemp(f"seed{request.param}"))


@pytest.fixture()
def conn(ds: Dataset):
    connection = ds.connect()
    yield connection
    connection.close()


def assessed(ds: Dataset) -> list[tuple[dict, dict]]:
    return [(sc, sku) for sc in ds.scenarios for sku in sc["skus"]]


def days(text_a: str, text_b: str) -> int:
    return (date.fromisoformat(text_a) - date.fromisoformat(text_b)).days


# ---------------------------------------------------------------- reproducibility


def test_same_seed_gives_identical_logical_content(ds: Dataset, tmp_path: Path) -> None:
    generate(ds.seed, tmp_path / "data", tmp_path / "keys", family=ds.family)
    assert dump(tmp_path / "data" / DB_NAME) == dump(ds.data / DB_NAME)
    for folder, name in (("data", SCENARIOS_NAME), ("keys", KEY_NAME)):
        ours = (ds.data if folder == "data" else ds.keys) / name
        assert (tmp_path / folder / name).read_bytes() == ours.read_bytes()


def test_no_hash_order_dependence(tmp_path: Path) -> None:
    outputs = []
    for hash_seed in ("0", "12345"):
        out = tmp_path / hash_seed
        env = {**os.environ, "PYTHONHASHSEED": hash_seed, "PYTHONPATH": str(ROOT / "src")}
        subprocess.run(
            [sys.executable, "-m", "scm_datagen", "--split", "dev", "--data-root",
             str(out / "data"), "--keys-root", str(out / "keys")],
            check=True, capture_output=True, env=env)
        outputs.append((dump(out / "data" / "dev" / DB_NAME),
                        (out / "keys" / "dev" / KEY_NAME).read_bytes()))
    assert outputs[0] == outputs[1]


def test_different_seeds_give_different_data(tmp_path_factory) -> None:
    a, b = (Dataset(seed, tmp_path_factory.mktemp(f"diff{seed}")) for seed in SEEDS[:2])
    assert dump(a.data / DB_NAME) != dump(b.data / DB_NAME)
    assert a.key["scenarios"] != b.key["scenarios"]


@pytest.mark.parametrize("split", sorted(cfg.SPLIT_SEEDS))
def test_checked_in_split_matches_its_seed(split: str, tmp_path: Path) -> None:
    data, keys = ROOT / "data" / split, ROOT / "eval" / "keys" / split
    if not (data / DB_NAME).exists():
        pytest.skip(f"{split} split not generated yet")
    generate(cfg.SPLIT_SEEDS[split], tmp_path / "data", tmp_path / "keys", split)
    assert dump(data / DB_NAME) == dump(tmp_path / "data" / DB_NAME)
    assert (data / SCENARIOS_NAME).read_bytes() == (tmp_path / "data" / SCENARIOS_NAME).read_bytes()
    assert (keys / KEY_NAME).read_bytes() == (tmp_path / "keys" / KEY_NAME).read_bytes()


def test_split_seeds_differ() -> None:
    assert len(set(cfg.SPLIT_SEEDS.values())) == len(cfg.SPLIT_SEEDS) == 2


# ---------------------------------------------------------------- leakage


def test_database_has_only_agent_visible_tables_and_columns(conn) -> None:
    tables = {r[0] for r in conn.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table', 'view')")}
    assert tables == set(EXPECTED_SCHEMA)
    for table, expected in EXPECTED_SCHEMA.items():
        columns = {r[1] for r in conn.execute(f"PRAGMA table_info({table})")}
        assert columns == expected, table
        for name in columns | ({table} - {"disruption_events"}):
            assert not any(token in name for token in ANSWER_TOKENS), f"{table}.{name}"


def test_agent_visible_directory_holds_no_answers(ds: Dataset) -> None:
    assert sorted(p.name for p in ds.data.iterdir()) == sorted([DB_NAME, SCENARIOS_NAME])
    index = json.loads((ds.data / SCENARIOS_NAME).read_text())
    assert all(set(item) == {"scenario_id", "event_id"} for item in index)
    assert [(i["scenario_id"], i["event_id"]) for i in index] == [
        (s["scenario_id"], s["event_id"]) for s in ds.scenarios]
    assert ds.data not in ds.keys.parents and ds.keys not in ds.data.parents


def test_repository_keeps_keys_outside_data() -> None:
    leaked = [p for p in (ROOT / "data").rglob("*")
              if p.is_file() and ("key" in p.name or "truth" in p.name)]
    assert leaked == []


def test_source_channel_does_not_reveal_faults(ds: Dataset, conn) -> None:
    source = dict(conn.execute("SELECT event_id, source FROM disruption_events"))
    faulty = {source[s["event_id"]] for s in ds.scenarios if s["category"] == "data_fault"}
    clean = {source[s["event_id"]] for s in ds.scenarios if s["category"] != "data_fault"}
    assert faulty <= clean


def test_stock_fraction_does_not_fingerprint_scenario_skus(conn) -> None:
    rows = conn.execute(
        "SELECT i.on_hand, s.daily_demand_mean FROM inventory i JOIN skus s USING (sku_id) "
        "WHERE i.sku_id IN (SELECT sku_id FROM purchase_orders WHERE status = 'open') "
        "AND s.daily_demand_mean >= 10").fetchall()
    fractions = [float(Fraction(on_hand) / Fraction(str(demand)) % 1)
                 for on_hand, demand in rows]
    assert min(fractions) < 0.15 and max(fractions) > 0.85
    assert 0.35 < sum(fractions) / len(fractions) < 0.65


# ---------------------------------------------------------------- relational integrity


def test_foreign_keys_and_one_shipment_per_order(conn) -> None:
    assert conn.execute("PRAGMA foreign_key_check").fetchall() == []
    orphans = {
        "po.link": "SELECT COUNT(*) FROM purchase_orders po WHERE NOT EXISTS (SELECT 1 FROM "
                   "sku_suppliers l WHERE l.sku_id = po.sku_id "
                   "AND l.supplier_id = po.supplier_id)",
        "sku.inventory": "SELECT COUNT(*) FROM skus WHERE sku_id NOT IN "
                         "(SELECT sku_id FROM inventory)",
        "po.shipment": "SELECT COUNT(*) FROM purchase_orders WHERE po_id NOT IN "
                       "(SELECT po_id FROM shipments)",
        "shipment.port": "SELECT COUNT(*) FROM shipments sh JOIN purchase_orders po "
                         "USING (po_id) JOIN suppliers su USING (supplier_id) "
                         "WHERE sh.origin_port != su.primary_port",
        "supplier.history": "SELECT COUNT(*) FROM suppliers WHERE supplier_id NOT IN (SELECT "
                            "supplier_id FROM purchase_orders WHERE status = 'delivered')",
    }
    for name, sql in orphans.items():
        assert conn.execute(sql).fetchone()[0] == 0, name
    total, distinct = conn.execute(
        "SELECT COUNT(*), COUNT(DISTINCT po_id) FROM shipments").fetchone()
    assert total == distinct == conn.execute(
        "SELECT COUNT(*) FROM purchase_orders").fetchone()[0]


def test_links_primaries_and_prices(conn) -> None:
    rows = conn.execute(
        "SELECT sku_id, SUM(is_primary), COUNT(*) FROM sku_suppliers GROUP BY sku_id").fetchall()
    assert len(rows) == cfg.N_SKUS and all(primaries == 1 for _, primaries, _ in rows)
    assert len(rows) / 2 < sum(1 for _, _, n in rows if n > 1) < len(rows)
    # An alternate is never cheaper than (or level with) the incumbent.
    assert conn.execute(
        "SELECT COUNT(*) FROM sku_suppliers a JOIN sku_suppliers p ON p.sku_id = a.sku_id "
        "AND p.is_primary = 1 WHERE a.is_primary = 0 AND a.unit_price <= p.unit_price"
    ).fetchone()[0] == 0


def test_at_most_one_open_order_per_sku_with_an_active_primary(conn) -> None:
    assert conn.execute("SELECT MAX(n) FROM (SELECT COUNT(*) n FROM purchase_orders "
                        "WHERE status = 'open' GROUP BY sku_id)").fetchone()[0] == 1
    assert conn.execute(
        "SELECT COUNT(*) FROM purchase_orders po JOIN sku_suppliers l "
        "USING (sku_id, supplier_id) JOIN suppliers s USING (supplier_id) "
        "WHERE po.status = 'open' AND (l.is_primary = 0 OR s.status != 'active')"
    ).fetchone()[0] == 0


def test_dates_are_sane(conn) -> None:
    sim = SIM.isoformat()
    rows = conn.execute(
        "SELECT po.status, po.order_date, po.promised_date, sh.original_eta, sh.current_eta, "
        "sh.status FROM purchase_orders po JOIN shipments sh USING (po_id)").fetchall()
    slipped = 0
    for status, ordered, promised, original, current, shipment in rows:
        assert ordered < promised and ordered < sim
        if status == "open":
            assert shipment == "in_transit" and sim < original <= current
            assert promised == original
            slipped += current > original
        else:
            # A delivered order never arrives on (or before) its order date.
            assert shipment == "delivered" and ordered < current < sim
    assert slipped > 0     # some open shipments had already slipped before any notice
    assert all(d <= sim for (d,) in conn.execute("SELECT event_date FROM disruption_events"))


def test_values_are_in_valid_ranges(conn) -> None:
    checks = [
        "SELECT COUNT(*) FROM skus WHERE daily_demand_mean <= 0 OR unit_cost <= 0 "
        "OR stockout_penalty_per_unit <= 0 OR daily_demand_std < 0",
        "SELECT COUNT(*) FROM suppliers WHERE reliability_score NOT BETWEEN 0 AND 1 "
        "OR lead_time_mean_days <= 0",
        "SELECT COUNT(*) FROM sku_suppliers WHERE unit_price <= 0 "
        "OR standard_lead_time_days < 3 OR expedite_days_saved < 1 "
        "OR expedite_days_saved >= standard_lead_time_days "
        "OR expedite_premium_pct NOT BETWEEN 8 AND 30",
        "SELECT COUNT(*) FROM inventory WHERE on_hand < 0 OR safety_stock < 0",
        "SELECT COUNT(*) FROM purchase_orders WHERE quantity <= 0",
    ]
    for sql in checks:
        assert conn.execute(sql).fetchone()[0] == 0, sql


# ---------------------------------------------------------------- scenario design


def test_generated_report_passes_validation(ds: Dataset) -> None:
    validate(ds.key["meta"]["report"])
    assert ds.key["meta"]["seed"] == ds.seed


def test_outcome_mix_is_balanced_within_each_scope(ds: Dataset) -> None:
    for scope in ("supplier", "port", "region"):
        outcomes = [s["expected_outcome"] for s in ds.scenarios
                    if s["scope"]["entity_type"] == scope and s["skus"]]
        assert outcomes.count("mitigate") == outcomes.count("monitor") > 0
    assert len(ds.scenarios) == 40
    assert {s["expected_outcome"] for s in ds.scenarios} == {
        "mitigate", "monitor", "no_exposure", "escalate"}


def test_scopes_do_not_overlap_and_bystanders_exist(ds: Dataset, conn) -> None:
    used = [po for sc in ds.scenarios for po in sc["affected_po_ids"]]
    assert len(used) == len(set(used))
    open_ids = {r[0] for r in conn.execute(
        "SELECT po_id FROM purchase_orders WHERE status = 'open'")}
    assert set(used) < open_ids
    assert len(open_ids - set(used)) >= cfg.MIN_BYSTANDER_ORDERS


def test_every_at_risk_sku_is_safe_without_the_delay(ds: Dataset) -> None:
    risky = [(sc, s) for sc, s in assessed(ds) if s["at_risk"]]
    assert risky
    for sc, sku in risky:
        assert sku["stockout_date"] >= sku["current_eta"]
        assert 1 <= sku["days_short"] <= sc["scope"]["delay_days"]


def test_margins_sit_near_the_boundary_on_both_sides(ds: Dataset) -> None:
    short = [s["days_short"] for _, s in assessed(ds) if s["at_risk"]]
    spare = [s["spare_days"] for _, s in assessed(ds) if not s["at_risk"]]
    assert sum(d <= 2 for d in short) >= cfg.MIN_NEAR_SHARE * len(short)
    assert sum(d <= 1 for d in spare) >= cfg.MIN_NEAR_SHARE * len(spare)
    assert max(short) > 2 and max(spare) > 2      # and not only boundary cases


def test_labels_match_independent_recomputation(ds: Dataset, conn) -> None:
    """Scope, stock-out date and risk recomputed without ``scm``."""
    for sc in ds.scenarios:
        scope = sc["scope"]
        if scope["entity_id"] is None:
            assert sc["affected_po_ids"] == [] and sc["expected_outcome"] == "escalate"
            continue
        rows = conn.execute(
            "SELECT po.po_id, po.sku_id, sh.current_eta, i.on_hand, s.daily_demand_mean "
            "FROM purchase_orders po JOIN shipments sh USING (po_id) "
            "JOIN suppliers su USING (supplier_id) JOIN inventory i USING (sku_id) "
            f"JOIN skus s USING (sku_id) WHERE po.status = 'open' "
            f"AND {SCOPE_SQL[scope['entity_type']]} ORDER BY po.po_id",
            (scope["entity_id"],)).fetchall()
        assert [r[0] for r in rows] == sc["affected_po_ids"]
        if sc["category"] == "data_fault":
            assert sc["skus"] == [] and sc["expected_outcome"] == "escalate"
            continue
        assert [r[0] for r in rows] == [s["po_id"] for s in sc["skus"]]
        any_risk = False
        for (_, sku_id, eta, on_hand, demand), sku in zip(rows, sc["skus"]):
            cover = Fraction(on_hand) / Fraction(str(demand))
            stockout = SIM + timedelta(days=cover.numerator // cover.denominator)
            new_eta = date.fromisoformat(eta) + timedelta(days=scope["delay_days"])
            assert sku["sku_id"] == sku_id
            assert sku["stockout_date"] == stockout.isoformat()
            assert sku["new_eta"] == new_eta.isoformat()
            assert sku["at_risk"] == (new_eta > stockout)
            assert sku["days_short"] == max(0, (new_eta - stockout).days)
            assert sku["spare_days"] == max(0, (stockout - new_eta).days)
            any_risk |= new_eta > stockout
        expected = "mitigate" if any_risk else "monitor" if rows else "no_exposure"
        assert sc["expected_outcome"] == expected


def cents(value) -> float:
    return float(Decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def test_option_costs_match_independent_recomputation(ds: Dataset, conn) -> None:
    """Every option rebuilt from the raw tables with Decimal arithmetic."""
    status = dict(conn.execute("SELECT supplier_id, status FROM suppliers"))
    for sc, sku in assessed(ds):
        scope = sc["scope"]
        hit = {r[0] for r in conn.execute(
            f"SELECT supplier_id FROM suppliers WHERE {SCOPE_COLUMN[scope['entity_type']]} = ?",
            (scope["entity_id"],))}
        demand, penalty = (Decimal(str(v)) for v in conn.execute(
            "SELECT daily_demand_mean, stockout_penalty_per_unit FROM skus WHERE sku_id = ?",
            (sku["sku_id"],)).fetchone())
        qty = conn.execute("SELECT quantity FROM purchase_orders WHERE po_id = ?",
                           (sku["po_id"],)).fetchone()[0]
        links = {r[0]: r[1:] for r in conn.execute(
            "SELECT supplier_id, unit_price, standard_lead_time_days, expedite_days_saved, "
            "expedite_premium_pct FROM sku_suppliers WHERE sku_id = ?", (sku["sku_id"],))}
        price, _, saved, pct = links[sku["supplier_id"]]
        price = Decimal(str(price))
        stockout = date.fromisoformat(sku["stockout_date"])
        eta, new_eta = (date.fromisoformat(sku[k]) for k in ("current_eta", "new_eta"))

        def option(kind, supplier, action, arrival):
            residual = max(0, (arrival - stockout).days)
            pen = cents(residual * demand * penalty)
            return {"option": kind, "supplier_id": supplier, "action_cost": action,
                    "arrival_date": arrival.isoformat(), "residual_shortage_days": residual,
                    "shortage_penalty": pen,
                    "total_cost": cents(Decimal(str(action)) + Decimal(str(pen)))}

        floor = max(eta, SIM + timedelta(days=3))
        expected = [option("expedite", sku["supplier_id"],
                           cents(qty * price * Decimal(str(pct)) / 100),
                           min(new_eta, max(new_eta - timedelta(days=saved), floor)))]
        for supplier in sorted(links):
            if supplier == sku["supplier_id"] or supplier in hit or status[supplier] != "active":
                continue
            alt_price, lead = Decimal(str(links[supplier][0])), links[supplier][1]
            action = (250 + cents(qty * alt_price * 2 / 100)
                      + cents(qty * max(Decimal(0), alt_price - price))
                      + cents(qty * price * 25 / 100 * (qty / demand) / 365))
            expected.append(option("alternate_supplier", supplier, cents(Decimal(str(action))),
                                   SIM + timedelta(days=lead)))
        expected.append(option("wait", sku["supplier_id"], 0.0, new_eta))
        assert sku["options"] == expected, sku["po_id"]
        order = ["expedite", "alternate_supplier", "wait"]
        best = min(expected, key=lambda o: (o["total_cost"], o["arrival_date"],
                                            order.index(o["option"]), o["supplier_id"]))
        assert sku["best_option"] == best
        assert expected[0]["arrival_date"] >= sku["current_eta"]
        if not sku["at_risk"]:
            assert best["option"] == "wait" and best["total_cost"] == 0


def test_no_option_dominates_and_criticality_does_not_decide(ds: Dataset) -> None:
    winners: dict[str, set[str]] = {}
    counts: dict[str, int] = {}
    for _, sku in assessed(ds):
        if sku["at_risk"]:
            option = sku["best_option"]["option"]
            counts[option] = counts.get(option, 0) + 1
            winners.setdefault(sku["criticality"], set()).add(option)
    assert all(counts.get(o, 0) >= cfg.MIN_OPTION_WINS
               for o in ("expedite", "alternate_supplier", "wait")), counts
    assert max(counts.values()) <= 0.6 * sum(counts.values())
    assert all(len(options) >= 2 for options in winners.values()), winners


def pick_best(options: list[dict], key) -> dict:
    return min(options, key=key)


def test_every_documented_rule_decides_some_answer(ds: Dataset) -> None:
    tagged: dict[str, list[tuple[dict, dict]]] = {t: [] for t in cfg.REQUIRED_RULE_TAGS}
    for sc, sku in assessed(ds):
        for tag in sku["tests_rule"]:
            tagged[tag].append((sc, sku))
        assert set(sku["tests_rule"]) <= set(sc["tests_rule"])
    assert all(tagged.values()), {t: len(v) for t, v in tagged.items()}

    for _, sku in tagged["arrival_on_stockout_date"]:
        assert sku["new_eta"] == sku["stockout_date"] and not sku["at_risk"]
    assert any(sc["expected_outcome"] == "monitor" for sc, _ in tagged["arrival_on_stockout_date"])
    for _, sku in tagged["exact_stock_division"]:
        assert int(sku["on_hand"] / sku["daily_demand_mean"]) == sku["cover_days"] - 1
        assert sku["new_eta"] == sku["stockout_date"] and not sku["at_risk"]
    for _, sku in tagged["cost_tie_break"]:
        totals = sorted(o["total_cost"] for o in sku["options"])
        assert sku["at_risk"] and totals[0] == totals[1] == sku["best_option"]["total_cost"]
    for tag, reason in (("alternate_hit_by_event", "hit_by_same_event"),
                        ("alternate_on_hold", "on_hold")):
        for sc, sku in tagged[tag]:
            assert sku["at_risk"]
            assert reason in {e["reason"] for e in sku["excluded_alternates"]}
    assert all(sc["scope"]["entity_type"] != "supplier"
               for sc, _ in tagged["alternate_hit_by_event"])
    for _, sku in tagged["expedite_min_days_clamp"]:
        expedite = sku["options"][0]
        assert expedite["arrival_date"] == (SIM + timedelta(days=3)).isoformat()
        assert expedite["residual_shortage_days"] > 0
        assert sku["best_option"]["option"] != "expedite"


def test_each_tie_break_is_decisive_by_counterfactual(ds: Dataset) -> None:
    """Re-pick every best option with one tie-break removed or reversed: the
    tagged SKUs, and only they, must get a different answer."""
    def order(o: dict) -> int:
        return OPTION_ORDER.index(o["option"])

    flipped = {"tie_break_earliest_arrival": [], "tie_break_lowest_supplier_id": []}
    for _, sku in assessed(ds):
        options, best = sku["options"], sku["best_option"]
        # 1. Skip "earliest arrival": cost, then option order, then supplier id.
        if pick_best(options, lambda o: (o["total_cost"], order(o), o["supplier_id"])) != best:
            flipped["tie_break_earliest_arrival"].append(sku)
            fixed_order = pick_best(options, lambda o: (o["total_cost"], order(o)))
            assert best["arrival_date"] < fixed_order["arrival_date"]
            assert order(best) > order(fixed_order)     # the fixed order alone picks the other
        # 2. Reverse "lowest supplier id" among options equal on all earlier keys.
        level = [o for o in options if (o["total_cost"], o["arrival_date"], o["option"])
                 == (best["total_cost"], best["arrival_date"], best["option"])]
        if max(level, key=lambda o: o["supplier_id"]) != best:
            flipped["tie_break_lowest_supplier_id"].append(sku)
            assert best["supplier_id"] == min(o["supplier_id"] for o in level)
    for tag, skus in flipped.items():
        assert len(skus) >= 1, tag
        assert all(sku["at_risk"] for sku in skus)
        tagged = [sku["po_id"] for _, sku in assessed(ds) if tag in sku["tests_rule"]]
        assert tagged == [sku["po_id"] for sku in skus]
    report = ds.key["meta"]["report"]["options"]["wrong_tie_break_flips"]
    assert report == {"earliest_arrival_dropped": len(flipped["tie_break_earliest_arrival"]),
                      "supplier_id_reversed": len(flipped["tie_break_lowest_supplier_id"])}


def test_best_option_never_hinges_on_rounding_and_wait_is_for_short_gaps(ds: Dataset) -> None:
    ties = 0
    for _, sku in assessed(ds):
        if not sku["at_risk"]:
            continue
        best = sku["best_option"]
        others = list(sku["options"])
        others.remove(best)
        runner_up = min(o["total_cost"] for o in others)
        if runner_up == best["total_cost"]:
            ties += 1
            assert "cost_tie_break" in sku["tests_rule"]
        else:
            gap = runner_up - best["total_cost"]
            assert gap >= cfg.MIN_BEST_GAP_ABS - 1e-9, sku["po_id"]
            assert gap >= cfg.MIN_BEST_GAP_SHARE * runner_up - 1e-9, sku["po_id"]
        if best["option"] == "wait":
            assert sku["days_short"] <= cfg.WAIT_TARGET_MAX_DAYS_SHORT, sku["po_id"]
    assert ties == 2      # exactly the two engineered ties


def test_single_sourcing_is_not_engineered_by_label(ds: Dataset, conn) -> None:
    """No alternate link is deleted for at-risk SKUs: the generator reports the
    share of single-sourced SKUs per label, and it matches the database."""
    alternates = dict(conn.execute(
        "SELECT sku_id, SUM(1 - is_primary) FROM sku_suppliers GROUP BY sku_id"))
    counts = {"at_risk": [0, 0], "safe": [0, 0]}
    for _, sku in assessed(ds):
        group = counts["at_risk" if sku["at_risk"] else "safe"]
        group[0] += alternates[sku["sku_id"]] == 0
        group[1] += 1
    reported = ds.key["meta"]["report"]["options"]["skus_without_an_alternate_link"]
    for label, (without, n) in counts.items():
        assert (reported[label]["without"], reported[label]["n"]) == (without, n)
    assert counts["at_risk"][0] >= cfg.MIN_AT_RISK_WITHOUT_ALTERNATE


def test_longer_delay_does_not_mark_the_harmful_scenario(ds: Dataset) -> None:
    """Recompute the twin shortcut: within (scope, event type), call the
    scenarios with an above-median delay 'mitigate'."""
    needs = [sc for sc in ds.scenarios if sc["skus"]]
    groups: dict[tuple[str, str], list[dict]] = {}
    for sc in needs:
        groups.setdefault((sc["scope"]["entity_type"], sc["event_type"]), []).append(sc)
    hits = 0
    for members in groups.values():
        delays = sorted(sc["scope"]["delay_days"] for sc in members)
        middle = (delays[(len(delays) - 1) // 2] + delays[len(delays) // 2]) / 2
        hits += sum((sc["scope"]["delay_days"] > middle) == (sc["expected_outcome"] == "mitigate")
                    for sc in members)
    reported = ds.key["meta"]["report"]["shortcuts"]["outcome"]["needing_arithmetic"]
    assert reported["group_median_delay_rule"] == round(hits / len(needs), 4)
    assert hits / len(needs) - 0.5 <= cfg.MAX_TWIN_RULE_EDGE
    # Monitor scenarios are not simply the shorter ones: among single-supplier
    # scenarios the typical monitor delay exceeds the shortest mitigate delay.
    by_outcome = {o: sorted(sc["scope"]["delay_days"] for sc in needs
                            if sc["scope"]["entity_type"] == "supplier"
                            and sc["expected_outcome"] == o) for o in ("mitigate", "monitor")}
    assert by_outcome["monitor"][-1] > by_outcome["mitigate"][0]
    assert by_outcome["monitor"][len(by_outcome["monitor"]) // 2] > by_outcome["mitigate"][0]


# ---------------------------------------------------------------- notices


def test_event_types_respect_the_scope_table(ds: Dataset) -> None:
    for sc in ds.scenarios:
        assert sc["event_type"] in cfg.EVENT_TYPES_BY_SCOPE[sc["scope"]["entity_type"]]


def test_every_event_type_occurs_in_every_dataset(ds: Dataset) -> None:
    """So no event type (or scope / type pair) can be in heldout but not dev."""
    pairs = {(sc["scope"]["entity_type"], sc["event_type"]) for sc in ds.scenarios}
    assert pairs == {(scope, kind) for scope, kinds in cfg.EVENT_TYPES_BY_SCOPE.items()
                     for kind in kinds}
    reasons = {sc["escalation_reason"] for sc in ds.scenarios if sc["escalation_reason"]}
    assert reasons == {"unknown_supplier", "ambiguous_supplier", "missing_delay",
                       "contradictory_delay"}
    kinds = {sc["scope"]["reference"]["kind"] for sc in ds.scenarios if sc["scope"]["reference"]}
    assert kinds == set(REFERENCE_SQL)


def test_notices_carry_the_scope_and_resolve_as_labelled(ds: Dataset, conn) -> None:
    notices = dict(conn.execute("SELECT event_id, notice_text FROM disruption_events"))
    with SupplyChainTools(conn) as tools:
        for sc in ds.scenarios:
            text, scope, reason = notices[sc["event_id"]], sc["scope"], sc["escalation_reason"]
            assert scope["name_as_written"] in text
            if scope["reference"]:
                continue        # see test_indirect_references_need_and_survive_a_lookup
            found = tools.resolve_entity(scope["name_as_written"])
            if reason == "unknown_supplier":
                assert found["status"] == "unknown" and scope["entity_id"] is None
            elif reason == "ambiguous_supplier":
                assert found["status"] == "ambiguous" and len(found["candidates"]) == 2
            else:
                assert (found["status"], found["entity_id"]) == ("matched", scope["entity_id"])
            if reason == "missing_delay":
                assert scope["delay_days"] is None and scope["stated_delays"] == []
                assert not re.search(r"\b[\w-]+[ -](?:day|week|hour)s?\b", text)
            elif reason == "contradictory_delay":
                assert scope["delay_days"] is None and len(set(scope["stated_delays"])) == 2
                assert all(f"{d} days" in text for d in scope["stated_delays"])
                # (pattern kept short on purpose: the held-out guard in
                # test_skills_hooks_memory.py flags longer runs of notice wording)
                assert re.search(r"neither|verify either", text, re.I)
            else:
                assert scope["delay_days"] >= 2
                for part in re.split(r" -> | \+ ", scope["delay_as_written"]):
                    assert part in text
            other = sc["notice"]["unaffected_entity"]
            if other:
                assert other["name_as_written"] in text
                assert other["entity_id"] != scope["entity_id"]


def test_indirect_references_need_and_survive_a_lookup(ds: Dataset, conn) -> None:
    """Some usable notices name the entity only by a reference. The entity's
    own name is absent from the text, and exactly one table lookup leads from
    the reference to the labelled entity."""
    notices = dict(conn.execute("SELECT event_id, notice_text FROM disruption_events"))
    names = dict(conn.execute("SELECT supplier_id, name FROM suppliers"))
    indirect = [sc for sc in ds.scenarios if sc["scope"]["reference"]]
    assert len(indirect) == sum(cfg.N_INDIRECT_REFERENCES.values())
    for sc in indirect:
        text, scope, ref = notices[sc["event_id"]], sc["scope"], sc["scope"]["reference"]
        assert sc["category"] != "data_fault" and "indirect_reference" in sc["notice"]["features"]
        assert ref["value"] == scope["name_as_written"] and ref["value"] in text
        rows = conn.execute(REFERENCE_SQL[ref["kind"]], (ref["value"],)).fetchall()
        assert rows == [(scope["entity_id"],)]
        if scope["entity_type"] == "supplier":
            assert " ".join(names[scope["entity_id"]].split()[:2]) not in text
        else:
            assert scope["entity_type"] == "port" and scope["entity_id"] not in text
        assert sc["scope"]["delay_days"] is not None


def family_only_strings(table, family: str) -> set[str]:
    found: set[str] = set()

    def walk(node) -> None:
        if isinstance(node, str):
            found.add(node)
        elif isinstance(node, dict):
            for child in node.values():
                walk(child)
        else:
            for child in node:
                walk(child)

    walk(table.get(family, []))
    return found


def test_each_split_has_wording_the_other_never_shows(ds: Dataset, conn) -> None:
    tables = [notice_tables.INCIDENT, notice_tables.AFFECTED, notice_tables.IMPACT,
              notice_tables.DATE_SHIFT, notice_tables.CORRECTED, notice_tables.MISSING,
              notice_tables.CONTRADICTION, notice_tables.UNAFFECTED, notice_tables.HOURS,
              notice_tables.SUM_OF_PARTS, notice_tables.DURATION_DISTRACTOR]
    other = next(f for f in cfg.NOTICE_FAMILIES if f != ds.family)
    wordings = [sc["notice"]["wording"] for sc in ds.scenarios]
    assert set(wordings) == {"shared", ds.family}
    assert wordings.count(ds.family) >= cfg.FAMILY_ONLY_SHARE * len(wordings) - 1
    texts = [r[0] for r in conn.execute("SELECT notice_text FROM disruption_events")]

    def fixed_parts(template: str) -> list[str]:
        # Literal stretches of a template between its {placeholders}.
        return [part for part in re.split(r"\{\w+\}", template) if len(part.split()) >= 3]

    seen = 0
    for table in tables:
        mine, theirs = family_only_strings(table, ds.family), family_only_strings(table, other)
        shared = family_only_strings(table, "shared")
        assert not (mine & theirs) and not (theirs & shared)
        for template in theirs:
            for part in fixed_parts(template):
                assert not any(part in text for text in texts), (other, part)
        seen += sum(any(part in text for text in texts)
                    for template in mine for part in fixed_parts(template)[:1])
    assert seen >= 10
    layouts = {sc["notice"]["style"] for sc in ds.scenarios}
    assert layouts & set(notice_tables.FAMILY_LAYOUTS[ds.family])
    assert not layouts & set(notice_tables.FAMILY_LAYOUTS[other])
    # Notations are shared capabilities, not family material: every split has
    # hours, sums and both date forms (so tools for them are developed on dev).
    formats = {sc["notice"]["delay_format"] for sc in ds.scenarios}
    assert {"hours", "sum", "weeks", "date_shift", "corrected", "digits", "words"} <= formats
    shifts = [sc for sc in ds.scenarios if sc["notice"]["delay_format"] == "date_shift"]
    iso = [sc for sc in shifts if "iso_dates" in sc["notice"]["features"]]
    assert iso and len(iso) < len(shifts)
    for table in (notice_tables.HOURS, notice_tables.SUM_OF_PARTS):
        assert set(table) == {"shared", *cfg.NOTICE_FAMILIES}
    mentions = notice_tables.REFERENCE_MENTION
    for kind in mentions:
        lead = mentions[kind][other].split("{")[0]
        assert not any(lead in text for text in texts)


def test_near_miss_supplier_is_unknown_but_looks_like_a_real_one(ds: Dataset, conn) -> None:
    near = [sc for sc in ds.scenarios if sc["notice"]["near_miss_of"]]
    assert len(near) == 1 and near[0]["expected_outcome"] == "escalate"
    with SupplyChainTools(conn) as tools:
        found = tools.resolve_entity(near[0]["scope"]["name_as_written"])
    assert found["status"] == "unknown"
    assert near[0]["notice"]["near_miss_of"] in [s["entity_id"] for s in found["similar_names"]]


def test_stated_delays_add_up_in_every_notation(ds: Dataset) -> None:
    """Date shifts (two date forms), hours and sums all equal the labelled delay."""
    months = {"December": 12, "January": 1}

    def parse(text: str) -> date:
        if re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
            return date.fromisoformat(text)
        bits = text.split()
        return date(int(bits[2]) if len(bits) == 3 else 2026, months[bits[1]], int(bits[0]))

    seen = set()
    for sc in ds.scenarios:
        fmt, written, delay = (sc["notice"]["delay_format"], sc["scope"]["delay_as_written"],
                               sc["scope"]["delay_days"])
        seen.add(fmt)
        if fmt == "date_shift":
            old, new = (parse(part) for part in written.split(" -> "))
            assert (new - old).days == delay
        elif fmt == "hours":
            assert int(written.split()[0]) == 24 * delay
        elif fmt == "sum":
            assert sum(int(part.split()[0]) for part in written.split(" + ")) == delay
        elif fmt in ("digits", "corrected"):
            assert written == f"{delay} days"
    assert {"date_shift", "digits", "corrected", "words", "weeks", "hours", "sum"} <= seen


def test_every_other_duration_in_a_notice_is_listed_with_its_role(ds: Dataset, conn) -> None:
    """The key lists each duration that is not the delay (a withdrawn figure,
    an unrelated one) so that a reader's account of the notice can be checked."""
    notices = dict(conn.execute("SELECT event_id, notice_text FROM disruption_events"))
    roles = set()
    for sc in ds.scenarios:
        others = sc["scope"]["other_durations"]
        assert all(o["text"] in notices[sc["event_id"]] for o in others)
        roles |= {o["role"] for o in others}
        features = sc["notice"]["features"]
        assert ("corrected_figure" in features) == any(o["role"] == "superseded" for o in others)
        assert ("distractor_duration" in features) == any(o["role"] == "unrelated" for o in others)
    assert roles == {"superseded", "unrelated"}


def test_notice_difficulty_mix_and_template_parser_baseline(ds: Dataset) -> None:
    kinds = [sc["notice"]["difficulty"] for sc in ds.scenarios]
    assert kinds.count("plain") >= cfg.MIN_PLAIN_NOTICES
    assert kinds.count("hard") >= cfg.MIN_PLAIN_NOTICES
    # The report is measured, never written into the scenarios.
    assert all("naive_regex" not in sc["notice"] for sc in ds.scenarios)
    parser = ds.key["meta"]["report"]["notices"]["template_parser"]
    assert parser["all"]["n"] == len(ds.scenarios)
    assert len(parser["not_read"]) == parser["all"]["n"] - parser["all"]["both"]
    assert sum(v["n"] for v in parser["by_wording"].values()) == len(ds.scenarios)
    in_sample = ds.seed == cfg.SPLIT_SEEDS["dev"]
    assert ("in-sample" in parser["fitted_on"]) == in_sample
    shared, own = parser["by_wording"]["shared"], parser["by_wording"][ds.family]
    if ds.family == "dev":
        # The baseline is not a strawman: it reads dev wording in a fresh world.
        assert parser["all"]["both"] >= cfg.MIN_DEV_PARSER_SHARE_SAME_FAMILY * parser["all"]["n"]
    else:
        # ... and heldout-only wording defeats it.
        assert own["both"] <= cfg.MAX_DEV_PARSER_SHARE_OTHER_FAMILY * own["n"]
        assert shared["both"] > own["both"]
        assert parser["all"]["both"] <= cfg.MAX_DEV_PARSER_SHARE_HELDOUT * parser["all"]["n"]
