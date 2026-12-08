"""Unit tests for every rule in ``scm.logic`` and ``scm.tools``.

Everything here runs on hand-written fixtures; nothing is imported from the
data generator, so these tests pin the rules independently of the dataset.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import timedelta
from decimal import Decimal

import pytest

from scm import errors, logic
from scm.logic import SIM_DATE
from scm.tools import SupplyChainTools


def day(n: int):
    return SIM_DATE + timedelta(days=n)


# ---------------------------------------------------------------- stock-out and risk


def test_cover_days_is_exact_where_binary_floats_lose_a_day() -> None:
    assert 33 / 2.2 < 15                      # the float trap this rule avoids
    assert logic.cover_days(33, 2.2) == 15
    assert logic.stockout_date(33, 2.2) == day(15)
    assert logic.cover_days(32, 2.2) == 14
    assert logic.cover_days(95, 10) == 9


def test_cover_days_on_every_exact_multiple() -> None:
    checked = 0
    for tenths in range(20, 3000, 7):
        for cover in range(1, 61):
            if (cover * tenths) % 10 == 0:
                stock = cover * tenths // 10
                assert logic.cover_days(stock, tenths / 10) == cover
                assert logic.cover_days(stock - 1, tenths / 10) == cover - 1
                checked += 1
    assert checked > 1000


@pytest.mark.parametrize("stock, demand", [(10, 0), (10, -1), (-1, 5), (None, 5), (True, 5),
                                           ("x", 5), (float("nan"), 5)])
def test_cover_days_rejects_bad_values(stock, demand) -> None:
    with pytest.raises(errors.InvalidQuantityError):
        logic.cover_days(stock, demand)


def test_delivery_on_the_stockout_date_is_in_time() -> None:
    stockout = day(9)
    assert not logic.is_at_risk(stockout, stockout)
    assert logic.days_short(stockout, stockout) == 0
    assert logic.is_at_risk(stockout, day(10))
    assert logic.days_short(stockout, day(13)) == 4
    assert logic.spare_days(stockout, day(13)) == 0
    assert logic.days_short(stockout, day(5)) == 0
    assert logic.spare_days(stockout, day(5)) == 4


@pytest.mark.parametrize("value", [7, 7.0, "7", " 7 ", "7.0", Decimal("7")])
def test_whole_day_delays_are_coerced(value) -> None:
    assert logic.to_whole_days(value) == 7
    assert logic.delayed_eta(SIM_DATE, value) == day(7)


@pytest.mark.parametrize("value", [-1, 2.5, "2.5", None, True, False, "seven", "",
                                   float("nan"), float("inf")])
def test_invalid_delays_raise_a_typed_error(value) -> None:
    with pytest.raises(errors.InvalidDelayError):
        logic.to_whole_days(value)
    with pytest.raises(ValueError):          # still catchable the conventional way
        logic.delayed_eta(SIM_DATE, value)


def test_event_outcome_mapping() -> None:
    assert logic.event_outcome(0, 0) == "no_exposure"
    assert logic.event_outcome(3, 0) == "monitor"
    assert logic.event_outcome(3, 1) == "mitigate"


# ---------------------------------------------------------------- costing


def test_expedite_arrival_clamps() -> None:
    # Plain case: new ETA minus the days saved.
    assert logic.expedite_arrival(day(30), day(20), 4) == day(26)
    # Never earlier than the pre-disruption ETA.
    assert logic.expedite_arrival(day(30), day(20), 15) == day(20)
    # Never sooner than EXPEDITE_MIN_DAYS from today ...
    assert logic.EXPEDITE_MIN_DAYS == 3
    assert logic.expedite_arrival(day(7), day(1), 6) == day(3)
    # ... and never later than simply waiting.
    assert logic.expedite_arrival(day(2), day(1), 1) == day(2)


def test_expedite_cost_and_penalty_round_half_up_to_cents() -> None:
    assert logic.expedite_cost(1000, 10.0, 12.5) == 1250.0
    assert logic.expedite_cost(3, 0.35, 15.0) == 0.16          # 0.1575
    assert logic.shortage_penalty(1, 1.5, 0.45) == 0.68        # 0.675
    assert logic.shortage_penalty(4, 50.0, 4.0) == 800.0
    assert logic.shortage_penalty(0, 50.0, 4.0) == 0.0


def test_alternate_cost_components() -> None:
    # 250 admin + 2 % of 1000 x 10.50 + 1000 x 0.50 premium
    # + carrying 1000 x 10 x 25 % x (1000 / 50 days) / 365 = 136.99
    assert logic.alternate_cost(1000, 10.0, 10.5, 50.0) == pytest.approx(1096.99, abs=1e-9)
    # A cheaper alternate earns no credit: only admin + inspection + carrying.
    assert logic.alternate_cost(1000, 10.0, 9.0, 50.0) == pytest.approx(
        250 + 180 + 136.99, abs=1e-9)


def _options(penalty: float, alternates=(), current=None, eta=20, delay=10, cover=24):
    current = current or logic.SupplyTerms("SUP-A", 10.0, 30, 6, 10.0)
    return logic.mitigation_options(
        quantity=1000, current=current, alternates=list(alternates), current_eta=day(eta),
        new_eta=day(eta + delay), stockout=day(cover), daily_demand=50.0,
        stockout_penalty=penalty)


def test_option_totals_are_action_cost_plus_residual_penalty() -> None:
    alt = logic.SupplyTerms("SUP-B", 10.5, 26, 5, 10.0)
    expedite, alternate, wait = _options(4.0, [alt])
    # Expedite arrives day 24 == stock-out day: no residual shortage.
    assert (expedite.arrival_date, expedite.residual_shortage_days) == (day(24), 0)
    assert (expedite.action_cost, expedite.total_cost) == (1000.0, 1000.0)
    # Alternate lands day 26: two days short at 50 x 4 per day.
    assert (alternate.arrival_date, alternate.residual_shortage_days) == (day(26), 2)
    assert alternate.shortage_penalty == 400.0
    assert alternate.total_cost == pytest.approx(1096.99 + 400.0, abs=1e-9)
    # Wait: six days short.
    assert (wait.action_cost, wait.residual_shortage_days, wait.total_cost) == (0.0, 6, 1200.0)
    assert logic.best_option([expedite, alternate, wait]) is expedite
    assert logic.best_option(_options(0.1, [alt])).option == "wait"


def test_no_single_option_dominates() -> None:
    fast_alt = logic.SupplyTerms("SUP-B", 10.2, 22, 5, 10.0)
    weak_expedite = logic.SupplyTerms("SUP-A", 10.0, 30, 1, 25.0)
    assert logic.best_option(_options(8.0, [fast_alt], weak_expedite)).option == (
        "alternate_supplier")
    dear_alt = logic.SupplyTerms("SUP-B", 11.5, 22, 5, 10.0)
    assert logic.best_option(_options(8.0, [dear_alt])).option == "expedite"
    assert logic.best_option(_options(0.2, [fast_alt])).option == "wait"


def test_exact_cost_tie_goes_to_the_earlier_arrival() -> None:
    # Expedite costs 1000 and removes the shortage; waiting costs 5 x 50 x 4 = 1000.
    expedite, wait = _options(4.0, cover=25)
    assert expedite.total_cost == wait.total_cost == 1000.0
    assert expedite.arrival_date < wait.arrival_date
    assert logic.best_option([wait, expedite]) is expedite


def test_remaining_tie_breaks_use_option_order_then_supplier_id() -> None:
    def make(option, supplier):
        return logic.MitigationOption(option, supplier, 5.0, day(3), 0, 0.0, 5.0)

    tied = [make("wait", "S1"), make("alternate_supplier", "S3"),
            make("alternate_supplier", "S2"), make("expedite", "S1")]
    assert logic.best_option(tied).option == "expedite"
    assert logic.best_option(tied[:3]).supplier_id == "S2"
    assert logic.best_option(tied[:2]).option == "alternate_supplier"


def test_safe_sku_keeps_all_options_and_wait_wins_at_zero() -> None:
    result = logic.assess(
        on_hand=2000, daily_demand=50.0, stockout_penalty=4.0, quantity=1000,
        current_eta=day(20), delay_days=10, alternates=[],
        current=logic.SupplyTerms("SUP-A", 10.0, 30, 6, 10.0))
    assert (result.cover_days, result.at_risk, result.days_short, result.spare_days) == (
        40, False, 0, 10)
    assert [o.option for o in result.options] == ["expedite", "wait"]
    assert (result.best_option.option, result.best_option.total_cost) == ("wait", 0.0)


# ---------------------------------------------------------------- tools on a fixture DB

SCHEMA = """
CREATE TABLE suppliers (supplier_id TEXT, name TEXT, region TEXT, country TEXT,
    primary_port TEXT, lead_time_mean_days REAL, reliability_score REAL, status TEXT);
CREATE TABLE skus (sku_id TEXT, name TEXT, category TEXT, unit_cost REAL,
    daily_demand_mean REAL, daily_demand_std REAL, criticality TEXT,
    stockout_penalty_per_unit REAL);
CREATE TABLE sku_suppliers (sku_id TEXT, supplier_id TEXT, unit_price REAL,
    standard_lead_time_days INTEGER, expedite_days_saved INTEGER,
    expedite_premium_pct REAL, is_primary INTEGER);
CREATE TABLE inventory (sku_id TEXT, on_hand INTEGER, safety_stock INTEGER);
CREATE TABLE purchase_orders (po_id TEXT, sku_id TEXT, supplier_id TEXT, quantity INTEGER,
    order_date TEXT, promised_date TEXT, status TEXT);
CREATE TABLE shipments (shipment_id TEXT, po_id TEXT, status TEXT, origin_port TEXT,
    original_eta TEXT, current_eta TEXT);
"""
SUPPLIERS = [
    ("SUP-001", "Kestrel Bearings GmbH", "Western Europe", "Germany", "Hamburg", "active"),
    ("SUP-002", "Kestrel Polymers Inc.", "Western Europe", "Germany", "Hamburg", "active"),
    ("SUP-003", "Norvik Tooling B.V.", "Western Europe", "Netherlands", "Rotterdam", "active"),
    ("SUP-004", "Wexford Wire & Cable Co., Ltd.", "South Asia", "India", "Chennai", "on_hold"),
    ("SUP-005", "Marlowe Castings Sdn. Bhd.", "Southeast Asia", "Malaysia", "Port Klang",
     "active"),
]
#: sku, demand, penalty, on_hand
SKUS = [("SKU-1", 50.0, 4.0, 1200), ("SKU-2", 2.2, 9.0, 33), ("SKU-3", 50.0, 4.0, 100),
        ("SKU-4", 50.0, 4.0, 5000), ("SKU-5", 50.0, 4.0, 5000), ("SKU-6", 50.0, 4.0, 5000)]
#: sku, supplier, price, lead, days saved, premium %, primary
LINKS = [
    ("SKU-1", "SUP-001", 10.0, 30, 1, 25.0, 1),
    ("SKU-1", "SUP-002", 10.1, 20, 3, 10.0, 0),     # cheap and fast, same port as SUP-001
    ("SKU-1", "SUP-004", 10.1, 18, 3, 10.0, 0),     # cheap and fast, but on hold
    ("SKU-1", "SUP-003", 13.0, 22, 3, 10.0, 0),     # eligible, dearer
    ("SKU-2", "SUP-003", 5.0, 20, 4, 10.0, 1),
    ("SKU-3", "SUP-005", 10.0, 30, 9, 5.0, 1),
    ("SKU-4", "SUP-001", 10.0, 30, 6, 10.0, 1),
    ("SKU-5", "SUP-002", 10.0, 30, 6, 10.0, 1),
]
#: po, sku, supplier, qty, status, current ETA offset (None = no shipment row)
ORDERS = [
    ("PO-1", "SKU-1", "SUP-001", 1000, "open", 20),
    ("PO-2", "SKU-2", "SUP-003", 60, "open", 9),
    ("PO-3", "SKU-3", "SUP-005", 1000, "open", 1),
    ("PO-4", "SKU-4", "SUP-001", 1000, "delivered", -30),
    ("PO-5", "SKU-5", "SUP-002", 1000, "open", None),
    ("PO-6", "SKU-6", "SUP-002", 1000, "open", 15),      # no sku_suppliers link
]


@pytest.fixture()
def tools():
    conn = sqlite3.connect(":memory:")
    conn.executescript(SCHEMA)
    conn.executemany("INSERT INTO suppliers VALUES (?, ?, ?, ?, ?, 20.0, 0.9, ?)", SUPPLIERS)
    for sku, demand, penalty, on_hand in SKUS:
        conn.execute("INSERT INTO skus VALUES (?, 'part', 'cat', 10.0, ?, 5.0, 'high', ?)",
                     (sku, demand, penalty))
        conn.execute("INSERT INTO inventory VALUES (?, ?, 10)", (sku, on_hand))
    conn.executemany("INSERT INTO sku_suppliers VALUES (?, ?, ?, ?, ?, ?, ?)", LINKS)
    ports = {s[0]: s[4] for s in SUPPLIERS}
    for po, sku, supplier, qty, status, eta in ORDERS:
        conn.execute("INSERT INTO purchase_orders VALUES (?, ?, ?, ?, '2026-11-01', "
                     "'2026-12-10', ?)", (po, sku, supplier, qty, status))
        if eta is not None:
            conn.execute(
                "INSERT INTO shipments VALUES (?, ?, 'in_transit', ?, ?, ?)",
                ("SH" + po[2:], po, ports[supplier], day(eta - 2).isoformat(),
                 day(eta).isoformat()))
    yield SupplyChainTools(conn)
    conn.close()


@pytest.mark.parametrize("text, expected", [
    ("Kestrel Bearings GmbH", "SUP-001"),
    ("kestrel bearings gmbh", "SUP-001"),
    ("KESTREL Bearings", "SUP-001"),
    ("Kestrel Polymers", "SUP-002"),
    ("Norvik Tooling", "SUP-003"),
    ("Norvik", "SUP-003"),
    ("the Norvik Tooling BV", "SUP-003"),
    ("Wexford Wire and Cable", "SUP-004"),
    ("Wexford Wire & Cable Co., Ltd.", "SUP-004"),
    ("Wexford Wire", "SUP-004"),
    ("sup-005", "SUP-005"),
    ("the Port of Hamburg", "Hamburg"),
    ("hamburg port", "Hamburg"),
    ("Port Klang", "Port Klang"),
    ("the Port of Port Klang", "Port Klang"),
    ("the South Asia region", "South Asia"),
    ("western europe", "Western Europe"),
])
def test_resolve_entity_matches_name_variants(tools, text, expected) -> None:
    found = tools.resolve_entity(text)
    assert (found["status"], found["entity_id"]) == ("matched", expected)
    assert found["candidates"] == [] and found["similar_names"] == []


def test_resolve_entity_reports_ambiguity_with_candidates(tools) -> None:
    found = tools.resolve_entity("Kestrel")
    assert found["status"] == "ambiguous" and found["entity_id"] is None
    assert [c["entity_id"] for c in found["candidates"]] == ["SUP-001", "SUP-002"]


def test_resolve_entity_never_fuzzy_matches_a_near_miss(tools) -> None:
    found = tools.resolve_entity("Norvig Plastics AS")
    assert found["status"] == "unknown" and found["entity_id"] is None
    assert [s["entity_id"] for s in found["similar_names"]] == ["SUP-003"]
    nothing = tools.resolve_entity("Zzyzx Holdings")
    assert nothing["status"] == "unknown" and nothing["similar_names"] == []
    assert tools.resolve_entity("Kestrel Marine")["status"] == "unknown"
    assert tools.resolve_entity("")["status"] == "unknown"


def test_resolve_entity_can_be_restricted_by_type(tools) -> None:
    assert tools.resolve_entity("Hamburg", "port")["status"] == "matched"
    assert tools.resolve_entity("Hamburg", "supplier")["status"] == "unknown"
    with pytest.raises(errors.InvalidEntityTypeError):
        tools.resolve_entity("Hamburg", "country")


def test_unknown_entity_differs_from_entity_without_open_orders(tools) -> None:
    quiet = tools.find_affected_orders("supplier", "SUP-004")
    assert quiet["orders"] == [] and quiet["suppliers_in_scope"] == ["SUP-004"]
    for kind, entity in (("supplier", "SUP-999"), ("port", "Atlantis"), ("region", "Narnia"),
                         ("supplier", "Kestrel Bearings GmbH")):
        with pytest.raises(errors.UnknownEntityError):
            tools.find_affected_orders(kind, entity)
    with pytest.raises(LookupError):
        tools.assess_event("port", "Atlantis", 5)
    with pytest.raises(errors.InvalidEntityTypeError):
        tools.find_affected_orders("country", "Germany")


def test_find_affected_orders_scopes(tools) -> None:
    def ids(kind, entity):
        return [o["po_id"] for o in tools.find_affected_orders(kind, entity)["orders"]]

    assert ids("supplier", "sup-001") == ["PO-1"]          # delivered PO-4 is not exposed
    assert ids("port", "HAMBURG") == ["PO-1", "PO-6"]      # PO-5 has no shipment / port
    assert ids("region", "western europe") == ["PO-1", "PO-2", "PO-5", "PO-6"]
    scope = tools.find_affected_orders("port", "Hamburg")
    assert scope["entity_id"] == "Hamburg"
    assert scope["suppliers_in_scope"] == ["SUP-001", "SUP-002"]


def test_assess_order_typed_errors(tools) -> None:
    with pytest.raises(errors.UnknownOrderError):
        tools.assess_order("PO-404", "supplier", "SUP-001", 5)
    with pytest.raises(errors.OrderNotOpenError):
        tools.assess_order("PO-4", "supplier", "SUP-001", 5)
    with pytest.raises(errors.MissingShipmentError):
        tools.assess_order("PO-5", "supplier", "SUP-002", 5)
    with pytest.raises(errors.MissingSupplyLinkError):
        tools.assess_order("PO-6", "supplier", "SUP-002", 5)
    with pytest.raises(errors.OrderNotInScopeError):
        tools.assess_order("PO-1", "supplier", "SUP-003", 5)
    with pytest.raises(errors.InvalidDelayError):
        tools.assess_order("PO-1", "supplier", "SUP-001", 2.5)
    with pytest.raises(TypeError):                 # the event scope cannot be left out
        tools.assess_order("PO-1", 5)              # type: ignore[call-arg]
    assert all(issubclass(e, errors.ScmError) for e in (
        errors.UnknownOrderError, errors.MissingSupplyLinkError, errors.InvalidDelayError))


def test_assess_order_coerces_integral_delays(tools) -> None:
    base = tools.assess_order("PO-1", "supplier", "SUP-001", 10)
    assert tools.assess_order("PO-1", "supplier", "SUP-001", 10.0) == base
    assert tools.assess_order("PO-1", "supplier", "SUP-001", "10") == base
    assert base["delay_days"] == 10 and base["new_eta"] == day(30).isoformat()


def test_delay_counts_from_current_eta_not_the_original(tools) -> None:
    order = tools.assess_order("PO-1", "supplier", "SUP-001", 4)
    assert order["current_eta"] == day(20).isoformat()      # original_eta is day 18
    assert order["new_eta"] == day(24).isoformat()
    assert order["stockout_date"] == day(24).isoformat() and order["cover_days"] == 24
    assert (order["at_risk"], order["days_short"], order["spare_days"]) == (False, 0, 0)
    late = tools.assess_order("PO-1", "supplier", "SUP-001", 5)
    assert (late["at_risk"], late["days_short"]) == (True, 1)


def _with_blocked(order: dict, supplier_id: str) -> logic.MitigationOption:
    """Best option if the excluded alternate ``supplier_id`` were allowed."""
    from datetime import date
    link = next(l for l in LINKS if l[0] == order["sku_id"] and l[1] == supplier_id)
    current = next(l for l in LINKS if l[0] == order["sku_id"] and l[6] == 1)
    stockout = date.fromisoformat(order["stockout_date"])
    blocked = logic.price_option(
        "alternate_supplier", supplier_id,
        logic.alternate_cost(order["quantity"], current[2], link[2], 50.0), day(link[3]),
        stockout, 50.0, 4.0)
    rest = [logic.MitigationOption(
        o["option"], o["supplier_id"], o["action_cost"], date.fromisoformat(o["arrival_date"]),
        o["residual_shortage_days"], o["shortage_penalty"], o["total_cost"])
        for o in order["options"]]
    return logic.best_option(rest + [blocked])


def test_alternate_at_the_struck_port_is_excluded_although_it_would_win(tools) -> None:
    order = tools.assess_order("PO-1", "port", "Hamburg", 10)
    offered = [o["supplier_id"] for o in order["options"] if o["option"] != "wait"]
    assert offered == ["SUP-001", "SUP-003"]
    assert {"supplier_id": "SUP-002", "reason": "hit_by_same_event"} in (
        order["excluded_alternates"])
    assert _with_blocked(order, "SUP-002").supplier_id == "SUP-002"
    assert order["best_option"]["supplier_id"] != "SUP-002"
    # Region scope excludes it too; a supplier-scoped event does not.
    region = tools.assess_order("PO-1", "region", "Western Europe", 10)
    assert [o["supplier_id"] for o in region["options"]] == ["SUP-001", "SUP-001"]
    single = tools.assess_order("PO-1", "supplier", "SUP-001", 10)
    assert single["best_option"] == next(
        o for o in single["options"] if o["supplier_id"] == "SUP-002")


def test_on_hold_alternate_is_excluded_although_it_would_win(tools) -> None:
    order = tools.assess_order("PO-1", "port", "Hamburg", 10)
    assert {"supplier_id": "SUP-004", "reason": "on_hold"} in order["excluded_alternates"]
    assert all(o["supplier_id"] != "SUP-004" for o in order["options"])
    assert _with_blocked(order, "SUP-004").supplier_id == "SUP-004"


def test_expedite_minimum_days_clamp_decides_the_best_option(tools) -> None:
    # PO-3: due tomorrow, 2 days of stock, delayed 8 days. Nine days saved would
    # put it back on day 1, but premium freight cannot land before day 3.
    order = tools.assess_order("PO-3", "supplier", "SUP-005", 8)
    expedite, wait = order["options"]
    assert order["stockout_date"] == day(2).isoformat() and order["days_short"] == 7
    assert expedite["arrival_date"] == day(3).isoformat()
    assert expedite["residual_shortage_days"] == 1
    assert expedite["total_cost"] == 500.0 + 200.0
    assert wait["total_cost"] == 1400.0 and order["best_option"] == expedite


def test_exact_division_inside_the_tools(tools) -> None:
    # 33 units at 2.2 a day last 15 days; the order lands on day 15: in time.
    stock = tools.get_stock_position("SKU-2")
    assert (stock["cover_days"], stock["stockout_date"]) == (15, day(15).isoformat())
    order = tools.assess_order("PO-2", "supplier", "SUP-003", 6)
    assert (order["new_eta"], order["at_risk"]) == (day(15).isoformat(), False)
    assert order["best_option"]["option"] == "wait"
    with pytest.raises(errors.UnknownSkuError):
        tools.get_stock_position("SKU-404")


def test_assess_event_outcomes_and_json_round_trip(tools) -> None:
    mitigate = tools.assess_event("supplier", "SUP-001", 10)
    assert (mitigate["outcome"], mitigate["n_at_risk"]) == ("mitigate", 1)
    assert mitigate["affected_po_ids"] == ["PO-1"]
    assert tools.assess_event("supplier", "SUP-001", "4")["outcome"] == "monitor"
    idle = tools.assess_event("supplier", "SUP-004", 10)
    assert (idle["outcome"], idle["orders"]) == ("no_exposure", [])
    for payload in (mitigate, idle, tools.resolve_entity("Kestrel"),
                    tools.find_affected_orders("port", "Hamburg"),
                    tools.get_stock_position("SKU-1")):
        assert json.loads(json.dumps(payload)) == payload
