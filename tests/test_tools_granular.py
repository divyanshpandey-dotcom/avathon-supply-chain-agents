"""Granular tools, typed errors and the defects fixed in ``scm.tools``.

No data value is hard-coded: ids are read from the dev database at run time.
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from scm import tools as scm_tools
from scm.errors import (
    InvalidDelayError, InvalidEntityTypeError, InvalidIdError, InvalidNameError, ScmError,
    UnknownEventError, UnknownOrderError, UnknownSkuError, error_payload,
)
from scm.tools import MAX_DELAY_DAYS, SupplyChainTools
from scm_agents.toolbox import (
    ASSESS_ORDER_RISK, GET_MITIGATION_OPTIONS, READ_NOTICE, RESOLVE_ENTITY, ROLE_TOOLS,
    SUBMIT_ACTION, TOOL_SPECS, Toolbox,
)

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "dev" / "supply_chain.db"


@pytest.fixture()
def tools():
    with SupplyChainTools(DB) as t:
        yield t


@pytest.fixture()
def open_order():
    """(po_id, sku_id, supplier_id) of some open order."""
    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    row = conn.execute("SELECT po_id, sku_id, supplier_id FROM purchase_orders "
                       "WHERE status = 'open' ORDER BY po_id LIMIT 1").fetchone()
    conn.close()
    return row


@pytest.fixture()
def event_id():
    return json.loads((ROOT / "data" / "dev" / "scenarios.json").read_text())[0]["event_id"]


# ------------------------------------------------------- fixed defects


@pytest.mark.parametrize("bad", [None, 123, 4.5, ["x"], {"name": "x"}])
def test_resolve_entity_rejects_non_strings_with_a_typed_error(tools, bad):
    with pytest.raises(InvalidNameError) as info:
        tools.resolve_entity(bad)
    assert isinstance(info.value, ScmError)


@pytest.mark.parametrize("huge", [10**12, 10**30, "1e400", MAX_DELAY_DAYS + 1, float(10**20)])
def test_huge_delay_is_a_typed_error_not_an_overflow(tools, open_order, huge):
    po, _, supplier = open_order
    with pytest.raises(InvalidDelayError):
        tools.assess_order(po, "supplier", supplier, huge)
    with pytest.raises(InvalidDelayError):
        tools.assess_event("supplier", supplier, huge)


def test_delay_at_the_bound_is_accepted(tools, open_order):
    po, _, supplier = open_order
    assert tools.assess_order(po, "supplier", supplier, MAX_DELAY_DAYS)["delay_days"] == MAX_DELAY_DAYS


@pytest.mark.parametrize("bad", [-1, 2.5, None, True, "soon"])
def test_invalid_delays_stay_typed(tools, open_order, bad):
    po, _, supplier = open_order
    with pytest.raises(InvalidDelayError):
        tools.assess_order(po, "supplier", supplier, bad)


def _misspell(name: str) -> str:
    """Drop one letter from the middle of the longest word."""
    words = name.split()
    i = max(range(len(words)), key=lambda k: len(words[k]))
    w = words[i]
    words[i] = w[:len(w) // 2] + w[len(w) // 2 + 1:]
    return " ".join(words)


def test_lookalike_suggestions_strip_the_port_of_wrapper(tools):
    ports = [e for e in tools.list_entities() if e["entity_type"] == "port"]
    checked = 0
    for port in ports:
        if len(port["name"]) < 7 or port["name"].casefold().startswith("port"):
            continue
        wrong = _misspell(port["name"])
        found = tools.resolve_entity(f"the port of {wrong}")
        if found["status"] != "unknown":
            continue        # the misspelling happens to be another real name
        assert found["entity_id"] is None
        suggestions = [s["entity_id"] for s in found["similar_names"]]
        assert suggestions and suggestions[0] == port["entity_id"], (wrong, suggestions)
        checked += 1
    assert checked >= 5


def test_ids_and_entity_type_are_case_insensitive(tools, open_order):
    po, sku, supplier = open_order
    exact = tools.assess_order(po, "supplier", supplier, 3)
    assert tools.assess_order(po.lower(), "SUPPLIER", supplier.lower(), 3) == exact
    assert tools.assess_order(f"  {po} ", " Supplier ", supplier, "3") == exact
    assert tools.get_stock_position(sku.lower())["sku_id"] == sku
    assert tools.find_affected_orders("Supplier", supplier.lower())["entity_type"] == "supplier"
    assert tools.resolve_entity(supplier, "SUPPLIER")["status"] == "matched"


def test_unknown_and_malformed_ids_are_typed(tools, open_order):
    po, _, supplier = open_order
    with pytest.raises(UnknownOrderError):
        tools.assess_order("PO-DOES-NOT-EXIST", "supplier", supplier, 1)
    with pytest.raises(UnknownSkuError):
        tools.get_stock_position("SKU-DOES-NOT-EXIST")
    with pytest.raises(InvalidIdError):
        tools.assess_order(None, "supplier", supplier, 1)
    with pytest.raises(InvalidIdError):
        tools.get_stock_position(42)
    with pytest.raises(InvalidEntityTypeError):
        tools.find_affected_orders("warehouse", supplier)
    with pytest.raises(InvalidEntityTypeError):
        tools.find_affected_orders(None, supplier)


# ----------------------------------------------------- added functions


def test_read_notice(tools, event_id):
    notice = tools.read_notice(event_id.lower())
    assert notice["event_id"] == event_id and notice["notice_text"].strip()
    assert set(notice) == {"event_id", "event_date", "source", "notice_text", "as_of"}
    assert event_id in tools.list_event_ids()
    with pytest.raises(UnknownEventError):
        tools.read_notice("EVT-DOES-NOT-EXIST")


def test_risk_and_option_tools_split_assess_order_without_changing_it(tools):
    checked = 0
    for supplier in (e for e in tools.list_entities() if e["entity_type"] == "supplier"):
        for order in tools.find_affected_orders("supplier", supplier["entity_id"])["orders"]:
            args = (order["po_id"], "supplier", supplier["entity_id"], 7)
            full = tools.assess_order(*args)
            risk = tools.assess_order_risk(*args)
            options = tools.get_mitigation_options(*args)
            assert "options" not in risk and "best_option" not in risk
            assert all(risk[k] == full[k] for k in scm_tools.RISK_FIELDS)
            assert risk["severity"] == (full["criticality"] if full["at_risk"] else "none")
            # the tool lists what is offered and does NOT rank it: choosing is the planner's job
            assert options["options"] == full["options"]
            assert not any("rank" in o for o in options["options"])
            assert "best_option" not in options
            assert scm_tools.selection_order(options["options"])[0] == full["best_option"]
            checked += 1
    assert checked > 0


def test_arithmetic_helpers():
    assert scm_tools.duration_to_days(2, 6)["total_days"] == 20
    assert scm_tools.duration_to_days("3", 0)["total_days"] == 21
    assert scm_tools.days_between("2026-12-04", "2026-12-16")["total_days"] == 12
    assert scm_tools.days_between("2026-12-28", "2027-01-03")["total_days"] == 6
    assert scm_tools.days_between("2026-12-16", "2026-12-04")["total_days"] == -12
    for bad in [(-1, 0), (1.5, 0), (10**9, 0), (60, 0)]:
        with pytest.raises(InvalidDelayError):
            scm_tools.duration_to_days(*bad)
    with pytest.raises(InvalidDelayError):
        scm_tools.days_between("4 December", "2026-12-16")


def test_error_payload_categories():
    assert error_payload(UnknownOrderError("x")) == {
        "ok": False, "error_type": "UnknownOrderError", "category": "not_found", "message": "x"}
    assert error_payload(InvalidDelayError("x"))["category"] == "invalid_argument"
    assert error_payload(RuntimeError("boom"))["category"] == "internal_error"


# ------------------------------------------------------------ toolbox


def test_toolbox_returns_structured_errors_and_never_raises(event_id, open_order):
    po, _, supplier = open_order
    box = Toolbox(DB, event_id)
    calls = [
        (RESOLVE_ENTITY, {"name": None}, "InvalidNameError"),
        (ASSESS_ORDER_RISK, {"po_id": po, "entity_type": "supplier", "entity_id": supplier,
                             "delay_days": 10**15}, "InvalidDelayError"),
        (ASSESS_ORDER_RISK, {"po_id": "PO-NOPE", "entity_type": "supplier", "entity_id": supplier,
                             "delay_days": 1}, "UnknownOrderError"),
        (GET_MITIGATION_OPTIONS, {"po_id": po}, "ActionRefused"),            # missing arguments
        (READ_NOTICE, {"event_id": event_id, "extra": 1}, "ActionRefused"),  # unexpected argument
        ("delete_everything", {}, "ActionRefused"),                          # no such tool
        (SUBMIT_ACTION, {"po_id": po, "option": "expedite", "supplier_id": supplier},
         "ActionRefused"),                                                   # nothing validated
    ]
    for i, (tool, args, error_type) in enumerate(calls, start=1):
        out = box.call(tool, args)
        assert out["ok"] is False and out["error_type"] == error_type, out
        assert out["evidence_id"] == f"ev-{i:04d}" and out["message"]
        assert box.evidence(out["evidence_id"]).ok is False      # failures are recorded too
    good = box.call(RESOLVE_ENTITY, {"name": supplier})
    assert good["ok"] and good["result"]["status"] == "matched"
    assert box.evidence(good["evidence_id"]).result == good["result"]
    assert not box.actions
    box.close()


def test_toolbox_refuses_other_events(event_id):
    events = json.loads((ROOT / "data" / "dev" / "scenarios.json").read_text())
    other = next(e["event_id"] for e in events if e["event_id"] != event_id)
    box = Toolbox(DB, event_id)
    assert box.call(READ_NOTICE, {"event_id": event_id})["ok"]
    out = box.call(READ_NOTICE, {"event_id": other})
    assert not out["ok"] and "out of scope" in out["message"]
    box.close()


def test_no_role_gets_a_do_everything_tool():
    every = set(TOOL_SPECS)
    assert "assess_event" not in every and "assess_order" not in every
    for role in ("signal_monitor", "risk_assessor", "mitigation_planner"):
        assert set(ROLE_TOOLS[role]) < every
    # roles do not share tools, and only the commit turn can act
    assert not set(ROLE_TOOLS["signal_monitor"]) & set(ROLE_TOOLS["risk_assessor"])
    assert not set(ROLE_TOOLS["risk_assessor"]) & set(ROLE_TOOLS["mitigation_planner"])
    assert ROLE_TOOLS["mitigation_planner:commit"] == (SUBMIT_ACTION,)
    assert [n for n, s in TOOL_SPECS.items() if not s.read_only] == [SUBMIT_ACTION]
