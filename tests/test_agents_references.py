"""Reference-only notices, the new delay notations and the data-card rules
they depend on. No model, no credentials.

A notice may identify its entity by a table reference instead of a name
(data card section 5): a PO id, a shipment id, a SKU (its primary supplier)
or "the port used by <supplier>". These tests cover the lookup tools, the
hand-off field that records the derivation, the validator's check of that
derivation, the pipeline end to end with a fake SDK, and the scorer's
breakdowns. Notices with wording the dev split does not contain (hours, a
sum of durations, ISO date shifts, a reference that does not exist) are
written into a temporary copy of the dev database.
"""

from __future__ import annotations

import asyncio
import json
import shutil
import sqlite3

import pytest

from _support import events, honest
from eval.oracle import grounded_delay, run_oracle
from eval.scorer import format_summary, load_key, score, score_scenario
from scm import tools as scm_tools
from scm.errors import (
    InvalidDelayError, MissingSupplyLinkError, UnknownEntityError, UnknownOrderError,
    UnknownShipmentError, UnknownSkuError,
)
from scm.tools import SupplyChainTools
from scm_agents import deterministic, validator
from scm_agents.baselines.rule import run_rule_baseline
from scm_agents.config import SIGNAL_MONITOR, SINGLE_LLM, load_config
from scm_agents.orchestrator import load_scenarios, run_multi_agent
from scm_agents import prompts, skills
from scm_agents.schemas import SCHEMA_VERSION, EntityClaim, SignalPayload
from scm_agents.testing import FakeSDK, honest_agents
from scm_agents.trace import read_trace
from scm_agents.toolbox import (
    DAYS_BETWEEN, DURATION_TO_DAYS, LOOKUP_ORDER_SUPPLIER, LOOKUP_SHIPMENT_SUPPLIER,
    LOOKUP_SKU_PRIMARY_SUPPLIER, LOOKUP_SUPPLIER_PORT, REFERENCE_TOOLS, RESOLVE_ENTITY,
    ROLE_TOOLS, SUM_DURATIONS, TOOL_SPECS, Toolbox,
)

DEV_DB = load_config(split="dev").database


def run(coro):
    return asyncio.run(coro)


@pytest.fixture(scope="module")
def key():
    return load_key("dev")


@pytest.fixture()
def cfg(tmp_path):
    return load_config(split="dev", results_dir=tmp_path / "results", approval_threshold=0.0)


@pytest.fixture()
def tools():
    with SupplyChainTools(DEV_DB) as t:
        yield t


@pytest.fixture()
def db():
    conn = sqlite3.connect(f"file:{DEV_DB}?mode=ro", uri=True)
    yield conn
    conn.close()


def reference_scenarios(key):
    return [s for s in key["scenarios"] if s["scope"].get("reference")]


def scenario_for(cfg, scenario_id):
    return next(s for s in load_scenarios(cfg) if s.scenario_id == scenario_id)


def codes(report):
    return {f.code for f in report.errors}


def with_notice(cfg, tmp_path, text):
    """A config whose dev database is a copy in which the first event's
    notice is ``text``. Returns ``(cfg, scenario)`` for that event."""
    data = tmp_path / "data"
    shutil.copytree(cfg.data_dir / "dev", data / "dev")
    custom = load_config(split="dev", data_dir=data, results_dir=cfg.results_dir,
                         approval_threshold=0.0)
    scenario = load_scenarios(custom)[0]
    conn = sqlite3.connect(custom.database)
    conn.execute("UPDATE disruption_events SET notice_text = ? WHERE event_id = ?",
                 (text, scenario.event_id))
    conn.commit()
    conn.close()
    return custom, scenario


def supplier_with_open_orders(tools):
    return next(e for e in tools.list_entities() if e["entity_type"] == "supplier"
                and tools.find_affected_orders("supplier", e["entity_id"])["orders"])


# ------------------------------------------------------------ lookup tools


def test_every_po_shipment_sku_and_supplier_resolves_by_exactly_one_table_hop(tools, db):
    for po, supplier in db.execute("SELECT po_id, supplier_id FROM purchase_orders"):
        out = tools.lookup_order_supplier(po)
        assert (out["entity_type"], out["entity_id"], out["reference_value"]) == ("supplier", supplier, po)
        assert out["reference_kind"] == "po_reference"
    for shipment, po, supplier in db.execute(
            "SELECT sh.shipment_id, sh.po_id, po.supplier_id FROM shipments sh "
            "JOIN purchase_orders po ON po.po_id = sh.po_id"):
        out = tools.lookup_shipment_supplier(shipment)
        assert (out["entity_id"], out["po_id"], out["reference_kind"]) == (
            supplier, po, "shipment_reference")
    for sku, supplier in db.execute(
            "SELECT sku_id, supplier_id FROM sku_suppliers WHERE is_primary = 1"):
        out = tools.lookup_sku_primary_supplier(sku)
        assert (out["entity_type"], out["entity_id"], out["reference_kind"]) == (
            "supplier", supplier, "sku_primary_supplier")
    for supplier, name, port in db.execute("SELECT supplier_id, name, primary_port FROM suppliers"):
        out = tools.lookup_supplier_port(supplier)
        assert (out["entity_type"], out["entity_id"], out["supplier_id"], out["supplier_name"]) == (
            "port", port, supplier, name)
        assert out["reference_kind"] == "port_of_supplier"


def test_a_delivered_order_is_a_valid_reference(tools, db):
    po, supplier = db.execute(
        "SELECT po_id, supplier_id FROM purchase_orders WHERE status != 'open' LIMIT 1").fetchone()
    out = tools.lookup_order_supplier(po.lower())            # ids are case-insensitive
    assert (out["po_id"], out["entity_id"]) == (po, supplier) and out["order_status"] != "open"


def test_a_reference_that_does_not_exist_is_a_typed_not_found_error(tools):
    for call, bad, error in (
            (tools.lookup_order_supplier, "PO-99999", UnknownOrderError),
            (tools.lookup_shipment_supplier, "SHP-99999", UnknownShipmentError),
            (tools.lookup_sku_primary_supplier, "SKU-9999", UnknownSkuError),
            (tools.lookup_supplier_port, "SUP-999", UnknownEntityError)):
        with pytest.raises(error):
            call(bad)
        assert issubclass(error, LookupError)
    box = Toolbox(DEV_DB, tools.list_event_ids()[0])
    for tool, arg in ((LOOKUP_ORDER_SUPPLIER, {"po_id": "PO-99999"}),
                      (LOOKUP_SHIPMENT_SUPPLIER, {"shipment_id": "SHP-99999"}),
                      (LOOKUP_SKU_PRIMARY_SUPPLIER, {"sku_id": "SKU-9999"}),
                      (LOOKUP_SUPPLIER_PORT, {"supplier_id": "SUP-999"})):
        out = box.call(tool, arg)
        assert out["ok"] is False and out["category"] == "not_found" and out["evidence_id"]
    box.close()


def test_sku_without_exactly_one_primary_link_is_refused(tmp_path):
    copy = tmp_path / "copy.db"
    shutil.copy(DEV_DB, copy)
    conn = sqlite3.connect(copy)
    sku = conn.execute("SELECT sku_id FROM skus LIMIT 1").fetchone()[0]
    conn.execute("UPDATE sku_suppliers SET is_primary = 0 WHERE sku_id = ?", (sku,))
    conn.commit()
    conn.close()
    with SupplyChainTools(copy) as t, pytest.raises(MissingSupplyLinkError):
        t.lookup_sku_primary_supplier(sku)


def test_resolve_entity_does_not_resolve_references_which_is_why_the_lookups_exist(tools, key):
    """Data card section 5: a PO id is ``unknown`` to ``resolve_entity`` and
    the supplier in a port reference resolves to the supplier, not the port."""
    for ks in reference_scenarios(key):
        ref, scope = ks["scope"]["reference"], ks["scope"]
        hit = tools.resolve_entity(ref["value"])
        if ref["kind"] == "port_of_supplier":
            assert hit["status"] == "matched" and hit["entity_type"] == "supplier"
        else:
            assert hit["status"] == "unknown"
        assert (hit["entity_type"], hit["entity_id"]) != (scope["entity_type"], scope["entity_id"])


def test_signal_monitor_has_the_lookups_and_no_other_role_does():
    lookups = set(REFERENCE_TOOLS.values()) | {SUM_DURATIONS}
    assert lookups <= set(ROLE_TOOLS[SIGNAL_MONITOR]) and lookups <= set(ROLE_TOOLS[SINGLE_LLM])
    for role, names in ROLE_TOOLS.items():
        if role not in (SIGNAL_MONITOR, SINGLE_LLM):
            assert not lookups & set(names), role
    assert all(TOOL_SPECS[t].read_only for t in lookups)
    assert set(REFERENCE_TOOLS) == set(scm_tools.REFERENCE_KINDS)


# ------------------------------------------------------- delay notations


def test_hours_convert_to_whole_days_and_are_never_rounded():
    assert scm_tools.duration_to_days(hours=72) == {"weeks": 0, "days": 0, "hours": 72, "total_days": 3}
    assert scm_tools.duration_to_days(1, 2, 24)["total_days"] == 10
    assert scm_tools.duration_to_days(hours=0)["total_days"] == 0
    for bad in (30, 1, 25, -24, 2.5, "x", None, True, 10 ** 9):
        with pytest.raises(InvalidDelayError):
            scm_tools.duration_to_days(hours=bad)


def test_sum_of_durations():
    out = scm_tools.sum_durations([{"days": 9}, {"days": 4}])
    assert out["total_days"] == 13 and [p["total_days"] for p in out["parts"]] == [9, 4]
    assert scm_tools.sum_durations([{"weeks": 1}, {"hours": 48}, {"days": 1}])["total_days"] == 10
    for bad in ([], [{"days": 3}], "9+4", None, [{"days": 3}, 4], [{"days": 3}, {"months": 1}],
                [{"days": 3}, {"hours": 5}], [{"days": 300}, {"days": 300}]):
        with pytest.raises(InvalidDelayError):
            scm_tools.sum_durations(bad)


def test_iso_dates_in_a_date_shift():
    assert scm_tools.days_between("2026-12-08", "2026-12-17")["total_days"] == 9
    with pytest.raises(InvalidDelayError):
        scm_tools.days_between("8 December", "17 December")


@pytest.mark.parametrize("impact, quote, basis, tool, args, days", [
    ("are now 72 hours behind the confirmed plan", "72 hours", "stated_hours",
     DURATION_TO_DAYS, {"weeks": 0, "days": 0, "hours": 72}, 3),
    ("are held for nine days at the plant plus a further 4 days in transit; both count",
     "nine days at the plant plus a further 4 days", "sum_of_durations", SUM_DURATIONS,
     {"durations": [{"weeks": 0, "days": 9, "hours": 0}, {"weeks": 0, "days": 4, "hours": 0}]}, 13),
    ("slip from 2026-12-08 to 2026-12-17", "from 2026-12-08 to 2026-12-17", "date_shift",
     DAYS_BETWEEN, {"start_date": "2026-12-08", "end_date": "2026-12-17"}, 9),
])
def test_new_delay_notations_validate_only_through_the_arithmetic_tool(
        cfg, tmp_path, tools, impact, quote, basis, tool, args, days):
    supplier = supplier_with_open_orders(tools)
    custom, scenario = with_notice(
        cfg, tmp_path, f"All open orders with {supplier['name']} {impact}.")
    box = Toolbox(custom.database, scenario.event_id)
    computed = box.call(tool, args)
    assert computed["ok"] and computed["result"]["total_days"] == days
    good = deterministic.build_signal(box, name=supplier["name"], delay_days=days, quote=quote,
                                      basis=basis, delay_evidence_id=computed["evidence_id"])
    assert validator.validate_signal(good, box).passed

    # the same figure with no tool result behind it
    no_tool = good.model_copy(deep=True)
    no_tool.delay.evidence_id = None
    assert "evidence_not_found" in codes(validator.validate_signal(no_tool, box))
    # the tool said one thing, the message another
    off = good.model_copy(deep=True)
    off.delay.delay_days = days + 1
    assert "delay_arithmetic_unverified" in codes(validator.validate_signal(off, box))
    if basis != "date_shift":
        # head arithmetic passed off as a plainly stated number of days
        head = good.model_copy(deep=True)
        head.delay.basis, head.delay.evidence_id = "stated_days", None
        assert "delay_quote_value_mismatch" in codes(validator.validate_signal(head, box))
        # the tool was fed figures the quoted words do not contain
        other_args = ({"weeks": 0, "days": 0, "hours": 48} if tool == DURATION_TO_DAYS else
                      {"durations": [{"weeks": 0, "days": 9, "hours": 0},
                                     {"weeks": 0, "days": 5, "hours": 0}]})
        other = box.call(tool, other_args)
        fed = good.model_copy(deep=True)
        fed.delay.evidence_id, fed.delay.delay_days = other["evidence_id"], other["result"]["total_days"]
        assert "delay_tool_input_mismatch" in codes(validator.validate_signal(fed, box))
    box.close()


# ------------------------------------------- derivation in the hand-off


def test_schema_records_how_the_entity_was_derived():
    assert SCHEMA_VERSION == "2.1"
    schema = EntityClaim.model_json_schema()
    assert "reference" in schema["properties"] and "reference" not in schema["required"]
    kinds = schema["$defs"]["EntityReference"]["properties"]["kind"]["enum"]
    assert set(kinds) == set(scm_tools.REFERENCE_KINDS)
    base = {"name_as_written": "PO-1", "entity_type": "supplier", "entity_id": "SUP-001",
            "evidence_id": "ev-0001"}
    assert EntityClaim(**base).reference is None                        # direct name
    assert EntityClaim(**base, reference={"kind": "po_reference", "value": "PO-1"}).reference.kind
    for bad in ({"kind": "customer_reference", "value": "x"}, {"kind": "po_reference"},
                {"kind": "po_reference", "value": "PO-1", "extra": 1}):
        with pytest.raises(ValueError):
            EntityClaim(**base, reference=bad)


def test_procedures_live_in_skills_and_conventions_in_project_memory():
    """Role prompts stay short: they name the role's skills; the reference
    procedure and the delay arithmetic are in SKILL.md files; the standing
    conventions are in the workspace CLAUDE.md (SDK project memory)."""
    body = lambda name: skills.skill_file(name).read_text(encoding="utf-8")       # noqa: E731
    for tool in REFERENCE_TOOLS.values():
        assert tool in body(skills.RESOLVING_REFERENCES)
    for tool in (SUM_DURATIONS, DURATION_TO_DAYS, DAYS_BETWEEN):
        assert tool in body(skills.GROUNDING_DELAY)
    for agent, template in ((SIGNAL_MONITOR, prompts.SIGNAL_MONITOR_PROMPT),
                            (SINGLE_LLM, prompts.SINGLE_LLM_PROMPT)):
        prompt = prompts.system_prompt(template, skills.ROLE_SKILLS[agent])
        assert all(name in prompt for name in skills.ROLE_SKILLS[agent])
        # the procedure itself is not repeated in the prompt
        assert not any(tool in prompt for tool in REFERENCE_TOOLS.values())
        assert len(prompt) < min(len(body(n)) for n in skills.ROLE_SKILLS[agent]) * len(
            skills.ROLE_SKILLS[agent])
    memory = " ".join((skills.AGENT_WORKSPACE / "CLAUDE.md").read_text(encoding="utf-8").split())
    for phrase in ("safety stock", "stock-out date", "current ETA"):
        assert phrase.lower() in memory.lower(), phrase


def test_every_dev_reference_notice_is_derived_validated_and_matches_the_key(cfg, key):
    scenarios = reference_scenarios(key)
    assert len(scenarios) >= 1
    assert all(s["expected_outcome"] != "escalate" for s in scenarios)   # faults never use one
    for ks in scenarios:
        scope, ref = ks["scope"], ks["scope"]["reference"]
        box = Toolbox(cfg.database, ks["event_id"])
        assert ref["value"].casefold() in box.notice_text().casefold()
        signal = deterministic.build_signal(box, name=None, reference=ref,
                                            delay_days=scope["delay_days"], quote=ref["value"],
                                            basis="corrected_figure")
        # (the quote is only a grounded placeholder; delay reading is tested elsewhere)
        assert signal.status == "ok" and signal.entity.reference.model_dump() == ref
        assert (signal.entity.entity_type, signal.entity.entity_id) == (
            scope["entity_type"], scope["entity_id"])
        record = box.evidence(signal.entity.evidence_id)
        assert record.tool == REFERENCE_TOOLS[ref["kind"]]
        # the event covers the whole supplier / port, not just the record named
        assert sorted(o.po_id for o in signal.affected_orders) == sorted(ks["affected_po_ids"])
        report = validator.validate_signal(signal, box)
        assert not {c for c in codes(report) if c.startswith(("entity", "evidence", "orders"))}
        box.close()


def _reference_case(cfg, key, kind):
    ks = next(s for s in reference_scenarios(key) if s["scope"]["reference"]["kind"] == kind)
    box = Toolbox(cfg.database, ks["event_id"])
    signal = deterministic.build_signal(box, name=None, reference=ks["scope"]["reference"],
                                        delay_days=ks["scope"]["delay_days"],
                                        **grounded_delay(box, ks))
    assert validator.validate_signal(signal, box).passed
    return ks, box, signal


@pytest.mark.parametrize("kind", sorted(scm_tools.REFERENCE_KINDS))
def test_validator_checks_the_derivation_against_the_recorded_lookup(cfg, key, kind, db):
    ks, box, good = _reference_case(cfg, key, kind)
    check = lambda s: codes(validator.validate_signal(s, box))            # noqa: E731

    bad = good.model_copy(deep=True)                 # claims an entity the lookup did not return
    bad.entity.entity_id = "SUP-99999"
    assert "entity_unverified" in check(bad)

    bad = good.model_copy(deep=True)                 # states a reference the lookup was not asked
    bad.entity.reference.value = "PO-99999"
    assert {"entity_reference_mismatch", "entity_reference_not_in_notice"} <= check(bad)

    bad = good.model_copy(deep=True)                 # the wrong lookup for this kind of reference
    other_kind = next(k for k in scm_tools.REFERENCE_KINDS
                      if REFERENCE_TOOLS[k] != REFERENCE_TOOLS[kind])
    bad.entity.reference.kind = other_kind
    assert "evidence_wrong_tool" in check(bad)

    bad = good.model_copy(deep=True)                 # a name match cited for a reference
    named = box.call(RESOLVE_ENTITY, {"name": good.entity.entity_id,
                                      "entity_type": good.entity.entity_type})
    bad.entity.evidence_id = named["evidence_id"]
    assert "evidence_wrong_tool" in check(bad)

    bad = good.model_copy(deep=True)                 # lookup evidence passed off as a name match
    bad.entity.reference = None
    assert "evidence_wrong_tool" in check(bad)

    bad = good.model_copy(deep=True)                 # a lookup that failed
    failed = box.call(REFERENCE_TOOLS[kind], {
        next(iter(TOOL_SPECS[REFERENCE_TOOLS[kind]].input_schema["required"])): "XX-0"})
    bad.entity.evidence_id = failed["evidence_id"]
    assert "evidence_is_error" in check(bad)

    bad = good.model_copy(deep=True)                 # never happened
    bad.entity.evidence_id = "ev-9999"
    assert "evidence_not_found" in check(bad)
    box.close()


def test_port_reference_needs_the_name_resolution_behind_the_lookup(cfg, key, db):
    """``lookup_supplier_port`` takes a supplier id, so the validator also
    requires a ``resolve_entity`` match of the *stated name* to that id."""
    ks = next(s for s in reference_scenarios(key)
              if s["scope"]["reference"]["kind"] == "port_of_supplier")
    ref, scope = ks["scope"]["reference"], ks["scope"]
    supplier_id = db.execute("SELECT supplier_id FROM suppliers WHERE name = ?",
                             (ref["value"],)).fetchone()[0]
    box = Toolbox(cfg.database, ks["event_id"])
    claim = grounded_delay(box, ks)
    # the model jumps straight to the lookup with an id it never resolved
    port = box.call(LOOKUP_SUPPLIER_PORT, {"supplier_id": supplier_id})
    orders = box.call("find_affected_orders", {"entity_type": "port",
                                               "entity_id": port["result"]["entity_id"]})
    payload = {
        "status": "ok", "event_id": ks["event_id"], "summary": "s",
        "entity": {"name_as_written": ref["value"], "entity_type": "port",
                   "entity_id": port["result"]["entity_id"], "reference": ref,
                   "evidence_id": port["evidence_id"]},
        "delay": {"delay_days": scope["delay_days"], "quote": claim["quote"],
                  "basis": claim["basis"], "evidence_id": claim["delay_evidence_id"],
                  "other_durations": claim["other_durations"]},
        "affected_orders": [{k: o[k] for k in ("po_id", "sku_id", "supplier_id")}
                            for o in orders["result"]["orders"]],
        "orders_evidence_id": orders["evidence_id"]}
    signal = SignalPayload.model_validate(payload)
    assert codes(validator.validate_signal(signal, box)) == {"entity_reference_mismatch"}
    # resolving a different supplier's name does not help
    other = db.execute("SELECT name FROM suppliers WHERE supplier_id != ? LIMIT 1",
                       (supplier_id,)).fetchone()[0]
    box.call(RESOLVE_ENTITY, {"name": other})
    assert "entity_reference_mismatch" in codes(validator.validate_signal(signal, box))
    # resolving the stated name does
    box.call(RESOLVE_ENTITY, {"name": ref["value"]})
    assert validator.validate_signal(signal, box).passed
    box.close()


def test_a_reference_to_a_record_that_does_not_exist_escalates(cfg, tmp_path, key):
    custom, scenario = with_notice(
        cfg, tmp_path, "The supplier of purchase order PO-99999 has halted production. All open "
                       "orders with the supplier of purchase order PO-99999 will be delayed by 9 days.")
    box = Toolbox(custom.database, scenario.event_id)
    signal = deterministic.build_signal(
        box, name=None, reference={"kind": "po_reference", "value": "PO-99999"},
        delay_days=9, quote="9 days")
    assert signal.status == "escalate" and signal.escalation.code == "unknown_entity"
    report = validator.validate_signal(signal, box)
    assert report.passed and not report.findings          # supported by the failed lookup
    box.close()

    # end to end with the fake SDK: one session, escalated, nothing assessed
    sdk = FakeSDK(honest_agents(scenario.event_id, "", 9, "9 days",
                                reference={"kind": "po_reference", "value": "PO-99999"}))
    result = run(run_multi_agent(custom, scenario, query_fn=sdk))
    assert result.outcome == "escalate" and result.escalation["code"] == "unknown_entity"
    assert [s["role"] for s in sdk.sessions] == ["signal"] and result.actions == []
    assert result.entity_id is None and result.affected_po_ids is None


def test_an_unknown_supplier_inside_a_port_reference_escalates(cfg, tmp_path):
    custom, scenario = with_notice(
        cfg, tmp_path, "Severe weather has closed the port used by Zzyzx Unobtainium GmbH. "
                       "Shipments from the port used by Zzyzx Unobtainium GmbH are delayed 9 days.")
    box = Toolbox(custom.database, scenario.event_id)
    signal = deterministic.build_signal(
        box, name=None, reference={"kind": "port_of_supplier", "value": "Zzyzx Unobtainium GmbH"},
        delay_days=9, quote="9 days")
    assert signal.status == "escalate" and signal.escalation.code == "unknown_entity"
    assert validator.validate_signal(signal, box).passed
    box.close()


# ------------------------------------------------ pipeline, fake SDK


def test_reference_notices_run_end_to_end_through_the_agents(cfg, key):
    for ks in reference_scenarios(key):
        ref = ks["scope"]["reference"]
        sdk = FakeSDK(honest(cfg, ks))
        result = run(run_multi_agent(cfg, scenario_for(cfg, ks["scenario_id"]), query_fn=sdk))
        assert result.error is None and result.outcome == ks["expected_outcome"], ks["scenario_id"]
        assert result.entity_reference == ref
        assert all(r.passed for r in result.validation)
        detail = score_scenario(ks, result.model_dump(mode="json"))
        assert detail["entity_correct"] and detail["affected_set_match"] and detail["outcome_correct"]
        assert detail["reference_kind"] == ref["kind"] and detail["predicted_reference"] == ref
        # the signal session made the lookup for this kind, and nothing but its own tools
        assert REFERENCE_TOOLS[ref["kind"]] in json.dumps(sdk.sessions[0]["calls"], default=str)
        assert [s["role"] for s in sdk.sessions][0] == "signal"
        handoff = next(e for e in events(cfg, result)
                       if e["type"] == "handoff")["data"]["message"]
        assert handoff["schema_version"] == "2.1"
        assert handoff["payload"]["entity"]["reference"] == ref


def test_reference_misread_as_the_named_supplier_is_scored_wrong_not_hidden(cfg, key):
    """A stated limit of plain code: "the port used by X" read as "X". The
    validator has nothing to contradict it; the scorer still marks the entity
    wrong. (The second reader is what can object: see the pipeline tests and
    section 3 of the fault-injection report.)"""
    ks = next(s for s in reference_scenarios(key)
              if s["scope"]["reference"]["kind"] == "port_of_supplier")
    sdk = FakeSDK(honest(cfg, ks, name=ks["scope"]["reference"]["value"], reference=None))
    result = run(run_multi_agent(cfg, scenario_for(cfg, ks["scenario_id"]), query_fn=sdk))
    assert result.escalation is None and all(r.passed for r in result.validation)
    detail = score_scenario(ks, result.model_dump(mode="json"))
    assert detail["entity_correct"] is False and detail["predicted_entity"][0] == "supplier"


def test_oracle_resolves_references_through_the_lookups_and_scores_full_marks(cfg, key):
    runs = []
    for scenario in load_scenarios(cfg):
        result = run(run_oracle(cfg, scenario, write_trace=False, key=key))
        runs.append(result.model_dump(mode="json"))
    report = score(runs, key)
    s = report["summary"]
    assert s["outcome_accuracy"]["n"] == s["outcome_accuracy"]["d"] == len(key["scenarios"])
    refs = s["breakdowns"]["by_entity_derivation"]["reference (all kinds)"]
    assert refs["entity_accuracy"]["n"] == refs["entity_accuracy"]["d"] == len(reference_scenarios(key))
    by_id = {r["scenario_id"]: r for r in runs}
    for ks in reference_scenarios(key):
        assert by_id[ks["scenario_id"]]["entity_reference"] == ks["scope"]["reference"]


def test_rule_baseline_follows_id_references_but_misreads_port_references(cfg, key):
    for ks in reference_scenarios(key):
        result = run(run_rule_baseline(cfg, scenario_for(cfg, ks["scenario_id"]), write_trace=False))
        kind = ks["scope"]["reference"]["kind"]
        if kind == "port_of_supplier":
            # it reads "the port used by X" as X: wrong, and no reference recorded
            assert (result.entity_type, result.entity_id) != ("port", ks["scope"]["entity_id"])
            assert result.entity_reference is None
        elif result.entity_reference is not None:
            # no master-data name in the notice and one id: followed through the lookup
            assert result.entity_reference == ks["scope"]["reference"]
            assert result.entity_id == ks["scope"]["entity_id"]


# ----------------------------------------------------------------- scorer


def _key_scenario(sid, outcome="monitor", reference=None, wording="shared", notice=True, skus=()):
    ks = {"scenario_id": sid, "event_id": f"EVT-{sid}", "category": "single_supplier",
          "expected_outcome": outcome, "escalation_reason": None,
          "scope": {"entity_type": "supplier", "entity_id": "SUP-001", "delay_days": 5,
                    "name_as_written": "PO-1" if reference else "Acme", "reference": reference},
          "affected_po_ids": [s["po_id"] for s in skus], "skus": list(skus),
          "tests_rule": sorted({t for s in skus for t in s.get("tests_rule", [])})}
    if notice:
        ks["notice"] = {"style": "ticket", "wording": wording, "delay_format": "hours",
                        "difficulty": "hard", "features": [], "a_field_added_later": 1}
    return ks


def _sku(po, at_risk, tags, option="expedite"):
    return {"po_id": po, "at_risk": at_risk, "tests_rule": tags,
            "best_option": {"option": option if at_risk else "wait", "supplier_id": "SUP-001"}}


def _result(sid, **kw):
    base = {"scenario_id": sid, "outcome": "monitor", "entity_type": "supplier",
            "entity_id": "SUP-001", "delay_days": 5, "affected_po_ids": [], "at_risk_po_ids": [],
            "recommendations": []}
    return {**base, **kw}


def test_scorer_breaks_results_down_by_wording_reference_and_rule_tag():
    ref = {"kind": "po_reference", "value": "PO-1"}
    tie = _sku("PO-1", True, ["tie_break_earliest_arrival", "cost_tie_break"], "alternate_supplier")
    low = _sku("PO-2", True, ["tie_break_lowest_supplier_id"], "alternate_supplier")
    edge = _sku("PO-3", False, ["arrival_on_stockout_date"])
    key = {"meta": {"split": "x", "notice_family": "heldout"}, "scenarios": [
        _key_scenario("A", "mitigate", ref, "heldout", skus=[tie, edge]),
        _key_scenario("B", "mitigate", None, "shared", skus=[low]),
        _key_scenario("C", "no_exposure", {"kind": "port_of_supplier", "value": "Acme"}, "heldout"),
        _key_scenario("D", "monitor", None, "shared", notice=False),       # no notice metadata
    ]}
    runs = [
        _result("A", outcome="mitigate", affected_po_ids=["PO-1", "PO-3"], at_risk_po_ids=["PO-1"],
                entity_reference=ref,
                recommendations=[{"po_id": "PO-1", "option": "expedite", "supplier_id": "SUP-001"}]),
        _result("B", outcome="mitigate", affected_po_ids=["PO-2"], at_risk_po_ids=["PO-2"],
                recommendations=[{"po_id": "PO-2", "option": "alternate_supplier",
                                  "supplier_id": "SUP-001"}]),
        _result("C", outcome="escalate", entity_type=None, entity_id=None, delay_days=None,
                affected_po_ids=None, at_risk_po_ids=None,
                escalation={"source": "signal_monitor", "code": "unknown_entity"}),
        # D: no result at all
    ]
    report = score(runs, key)
    b = report["summary"]["breakdowns"]
    assert set(b["by_wording"]) == {"heldout", "shared", "None"}
    assert b["by_wording"]["heldout"]["outcome_accuracy"] == {"value": 0.5, "n": 1, "d": 2}
    assert b["by_wording"]["shared"]["outcome_accuracy"]["n"] == 1
    d = b["by_entity_derivation"]
    assert d["reference (all kinds)"]["entity_accuracy"] == {"value": 0.5, "n": 1, "d": 2}
    assert d["reference: po_reference"]["entity_accuracy"]["n"] == 1
    # a reference notice escalated as "unknown entity" is wrong, and visible as such
    assert d["reference: port_of_supplier"]["outcome_accuracy"] == {"value": 0.0, "n": 0, "d": 1}
    assert d["reference: port_of_supplier"]["escalated"] == 1
    assert d["direct name"]["n_scenarios"] == 2
    assert b["by_delay_format"]["hours"]["n_scenarios"] == 3
    t = b["by_tests_rule"]
    assert t["tie_break_earliest_arrival"]["at_risk_label"] == {"value": 1.0, "n": 1, "d": 1}
    assert t["tie_break_earliest_arrival"]["best_option"] == {"value": 0.0, "n": 0, "d": 1}   # fell to expedite
    assert t["tie_break_lowest_supplier_id"]["best_option"] == {"value": 1.0, "n": 1, "d": 1}
    assert t["arrival_on_stockout_date"] == {"at_risk_label": {"value": 1.0, "n": 1, "d": 1},
                                             "best_option": {"value": None, "n": 0, "d": 0}}
    detail = {x["scenario_id"]: x for x in report["scenarios"]}
    assert detail["A"]["reference_kind"] == "po_reference" and detail["A"]["wording"] == "heldout"
    assert detail["A"]["style"] == "ticket" and detail["D"]["missing"] and detail["D"]["wording"] is None
    assert "by tests_rule tag" in format_summary("x", report["summary"])


def test_scorer_reads_the_real_dev_key_fields(key):
    assert key["meta"]["notice_family"] == "dev"
    seen = {(s["notice"]["wording"]) for s in key["scenarios"]}
    assert seen <= {"shared", "dev", "heldout"} and len(seen) > 1
    assert all("naive_regex" not in s["notice"] for s in key["scenarios"])
    report = score([], key)                                   # nothing run: everything missing
    b = report["summary"]["breakdowns"]
    assert sum(g["n_scenarios"] for g in b["by_wording"].values()) == len(key["scenarios"])
    assert b["by_entity_derivation"]["reference (all kinds)"]["n_scenarios"] == len(
        reference_scenarios(key))
    assert {"tie_break_earliest_arrival", "tie_break_lowest_supplier_id"} <= set(b["by_tests_rule"])
    assert all(g["at_risk_label"]["n"] == 0 for g in b["by_tests_rule"].values())


# ------------------------------------- tools.py agrees with the data card


def _first_assessment(tools, predicate):
    for entity in tools.list_entities():
        scope = tools.find_affected_orders(entity["entity_type"], entity["entity_id"])
        for order in scope["orders"]:
            out = tools.assess_order(order["po_id"], entity["entity_type"], entity["entity_id"], 10)
            if predicate(out, scope):
                return entity, out
    return None, None


def test_options_list_order_is_expedite_then_alternates_by_id_then_wait(tools):
    """Data card rule 6, "Order of the options list"."""
    checked = 0
    for entity in tools.list_entities():
        if entity["entity_type"] != "supplier":
            continue
        for order in tools.find_affected_orders("supplier", entity["entity_id"])["orders"]:
            options = tools.assess_order(order["po_id"], "supplier", entity["entity_id"], 7)["options"]
            alternates = [o["supplier_id"] for o in options if o["option"] == "alternate_supplier"]
            assert [o["option"] for o in options] == (
                ["expedite"] + ["alternate_supplier"] * len(alternates) + ["wait"])
            assert alternates == sorted(alternates) and order["supplier_id"] not in alternates
            assert options[0]["supplier_id"] == options[-1]["supplier_id"] == order["supplier_id"]
            checked += 1
    assert checked > 10


def test_expedite_terms_come_from_the_orders_own_link_not_an_alternates(tools, db):
    """Data card rule 6: premium and days saved are read from the
    ``sku_suppliers`` row of the order's own sku and supplier."""
    from decimal import ROUND_HALF_UP, Decimal
    checked = 0
    for entity in tools.list_entities():
        if entity["entity_type"] != "supplier":
            continue
        for order in tools.find_affected_orders("supplier", entity["entity_id"])["orders"]:
            links = db.execute("SELECT supplier_id, unit_price, expedite_premium_pct FROM "
                               "sku_suppliers WHERE sku_id = ?", (order["sku_id"],)).fetchall()
            if len({(l[1], l[2]) for l in links}) < 2:
                continue                                  # needs an alternate with other terms
            own = next(l for l in links if l[0] == order["supplier_id"])
            want = (Decimal(order["quantity"]) * Decimal(str(own[1])) * Decimal(str(own[2]))
                    / 100).quantize(Decimal("0.01"), ROUND_HALF_UP)
            out = tools.assess_order(order["po_id"], "supplier", entity["entity_id"], 7)
            assert Decimal(str(out["options"][0]["action_cost"])) == want
            checked += 1
    assert checked > 5


def test_exclusion_reason_precedence_and_on_hold_own_supplier(tmp_path, tools):
    """Data card rule 6: an alternate that is on hold *and* hit by the event
    is reported once, as ``hit_by_same_event``; an order whose own supplier
    is on hold is still assessed, with ``expedite`` on offer."""
    entity, out = _first_assessment(tools, lambda o, s: any(
        x["reason"] == "hit_by_same_event" for x in o["excluded_alternates"]))
    assert out is not None, "dev has no alternate hit by its order's event"
    alternate = next(x["supplier_id"] for x in out["excluded_alternates"]
                     if x["reason"] == "hit_by_same_event")
    copy = tmp_path / "copy.db"
    shutil.copy(DEV_DB, copy)
    conn = sqlite3.connect(copy)
    conn.execute("UPDATE suppliers SET status = 'on_hold' WHERE supplier_id IN (?, ?)",
                 (alternate, out["supplier_id"]))
    conn.commit()
    conn.close()
    with SupplyChainTools(copy) as changed:
        again = changed.assess_order(out["po_id"], entity["entity_type"], entity["entity_id"], 10)
    assert [x for x in again["excluded_alternates"] if x["supplier_id"] == alternate] == [
        {"supplier_id": alternate, "reason": "hit_by_same_event"}]
    assert again["options"][0]["option"] == "expedite"           # own supplier on hold: not checked
    assert again["at_risk"] == out["at_risk"] and again["options"][0] == out["options"][0]


def test_on_hold_alternate_is_excluded_with_its_own_reason(tools, db):
    entity, out = _first_assessment(tools, lambda o, s: any(
        x["reason"] == "on_hold" for x in o["excluded_alternates"]))
    assert out is not None, "dev has no on-hold alternate on an open order"
    held = {x["supplier_id"] for x in out["excluded_alternates"] if x["reason"] == "on_hold"}
    assert not held & {o["supplier_id"] for o in out["options"]}
    for supplier in held:
        assert db.execute("SELECT status FROM suppliers WHERE supplier_id = ?",
                          (supplier,)).fetchone()[0] == "on_hold"


def test_alternates_are_every_other_link_whatever_its_primary_flag(tmp_path, tools):
    """Data card rule 6, "Which links are alternates"."""
    entity, out = _first_assessment(tools, lambda o, s: any(
        x["option"] == "alternate_supplier" for x in o["options"]))
    alternate = next(o["supplier_id"] for o in out["options"] if o["option"] == "alternate_supplier")
    copy = tmp_path / "copy.db"
    shutil.copy(DEV_DB, copy)
    conn = sqlite3.connect(copy)
    conn.execute("UPDATE sku_suppliers SET is_primary = 1 WHERE sku_id = ? AND supplier_id = ?",
                 (out["sku_id"], alternate))
    conn.commit()
    conn.close()
    with SupplyChainTools(copy) as changed:
        again = changed.assess_order(out["po_id"], entity["entity_type"], entity["entity_id"], 10)
    assert again["options"] == out["options"]


def test_a_one_word_leading_name_matches_and_a_shared_first_word_is_ambiguous(tools):
    """Data card rule 11: no minimum length for a leading-words match."""
    suppliers = [e for e in tools.list_entities() if e["entity_type"] == "supplier"]
    first = {}
    for s in suppliers:
        first.setdefault(s["name"].split()[0].casefold(), []).append(s)
    places = {e["name"].casefold() for e in tools.list_entities() if e["entity_type"] != "supplier"}
    unique = next(v[0] for k, v in first.items() if len(v) == 1 and k not in places and k != "the")
    hit = tools.resolve_entity(unique["name"].split()[0])
    assert (hit["status"], hit["entity_id"]) == ("matched", unique["entity_id"])
    shared = next((v for k, v in first.items() if len(v) > 1 and k != "the"), None)
    assert shared is not None, "dev has no two suppliers sharing a first word"
    hit = tools.resolve_entity(shared[0]["name"].split()[0])
    assert hit["status"] == "ambiguous"
    assert {c["entity_id"] for c in hit["candidates"]} == {s["entity_id"] for s in shared}
