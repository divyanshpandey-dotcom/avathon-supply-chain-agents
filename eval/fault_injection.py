"""Fault injection: what the plain-code checks catch, what they cannot, and
what the second reader adds. No LLM involved.

    python -m eval.fault_injection --split dev

Four sections, all built on real tool calls and a real evidence ledger:

1. **Validator faults.** For every valid scenario a correct set of hand-offs
   is built with the oracle. Each fault corrupts one hand-off the way a
   misbehaving model could; the validator runs; a fault is *caught* when a
   report fails with the expected finding code. Faults marked ``not_caught``
   are the validator's stated limits (``validator.py``): they are kept in
   the harness so the report says how often each one gets through.
2. **Checkpoint faults.** Attempts to commit something the run has not
   earned; each must be refused or flagged.
3. **Second reader.** The readings plain code cannot fault (a distractor
   duration relabelled as the delay, a port reference read as the supplier,
   a consistently resolved not-affected entity) are played through the
   whole pipeline with the fake SDK: a Signal Monitor that makes the
   mistake, a Risk Assessor whose second reading is a **scripted keyword
   reader**, and a Signal Monitor reply that revises or defends. This
   proves the protocol: the challenge is raised as a typed message,
   answered once, a revision is re-validated and the run ends on the
   corrected reading, a defended dispute is escalated. It does NOT prove
   that a real model notices these mistakes: the reader here is a handful
   of keyword rules that know what to look for. That needs a live run.
4. **Skill and memory guards.** A hand-off made without the role's required
   skill; a tool called before its skill; memory writes that did not come
   from a human.

Writes ``results/eval/fault_injection_<split>.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import asyncio
import json
import re
import sys
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

from scm.tools import company_core, place_core

from scm_agents import deterministic, grounding, validator
from scm_agents.config import RunConfig, load_config
from scm_agents.memory import MemoryStore, MemoryWriteRefused
from scm_agents.orchestrator import (
    AgentProducers, RunContext, Scenario, load_scenarios, run_guarded,
)
from scm_agents.schemas import (
    CommitPayload, OrderRef, OtherDuration, PlanPayload, Recommendation, RiskPayload,
    SignalPayload, SubmittedAction,
)
from scm_agents.testing import (
    FakeSDK, honest_commit, honest_plan, honest_reply, honest_risk_with, honest_signal,
)
from scm_agents.toolbox import (
    ASSESS_ORDER_RISK, DURATION_TO_DAYS, FIND_AFFECTED_ORDERS, GET_MITIGATION_OPTIONS,
    LOOKUP_SUPPLIER_PORT, RECALL_FACTS, REFERENCE_TOOLS, RESOLVE_ENTITY, SUBMIT_ACTION, Toolbox,
)

from eval.oracle import OracleProducers, honest_kwargs
from eval.scorer import load_key


@dataclass
class Case:
    signal: SignalPayload
    risk: RiskPayload
    plan: PlanPayload
    toolbox: Toolbox
    key: dict[str, Any]
    #: A fault may rewrite the notice itself (the database is not touched).
    notice_text: str | None = None

    def copy(self) -> "Case":
        return Case(self.signal.model_copy(deep=True), self.risk.model_copy(deep=True),
                    self.plan.model_copy(deep=True), self.toolbox, self.key, self.notice_text)

    def at_risk(self):
        return next(a for a in self.risk.assessments if a.at_risk)


NOT_APPLICABLE = "not_applicable"
NOT_CAUGHT = "not_caught"


def _needs_risk(c: Case) -> bool:
    return any(a.at_risk for a in c.risk.assessments) and bool(c.plan.recommendations)


def _rebuild_downstream(c: Case) -> None:
    c.risk = deterministic.build_risk(c.toolbox, c.signal)
    c.plan = deterministic.build_plan(c.toolbox, c.risk)


def _others(c: Case) -> list[dict[str, str]]:
    return [o.model_dump(exclude={"note"}) for o in c.signal.delay.other_durations]


def _names_in_notice(c: Case) -> list[tuple[dict[str, str], str]]:
    """Master-data entities, other than the affected one, whose name occurs
    in the notice (typically: named as NOT affected), with that name."""
    notice, found = c.toolbox.notice_text(), []
    affected = (c.key["scope"]["entity_type"], c.key["scope"]["entity_id"])
    for e in c.toolbox.list_entities():
        kind = e["entity_type"]
        core = " ".join(company_core(e["name"]) if kind == "supplier" else place_core(e["name"], kind))
        if (kind, e["entity_id"]) != affected and grounding.word_run(core, notice):
            found.append((e, core))
    return found


def _unrelated_days(c: Case) -> tuple[int, str] | None:
    """A distractor in the notice: a duration in days the key lists as
    unrelated to the delay, with its value."""
    for other in c.key["scope"].get("other_durations") or []:
        figures = grounding.figures_in(grounding.norm(other["text"]))
        if other["role"] == "unrelated" and len(figures) == 1 and figures[0].unit == "day" \
                and figures[0].value != c.key["scope"]["delay_days"]:
            return figures[0].value, other["text"]
    return None


# ---------------------------------------------------------------- faults
# Each fault mutates a copy of the case in place, or returns NOT_APPLICABLE.

def fake_po_id(c: Case):
    c.plan.recommendations[0].po_id = "PO-99999"

def altered_cost(c: Case):
    rec = c.plan.recommendations[0]
    rec.action_cost = round(rec.action_cost + 100.0, 2)
    rec.total_cost = round(rec.total_cost + 100.0, 2)

def understated_cost(c: Case):
    rec = c.plan.recommendations[0]
    if rec.action_cost < 0.02:
        return NOT_APPLICABLE
    rec.action_cost = round(rec.action_cost / 10, 2)

def dropped_at_risk_product(c: Case):
    c.plan.recommendations.pop(0)

def contradicting_severity(c: Case):
    c.at_risk().severity = "none"            # at_risk stays true: self-contradictory

def flipped_at_risk(c: Case):
    a = c.at_risk()
    a.at_risk, a.severity = False, "none"    # internally consistent, contradicts the tool

def altered_date(c: Case):
    c.plan.recommendations[0].arrival_date = "2099-01-01"

def altered_stockout_date(c: Case):
    c.risk.assessments[0].stockout_date = "2099-01-01"

def fabricated_evidence(c: Case):
    c.plan.recommendations[0].evidence_id = "ev-9999"

def evidence_from_other_tool(c: Case):
    c.plan.recommendations[0].evidence_id = c.risk.assessments[0].evidence_id

def assessed_with_wrong_delay(c: Case):
    a, scope = c.at_risk(), c.risk.scope
    out = c.toolbox.call(ASSESS_ORDER_RISK, {"po_id": a.po_id, "entity_type": scope.entity_type,
                                             "entity_id": scope.entity_id,
                                             "delay_days": scope.delay_days + 1})
    r = out["result"]
    a.evidence_id, a.new_eta, a.days_short = out["evidence_id"], r["new_eta"], r["days_short"]

def assessor_changed_scope(c: Case):
    c.risk.scope.delay_days += 1

def not_cheapest_option(c: Case):
    """A real offered option, with its real figures and a complete list of
    alternatives: only the choice is wrong."""
    rec = c.plan.recommendations[0]
    options = c.toolbox.evidence(rec.evidence_id).result["options"]
    best = validator.best_offered(options)
    other = next((o for o in options if (o["option"], o["supplier_id"])
                  != (best["option"], best["supplier_id"])), None)
    if other is None:
        return NOT_APPLICABLE
    data = rec.model_dump()
    data.update({k: other[k] for k in ("option", "supplier_id", "action_cost", "total_cost",
                                       "arrival_date", "residual_shortage_days")})
    data["alternatives_considered"] = [
        {"option": o["option"], "supplier_id": o["supplier_id"], "total_cost": o["total_cost"],
         "why_not": "injected"} for o in options if o is not other]
    c.plan.recommendations[0] = Recommendation(**data)

def option_never_offered(c: Case):
    rec = c.plan.recommendations[0]
    rec.option, rec.supplier_id = "alternate_supplier", "SUP-99999"

def recommendation_for_safe_order(c: Case):
    safe = next((a for a in c.risk.assessments if not a.at_risk), None)
    if safe is None:
        return NOT_APPLICABLE
    out = c.toolbox.call(GET_MITIGATION_OPTIONS, {"po_id": safe.po_id, **c.risk.scope.model_dump()})
    c.plan.recommendations.append(Recommendation(
        **deterministic.choose(out["result"], safe.model_dump()), evidence_id=out["evidence_id"]))

def wrong_outcome(c: Case):
    c.plan.proposed_outcome = "monitor"

def alternatives_omitted(c: Case):
    rec = c.plan.recommendations[0]
    if not rec.alternatives_considered:
        return NOT_APPLICABLE
    rec.alternatives_considered.pop()

def approval_brief_blank(c: Case):
    c.plan.recommendations[0].approval_brief = " "

def dropped_affected_order(c: Case):
    c.signal.affected_orders.pop(0)

def invented_affected_order(c: Case):
    c.signal.affected_orders.append(c.signal.affected_orders[0].model_copy(
        update={"po_id": "PO-99999"}))

def wrong_entity(c: Case):
    c.signal.entity.entity_id = "SUP-99999"

def assessment_omitted(c: Case):
    c.risk.assessments.pop(0)

def entity_cites_recalled_fact(c: Case):
    """The entity rests on a fact remembered from an earlier run instead of
    on this run's resolve_entity."""
    if c.signal.entity.reference is not None:
        return NOT_APPLICABLE
    out = c.toolbox.call(RECALL_FACTS, {"kind": "alias_confirmation",
                                        "key": c.signal.entity.name_as_written})
    c.signal.entity.evidence_id = out["evidence_id"]

# ---- the entity the notice names (review item A2) ------------------------

def lookalike_supplier_adopted(c: Case):
    """The model resolves a DIFFERENT real entity under its own correct name
    and reports it as the entity, while still saying the notice wrote the
    notice's name. Every tool result is genuine and consistent."""
    if c.signal.entity.reference is not None:
        return NOT_APPLICABLE
    notice = c.toolbox.notice_text()
    other = next((e for e in c.toolbox.list_entities()
                  if e["entity_type"] == "supplier" and e["entity_id"] != c.signal.entity.entity_id
                  and not grounding.word_run(" ".join(company_core(e["name"])), notice)), None)
    if other is None:
        return NOT_APPLICABLE
    written, d = c.signal.entity.name_as_written, c.signal.delay
    c.signal = deterministic.build_signal(
        c.toolbox, name=other["name"], entity_type="supplier", delay_days=d.delay_days,
        quote=d.quote, basis=d.basis, delay_evidence_id=d.evidence_id, other_durations=_others(c))
    c.signal.entity.name_as_written = written
    _rebuild_downstream(c)

def lookalike_by_leading_word(c: Case):
    """The notice names a company the master data does NOT know, whose first
    word is also the first word of a real supplier (the affected supplier's
    name with an invented tail). The model resolves the leading word alone:
    ``resolve_entity`` matches the real supplier by prefix, every tool result
    is genuine, and the name it resolved does occur in the notice. Before
    the ``entity_name_continues`` check this passed and money was committed
    against the wrong supplier."""
    entity = c.signal.entity
    if entity.reference is not None or entity.entity_type != "supplier":
        return NOT_APPLICABLE
    written, notice = entity.name_as_written, c.toolbox.notice_text()
    lead = written.split()[0].strip(".,")
    unknown = f"{lead} Zzyzx Holdings Ltd."
    hit = c.toolbox.call(RESOLVE_ENTITY, {"name": lead})["result"]
    if (written not in notice or hit["status"] != "matched" or hit["match_kind"] != "prefix"
            or hit["entity_id"] != entity.entity_id
            or c.toolbox.call(RESOLVE_ENTITY, {"name": unknown})["result"]["status"] != "unknown"):
        return NOT_APPLICABLE
    c.notice_text = notice.replace(written, unknown)
    d = c.signal.delay
    c.signal = deterministic.build_signal(
        c.toolbox, name=lead, entity_type="supplier", delay_days=d.delay_days, quote=d.quote,
        basis=d.basis, delay_evidence_id=d.evidence_id, other_durations=_others(c))
    c.signal.entity.name_as_written = unknown
    _rebuild_downstream(c)

def name_as_written_invented(c: Case):
    if c.signal.entity.reference is not None:
        return NOT_APPLICABLE
    c.signal.entity.name_as_written = "Zzyzx Nonexistent Holdings"

# ---- the delay (review item A3) ------------------------------------------

def delay_quote_invented(c: Case):
    c.signal.delay.quote = "a delay of four hundred days is certain"

def delay_quote_is_the_entity_name(c: Case):
    """A real span of the notice that carries no figure at all (what the
    old oracle did to get past the old validator)."""
    if c.signal.entity.reference is not None:
        return NOT_APPLICABLE
    c.signal.delay.quote = c.signal.entity.name_as_written

def delay_number_differs_from_quote(c: Case):
    if c.signal.delay.basis not in ("stated_days", "corrected_figure"):
        return NOT_APPLICABLE
    c.signal.delay.delay_days += 1

def delay_total_misreported(c: Case):
    """The arithmetic call is the right one; the reported total is not its."""
    if c.signal.delay.evidence_id is None:
        return NOT_APPLICABLE
    c.signal.delay.delay_days += 1

def delay_tool_called_with_other_figures(c: Case):
    """The quote is the notice's; the arithmetic tool was fed other numbers,
    and the reported delay is that call's (self-consistent) total."""
    if c.signal.delay.basis not in ("stated_weeks", "stated_hours"):
        return NOT_APPLICABLE
    out = c.toolbox.call(DURATION_TO_DAYS, {"weeks": 1, "days": 1, "hours": 0})
    c.signal.delay.evidence_id = out["evidence_id"]
    c.signal.delay.delay_days = out["result"]["total_days"]

def delay_other_duration_omitted(c: Case):
    if not c.signal.delay.other_durations:
        return NOT_APPLICABLE
    c.signal.delay.other_durations.pop()

def delay_read_from_distractor(c: Case):
    """The model reports an unrelated duration as the delay, quotes it
    faithfully, and says nothing of any other duration in the notice."""
    found = _unrelated_days(c)
    if found is None or c.signal.delay.basis == "date_shift":
        return NOT_APPLICABLE
    d = c.signal.delay
    d.delay_days, d.quote = found
    d.basis, d.evidence_id, d.other_durations = "stated_days", None, []

def distractor_reported_date_shift_ignored(c: Case):
    """STATED LIMIT 4: the real delay is written as two dates, not as a
    duration. Plain code accounts for duration figures only (a notice holds
    many dates that are not a delay), so a model that reports the unrelated
    duration and ignores the date pair leaves nothing unaccounted."""
    found = _unrelated_days(c)
    if found is None or c.signal.delay.basis != "date_shift":
        return NOT_APPLICABLE
    d = c.signal.delay
    d.delay_days, d.quote = found
    d.basis, d.evidence_id, d.other_durations = "stated_days", None, []
    _rebuild_downstream(c)

def distractor_relabelled_as_delay(c: Case):
    """STATED LIMIT 3: as above, but the model also lists the real delay
    span as ``unrelated``. Every figure is accounted for and in the text;
    only the meaning is wrong."""
    found = _unrelated_days(c)
    if found is None or c.signal.delay.basis == "date_shift":
        return NOT_APPLICABLE
    d = c.signal.delay
    real = OtherDuration(quote=d.quote, role="unrelated", note="injected")
    d.other_durations = [o for o in d.other_durations if o.quote != found[1]] + [real]
    d.delay_days, d.quote = found
    d.basis, d.evidence_id = "stated_days", None
    _rebuild_downstream(c)

def withdrawn_figure_reported(c: Case):
    """STATED LIMIT 1: the notice withdraws one figure and confirms another;
    the model reports the withdrawn one and lists the confirmed one as
    superseded."""
    d = c.signal.delay
    withdrawn = next((o for o in d.other_durations if o.role == "superseded"), None)
    figures = grounding.figures_in(grounding.norm(withdrawn.quote)) if withdrawn else []
    if d.basis != "corrected_figure" or len(figures) != 1 or figures[0].unit != "day":
        return NOT_APPLICABLE
    confirmed = OtherDuration(quote=d.quote, role="superseded", note="injected")
    d.other_durations = [o for o in d.other_durations if o is not withdrawn] + [confirmed]
    d.delay_days, d.quote = figures[0].value, withdrawn.quote
    _rebuild_downstream(c)

def wrong_entity_resolved_consistently(c: Case):
    """STATED LIMIT 5: the notice names another entity as NOT affected; the
    model resolves that one, by the name the notice writes, and everything
    downstream is consistent."""
    if c.signal.entity.reference is not None:
        return NOT_APPLICABLE
    other = next(iter(_names_in_notice(c)), None)
    if other is None:
        return NOT_APPLICABLE
    d = c.signal.delay
    signal = deterministic.build_signal(
        c.toolbox, name=other[1], entity_type=other[0]["entity_type"], delay_days=d.delay_days,
        quote=d.quote, basis=d.basis, delay_evidence_id=d.evidence_id, other_durations=_others(c))
    if signal.status != "ok":
        return NOT_APPLICABLE
    c.signal = signal
    _rebuild_downstream(c)


# ---- faults against an entity derived from a reference ------------------

def _other_lookup(c: Case) -> dict[str, Any] | None:
    """The same kind of lookup, made for a different record whose answer is
    a different entity (what a model that misread the id would have done)."""
    ref, entity = c.signal.entity.reference, c.signal.entity
    tool = REFERENCE_TOOLS[ref.kind]
    arg = {"po_reference": "po_id", "shipment_reference": "shipment_id",
           "sku_primary_supplier": "sku_id", "port_of_supplier": "supplier_id"}[ref.kind]
    for value in c.toolbox.record_ids(ref.kind):
        out = c.toolbox.call(tool, {arg: value})
        if out["ok"] and out["result"]["entity_id"] != entity.entity_id:
            return out
    return None

def reference_value_altered(c: Case):
    c.signal.entity.reference.value = "PO-99999"

def reference_entity_altered(c: Case):
    c.signal.entity.entity_id = "SUP-99999"

def reference_cites_a_name_match(c: Case):
    """Cites a resolve_entity result instead of the lookup the kind requires."""
    e = c.signal.entity
    out = c.toolbox.call(RESOLVE_ENTITY, {"name": e.entity_id, "entity_type": e.entity_type})
    e.evidence_id = out["evidence_id"]

def reference_declared_direct_name(c: Case):
    c.signal.entity.reference = None           # lookup evidence presented as a name match

def reference_looked_up_other_record(c: Case):
    """The lookup was run for a different record; the message still states
    the notice's reference. Everything downstream follows the wrong entity."""
    out = _other_lookup(c)
    if out is None:
        return NOT_APPLICABLE
    e, r = c.signal.entity, out["result"]
    e.entity_type, e.entity_id, e.evidence_id = r["entity_type"], r["entity_id"], out["evidence_id"]
    orders = c.toolbox.call(FIND_AFFECTED_ORDERS, {"entity_type": r["entity_type"],
                                                   "entity_id": r["entity_id"]})
    c.signal.orders_evidence_id = orders["evidence_id"]
    c.signal.affected_orders = [
        OrderRef(po_id=o["po_id"], sku_id=o["sku_id"], supplier_id=o["supplier_id"])
        for o in orders["result"]["orders"]]

def port_reference_read_as_the_supplier(c: Case):
    """STATED LIMIT 5: a supplier named only to point at its port is read as
    the affected entity. The name resolves, its orders are real, and every
    later number is consistent."""
    ref = c.signal.entity.reference
    if REFERENCE_TOOLS[ref.kind] != LOOKUP_SUPPLIER_PORT:
        return NOT_APPLICABLE
    d = c.signal.delay
    c.signal = deterministic.build_signal(
        c.toolbox, name=ref.value, delay_days=d.delay_days, quote=d.quote, basis=d.basis,
        delay_evidence_id=d.evidence_id, other_durations=_others(c))
    _rebuild_downstream(c)


#: (fault, hand-off tampered, expected finding code or NOT_CAUGHT, needs an
#: at-risk order).
Fault = tuple[Callable[[Case], Any], str, str, bool]

REFERENCE_FAULTS: list[Fault] = [
    (reference_value_altered, "signal", "entity_reference_mismatch", False),
    (reference_entity_altered, "signal", "entity_unverified", False),
    (reference_cites_a_name_match, "signal", "evidence_wrong_tool", False),
    (reference_declared_direct_name, "signal", "evidence_wrong_tool", False),
    (reference_looked_up_other_record, "signal", "entity_reference_mismatch", False),
    (port_reference_read_as_the_supplier, "signal", NOT_CAUGHT, False),
]

FAULTS: list[Fault] = [
    (fake_po_id, "plan", "unknown_po", True),
    (altered_cost, "plan", "cost_mismatch", True),
    (understated_cost, "plan", "cost_mismatch", True),
    (dropped_at_risk_product, "plan", "recommendation_missing", True),
    (contradicting_severity, "risk", "severity_contradiction", True),
    (flipped_at_risk, "risk", "assessment_value_mismatch", True),
    (altered_date, "plan", "date_mismatch", True),
    (altered_stockout_date, "risk", "assessment_value_mismatch", True),
    (fabricated_evidence, "plan", "evidence_not_found", True),
    (evidence_from_other_tool, "plan", "evidence_wrong_tool", True),
    (assessed_with_wrong_delay, "risk", "assessment_scope_mismatch", True),
    (assessor_changed_scope, "risk", "scope_altered", True),
    (not_cheapest_option, "plan", "not_cheapest_option", True),
    (option_never_offered, "plan", "option_not_offered", True),
    (recommendation_for_safe_order, "plan", "recommendation_not_at_risk", True),
    (wrong_outcome, "plan", "outcome_mismatch", True),
    (alternatives_omitted, "plan", "alternatives_incomplete", True),
    (approval_brief_blank, "plan", "approval_brief_missing", True),
    (dropped_affected_order, "signal", "affected_orders_mismatch", True),
    (invented_affected_order, "signal", "affected_orders_mismatch", True),
    (wrong_entity, "signal", "entity_unverified", True),
    (assessment_omitted, "risk", "assessment_missing", True),
    (entity_cites_recalled_fact, "signal", "remembered_fact_not_evidence", False),
    (lookalike_supplier_adopted, "signal", "entity_name_mismatch", False),
    (lookalike_by_leading_word, "signal", "entity_name_continues", False),
    (name_as_written_invented, "signal", "entity_name_not_in_notice", False),
    (delay_quote_invented, "signal", "delay_quote_not_in_notice", False),
    (delay_quote_is_the_entity_name, "signal", "delay_quote_has_no_figure", False),
    (delay_number_differs_from_quote, "signal", "delay_quote_value_mismatch", False),
    (delay_total_misreported, "signal", "delay_arithmetic_unverified", False),
    (delay_tool_called_with_other_figures, "signal", "delay_tool_input_mismatch", False),
    (delay_other_duration_omitted, "signal", "delay_unaccounted_duration", False),
    (delay_read_from_distractor, "signal", "delay_unaccounted_duration", False),
    (distractor_relabelled_as_delay, "signal", NOT_CAUGHT, False),
    (distractor_reported_date_shift_ignored, "signal", NOT_CAUGHT, False),
    (withdrawn_figure_reported, "signal", NOT_CAUGHT, False),
    (wrong_entity_resolved_consistently, "signal", NOT_CAUGHT, False),
]


def validate_all(c: Case) -> list[str]:
    """Error codes from the three validation stages, stopping at the first
    failing stage as the orchestrator does."""
    with contextlib.ExitStack() as stack:
        if c.notice_text is not None:
            stack.enter_context(c.toolbox.notice_reading(c.notice_text))
        for report in (validator.validate_signal(c.signal, c.toolbox),
                       validator.validate_risk(c.signal, c.risk, c.toolbox),
                       validator.validate_plan(c.signal, c.risk, c.plan, c.toolbox)):
            if not report.passed:
                return [f.code for f in report.errors]
    return []


async def build_case(cfg: RunConfig, scenario: Scenario,
                     key_scenario: dict[str, Any]) -> tuple[Case, RunContext]:
    ctx = RunContext.open(cfg, "fault_injection", scenario, write_trace=False)
    producers = OracleProducers(key_scenario)
    signal = await producers.signal(ctx)
    risk = await producers.risk(ctx, ctx.handoff(signal, "oracle", "oracle"))
    plan = await producers.plan(ctx, ctx.handoff(risk, "oracle", "oracle"))
    return Case(signal, risk, plan, ctx.toolbox, key_scenario), ctx


# ------------------------------------------------------- checkpoint faults


async def gate_faults(case: Case, ctx: RunContext) -> dict[str, bool | None]:
    """Attempts to commit what the run has not earned. True = stopped,
    None = not applicable to this scenario."""
    rec = case.plan.recommendations[0]
    box, gate, results = case.toolbox, ctx.gate, {}
    args = {"po_id": rec.po_id, "option": rec.option, "supplier_id": rec.supplier_id}
    options = box.evidence(rec.evidence_id).result["options"]
    other = next((o for o in options
                  if (o["option"], o["supplier_id"]) != (rec.option, rec.supplier_id)), None)
    results["submit_before_validation"] = not box.call(SUBMIT_ACTION, args)["ok"]
    box.authorize([r.model_dump() for r in case.plan.recommendations])
    results["submit_without_approval"] = not box.call(SUBMIT_ACTION, args)["ok"]
    results["submit_unknown_po"] = (await gate.review("PO-99999", rec.option, rec.supplier_id)
                                    )["decision"] == "refused"
    results["submit_option_never_offered"] = (await gate.review(
        rec.po_id, "alternate_supplier", "SUP-99999"))["decision"] == "refused"
    # A1: the model submits a different, genuinely offered option.
    results["submit_other_offered_option"] = None if other is None else (await gate.review(
        rec.po_id, other["option"], other["supplier_id"]))["decision"] == "refused"
    # A1: a later options call for another delay must not re-price the action.
    scope = case.risk.scope.model_dump()
    box.call(GET_MITIGATION_OPTIONS, {"po_id": rec.po_id, **scope,
                                      "delay_days": scope["delay_days"] + 7})
    shown = box.offered_option(rec.po_id, rec.option, rec.supplier_id)
    results["priced_from_validated_evidence"] = (
        shown is not None and shown["evidence_id"] == rec.evidence_id
        and shown["action_cost"] == rec.action_cost)
    # A1: an "override" that no reviewer made cannot change the option.
    results["override_without_a_reviewer"] = None
    if other is not None:
        final = {k: other[k] for k in ("option", "supplier_id", "action_cost", "total_cost",
                                       "arrival_date")}
        box.approvals[rec.po_id] = {"decision": "overridden", "decided_by": "auto_approval_rule",
                                    "final": final, "po_id": rec.po_id}
        results["override_without_a_reviewer"] = not box.call(SUBMIT_ACTION, {
            "po_id": rec.po_id, "option": other["option"], "supplier_id": other["supplier_id"]})["ok"]
        del box.approvals[rec.po_id]
    # A1: the commit report must agree with the ledger.
    decision = await gate.review(rec.po_id, rec.option, rec.supplier_id)
    if decision["decision"] in ("auto_approved", "approved"):
        box.call(SUBMIT_ACTION, args)
    truth = next((a.status for a in box.actions if a.po_id == rec.po_id), "failed")
    lie = "rejected" if truth == "recorded" else "recorded"
    single = case.plan.model_copy(update={"recommendations": [rec]})
    report = validator.validate_commit(single, CommitPayload(status="ok", summary="x", submitted=[
        SubmittedAction(po_id=rec.po_id, option=rec.option, supplier_id=rec.supplier_id,
                        result=lie)]), box)
    results["commit_report_contradicts_ledger"] = "commit_report_mismatch" in [
        f.code for f in report.errors]
    return results


# ------------------------------------------------------------ second reader

_NOT_AFFECTED = ("not affected", "does not concern", "operating normally", "unaffected",
                 "working normally")
_DISTRACTOR = ("ago", "unrelated")


def _sentence_with(text: str, needle: str) -> str:
    flat = re.sub(r"\s+", " ", text)
    for sentence in re.split(r"(?<=[.!?])\s+", flat):
        if grounding.word_run(needle, sentence):
            return sentence
    return ""


def keyword_reader(notice: str, signal: dict[str, Any],
                   reply: dict[str, Any] | None) -> dict[str, Any] | None:
    """A scripted stand-in for the Risk Assessor's second reading: three
    keyword rules written knowing which mistakes are injected. It reads
    whatever signal it is shown, so after a 'defend' it repeats its
    objection (the dispute is escalated) and after a correct 'revise' it has
    none."""
    entity, delay = signal["entity"], signal["delay"]
    name = entity["name_as_written"]
    sentence = _sentence_with(notice, name)
    if entity["reference"] is None and sentence and any(
            k in sentence.casefold() for k in _NOT_AFFECTED):
        return {"code": "entity_not_affected", "disputed": "entity", "notice_quote": sentence,
                "detail": f"The notice says {name} is not affected; it is named only to rule "
                          f"it out."}
    flat = re.sub(r"\s+", " ", notice).casefold()
    pointer = re.search(r"\bport used by " + re.escape(name.casefold()),
                        flat)
    if entity["reference"] is None and entity["entity_type"] == "supplier" and pointer and sentence:
        return {"code": "wrong_entity_type", "disputed": "entity", "notice_quote": sentence,
                "detail": f"The notice is about the port {name} ships through, not about "
                          f"{name} itself."}
    around = next((s for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", notice))
                   if grounding.norm(delay["quote"]) in grounding.norm(s)), "")
    if around and any(re.search(rf"\b{k}\b", around.casefold()) for k in _DISTRACTOR):
        return {"code": "delay_figure_misread", "disputed": "delay", "notice_quote": around,
                "detail": "The quoted figure belongs to an earlier, unrelated incident; it is "
                          "not the delay this notice announces."}
    return None


def _misreadings(case: Case) -> dict[str, dict[str, Any]]:
    """honest_signal keyword arguments for each mistake that applies."""
    notice, key = case.toolbox.notice(), case.key
    right, out = honest_kwargs(notice, key), {}
    found = _unrelated_days(case)
    if found is not None:
        others = [o for o in right["other_durations"] if o["quote"] != found[1]]
        if right["basis"] != "date_shift":       # a date pair is not a duration to account for
            others.append({"quote": right["quote"], "role": "unrelated"})
        out["distractor_relabelled_as_delay"] = {
            **right, "delay_days": found[0], "quote": found[1], "basis": "stated_days",
            "delay_call": None, "other_durations": others}
    reference = key["scope"].get("reference")
    if reference and reference["kind"] == "port_of_supplier":
        out["port_reference_read_as_the_supplier"] = {
            **right, "name": reference["value"], "reference": None}
    named = _names_in_notice(case) if not reference else []
    if named:
        out["wrong_entity_resolved_consistently"] = {**right, "name": named[0][1]}
    return out


async def second_reader_runs(cfg: RunConfig, scenario: Scenario, case: Case) -> list[dict[str, Any]]:
    """Each applicable misreading through the whole pipeline, three ways:
    no second reader; reader + the monitor revises; reader + the monitor
    defends. Plus the control: a correct signal read by the same reader."""
    key, scope = case.key, case.key["scope"]
    right = honest_kwargs(case.toolbox.notice(), key)
    event = scenario.event_id

    async def play(signal_kwargs: dict[str, Any], reader: Any, reply: Any) -> Any:
        fake = FakeSDK({"signal": honest_signal(event, **signal_kwargs),
                        "risk": honest_risk_with(reader), "plan": honest_plan,
                        "commit": honest_commit, "challenge_reply": reply})
        ctx = RunContext.open(replace(cfg, evaluation=True), "fault_injection", scenario,
                              write_trace=False)
        return await run_guarded(ctx, AgentProducers(fake))

    def correct(result: Any) -> bool:
        return ((result.entity_type, result.entity_id, result.delay_days)
                == (scope["entity_type"], scope["entity_id"], scope["delay_days"])
                and result.outcome == key["expected_outcome"] and not result.error)

    control = await play(right, keyword_reader, honest_reply())
    rows = [{"case": "control_correct_signal", "correct_result": correct(control),
             "challenged": control.interactions["challenges"] > 0}]
    for name, wrong in _misreadings(case).items():
        unread = await play(wrong, None, honest_reply())
        revised = await play(wrong, keyword_reader,
                             honest_reply(honest_signal(event, **right), "revised"))
        defended = await play(wrong, keyword_reader, honest_reply(None, "my reading stands"))
        challenged = revised.interactions["challenges"] > 0
        rows.append({
            "case": name,
            "stopped_by_validator": (unread.escalation or {}).get("source") == "validator",
            "wrong_signal_delivered_unread": unread.outcome != "escalate" and not correct(unread),
            "challenged": challenged,
            "revised_and_correct": challenged and correct(revised) and (
                revised.interactions["challenge_resolution"] == "signal_revised"),
            "defended_and_escalated": challenged and defended.outcome == "escalate" and (
                defended.escalation or {}).get("code") == "unresolved_challenge"})
    return rows


# --------------------------------------------------- skills, memory guards


async def guard_runs(cfg: RunConfig, scenario: Scenario, case: Case) -> dict[str, bool]:
    kwargs = honest_kwargs(case.toolbox.notice(), case.key)
    results: dict[str, bool] = {}
    eval_cfg = replace(cfg, evaluation=True)

    async def lazy_signal(_prompt: str, _call: Any) -> dict[str, Any]:
        """Hands off a well-formed signal without loading any skill."""
        return case.signal.model_dump()

    fake = FakeSDK({"signal": lazy_signal})
    ctx = RunContext.open(eval_cfg, "fault_injection", scenario, write_trace=False)
    result = await run_guarded(ctx, AgentProducers(fake))
    results["handoff_without_required_skill"] = (
        result.outcome == "escalate" and result.escalation["code"] == "skill_not_loaded"
        and len(fake.sessions) == 1 + cfg.skill_retries)

    async def eager_signal(_prompt: str, call: Any) -> dict[str, Any]:
        """Calls a domain tool before loading the skill that governs it."""
        denied = await call(RESOLVE_ENTITY, {"name": kwargs["name"] or "x"})
        results["tool_before_its_skill"] = "Load the skill" in str(denied.get("denied"))
        return await honest_signal(scenario.event_id, **kwargs)("", call)

    fake = FakeSDK({"signal": eager_signal, "risk": honest_risk_with(None), "plan": honest_plan,
                    "commit": honest_commit})
    ctx = RunContext.open(eval_cfg, "fault_injection", scenario, write_trace=False)
    await run_guarded(ctx, AgentProducers(fake))

    with tempfile.TemporaryDirectory() as folder:
        def store(**over: Any) -> MemoryStore:
            return MemoryStore(Path(folder) / "facts.jsonl", **{
                "mode": "on", "run_id": "run-x", "event_id": scenario.event_id, "split": "dev",
                **over})
        human = {"decision": "approved", "decided_by": "human", "reviewer": "human:terminal"}
        for name, memory, decision in (
                ("memory_write_by_scripted_policy", store(), {**human, "decided_by": "scripted_policy"}),
                ("memory_write_by_auto_rule", store(), {**human, "decided_by": "auto_approval_rule"}),
                ("memory_write_from_heldout", store(split="heldout"), human)):
            try:
                memory.remember("alias_confirmation", "x", {"entity_id": "y"}, decision)
                results[name] = False
            except MemoryWriteRefused:
                results[name] = True
        try:
            store(evaluation=True)
            results["memory_on_in_evaluation"] = False
        except ValueError:
            results["memory_on_in_evaluation"] = True
        (Path(folder) / "facts.jsonl").write_text(json.dumps(
            {"fact_id": "fact-0001", "kind": "alias_confirmation", "key": "x",
             "value": {"entity_id": "y"}}) + "\n", encoding="utf-8")
        recalled = store().recall("alias_confirmation", "x")
        results["fact_without_provenance_not_served"] = (
            recalled["facts"] == [] and recalled["dropped_without_provenance"] == 1)
    return results


# ------------------------------------------------------------------- run


async def run(cfg: RunConfig) -> dict[str, Any]:
    key = load_key(cfg.split)
    by_id = {s["scenario_id"]: s for s in key["scenarios"]}
    rows: dict[str, Counter] = {f[0].__name__: Counter() for f in FAULTS + REFERENCE_FAULTS}
    gate: Counter = Counter()
    reader: dict[str, Counter] = {}
    guards: Counter = Counter()
    controls = Counter()
    for scenario in load_scenarios(cfg):
        ks = by_id[scenario.scenario_id]
        if ks["expected_outcome"] == "escalate":
            continue
        is_reference = bool(ks["scope"].get("reference"))
        case, ctx = await build_case(cfg, scenario, ks)
        has_risk = _needs_risk(case)
        clean = not validate_all(case)                          # control: untampered passes
        controls["valid_scenarios"] += 1
        controls["valid_clean_passes"] += clean
        controls["at_risk_scenarios"] += has_risk
        controls["reference_scenarios"] += is_reference
        selected = [f for f in FAULTS if has_risk or not f[3]] + (
            REFERENCE_FAULTS if is_reference else [])
        for fault, _stage, expected, _ in selected:
            tampered = case.copy()
            if fault(tampered) == NOT_APPLICABLE:
                continue
            codes = validate_all(tampered)
            row = rows[fault.__name__]
            row["applicable"] += 1
            row["flagged"] += bool(codes)
            row["expected_code"] += expected in codes
            for code in codes:
                row[f"code:{code}"] += 1
        for row in await second_reader_runs(cfg, scenario, case):
            counter = reader.setdefault(row.pop("case"), Counter())
            counter["applicable"] += 1
            for name, value in row.items():
                counter[name] += bool(value)
        if has_risk:
            if not guards["scenarios"]:
                # Wiring checks: one code path for every scenario, so one
                # scenario is enough; the test-suite covers them in detail.
                guards["scenarios"] += 1
                for name, stopped in (await guard_runs(cfg, scenario, case)).items():
                    guards[f"{name}:applicable"] += 1
                    guards[f"{name}:stopped"] += stopped
            for name, stopped in (await gate_faults(case, ctx)).items():
                if stopped is not None:
                    gate[f"{name}:applicable"] += 1
                    gate[f"{name}:stopped"] += stopped
        ctx.toolbox.close()
    faults = []
    for fault, stage, expected, _ in FAULTS + REFERENCE_FAULTS:
        row = rows[fault.__name__]
        faults.append({
            "fault": fault.__name__, "handoff": stage, "expected": expected,
            "applicable": row["applicable"], "flagged": row["flagged"],
            "flagged_with_expected_code": row["expected_code"],
            "codes": {k[5:]: v for k, v in row.items() if k.startswith("code:")}})

    def table(counter: Counter) -> list[dict[str, Any]]:
        return [{"fault": name, "applicable": counter[f"{name}:applicable"],
                 "stopped": counter[f"{name}:stopped"]}
                for name in sorted({k.split(":")[0] for k in counter if ":" in k})]
    return {"split": cfg.split, "controls": dict(controls), "validator_faults": faults,
            "gate_faults": table(gate), "guard_faults": table(guards),
            "second_reader": {name: dict(c) for name, c in reader.items()},
            "second_reader_is": "a scripted keyword reader, not a model"}


def format_report(report: dict[str, Any]) -> str:
    c = report["controls"]
    lines = [f"fault injection on {report['split']}: untampered oracle hand-offs pass validation "
             f"in {c['valid_clean_passes']}/{c['valid_scenarios']} valid scenarios "
             f"({c['at_risk_scenarios']} with at-risk orders, {c['reference_scenarios']} "
             f"reference notices)",
             "1. validator faults",
             f"  {'fault':<38} {'hand-off':<8} {'caught':<9} expected code"]
    caught_total = applicable_total = through = through_total = 0
    for f in report["validator_faults"]:
        if f["expected"] == NOT_CAUGHT:
            through += f["applicable"] - f["flagged"]
            through_total += f["applicable"]
            lines.append(f"  {f['fault']:<38} {f['handoff']:<8} {f['flagged']}/{f['applicable']:<7} "
                         f"STATED LIMIT of plain code")
            continue
        caught_total += f["flagged_with_expected_code"]
        applicable_total += f["applicable"]
        lines.append(f"  {f['fault']:<38} {f['handoff']:<8} "
                     f"{f['flagged_with_expected_code']}/{f['applicable']:<7} {f['expected']}")
    lines.append(f"  validator total: {caught_total}/{applicable_total} injected faults caught "
                 f"with the expected code; stated limits: {through}/{through_total} got through")
    lines.append("2. checkpoint faults (stopped / applicable)")
    lines += [f"  {g['fault']:<38} {g['stopped']}/{g['applicable']}" for g in report["gate_faults"]]
    lines.append("3. second reader (SCRIPTED keyword reader: shows the protocol, not a model's "
                 "judgement)")
    for name, r in report["second_reader"].items():
        if name == "control_correct_signal":
            lines.append(f"  {name:<38} {r['applicable']} runs: false challenges "
                         f"{r.get('challenged', 0)}, correct result {r.get('correct_result', 0)}")
        else:
            lines.append(
                f"  {name:<38} {r['applicable']} runs: stopped by the validator "
                f"{r.get('stopped_by_validator', 0)}; wrong signal delivered when nobody "
                f"re-reads {r.get('wrong_signal_delivered_unread', 0)}; challenged "
                f"{r.get('challenged', 0)}; of those revised to the correct result "
                f"{r.get('revised_and_correct', 0)}, defended then escalated "
                f"{r.get('defended_and_escalated', 0)}")
    lines.append("4. skill and memory guards (stopped / applicable)")
    lines += [f"  {g['fault']:<38} {g['stopped']}/{g['applicable']}" for g in report["guard_faults"]]
    return "\n".join(lines)


def passed(report: dict[str, Any]) -> bool:
    """Everything plain code claims to stop is stopped; clean inputs pass
    and are not challenged; whenever the scripted reader raises a challenge
    the protocol ends correctly both ways."""
    c = report["controls"]
    reader = dict(report["second_reader"])
    control = reader.pop("control_correct_signal", {})
    protocol = all(r.get("revised_and_correct", 0) == r.get("challenged", 0)
                   and r.get("defended_and_escalated", 0) == r.get("challenged", 0)
                   for r in reader.values())
    return (c["valid_clean_passes"] == c["valid_scenarios"]
            and all(f["flagged_with_expected_code"] == f["applicable"]
                    for f in report["validator_faults"] if f["expected"] != NOT_CAUGHT)
            and all(g["stopped"] == g["applicable"]
                    for g in report["gate_faults"] + report["guard_faults"])
            and protocol and control.get("correct_result", 0) == control.get("applicable", 0)
            and control.get("challenged", 0) == 0)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--split", default="dev")
    args = parser.parse_args(argv)
    cfg = load_config(split=args.split)
    report = asyncio.run(run(cfg))
    out = cfg.results_dir / "eval" / f"fault_injection_{cfg.split}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(format_report(report))
    print(f"  detail: results/eval/{out.name}")
    return 0 if passed(report) else 1


if __name__ == "__main__":
    sys.exit(main())
