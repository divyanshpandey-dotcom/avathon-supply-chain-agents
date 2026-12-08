"""Hand-off payloads assembled by plain code from the same granular tools.

Used where no model is involved: the rule baseline, the oracle (in
``eval/``), the fault-injection harness and the tests. It goes through
``Toolbox.call`` exactly as an agent would, so the evidence ledger, the
validator and the approval gate see the same kind of run.
"""

from __future__ import annotations

from typing import Any

from scm import logic

from scm_agents import validator
from scm_agents.schemas import (
    DelayClaim, EntityClaim, EntityReference, Escalation, OrderRef, OtherDuration, PlanPayload,
    Recommendation, RiskAssessment, RiskPayload, Scope, SignalPayload,
)
from scm_agents.toolbox import (
    ASSESS_ORDER_RISK, FIND_AFFECTED_ORDERS, GET_MITIGATION_OPTIONS, LOOKUP_ORDER_SUPPLIER,
    LOOKUP_SHIPMENT_SUPPLIER, LOOKUP_SKU_PRIMARY_SUPPLIER, LOOKUP_SUPPLIER_PORT, REFERENCE_TOOLS,
    RESOLVE_ENTITY, Toolbox,
)

_REFERENCE_ARG = {LOOKUP_ORDER_SUPPLIER: "po_id", LOOKUP_SHIPMENT_SUPPLIER: "shipment_id",
                  LOOKUP_SKU_PRIMARY_SUPPLIER: "sku_id"}


def resolve_reference(toolbox: Toolbox, kind: str, value: str) -> dict[str, Any]:
    """Turn a reference into its entity through the lookup tool for ``kind``.

    Returns the lookup's tool payload (``ok`` true: ``result`` carries
    ``entity_type`` / ``entity_id``; ``ok`` false: the typed error). For
    ``port_of_supplier`` the supplier's name is resolved first; a name that
    does not match exactly one supplier comes back as
    ``{"ok": False, "status": <ambiguous|unknown>}``.
    """
    tool = REFERENCE_TOOLS[kind]
    if tool != LOOKUP_SUPPLIER_PORT:
        return toolbox.call(tool, {_REFERENCE_ARG[tool]: value})
    named = toolbox.call(RESOLVE_ENTITY, {"name": value, "entity_type": "supplier"})
    if not named["ok"]:
        return named
    if named["result"]["status"] != "matched":
        return {"ok": False, "status": named["result"]["status"], "category": "not_found",
                "message": f"{value!r} resolves as {named['result']['status']}"}
    return toolbox.call(tool, {"supplier_id": named["result"]["entity_id"]})


def escalated_signal(event_id: str, code: str, detail: str) -> SignalPayload:
    return SignalPayload(status="escalate", escalation=Escalation(code=code, detail=detail),
                         event_id=event_id, summary=detail)


def build_signal(toolbox: Toolbox, *, name: str | None, delay_days: int | None, quote: str,
                 basis: str = "stated_days", delay_evidence_id: str | None = None,
                 entity_type: str | None = None,
                 reference: dict[str, str] | None = None,
                 other_durations: list[dict[str, str]] | None = None) -> SignalPayload:
    """Resolve ``name`` (or the ``reference`` ``{"kind", "value"}``), look up
    the entity's orders, and state the delay. ``name`` must be the name as
    the notice writes it; ``other_durations`` are ``{"quote", "role"}``."""
    event_id = toolbox.event_id
    if reference:
        resolved = resolve_reference(toolbox, reference["kind"], reference["value"])
        if not resolved["ok"]:
            if resolved.get("category") == "not_found":
                code = ("ambiguous_entity" if resolved.get("status") == "ambiguous"
                        else "unknown_entity")
                return escalated_signal(event_id, code, resolved["message"])
            return escalated_signal(event_id, "tool_failure", resolved["message"])
        hit, name = resolved["result"], reference["value"]
    else:
        if not name:
            return escalated_signal(event_id, "unknown_entity",
                                    "no known entity found in the notice")
        args: dict[str, Any] = {"name": name}
        if entity_type:
            args["entity_type"] = entity_type
        resolved = toolbox.call(RESOLVE_ENTITY, args)
        if not resolved["ok"]:
            return escalated_signal(event_id, "tool_failure", resolved["message"])
        hit = resolved["result"]
        if hit["status"] != "matched":
            code = "ambiguous_entity" if hit["status"] == "ambiguous" else "unknown_entity"
            return escalated_signal(event_id, code, f"{name!r} resolves as {hit['status']}")
    if delay_days is None:
        return escalated_signal(event_id, "no_delay_stated",
                                "no single usable delay could be read from the notice")
    orders = toolbox.call(FIND_AFFECTED_ORDERS, {"entity_type": hit["entity_type"],
                                                 "entity_id": hit["entity_id"]})
    if not orders["ok"]:
        return escalated_signal(event_id, "tool_failure", orders["message"])
    return SignalPayload(
        status="ok", event_id=event_id,
        entity=EntityClaim(name_as_written=name, entity_type=hit["entity_type"],
                           entity_id=hit["entity_id"], evidence_id=resolved["evidence_id"],
                           reference=EntityReference(**reference) if reference else None),
        delay=DelayClaim(delay_days=delay_days, quote=quote, basis=basis,
                         evidence_id=delay_evidence_id,
                         other_durations=[OtherDuration(**o) for o in other_durations or []]),
        affected_orders=[OrderRef(po_id=o["po_id"], sku_id=o["sku_id"],
                                  supplier_id=o["supplier_id"])
                         for o in orders["result"]["orders"]],
        orders_evidence_id=orders["evidence_id"],
        summary=f"{hit['entity_type']} {hit['entity_id']} delayed {delay_days} days; "
                f"{len(orders['result']['orders'])} open orders exposed.")


def risk_reasoning(r: dict[str, Any]) -> str:
    """Why one order is, or is not, a stock-out, from the tool's own values."""
    if r["at_risk"]:
        return (f"Stock of {r['sku_id']} runs out on {r['stockout_date']} and the delayed "
                f"delivery lands on {r['new_eta']}: {r['days_short']} days without stock.")
    return (f"Stock of {r['sku_id']} lasts until {r['stockout_date']}; the delayed delivery "
            f"lands on {r['new_eta']}, {r['spare_days']} days to spare.")


def build_risk(toolbox: Toolbox, signal: SignalPayload) -> RiskPayload:
    scope = Scope(entity_type=signal.entity.entity_type, entity_id=signal.entity.entity_id,
                  delay_days=signal.delay.delay_days)
    assessments = []
    for order in signal.affected_orders:
        out = toolbox.call(ASSESS_ORDER_RISK, {"po_id": order.po_id, **scope.model_dump()})
        if not out["ok"]:
            return RiskPayload(status="escalate", scope=scope, summary=out["message"],
                               escalation=Escalation(code="tool_failure", detail=out["message"]))
        r = out["result"]
        assessments.append(RiskAssessment(
            po_id=r["po_id"], sku_id=r["sku_id"], at_risk=r["at_risk"], severity=r["severity"],
            stockout_date=r["stockout_date"], new_eta=r["new_eta"], days_short=r["days_short"],
            spare_days=r["spare_days"], evidence_id=out["evidence_id"],
            reasoning=risk_reasoning(r)))
    n = sum(a.at_risk for a in assessments)
    return RiskPayload(status="ok", scope=scope, assessments=assessments,
                       summary=f"{n} of {len(assessments)} exposed orders are at risk.")


def _why_not(best: dict[str, Any], other: dict[str, Any]) -> str:
    extra = round(other["total_cost"] - best["total_cost"], 2)
    if extra > 0:
        return f"total cost is {extra:,.2f} higher ({other['total_cost']:,.2f})"
    if other["arrival_date"] != best["arrival_date"]:
        return f"same total cost but arrives later ({other['arrival_date']})"
    return "same total cost and arrival; loses the tie-break of the option rule"


def choose(options_result: dict[str, Any], assessment: dict[str, Any]) -> dict[str, Any]:
    """The ``Recommendation`` fields (minus ``evidence_id``) for one at-risk
    order, chosen under rule 8 from an unranked options result, with every
    other option accounted for and a brief for the reviewer."""
    options = options_result["options"]
    best = validator.best_offered(options)
    key = (best["option"], best["supplier_id"])
    others = [o for o in options if (o["option"], o["supplier_id"]) != key]
    wait = next((o for o in options if o["option"] == "wait"), best)
    rationale = (f"{best['option']} via {best['supplier_id']}: action cost "
                 f"{best['action_cost']:,.2f}, total cost {best['total_cost']:,.2f}, arrives "
                 f"{best['arrival_date']}, {best['residual_shortage_days']} days of shortage "
                 f"remain. It has the lowest total cost of the {len(options)} options.")
    brief = (f"{assessment['sku_id']} runs out on {assessment['stockout_date']}; the delayed "
             f"delivery of {assessment['po_id']} lands on {assessment['new_eta']}, "
             f"{assessment['days_short']} days short. Proposed: {best['option']} via "
             f"{best['supplier_id']} for {best['action_cost']:,.2f}, arriving "
             f"{best['arrival_date']}. If this is rejected and nothing else is done, the "
             f"shortage lasts {wait['residual_shortage_days']} days (estimated cost "
             f"{wait['total_cost']:,.2f}).")
    return {
        "po_id": assessment["po_id"], "sku_id": assessment["sku_id"],
        **{k: best[k] for k in ("option", "supplier_id", "action_cost", "total_cost",
                                "arrival_date", "residual_shortage_days")},
        "rationale": rationale, "approval_brief": brief,
        "alternatives_considered": [
            {"option": o["option"], "supplier_id": o["supplier_id"],
             "total_cost": o["total_cost"], "why_not": _why_not(best, o)} for o in others]}


def build_plan(toolbox: Toolbox, risk: RiskPayload) -> PlanPayload:
    recommendations = []
    for a in risk.assessments:
        if not a.at_risk:
            continue
        out = toolbox.call(GET_MITIGATION_OPTIONS, {"po_id": a.po_id, **risk.scope.model_dump()})
        if not out["ok"]:
            return PlanPayload(status="escalate", proposed_outcome="escalate",
                               summary=out["message"],
                               escalation=Escalation(code="tool_failure", detail=out["message"]))
        recommendations.append(Recommendation(
            **choose(out["result"], a.model_dump()), evidence_id=out["evidence_id"]))
    outcome = logic.event_outcome(len(risk.assessments), len(recommendations))
    return PlanPayload(status="ok", proposed_outcome=outcome, recommendations=recommendations,
                       summary=f"{outcome}: {len(recommendations)} recommendations.")
