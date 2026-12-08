"""The granular tools the agents call, bound to one run.

``Toolbox`` wraps :class:`scm.tools.SupplyChainTools` and adds:

* an **evidence ledger**: every call (successful or not) is recorded with an
  ``evidence_id`` that is returned to the model inside the result. Claims in
  hand-offs cite these ids; the validator compares claims with the recorded
  results. The ledger is written by the tool handler itself, in this
  process, so it holds what the tool really returned, independent of what a
  model later says it returned;
* **structured errors**: a failing call returns ``{"ok": false,
  "error_type", "category", "message"}`` (``scm.errors.error_payload``); it
  never raises into the SDK and is never swallowed;
* the **action ledger** behind ``submit_action``, the only tool with a side
  effect on the business. It records exactly one thing per order: the
  (option, supplier) of the plan the validator passed, or the option a
  reviewer chose instead. Anything else is refused, whoever asks;
* ``recall_confirmed_facts``, the one narrow window on the cross-run store
  of human-confirmed facts (``memory.py``); present only when memory is on.

No tool here returns the whole answer for an event: each returns one lookup
or one per-order computation, and no agent is given all of them.
``get_mitigation_options`` lists options in a fixed order with no rank: the
choice is the planner's, and the validator checks it.
"""

from __future__ import annotations

import contextlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from scm import tools as scm_tools
from scm.errors import ScmError, error_payload
from scm.tools import SupplyChainTools

from scm_agents.config import MITIGATION_PLANNER, RISK_ASSESSOR, SIGNAL_MONITOR, SINGLE_LLM
from scm_agents.memory import FACT_KINDS, MemoryStore
from scm_agents.schemas import ActionRecord

MCP_SERVER = "scm"

READ_NOTICE = "read_notice"
RESOLVE_ENTITY = "resolve_entity"
FIND_AFFECTED_ORDERS = "find_affected_orders"
DURATION_TO_DAYS = "duration_to_days"
DAYS_BETWEEN = "days_between"
SUM_DURATIONS = "sum_durations"
LOOKUP_ORDER_SUPPLIER = "lookup_order_supplier"
LOOKUP_SHIPMENT_SUPPLIER = "lookup_shipment_supplier"
LOOKUP_SKU_PRIMARY_SUPPLIER = "lookup_sku_primary_supplier"
LOOKUP_SUPPLIER_PORT = "lookup_supplier_port"
#: Reference kind (answer-key spelling) -> the one lookup tool that resolves it.
REFERENCE_TOOLS: dict[str, str] = {
    scm_tools.REF_PO: LOOKUP_ORDER_SUPPLIER,
    scm_tools.REF_SHIPMENT: LOOKUP_SHIPMENT_SUPPLIER,
    scm_tools.REF_SKU: LOOKUP_SKU_PRIMARY_SUPPLIER,
    scm_tools.REF_PORT_OF_SUPPLIER: LOOKUP_SUPPLIER_PORT,
}
_SIGNAL_TOOLS = (READ_NOTICE, RESOLVE_ENTITY, LOOKUP_ORDER_SUPPLIER, LOOKUP_SHIPMENT_SUPPLIER,
                 LOOKUP_SKU_PRIMARY_SUPPLIER, LOOKUP_SUPPLIER_PORT, FIND_AFFECTED_ORDERS,
                 DURATION_TO_DAYS, SUM_DURATIONS, DAYS_BETWEEN)
GET_STOCK_POSITION = "get_stock_position"
ASSESS_ORDER_RISK = "assess_order_risk"
GET_MITIGATION_OPTIONS = "get_mitigation_options"
SUBMIT_ACTION = "submit_action"
RECALL_FACTS = "recall_confirmed_facts"
#: Single-LLM system only: the declaration that puts the validator inside
#: the one session (see ``baselines/single_llm.py``).
PROPOSE_PLAN = "propose_plan"
APPROVED_DECISIONS = ("auto_approved", "approved", "overridden")
#: Deciders whose "overridden" may replace the validated option.
OVERRIDE_DECIDERS = ("human", "scripted_policy")

ROLE_TOOLS: dict[str, tuple[str, ...]] = {
    SIGNAL_MONITOR: _SIGNAL_TOOLS,
    RISK_ASSESSOR: (ASSESS_ORDER_RISK, GET_STOCK_POSITION),
    MITIGATION_PLANNER: (GET_MITIGATION_OPTIONS,),
    MITIGATION_PLANNER + ":commit": (SUBMIT_ACTION,),
    SINGLE_LLM: (*_SIGNAL_TOOLS, ASSESS_ORDER_RISK, GET_STOCK_POSITION, GET_MITIGATION_OPTIONS,
                 PROPOSE_PLAN, SUBMIT_ACTION),
}
#: Roles that may read the human-confirmed fact store when memory is on.
_MEMORY_READERS = (SIGNAL_MONITOR, MITIGATION_PLANNER, SINGLE_LLM)


def role_tools(role: str, *, memory: bool = False) -> tuple[str, ...]:
    """The tools one role may see (``<agent>:commit`` for the planner's
    commit turn, which gets only ``submit_action``)."""
    tools = ROLE_TOOLS[role]
    return (*tools, RECALL_FACTS) if memory and role in _MEMORY_READERS else tools


_SCOPE_PROPS = {
    "entity_type": {"type": "string", "enum": list(scm_tools.ENTITY_TYPES),
                    "description": "Type of the entity hit by the event."},
    "entity_id": {"type": "string",
                  "description": "Canonical id from resolve_entity (supplier id, port or region name)."},
    "delay_days": {"type": "integer", "description": "The event's delay in whole days."},
}


def _schema(props: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {"type": "object", "properties": props, "required": required,
            "additionalProperties": False}


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    input_schema: dict[str, Any]
    read_only: bool = True


_DURATION_ITEM = {k: {"type": "integer", "minimum": 0} for k in ("weeks", "days", "hours")}

TOOL_SPECS: dict[str, ToolSpec] = {s.name: s for s in (
    ToolSpec(READ_NOTICE,
             "Read the free text of one disruption notice. The affected entity and the delay "
             "are stated only in this text; nothing is pre-parsed.",
             _schema({"event_id": {"type": "string"}}, ["event_id"])),
    ToolSpec(RESOLVE_ENTITY,
             "Match a name as written in a notice to a supplier, port or region in the master "
             "data. Matching is exact after normalisation, never fuzzy. status is 'matched' "
             "(use entity_id), 'ambiguous' (several fit) or 'unknown' (nothing fits; "
             "similar_names are look-alikes for a human, never a match). match_kind says how "
             "it matched: 'exact', 'id', 'place', or 'prefix' (only the leading words of a "
             "supplier's name; valid only if the notice writes no longer company name).",
             _schema({"name": {"type": "string", "description": "The name exactly as written."},
                      "entity_type": {"type": "string", "enum": list(scm_tools.ENTITY_TYPES),
                                      "description": "Optional: restrict the search to one type."}},
                     ["name"])),
    ToolSpec(FIND_AFFECTED_ORDERS,
             "List the open purchase orders exposed to a disruption on one resolved entity. "
             "An entity that exists but has no open orders returns orders == [].",
             _schema({k: _SCOPE_PROPS[k] for k in ("entity_type", "entity_id")},
                     ["entity_type", "entity_id"])),
    ToolSpec(DURATION_TO_DAYS,
             "Convert ONE duration given in weeks, days and/or hours to whole days (weeks x 7 + "
             "days + hours / 24). Hours that are not a whole number of days are refused, not "
             "rounded.",
             _schema(dict(_DURATION_ITEM), ["weeks", "days", "hours"])),
    ToolSpec(SUM_DURATIONS,
             "Add two or more durations that all count towards one delay. Each item has weeks, "
             "days and hours (0 for the parts not stated).",
             _schema({"durations": {"type": "array", "minItems": 2, "items": _schema(
                 dict(_DURATION_ITEM), ["weeks", "days", "hours"])}}, ["durations"])),
    ToolSpec(LOOKUP_ORDER_SUPPLIER,
             "The supplier of one purchase order (open or delivered), returned as an entity.",
             _schema({"po_id": {"type": "string"}}, ["po_id"])),
    ToolSpec(LOOKUP_SHIPMENT_SUPPLIER,
             "The supplier of the purchase order one shipment belongs to, returned as an entity.",
             _schema({"shipment_id": {"type": "string"}}, ["shipment_id"])),
    ToolSpec(LOOKUP_SKU_PRIMARY_SUPPLIER,
             "The primary supplier of one SKU, returned as an entity.",
             _schema({"sku_id": {"type": "string"}}, ["sku_id"])),
    ToolSpec(LOOKUP_SUPPLIER_PORT,
             "The primary port of one supplier, returned as an entity of type port. Takes the "
             "supplier id that resolve_entity returned for the supplier's name.",
             _schema({"supplier_id": {"type": "string"}}, ["supplier_id"])),
    ToolSpec(DAYS_BETWEEN,
             "Whole days from start_date to end_date (ISO YYYY-MM-DD).",
             _schema({"start_date": {"type": "string"}, "end_date": {"type": "string"}},
                     ["start_date", "end_date"])),
    ToolSpec(GET_STOCK_POSITION,
             "On-hand stock, mean daily demand, criticality and projected stock-out date of one "
             "SKU. Context only: it does not know about the delay.",
             _schema({"sku_id": {"type": "string"}}, ["sku_id"])),
    ToolSpec(ASSESS_ORDER_RISK,
             "For one affected open order: the stock-out date, the delayed ETA, whether stock "
             "runs out before the delayed delivery (at_risk), days_short / spare_days and "
             "severity. Must be called with the event's own entity and delay.",
             _schema({"po_id": {"type": "string"}, **_SCOPE_PROPS},
                     ["po_id", "entity_type", "entity_id", "delay_days"])),
    ToolSpec(GET_MITIGATION_OPTIONS,
             "For one at-risk order: every costed response (expedite, each eligible alternate "
             "supplier, wait) with action_cost, total_cost, arrival_date and "
             "residual_shortage_days, plus the alternates that were excluded and why. The "
             "options are listed in a fixed order that expresses no preference.",
             _schema({"po_id": {"type": "string"}, **_SCOPE_PROPS},
                     ["po_id", "entity_type", "entity_id", "delay_days"])),
    ToolSpec(SUBMIT_ACTION,
             "Commit the validated action for one order. A costly action pauses for a "
             "reviewer, who may approve it, replace it with another offered option, or reject "
             "it. Only the (option, supplier) of the validated plan is accepted; the cost is "
             "looked up by the system, you do not pass it.",
             _schema({"po_id": {"type": "string"},
                      "option": {"type": "string", "enum": ["expedite", "alternate_supplier", "wait"]},
                      "supplier_id": {"type": "string"}},
                     ["po_id", "option", "supplier_id"]),
             read_only=False),
    ToolSpec(RECALL_FACTS,
             "Read facts a human reviewer confirmed in earlier runs. kind 'alias_confirmation': "
             "key is a name as a notice wrote it. kind 'reviewer_override': key is a SKU id. "
             "Returns each fact with who confirmed it and in which run. Context only: a "
             "remembered fact is never evidence for a claim.",
             _schema({"kind": {"type": "string", "enum": list(FACT_KINDS)},
                      "key": {"type": "string"}}, ["kind", "key"])),
    ToolSpec(PROPOSE_PLAN,
             "Declare your signal, risk and plan parts for checking BEFORE you submit anything. "
             "Returns passed true, or the findings to correct. submit_action is refused until "
             "a declaration has passed, and then accepts only what that plan contains.",
             _schema({"signal": {"type": "object"}, "risk": {"type": ["object", "null"]},
                      "plan": {"type": ["object", "null"]}}, ["signal", "risk", "plan"])),
)}


def fq_name(tool: str) -> str:
    """Name the model sees for an in-process tool: ``mcp__<server>__<tool>``."""
    return f"mcp__{MCP_SERVER}__{tool}"


def bare_name(tool: str) -> str:
    prefix = f"mcp__{MCP_SERVER}__"
    return tool[len(prefix):] if tool.startswith(prefix) else tool


@dataclass
class EvidenceRecord:
    evidence_id: str
    agent: str | None
    tool: str
    args: dict[str, Any]
    ok: bool
    result: dict[str, Any]


class ActionRefused(ScmError, ValueError):
    """``submit_action`` was asked for something the run has not earned."""


@dataclass
class Toolbox:
    """Tools, evidence ledger and action ledger for one run."""

    database: str | Path
    event_id: str
    #: Set by ``enter`` while an agent's session is running.
    current_agent: str | None = None
    #: The tools of the role whose session is running (``enter``); ``None``
    #: when plain code is calling (orchestrator, baselines, harness).
    current_tools: frozenset[str] | None = None
    #: Cross-run store of human-confirmed facts; ``None`` = no memory tool.
    memory: MemoryStore | None = None
    #: Single-LLM system: runs the validator on a declared plan.
    plan_checker: Callable[[dict[str, Any]], dict[str, Any]] | None = None
    ledger: list[EvidenceRecord] = field(default_factory=list)
    actions: list[ActionRecord] = field(default_factory=list)
    #: Approval decisions keyed by canonical PO id, written by the gate.
    approvals: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The validated plan: canonical PO id -> option, supplier_id, evidence_id.
    _authorized: dict[str, dict[str, str]] | None = None

    def __post_init__(self) -> None:
        self._tools = SupplyChainTools(self.database)
        self._notice: dict[str, Any] | None = None
        self._impl: dict[str, Callable[..., dict[str, Any]]] = {
            READ_NOTICE: self._read_notice,
            RESOLVE_ENTITY: self._tools.resolve_entity,
            FIND_AFFECTED_ORDERS: self._tools.find_affected_orders,
            DURATION_TO_DAYS: scm_tools.duration_to_days,
            DAYS_BETWEEN: scm_tools.days_between,
            SUM_DURATIONS: scm_tools.sum_durations,
            LOOKUP_ORDER_SUPPLIER: self._tools.lookup_order_supplier,
            LOOKUP_SHIPMENT_SUPPLIER: self._tools.lookup_shipment_supplier,
            LOOKUP_SKU_PRIMARY_SUPPLIER: self._tools.lookup_sku_primary_supplier,
            LOOKUP_SUPPLIER_PORT: self._tools.lookup_supplier_port,
            GET_STOCK_POSITION: self._tools.get_stock_position,
            ASSESS_ORDER_RISK: self._tools.assess_order_risk,
            GET_MITIGATION_OPTIONS: self._tools.get_mitigation_options,
            SUBMIT_ACTION: self._submit_action,
            RECALL_FACTS: self._recall,
            PROPOSE_PLAN: self._propose_plan,
        }

    def close(self) -> None:
        self._tools.close()

    # ------------------------------------------------------------ calling

    def enter(self, agent: str, phase: str = "main") -> None:
        """An agent session starts: from now until ``leave`` every call is
        attributed to ``agent`` and checked against that role's tools, here,
        independently of the session's tool list, allow-list and hooks. A
        name that is not a role gets no tool at all."""
        role = f"{agent}:commit" if phase == "commit" else agent
        memory = self.memory is not None and self.memory.enabled
        self.current_agent = agent
        self.current_tools = (frozenset(role_tools(role, memory=memory))
                              if role in ROLE_TOOLS else frozenset())

    def leave(self) -> None:
        self.current_agent = self.current_tools = None

    def call(self, tool: str, args: dict[str, Any] | None) -> dict[str, Any]:
        """Run one tool; always returns a JSON-ready payload with
        ``ok``, ``tool`` and ``evidence_id``; never raises."""
        args = dict(args or {})
        evidence_id = f"ev-{len(self.ledger) + 1:04d}"
        try:
            if tool not in self._impl:
                raise ActionRefused(f"no tool named {tool!r}")
            if self.current_tools is not None and tool not in self.current_tools:
                raise ActionRefused(f"{tool} is not a tool of {self.current_agent}")
            spec = TOOL_SPECS[tool]
            unknown = set(args) - set(spec.input_schema["properties"])
            missing = [k for k in spec.input_schema["required"] if k not in args]
            if unknown or missing:
                raise ActionRefused(
                    f"{tool}: missing arguments {missing}, unexpected arguments {sorted(unknown)}")
            result = self._impl[tool](**args)
            ok = True
        except ScmError as exc:
            result, ok = error_payload(exc), False
        except Exception as exc:  # noqa: BLE001 - reported to the model, typed as internal
            result, ok = error_payload(exc), False
        self.ledger.append(EvidenceRecord(evidence_id, self.current_agent, tool, args, ok, result))
        if ok:
            return {"ok": True, "tool": tool, "evidence_id": evidence_id, "result": result}
        return {**result, "tool": tool, "evidence_id": evidence_id}

    def call_json(self, tool: str, args: dict[str, Any] | None) -> tuple[str, bool]:
        payload = self.call(tool, args)
        return json.dumps(payload), bool(payload["ok"])

    # ------------------------------------------------------------- lookup

    def evidence(self, evidence_id: str | None) -> EvidenceRecord | None:
        return next((r for r in self.ledger if r.evidence_id == evidence_id), None)

    def latest(self, tool: str, **match: Any) -> EvidenceRecord | None:
        """Most recent successful result of ``tool`` whose result has ``match``."""
        for record in reversed(self.ledger):
            if record.tool == tool and record.ok and all(
                    record.result.get(k) == v for k, v in match.items()):
                return record
        return None

    def notice(self) -> dict[str, Any]:
        """The run's notice (``event_id``, ``event_date``, ``source``,
        ``notice_text``), read straight from the database, not from a model."""
        if self._notice is None:
            self._notice = self._tools.read_notice(self.event_id)
        return self._notice

    def notice_text(self) -> str:
        return self.notice()["notice_text"]

    @contextlib.contextmanager
    def notice_reading(self, text: str):
        """Harness use (fault injection): within the block the run's notice
        reads ``text``, so that a hand-off can be validated against a notice
        the database does not contain. No agent tool reaches this."""
        original = self.notice()
        self._notice = {**original, "notice_text": text}
        try:
            yield
        finally:
            self._notice = original

    def canonical_po(self, po_id: Any) -> str | None:
        """Stored spelling of a PO id, or ``None`` when it does not exist."""
        return self._tools.canonical_po(po_id)

    def record_ids(self, reference_kind: str) -> list[str]:
        """Ids a reference of this kind could name (harness use; no agent tool)."""
        return self._tools.record_ids(reference_kind)

    def list_entities(self) -> list[dict[str, str]]:
        """Master data (for code-only producers; no agent tool exposes it)."""
        return self._tools.list_entities()

    # ------------------------------------------------- the validated plan

    def authorize(self, recommendations: list[dict[str, Any]]) -> None:
        """Called once the validator has passed a plan: these, and only
        these, (order, option, supplier) triples may be submitted, each
        priced from the evidence record the plan cited for it."""
        self._authorized = {
            r["po_id"]: {"option": r["option"], "supplier_id": r["supplier_id"],
                         "evidence_id": r["evidence_id"]} for r in recommendations}

    def planned(self, po_id: Any) -> dict[str, str] | None:
        """The validated plan's entry for an order, if there is one."""
        canonical = self.canonical_po(po_id)
        return (self._authorized or {}).get(canonical) if canonical else None

    def offered_options(self, po_id: Any) -> list[dict[str, Any]]:
        """Every option of the evidence record the VALIDATED plan cited for
        this order: the only options a reviewer can be shown or can choose.
        (Not "the latest options call": a later call with another delay or
        entity must not be able to re-price an approved action.)"""
        entry = self.planned(po_id)
        record = self.evidence(entry["evidence_id"]) if entry else None
        if record is None or record.tool != GET_MITIGATION_OPTIONS or not record.ok:
            return []
        return [{**o, "po_id": record.result["po_id"], "sku_id": record.result["sku_id"],
                 "evidence_id": record.evidence_id} for o in record.result["options"]]

    def offered_option(self, po_id: Any, option: Any, supplier_id: Any) -> dict[str, Any] | None:
        for offered in self.offered_options(po_id):
            if offered["option"] == option and str(offered["supplier_id"]).casefold() == str(
                    supplier_id).casefold():
                return offered
        return None

    def authorization_problem(self, po_id: Any) -> str | None:
        """Why ``submit_action`` for this order must be refused, if it must."""
        canonical = self.canonical_po(po_id)
        if canonical is None:
            return f"purchase order {po_id!r} does not exist"
        if self._authorized is None:
            return "no validated plan exists yet; actions cannot be submitted before validation"
        if canonical not in self._authorized:
            return f"{canonical} is not part of the validated plan"
        if any(a.po_id == canonical for a in self.actions):
            return f"an action for {canonical} was already decided in this run"
        return None

    def differs_from_plan(self, po_id: Any, option: Any, supplier_id: Any) -> str | None:
        """Message when (option, supplier) is not the validated one."""
        entry = self.planned(po_id)
        if entry is None:
            return f"{po_id} is not part of the validated plan"
        if (option, str(supplier_id).casefold()) != (entry["option"],
                                                     entry["supplier_id"].casefold()):
            return (f"{option} with {supplier_id} is not the validated plan for {po_id}, which "
                    f"is {entry['option']} with {entry['supplier_id']}")
        return None

    # -------------------------------------------------------------- tools

    def _read_notice(self, event_id: str) -> dict[str, Any]:
        notice = self._tools.read_notice(event_id)
        if notice["event_id"] != self.event_id:
            raise ActionRefused(
                f"this run is about event {self.event_id}; {notice['event_id']} is out of scope")
        return notice

    def _recall(self, kind: str, key: str) -> dict[str, Any]:
        if self.memory is None or not self.memory.enabled:
            raise ActionRefused("memory is off for this run")
        return self.memory.recall(kind, key, agent=self.current_agent)

    def _propose_plan(self, signal: Any, risk: Any, plan: Any) -> dict[str, Any]:
        if self.plan_checker is None:
            raise ActionRefused("propose_plan is not available in this system")
        return self.plan_checker({"signal": signal, "risk": risk, "plan": plan})

    def _submit_action(self, po_id: str, option: str, supplier_id: str) -> dict[str, Any]:
        problem = self.authorization_problem(po_id)
        if problem:
            raise ActionRefused(problem)
        canonical = self.canonical_po(po_id)
        approval = self.approvals.get(canonical)
        if approval is None or approval.get("decision") not in APPROVED_DECISIONS:
            raise ActionRefused(
                f"no approval decision is recorded for {canonical}; the action was not committed")
        final = approval["final"]
        if (option, str(supplier_id).casefold()) != (final["option"],
                                                     final["supplier_id"].casefold()):
            raise ActionRefused("the submitted option differs from the one that was approved")
        overridden = (approval["decision"] == "overridden"
                      and approval.get("decided_by") in OVERRIDE_DECIDERS)
        if not overridden:
            problem = self.differs_from_plan(canonical, final["option"], final["supplier_id"])
            if problem:
                raise ActionRefused(problem)
        offered = self.offered_option(canonical, final["option"], final["supplier_id"])
        if offered is None:
            raise ActionRefused(
                f"{final['option']} with {final['supplier_id']} is not among the options the "
                f"validated plan's evidence offers for {canonical}")
        record = ActionRecord(
            po_id=canonical, sku_id=offered["sku_id"], option=offered["option"],
            supplier_id=offered["supplier_id"], action_cost=offered["action_cost"],
            total_cost=offered["total_cost"], arrival_date=offered["arrival_date"],
            status="recorded", approval=approval)
        self.actions.append(record)
        return {"status": "recorded", "po_id": record.po_id, "option": record.option,
                "supplier_id": record.supplier_id, "action_cost": record.action_cost,
                "approval": approval["decision"],
                # What made the decision: human | scripted_policy | auto_approval_rule.
                "decided_by": approval.get("decided_by"),
                "replaced_by_reviewer": overridden}

    def record_rejection(self, po_id: str, approval: dict[str, Any]) -> None:
        proposed = approval.get("proposed") or {}
        offered = self.offered_option(po_id, proposed.get("option"),
                                      proposed.get("supplier_id")) or {}
        self.actions.append(ActionRecord(
            po_id=po_id, sku_id=offered.get("sku_id"), option=proposed.get("option", ""),
            supplier_id=proposed.get("supplier_id", ""), action_cost=offered.get("action_cost"),
            total_cost=offered.get("total_cost"), arrival_date=offered.get("arrival_date"),
            status="rejected", approval=approval))
