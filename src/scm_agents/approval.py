"""The checkpoint on ``submit_action``: validated-plan binding, the cost
rule, and the human review.

The gate is the SDK's ``can_use_tool`` permission callback: ``submit_action``
is deliberately left out of ``allowed_tools``, so every call to it reaches
this callback before the tool runs (the read-only tools are pre-approved and
never do). The callback may stay pending for as long as the human needs; that
wait is not counted against the session's wall-clock limit.

What happens to one proposed action, in order:

1. **System refusal** (``decided_by: system_refusal``): the order is unknown,
   no plan has been validated, the order already has a decision, or the
   submitted (option, supplier) is not the validated plan's. Nothing a model
   says can get past this; only a reviewer's override changes the option.
2. **Auto-approval rule** (``decided_by: auto_approval_rule``): action cost at
   or below the threshold.
3. Otherwise an ``approval_request`` is traced with a **review packet** and
   a reviewer decides approve / override (another offered option) / reject:
   ``decided_by: human`` at the terminal, or ``decided_by: scripted_policy``
   in batch runs. A scripted decision is never called human anywhere: not in
   the decision record, not in the trace's agent column, not in the message
   the model receives.

Costs and options shown to the reviewer are never the model's figures: they
come from the evidence record the validated plan cited. The packet's prose
(rationale, approval brief, stock-out reasoning) IS the model's and is
labelled so.

Only a ``human`` decision may add to the cross-run memory (``memory.py``).
"""

from __future__ import annotations

import asyncio
import time
from typing import Any, Callable

from claude_agent_sdk.types import PermissionResultAllow, PermissionResultDeny, ToolPermissionContext

from scm_agents.config import AUTO_APPROVAL_RULE, HUMAN, SCRIPTED_POLICY, SYSTEM
from scm_agents.memory import HUMAN_REVIEWER_ID, MemoryWriteRefused
from scm_agents.toolbox import PROPOSE_PLAN, SUBMIT_ACTION, Toolbox, bare_name
from scm_agents.trace import TraceWriter

SCRIPTED_POLICIES = ("approve", "reject", "override_wait")
#: ``decided_by`` value -> the name the decision is traced under.
DECIDER_AGENT = {"human": HUMAN, "scripted_policy": SCRIPTED_POLICY,
                 "auto_approval_rule": AUTO_APPROVAL_RULE, "system_refusal": SYSTEM}
_DENIAL = {
    "human": "A human reviewer rejected this action.",
    "scripted_policy": "The scripted review policy (not a person) rejected this action.",
}


class ApprovalGate:
    def __init__(self, toolbox: Toolbox, trace: TraceWriter, *, threshold: float,
                 mode: str = "scripted", policy: str = "approve",
                 input_fn: Callable[[str], str] = input,
                 print_fn: Callable[[str], None] = print) -> None:
        if policy not in SCRIPTED_POLICIES:
            raise ValueError(f"reviewer policy must be one of {SCRIPTED_POLICIES}")
        self.toolbox, self.trace = toolbox, trace
        self.threshold, self.mode, self.policy = threshold, mode, policy
        self._input, self._print = input_fn, print_fn
        #: Validated hand-offs the review packet is built from; set by the
        #: orchestrator before the commit step.
        self.context: dict[str, Any] = {}
        #: Seconds spent waiting for a human in the session now running.
        self.human_wait_s = 0.0
        self._waiting_since: float | None = None

    def waited(self) -> float:
        """Human wait so far, including a prompt that is still open."""
        open_wait = time.monotonic() - self._waiting_since if self._waiting_since else 0.0
        return self.human_wait_s + open_wait

    # -------------------------------------------------------------- core

    def _refuse(self, po_id: Any, reason: str) -> dict[str, Any]:
        decision = {"po_id": po_id, "decision": "refused", "reason": reason,
                    "decided_by": "system_refusal", "reviewer": "system"}
        self.trace.emit("approval_decision", SYSTEM, **decision)
        return decision

    async def review(self, po_id: Any, option: Any, supplier_id: Any) -> dict[str, Any]:
        """Decide one proposed action. Returns the decision record; when the
        action may proceed it is also stored in ``toolbox.approvals``."""
        problem = (self.toolbox.authorization_problem(po_id)
                   or self.toolbox.differs_from_plan(po_id, option, supplier_id))
        offered = None if problem else self.toolbox.offered_option(po_id, option, supplier_id)
        if problem is None and offered is None:
            problem = (f"{option} with {supplier_id} for {po_id} is not among the options the "
                       f"validated plan's evidence offers")
        if problem:
            return self._refuse(po_id, problem)

        po, cost = offered["po_id"], offered["action_cost"]
        proposed = _pick(offered)
        base = {"po_id": po, "proposed": proposed, "threshold": self.threshold}
        if cost <= self.threshold:
            decision = {**base, "decision": "auto_approved", "final": proposed,
                        "decided_by": "auto_approval_rule",
                        "reviewer": "rule:action_cost_at_or_below_threshold"}
        else:
            options = [_pick(o) | {"residual_shortage_days": o["residual_shortage_days"]}
                       for o in self.toolbox.offered_options(po)]
            packet = self.review_packet(po, options)
            self.trace.emit("approval_request", SYSTEM, status="pending", mode=self.mode,
                            packet=packet, **base)
            if self.mode == "interactive":
                choice = await self._ask(po, proposed, options, packet)
                decision = {**base, **choice}
                if choice["decided_by"] == "human":
                    decision["reviewer"] = HUMAN_REVIEWER_ID
            else:
                decision = {**base, **self._scripted(proposed, options),
                            "decided_by": "scripted_policy",
                            "reviewer": f"scripted_policy:{self.policy}"}
        self.trace.emit("approval_decision", DECIDER_AGENT[decision["decided_by"]], **decision)
        if decision["decision"] == "refused":
            return decision
        self.toolbox.approvals[po] = decision
        if decision["decision"] == "rejected":
            self.toolbox.record_rejection(po, decision)
        self._remember(po, decision)
        return decision

    def _scripted(self, proposed: dict[str, Any], options: list[dict[str, Any]]) -> dict[str, Any]:
        if self.policy == "reject":
            return {"decision": "rejected", "final": None}
        if self.policy == "override_wait":
            wait = _pick(next(o for o in options if o["option"] == "wait"))
            same = _key(wait) == _key(proposed)
            return {"decision": "approved" if same else "overridden", "final": wait}
        return {"decision": "approved", "final": proposed}

    # ------------------------------------------------------ review packet

    def review_packet(self, po: str, options: list[dict[str, Any]]) -> dict[str, Any]:
        """Everything the reviewer decides from. ``from_tools`` values were
        read from the database / evidence ledger by this process;
        ``from_agents`` values are the agents' own words."""
        signal, risk, plan = (self.context.get(k) for k in ("signal", "risk", "plan"))
        packet: dict[str, Any] = {"po_id": po, "from_tools": {
            "notice_text": self.toolbox.notice_text(), "options": options}, "from_agents": {}}
        said = packet["from_agents"]
        if signal is not None and signal.status == "ok":
            said["entity"] = signal.entity.model_dump()
            said["delay"] = signal.delay.model_dump()
        assessment = next((a for a in getattr(risk, "assessments", []) if a.po_id == po), None)
        if assessment is not None:
            said["stock_out"] = assessment.model_dump()
        rec = next((r for r in getattr(plan, "recommendations", []) if r.po_id == po), None)
        if rec is not None:
            said["rationale"], said["approval_brief"] = rec.rationale, rec.approval_brief
            said["alternatives_considered"] = [a.model_dump() for a in rec.alternatives_considered]
        return packet

    @staticmethod
    def render_packet(packet: dict[str, Any], proposed: dict[str, Any],
                      threshold: float) -> str:
        tools, said = packet["from_tools"], packet["from_agents"]
        lines = ["", "=" * 78, f"APPROVAL NEEDED  order {packet['po_id']}", "",
                 "NOTICE (as received):", f"  {tools['notice_text']}", ""]
        if "entity" in said:
            e, d = said["entity"], said["delay"]
            how = (f"via {e['reference']['kind']} {e['reference']['value']!r}" if e["reference"]
                   else "named in the notice")
            lines += ["WHAT THE AGENTS READ (their claims; evidence ids are checked by code):",
                      f"  affected: {e['entity_type']} {e['entity_id']}  written as "
                      f"{e['name_as_written']!r}, {how}  [{e['evidence_id']}]",
                      f"  delay:    {d['delay_days']} days ({d['basis']})  quoted: {d['quote']!r}"]
            lines += [f"  other duration in the notice: {o['quote']!r} = {o['role']}"
                      + (f" ({o['note']})" if o["note"] else "") for o in d["other_durations"]]
        if "stock_out" in said:
            a = said["stock_out"]
            lines += ["", "WHY THIS ORDER IS AT RISK:",
                      f"  stock runs out {a['stockout_date']}; delayed delivery {a['new_eta']}; "
                      f"{a['days_short']} days short; severity {a['severity']}  [{a['evidence_id']}]"]
            if a["reasoning"]:
                lines.append(f"  assessor: {a['reasoning']}")
        lines += ["", f"PROPOSED: {proposed['option']} via {proposed['supplier_id']}  action cost "
                      f"{proposed['action_cost']:,.2f}  (threshold {threshold:,.2f})"]
        for label in ("approval_brief", "rationale"):
            if said.get(label):
                lines.append(f"  planner's {label.replace('_', ' ')}: {said[label]}")
        why = {(a["option"], a["supplier_id"]): a["why_not"]
               for a in said.get("alternatives_considered", [])}
        lines += ["", "ALL OPTIONS (figures from the options tool; listing order, no preference):"]
        for n, o in enumerate(tools["options"], start=1):
            mark = "  <- proposed" if _key(o) == _key(proposed) else ""
            lines.append(f"  [{n}] {o['option']:<18} {o['supplier_id']:<8} "
                         f"action {o['action_cost']:>12,.2f}  total {o['total_cost']:>12,.2f}  "
                         f"arrives {o['arrival_date']}  short {o['residual_shortage_days']}d{mark}")
            if _key(o) in why:
                lines.append(f"        planner: not chosen because {why[_key(o)]}")
        lines += ["", "  a = approve   o <n> = replace with option n   r = reject"]
        return "\n".join(lines)

    async def _ask(self, po: str, proposed: dict[str, Any], options: list[dict[str, Any]],
                   packet: dict[str, Any]) -> dict[str, Any]:
        self._print(self.render_packet(packet, proposed, self.threshold))
        self._waiting_since = time.monotonic()
        try:
            while True:
                try:
                    answer = (await asyncio.to_thread(self._input, "decision> ")).strip().lower()
                except (EOFError, KeyboardInterrupt):
                    # No reviewer is there. That is not a human rejection.
                    return {"decision": "refused", "decided_by": "system_refusal",
                            "reviewer": "system", "final": None,
                            "reason": "no reviewer input was available (end of input); the "
                                      "action was not decided by anyone"}
                if answer in ("a", "approve", "y", "yes"):
                    return {"decision": "approved", "final": proposed, "decided_by": "human"}
                if answer in ("r", "reject", "n", "no"):
                    return {"decision": "rejected", "final": None, "decided_by": "human"}
                parts = answer.split()
                if (len(parts) == 2 and parts[0] in ("o", "override") and parts[1].isdigit()
                        and 1 <= int(parts[1]) <= len(options)):
                    final = _pick(options[int(parts[1]) - 1])
                    same = _key(final) == _key(proposed)
                    return {"decision": "approved" if same else "overridden", "final": final,
                            "decided_by": "human"}
                self._print(f"  not understood: type a, r, or o <n> with n in 1..{len(options)}")
        finally:
            self.human_wait_s += time.monotonic() - self._waiting_since
            self._waiting_since = None

    # ------------------------------------------------------------ memory

    def _remember(self, po: str, decision: dict[str, Any]) -> None:
        """A human's approve / override confirms two things worth keeping.
        Anything else is not offered to the store at all; the store would
        refuse it anyway."""
        memory = self.toolbox.memory
        if (memory is None or not memory.enabled or decision.get("decided_by") != "human"
                or decision["decision"] not in ("approved", "overridden")):
            return
        signal = self.context.get("signal")
        try:
            if signal is not None and signal.status == "ok" and signal.entity.reference is None:
                memory.remember("alias_confirmation", signal.entity.name_as_written,
                                {"entity_type": signal.entity.entity_type,
                                 "entity_id": signal.entity.entity_id}, decision)
            if decision["decision"] == "overridden":
                sku = next((o["sku_id"] for o in self.toolbox.offered_options(po)), po)
                memory.remember("reviewer_override", sku,
                                {"po_id": po, "proposed": decision["proposed"],
                                 "chosen": decision["final"]}, decision)
        except MemoryWriteRefused:
            pass        # traced by the store; a refused write never blocks the action

    # ------------------------------------------------------- SDK adapter

    async def can_use_tool(self, tool_name: str, input_data: dict[str, Any],
                           context: ToolPermissionContext
                           ) -> PermissionResultAllow | PermissionResultDeny:
        """``ClaudeAgentOptions.can_use_tool``: reached only by tools that
        are not pre-approved, i.e. ``submit_action``."""
        if bare_name(tool_name) == PROPOSE_PLAN:
            return PermissionResultAllow(updated_input=input_data)
        if bare_name(tool_name) != SUBMIT_ACTION:
            self.trace.emit("tool_denied", self.toolbox.current_agent, tool=tool_name,
                            input=input_data, reason="tool is not available to this agent")
            return PermissionResultDeny(message=f"{tool_name} is not available to this agent.")
        decision = await self.review(input_data.get("po_id"), input_data.get("option"),
                                     input_data.get("supplier_id"))
        if decision["decision"] == "refused":
            return PermissionResultDeny(
                message=f"Refused by the system: {decision['reason']}. Do not retry; report "
                        f"this order as failed.")
        if decision["decision"] == "rejected":
            return PermissionResultDeny(
                message=f"{_DENIAL[decision['decided_by']]} Do not resubmit it or another "
                        f"option for this order; report it as rejected.")
        final = decision["final"]
        return PermissionResultAllow(updated_input={
            "po_id": decision["po_id"], "option": final["option"],
            "supplier_id": final["supplier_id"]})


def _key(option: dict[str, Any]) -> tuple[str, str]:
    return option["option"], option["supplier_id"]


def _pick(option: dict[str, Any]) -> dict[str, Any]:
    return {k: option[k] for k in ("option", "supplier_id", "action_cost", "total_cost",
                                   "arrival_date")}
