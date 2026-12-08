"""The thin orchestrator: fixed order, typed hand-offs, validation, the two
feedback loops, routing.

The orchestrator decides nothing about the notice. It runs the agents in a
fixed order and carries messages between them:

* each final answer is validated against its Pydantic schema (bounded retry)
  and checked for the skills its role requires (bounded retry);
* the deterministic validator checks the hand-off against the evidence
  ledger and the notice. A rejected hand-off goes **back to its author** as a
  ``revision_request`` with the findings, ``revision_rounds`` times; only
  then is the case escalated;
* the Risk Assessor may return a ``challenge`` instead of an assessment. The
  challenge is delivered to the Signal Monitor, which replies once (revise
  or defend); the assessor then assesses, or challenges again, which
  escalates the case with both positions;
* a validated plan is bound to the action ledger (``Toolbox.authorize``) and
  committed through the checkpoint.

Every message of these exchanges is an ``AgentMessage`` in the trace. The
receiver written on a hand-off is decided after validation and routing, so
the trace never shows a message delivered to an agent that did not run.

``run_pipeline`` is written against a small ``Producers`` interface, so the
same control flow, validator, checkpoint and trace serve the three-agent
system (``AgentProducers``), the hybrid (``HybridProducers``: Signal Monitor
agent, the rest plain code) and the code-only systems (rule baseline, oracle).
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from pydantic import BaseModel, ValidationError

from scm import logic

from scm_agents import deterministic, prompts, validator
from scm_agents.approval import DECIDER_AGENT, ApprovalGate
from scm_agents.config import (
    HUMAN, MITIGATION_PLANNER, ORCHESTRATOR, PER_ITEM_TOOL_CALLS, RISK_ASSESSOR,
    SIGNAL_MAX_TOOL_CALLS, SIGNAL_MONITOR, TOOL_CALL_SLACK, VALIDATOR, RunConfig,
)
from scm_agents.memory import MemoryStore
from scm_agents.schemas import (
    AgentMessage, AgentUsage, ChallengePayload, ChallengeReplyPayload, CommitPayload,
    PlanPayload, Reading, RevisionRequestPayload, RiskPayload, RunResult, SignalPayload,
    ValidationReport, wrap,
)
from scm_agents.sdk_runner import AgentSpec, QueryFn, run_session
from scm_agents.skills import ROLE_SKILLS, required_for
from scm_agents.toolbox import READ_NOTICE, SUBMIT_ACTION, Toolbox, role_tools
from scm_agents.trace import TraceWriter


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    event_id: str


def load_scenarios(cfg: RunConfig) -> list[Scenario]:
    """Scenario id -> event id. This file holds nothing else (no answers)."""
    with open(cfg.scenarios_file, encoding="utf-8") as handle:
        return [Scenario(s["scenario_id"], s["event_id"]) for s in json.load(handle)]


@dataclass
class AgentFailure:
    """An agent could not produce a usable hand-off."""

    code: str            # agent_error | timeout | schema_invalid | step_cap | skill_not_loaded
    detail: str


def reading_of(signal: SignalPayload | None, risk: RiskPayload | None,
               plan: PlanPayload | None) -> Reading:
    ok = signal is not None and signal.status == "ok"
    return Reading(
        entity_type=signal.entity.entity_type if ok else None,
        entity_id=signal.entity.entity_id if ok else None,
        entity_reference=(signal.entity.reference.model_dump()
                          if ok and signal.entity.reference else None),
        delay_days=signal.delay.delay_days if ok else None,
        delay_basis=signal.delay.basis if ok else None,
        affected_po_ids=sorted(o.po_id for o in signal.affected_orders) if ok else None,
        at_risk_po_ids=(sorted(a.po_id for a in risk.assessments if a.at_risk)
                        if risk is not None and risk.status == "ok" else None),
        recommendations=[r.model_dump() for r in plan.recommendations] if plan else [])


@dataclass
class RunContext:
    """Per-run state shared by the orchestrator, the gate and the producers."""

    cfg: RunConfig
    system: str
    scenario: Scenario
    run_id: str
    toolbox: Toolbox
    trace: TraceWriter
    gate: ApprovalGate
    usage: dict[str, AgentUsage] = field(default_factory=dict)
    reports: list[ValidationReport] = field(default_factory=list)
    #: Delivered: hand-offs that passed validation.
    signal: SignalPayload | None = None
    risk: RiskPayload | None = None
    plan: PlanPayload | None = None
    #: Claimed: the last hand-off of each stage, validated or not.
    claimed: dict[str, Any] = field(default_factory=dict)
    interactions: dict[str, Any] = field(default_factory=lambda: {
        "revision_rounds": {"signal": 0, "risk": 0, "plan": 0}, "challenges": 0,
        "challenge_resolution": None, "skill_retries": 0, "transient_retries": 0})
    unresolved_po_ids: list[str] = field(default_factory=list)
    _seq: int = 0
    _t0: float = field(default_factory=time.monotonic)

    @classmethod
    def open(cls, cfg: RunConfig, system: str, scenario: Scenario, *,
             write_trace: bool = True, input_fn: Any = input,
             print_fn: Any = print) -> "RunContext":
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")[:-3]
        # The run id is shown to the models, so it says nothing about the
        # split or the scenario. The trace FILE name (never shown) does.
        run_id = f"run-{uuid.uuid4().hex[:12]}"
        name = f"{cfg.split}-{scenario.scenario_id}-{system}-{stamp}.jsonl"
        trace = TraceWriter(run_id, cfg.trace_dir / name if write_trace else None)
        memory = (MemoryStore(cfg.memory_file, mode=cfg.memory_mode, run_id=run_id,
                              event_id=scenario.event_id, split=cfg.split,
                              evaluation=cfg.evaluation, emit=trace.emit)
                  if cfg.memory_mode == "on" else None)
        toolbox = Toolbox(cfg.database, scenario.event_id, memory=memory)
        gate = ApprovalGate(toolbox, trace, threshold=cfg.approval_threshold,
                            mode=cfg.approval_mode, policy=cfg.reviewer_policy,
                            input_fn=input_fn, print_fn=print_fn)
        trace.emit("run_start", ORCHESTRATOR, system=system, split=cfg.split,
                   scenario_id=scenario.scenario_id, event_id=scenario.event_id,
                   approval_mode=cfg.approval_mode, approval_threshold=cfg.approval_threshold,
                   reviewer_policy=cfg.reviewer_policy if cfg.approval_mode == "scripted" else None,
                   memory_mode=cfg.memory_mode, evaluation=cfg.evaluation,
                   limits={"schema_retries": cfg.schema_retries,
                           "revision_rounds": cfg.revision_rounds,
                           "challenge_rounds": cfg.challenge_rounds,
                           "skill_retries": cfg.skill_retries,
                           "transient_retries": cfg.transient_retries,
                           "session_timeout_s": cfg.session_timeout_s},
                   models={k: v.model for k, v in cfg.agents.items()})
        return cls(cfg, system, scenario, run_id, toolbox, trace, gate)

    # ----------------------------------------------------------- helpers

    def add_usage(self, usage: AgentUsage) -> None:
        total = self.usage.setdefault(usage.agent, AgentUsage(agent=usage.agent, model=usage.model))
        for name in ("sessions", "num_turns", "tool_calls", "input_tokens", "output_tokens",
                     "cache_creation_input_tokens", "cache_read_input_tokens"):
            setattr(total, name, getattr(total, name) + getattr(usage, name))
        for name in ("cost_usd", "wall_clock_s", "api_duration_s"):
            setattr(total, name, round(getattr(total, name) + getattr(usage, name), 6))

    def handoff(self, payload: BaseModel, sender: str, receiver: str) -> AgentMessage:
        self._seq += 1
        message = wrap(payload, run_id=self.run_id, sender=sender, receiver=receiver, seq=self._seq)
        self.trace.emit("handoff", sender, message=message.model_dump(mode="json"))
        return message

    def validated(self, report: ValidationReport) -> ValidationReport:
        self.reports.append(report)
        self.trace.emit("validation", VALIDATOR, report=report.model_dump())
        return report

    def route(self, decision: str, reason: str) -> None:
        self.trace.emit("route", ORCHESTRATOR, decision=decision, reason=reason)

    def finish(self, outcome: str, *, escalation: dict[str, Any] | None = None,
               proposed: str | None = None, error: str | None = None) -> RunResult:
        path = self.trace.path
        delivered = reading_of(self.signal, self.risk, self.plan)
        result = RunResult(
            **delivered.model_dump(),
            system=self.system, split=self.cfg.split, scenario_id=self.scenario.scenario_id,
            event_id=self.scenario.event_id, run_id=self.run_id, outcome=outcome,
            proposed_outcome=proposed, escalation=escalation,
            claimed=reading_of(*(self.claimed.get(k) for k in ("signal", "risk", "plan"))),
            actions=list(self.toolbox.actions), unresolved_po_ids=self.unresolved_po_ids,
            interactions=self.interactions, validation=self.reports,
            usage=list(self.usage.values()),
            total_cost_usd=round(sum(u.cost_usd for u in self.usage.values()), 6),
            wall_clock_s=round(time.monotonic() - self._t0, 3),
            trace_file=(path.relative_to(self.cfg.results_dir).as_posix()
                        if path is not None and path.is_relative_to(self.cfg.results_dir)
                        else path.name if path is not None else None),
            error=error)
        self.trace.emit("run_end", ORCHESTRATOR, result=result.model_dump(mode="json"))
        self.trace.close()
        self.toolbox.close()
        return result


class Producers(Protocol):
    """Whatever produces the hand-offs: SDK sessions or plain code.
    ``revise`` and ``challenge_reply`` return ``None`` when the producer
    cannot do it (plain code does not negotiate)."""

    async def signal(self, ctx: RunContext) -> SignalPayload | AgentFailure: ...
    async def risk(self, ctx: RunContext, message: AgentMessage,
                   reply: AgentMessage | None = None) -> RiskPayload | AgentFailure: ...
    async def plan(self, ctx: RunContext, message: AgentMessage) -> PlanPayload | AgentFailure: ...
    async def commit(self, ctx: RunContext,
                     message: AgentMessage) -> CommitPayload | AgentFailure | None: ...
    async def revise(self, ctx: RunContext, stage: str, request: AgentMessage,
                     rejected: AgentMessage) -> Any: ...
    async def challenge_reply(self, ctx: RunContext, challenge: AgentMessage,
                              signal: AgentMessage) -> Any: ...


def agent_escalation(source: str, payload: Any) -> dict[str, Any]:
    return {"source": source, "code": payload.escalation.code,
            "detail": payload.escalation.detail}


def failure_escalation(source: str, failure: AgentFailure) -> dict[str, Any]:
    return {"source": source, "code": failure.code, "detail": failure.detail}


def validator_escalation(report: ValidationReport) -> dict[str, Any]:
    return {"source": VALIDATOR, "code": f"validation_failed:{report.stage}",
            "detail": "; ".join(f.message for f in report.errors),
            "findings": [f.code for f in report.errors], "after_revisions": report.round}


_STAGE_SENDER = {"signal": SIGNAL_MONITOR, "risk": RISK_ASSESSOR, "plan": MITIGATION_PLANNER}


async def _stage(ctx: RunContext, producers: Producers, stage: str, payload: Any, validate: Any,
                 receiver_for: Any) -> tuple[Any, AgentMessage | None, RunResult | None]:
    """Validate a hand-off; on findings send it back for a bounded number of
    revisions. Returns ``(payload, message, None)`` once it passes, or
    ``(None, None, result)`` when the run ends here."""
    sender, cfg, report = _STAGE_SENDER[stage], ctx.cfg, None
    for round_ in range(cfg.revision_rounds + 1):
        if isinstance(payload, AgentFailure):
            return None, None, ctx.finish("escalate", escalation=failure_escalation(sender, payload),
                                          error=payload.detail)
        ctx.claimed[stage] = payload
        report = validate(payload)
        report.round = round_
        if report.passed:
            message = ctx.handoff(payload, sender, receiver_for(payload))
            ctx.validated(report)
            setattr(ctx, stage, payload)
            return payload, message, None
        rejected = ctx.handoff(payload, sender, VALIDATOR)
        ctx.validated(report)
        if round_ == cfg.revision_rounds:
            break
        request = ctx.handoff(RevisionRequestPayload(
            stage=stage, round=round_ + 1, max_rounds=cfg.revision_rounds,
            rejected_message_id=rejected.message_id, findings=report.errors,
            instruction="Correct the findings and hand off again; escalate if you cannot."),
            VALIDATOR, sender)
        revised = await producers.revise(ctx, stage, request, rejected)
        if revised is None:
            ctx.route("escalate", f"{sender} cannot revise its hand-off")
            break
        ctx.interactions["revision_rounds"][stage] += 1
        payload = revised
    return None, None, ctx.finish("escalate", escalation=validator_escalation(report),
                                  proposed=getattr(payload, "proposed_outcome", None))


async def run_pipeline(ctx: RunContext, producers: Producers) -> RunResult:
    """Signal Monitor <-> Risk Assessor -> Mitigation Planner -> validator ->
    checkpoint, with a feedback loop or an escalation at every seam."""
    cfg, toolbox = ctx.cfg, ctx.toolbox

    def signal_receiver(s: SignalPayload) -> str:
        # Every valid signal goes to the Risk Assessor, even one with no
        # exposed order: "nothing is exposed" is the conclusion no later
        # number can contradict, so it is the one that most needs a second
        # reader (a wrongly resolved entity often has no open orders).
        return HUMAN if s.status == "escalate" else RISK_ASSESSOR

    def risk_receiver(r: RiskPayload) -> str:
        if r.status == "escalate":
            return HUMAN
        if r.status == "challenge":
            return ORCHESTRATOR
        idle = not any(a.at_risk for a in r.assessments) and cfg.skip_idle_agents
        return ORCHESTRATOR if idle else MITIGATION_PLANNER

    # 1. Signal Monitor ---------------------------------------------------
    signal, signal_msg, done = await _stage(
        ctx, producers, "signal", await producers.signal(ctx),
        lambda p: validator.validate_signal(p, toolbox), signal_receiver)
    if done:
        return done

    # 2. Risk Assessor, with the challenge loop ----------------------------
    reply_msg: AgentMessage | None = None
    while True:
        if signal.status == "escalate":
            return ctx.finish("escalate", proposed="escalate",
                              escalation=agent_escalation(SIGNAL_MONITOR, signal))
        current = signal
        risk, risk_msg, done = await _stage(
            ctx, producers, "risk", await producers.risk(ctx, signal_msg, reply_msg),
            lambda p: validator.validate_risk(current, p, toolbox), risk_receiver)
        if done:
            return done
        if risk.status != "challenge":
            break
        ctx.risk = None
        ctx.interactions["challenges"] += 1
        challenge_msg = ctx.handoff(ChallengePayload(
            event_id=signal.event_id, challenged_message_id=signal_msg.message_id,
            challenge=risk.challenge, summary=risk.summary), RISK_ASSESSOR,
            SIGNAL_MONITOR if ctx.interactions["challenges"] <= cfg.challenge_rounds else HUMAN)
        unresolved = {"source": RISK_ASSESSOR, "code": "unresolved_challenge",
                      "detail": risk.challenge.detail, "challenge": risk.challenge.model_dump(),
                      "reply": reply_msg.payload.reply if reply_msg else None}
        if ctx.interactions["challenges"] > cfg.challenge_rounds:
            ctx.interactions["challenge_resolution"] = "unresolved"
            return ctx.finish("escalate", escalation=unresolved)
        reply = await producers.challenge_reply(ctx, challenge_msg, signal_msg)
        if reply is None:
            ctx.interactions["challenge_resolution"] = "unresolved"
            ctx.route("escalate", "the signal's producer cannot answer a challenge")
            return ctx.finish("escalate", escalation=unresolved)
        if isinstance(reply, AgentFailure):
            return ctx.finish("escalate", escalation=failure_escalation(SIGNAL_MONITOR, reply),
                              error=reply.detail)
        reply_msg = ctx.handoff(reply, SIGNAL_MONITOR, RISK_ASSESSOR)
        ctx.interactions["challenge_resolution"] = (
            "signal_revised" if reply.stance == "revise" else "signal_defended")
        if reply.stance == "revise":
            ctx.signal = None           # the challenged signal is no longer delivered
            signal, signal_msg, done = await _stage(
                ctx, producers, "signal", reply.signal,
                lambda p: validator.validate_signal(p, toolbox), signal_receiver)
            if done:
                return done

    if risk.status == "escalate":
        return ctx.finish("escalate", proposed="escalate",
                          escalation=agent_escalation(RISK_ASSESSOR, risk))
    n_at_risk = sum(a.at_risk for a in risk.assessments)
    if n_at_risk == 0 and cfg.skip_idle_agents:
        outcome = logic.event_outcome(len(signal.affected_orders), 0)
        ctx.route("skip mitigation_planner",
                  "no exposed order is at risk: nothing to plan" if signal.affected_orders
                  else "no open order is exposed: nothing to plan")
        return ctx.finish(outcome, proposed=outcome)

    # 3. Mitigation Planner ----------------------------------------------
    plan, plan_msg, done = await _stage(
        ctx, producers, "plan", await producers.plan(ctx, risk_msg),
        lambda p: validator.validate_plan(signal, risk, p, toolbox),
        lambda p: HUMAN if p.status == "escalate" else
        MITIGATION_PLANNER if p.recommendations else ORCHESTRATOR)
    if done:
        return done
    if plan.status == "escalate":
        return ctx.finish("escalate", proposed="escalate",
                          escalation=agent_escalation(MITIGATION_PLANNER, plan))
    if not plan.recommendations:
        return ctx.finish(plan.proposed_outcome, proposed=plan.proposed_outcome)

    # 4. Checkpoint + commit (only for a validated plan) --------------------
    toolbox.authorize([r.model_dump() for r in plan.recommendations])
    ctx.gate.context = {"signal": signal, "risk": risk, "plan": plan}
    commit = await producers.commit(ctx, plan_msg)
    error = None
    if isinstance(commit, AgentFailure):
        # The session died; whatever it had already submitted stays recorded
        # and is reported. The run is marked failed either way.
        error = f"commit step failed ({commit.code}): {commit.detail}"
        ctx.trace.emit("error", MITIGATION_PLANNER, phase="commit", code=commit.code,
                       detail=commit.detail)
        commit = None
    elif commit is not None:
        ctx.handoff(commit, MITIGATION_PLANNER, ORCHESTRATOR)
    return conclude_commit(ctx, plan, commit, error)


def conclude_commit(ctx: RunContext, plan: PlanPayload, commit: CommitPayload | None,
                    error: str | None = None) -> RunResult:
    """Compare the action ledger with the validated plan and the commit
    report, and settle the outcome: every action rejected is an escalation
    (at-risk orders are left unmitigated), some rejected is ``mitigate`` with
    ``unresolved_po_ids``."""
    toolbox = ctx.toolbox
    report = ctx.validated(validator.validate_commit(plan, commit, toolbox))
    recorded = {a.po_id for a in toolbox.actions if a.status == "recorded"}
    ctx.unresolved_po_ids = sorted({r.po_id for r in plan.recommendations} - recorded)
    if not report.passed:
        return ctx.finish("escalate", proposed=plan.proposed_outcome, error=error,
                          escalation=validator_escalation(report))
    if not recorded:
        deciders = sorted({a.approval.get("decided_by", "unknown") for a in toolbox.actions})
        return ctx.finish("escalate", proposed=plan.proposed_outcome, error=error, escalation={
            "source": DECIDER_AGENT.get(deciders[0], ORCHESTRATOR) if len(deciders) == 1
            else ORCHESTRATOR,
            "code": "all_actions_rejected", "decided_by": deciders,
            "detail": f"every proposed action was rejected; {len(ctx.unresolved_po_ids)} "
                      f"at-risk orders have no mitigation: {ctx.unresolved_po_ids}"})
    return ctx.finish(plan.proposed_outcome, proposed=plan.proposed_outcome, error=error)


# ---------------------------------------------------------------- agents


async def ask_agent(ctx: RunContext, spec: AgentSpec, prompt: str,
                    query_fn: QueryFn | None) -> BaseModel | AgentFailure:
    """Run a session and return its validated hand-off. Bounded retries, each
    traced: a transport fault or timeout (only while the action ledger is
    untouched), a schema failure (with the error attached), a hand-off made
    without the skills the role requires."""
    cfg, toolbox = ctx.cfg, ctx.toolbox
    left = {"schema": cfg.schema_retries, "skill": cfg.skill_retries,
            "transient": cfg.transient_retries}
    attempt_prompt, attempt = prompt, 0
    while True:
        attempt += 1
        before = (len(toolbox.actions), len(toolbox.approvals))
        outcome = await run_session(spec, attempt_prompt, toolbox=toolbox, trace=ctx.trace,
                                    gate=ctx.gate, cfg=cfg, query_fn=query_fn)
        ctx.add_usage(outcome.usage)
        untouched = before == (len(toolbox.actions), len(toolbox.approvals))
        if outcome.step_cap_hit:
            return AgentFailure("step_cap", outcome.error or "tool-call cap reached")
        if outcome.error is not None:
            if outcome.error_kind in ("transport", "timeout") and left["transient"] and untouched:
                left["transient"] -= 1
                ctx.interactions["transient_retries"] += 1
                ctx.trace.emit("retry", ORCHESTRATOR, of_agent=spec.name, phase=spec.phase,
                               reason=outcome.error_kind, detail=outcome.error, attempt=attempt)
                continue
            return AgentFailure("timeout" if outcome.error_kind == "timeout" else "agent_error",
                                outcome.error)
        try:
            payload = spec.output_model.model_validate(outcome.structured)
        except ValidationError as exc:
            detail = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in exc.errors())
            ctx.trace.emit("schema_error", spec.name, attempt=attempt, detail=detail,
                           answer=outcome.structured)
            if not left["schema"]:
                return AgentFailure("schema_invalid", f"hand-off failed schema validation after "
                                                      f"{attempt} attempts: {detail}")
            left["schema"] -= 1
            attempt_prompt = prompt + prompts.retry_suffix(detail)
            continue
        status = getattr(getattr(payload, "signal", payload), "status", None)
        required = [s for s in required_for(spec.name, spec.phase, escalating=status == "escalate")
                    if s in spec.skills]
        missing = [s for s in required if s not in outcome.skills_loaded]
        ctx.trace.emit("skill_check", VALIDATOR, of_agent=spec.name, phase=spec.phase,
                       required=required, loaded=list(outcome.skills_loaded), missing=missing,
                       passed=not missing)
        if not missing:
            return payload
        if not left["skill"] or not untouched:
            return AgentFailure("skill_not_loaded",
                                f"{spec.name} handed off without loading {missing}")
        left["skill"] -= 1
        ctx.interactions["skill_retries"] += 1
        attempt_prompt = prompt + prompts.skill_suffix(missing)


def signal_context(ctx: RunContext) -> dict[str, Any]:
    """What the second reader is given besides the hand-off: the notice and
    every tool result the Signal Monitor obtained in this run."""
    return {"notice": ctx.toolbox.notice(), "signal_monitor_tool_results": [
        {"evidence_id": r.evidence_id, "tool": r.tool, "args": r.args, "ok": r.ok,
         "result": r.result} for r in ctx.toolbox.ledger
        if r.agent == SIGNAL_MONITOR and r.tool != READ_NOTICE]}


class AgentProducers:
    """The three-agent system: one SDK session per hand-off."""

    def __init__(self, query_fn: QueryFn | None = None) -> None:
        self.query_fn = query_fn
        self._asked: dict[str, tuple[AgentSpec, str]] = {}

    def _spec(self, ctx: RunContext, name: str, phase: str, template: str,
              output_model: type[BaseModel], cap: int) -> AgentSpec:
        role = f"{name}:commit" if phase == "commit" else name
        return AgentSpec(name=name, phase=phase,
                         system_prompt=prompts.system_prompt(template, ROLE_SKILLS[name]),
                         tool_names=role_tools(role, memory=ctx.cfg.memory_mode == "on"),
                         output_model=output_model, model=ctx.cfg.model_for(name),
                         max_tool_calls=cap, skills=ROLE_SKILLS[name])

    async def _ask(self, ctx: RunContext, stage: str, spec: AgentSpec, prompt: str) -> Any:
        self._asked[stage] = (spec, prompt)
        return await ask_agent(ctx, spec, prompt, self.query_fn)

    async def signal(self, ctx: RunContext) -> SignalPayload | AgentFailure:
        spec = self._spec(ctx, SIGNAL_MONITOR, "main", prompts.SIGNAL_MONITOR_PROMPT,
                          SignalPayload, SIGNAL_MAX_TOOL_CALLS)
        return await self._ask(ctx, "signal", spec,
                               prompts.signal_user_prompt(ctx.run_id, ctx.scenario.event_id))

    async def risk(self, ctx: RunContext, message: AgentMessage,
                   reply: AgentMessage | None = None) -> RiskPayload | AgentFailure:
        n = len(message.payload.affected_orders)
        spec = self._spec(ctx, RISK_ASSESSOR, "main", prompts.RISK_ASSESSOR_PROMPT, RiskPayload,
                          PER_ITEM_TOOL_CALLS * n + TOOL_CALL_SLACK)
        context = signal_context(ctx)
        if reply is not None:
            context["challenge_reply"] = reply.model_dump(mode="json")
        instruction = (prompts.RISK_INSTRUCTION if reply is None
                       else prompts.RISK_AFTER_REPLY_INSTRUCTION)
        return await self._ask(ctx, "risk", spec,
                               prompts.handoff_user_prompt(message, instruction, context))

    async def challenge_reply(self, ctx: RunContext, challenge: AgentMessage,
                              signal: AgentMessage) -> ChallengeReplyPayload | AgentFailure:
        spec = self._spec(ctx, SIGNAL_MONITOR, "challenge_reply", prompts.SIGNAL_MONITOR_PROMPT,
                          ChallengeReplyPayload, SIGNAL_MAX_TOOL_CALLS)
        context = {"notice": ctx.toolbox.notice(),
                   "your_handoff": signal.model_dump(mode="json")}
        return await ask_agent(ctx, spec, prompts.handoff_user_prompt(
            challenge, prompts.CHALLENGE_REPLY_INSTRUCTION, context), self.query_fn)

    async def plan(self, ctx: RunContext, message: AgentMessage) -> PlanPayload | AgentFailure:
        n = sum(a.at_risk for a in message.payload.assessments)
        spec = self._spec(ctx, MITIGATION_PLANNER, "main", prompts.MITIGATION_PLANNER_PROMPT,
                          PlanPayload, PER_ITEM_TOOL_CALLS * n + TOOL_CALL_SLACK)
        return await self._ask(ctx, "plan", spec,
                               prompts.handoff_user_prompt(message, prompts.PLAN_INSTRUCTION))

    async def revise(self, ctx: RunContext, stage: str, request: AgentMessage,
                     rejected: AgentMessage) -> Any:
        if stage not in self._asked:
            return None
        spec, prompt = self._asked[stage]
        return await ask_agent(ctx, spec, prompt + prompts.revision_suffix(request, rejected),
                               self.query_fn)

    async def commit(self, ctx: RunContext,
                     message: AgentMessage) -> CommitPayload | AgentFailure:
        n = len(message.payload.recommendations)
        spec = self._spec(ctx, MITIGATION_PLANNER, "commit", prompts.MITIGATION_PLANNER_PROMPT,
                          CommitPayload, PER_ITEM_TOOL_CALLS * n + TOOL_CALL_SLACK)
        return await ask_agent(
            ctx, spec, prompts.handoff_user_prompt(message, prompts.COMMIT_INSTRUCTION),
            self.query_fn)


class CodeProducers:
    """Risk, plan and commit by plain code over the same tools. Plain code
    does not revise or answer a challenge: those return ``None`` and the
    case is escalated."""

    async def risk(self, ctx: RunContext, message: AgentMessage,
                   reply: AgentMessage | None = None) -> RiskPayload | AgentFailure:
        return deterministic.build_risk(ctx.toolbox, message.payload)

    async def plan(self, ctx: RunContext, message: AgentMessage) -> PlanPayload | AgentFailure:
        return deterministic.build_plan(ctx.toolbox, message.payload)

    async def commit(self, ctx: RunContext, message: AgentMessage) -> None:
        for rec in message.payload.recommendations:
            decision = await ctx.gate.review(rec.po_id, rec.option, rec.supplier_id)
            if decision["decision"] in ("auto_approved", "approved", "overridden"):
                final = decision["final"]
                out = ctx.toolbox.call(SUBMIT_ACTION, {"po_id": rec.po_id, "option": final["option"],
                                                       "supplier_id": final["supplier_id"]})
                ctx.trace.emit("action", ORCHESTRATOR, result=out)
        return None

    async def revise(self, ctx: RunContext, stage: str, request: AgentMessage,
                     rejected: AgentMessage) -> None:
        return None

    async def challenge_reply(self, ctx: RunContext, challenge: AgentMessage,
                              signal: AgentMessage) -> None:
        return None


class HybridProducers(CodeProducers):
    """Ablation: the Signal Monitor is the agent; everything after it is
    plain code. Two things are removed at once: the Risk Assessor's second
    reading of the notice (no challenge) and the judgement of the later
    agents. A gap to ``agents`` therefore measures both together."""

    def __init__(self, query_fn: QueryFn | None = None) -> None:
        self._agents = AgentProducers(query_fn)

    async def signal(self, ctx: RunContext) -> SignalPayload | AgentFailure:
        return await self._agents.signal(ctx)

    async def revise(self, ctx: RunContext, stage: str, request: AgentMessage,
                     rejected: AgentMessage) -> Any:
        return await self._agents.revise(ctx, stage, request, rejected) if stage == "signal" else None


async def run_guarded(ctx: RunContext, producers: Producers) -> RunResult:
    """``run_pipeline``; a crash is an escalation with the cause recorded."""
    try:
        return await run_pipeline(ctx, producers)
    except Exception as exc:  # noqa: BLE001
        detail = f"{type(exc).__name__}: {exc}"
        ctx.trace.emit("error", ORCHESTRATOR, detail=detail)
        return ctx.finish("escalate", error=detail, escalation={
            "source": ORCHESTRATOR, "code": "internal_error", "detail": detail})


async def run_multi_agent(cfg: RunConfig, scenario: Scenario, *, query_fn: QueryFn | None = None,
                          write_trace: bool = True, input_fn: Any = input,
                          print_fn: Any = print) -> RunResult:
    ctx = RunContext.open(cfg, "agents", scenario, write_trace=write_trace,
                          input_fn=input_fn, print_fn=print_fn)
    return await run_guarded(ctx, AgentProducers(query_fn))


async def run_hybrid(cfg: RunConfig, scenario: Scenario, *, query_fn: QueryFn | None = None,
                     write_trace: bool = True, input_fn: Any = input,
                     print_fn: Any = print) -> RunResult:
    ctx = RunContext.open(cfg, "hybrid", scenario, write_trace=write_trace,
                          input_fn=input_fn, print_fn=print_fn)
    return await run_guarded(ctx, HybridProducers(query_fn))
