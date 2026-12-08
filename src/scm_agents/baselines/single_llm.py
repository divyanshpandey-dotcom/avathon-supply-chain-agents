"""Single-LLM system: one session, every tool, every skill.

It exists to answer "why several agents?" fairly. The one session gets what
the three agents get between them: the same domain tools, the same six
skills, the same operating conventions, the same validator and the same
checkpoint. Two things are necessarily different, and they are the
comparison:

* **no second reader.** Nobody re-reads the notice against the signal, so
  there is no challenge; what plain code cannot check about the reading is
  checked by no one before the human;
* **one context.** Notice, every order's risk figures and every option list
  share one window and one tool list.

So that validation and approval are enforced *before* anything is committed
(as in the pipeline) rather than after the session, the session has one extra
tool, ``propose_plan``: it declares its signal, risk and plan, the same
validator runs inside the tool call and returns the findings, and the model
may correct and declare again. ``submit_action`` is refused by the permission
callback until a declaration has passed, and then accepts exactly that plan.
The extra tool is a declaration, not information: it returns nothing the
validator would not have told an agent in a revision request.

Made comparable, and what stays unequal (README, question 1):

* **revisions**: the pipeline allows ``revision_rounds`` per stage, i.e. up
  to three corrected hand-offs in one run; the single session gets the same
  total, ``1 + 3 x revision_rounds`` declarations. Unequal: the pipeline's
  are reserved one per stage, the single session may spend all on one part;
* **wall clock**: ``SINGLE_LLM_SESSION_EQUIVALENTS`` x the per-session limit,
  because the one session does the work of the pipeline's four. Derived
  from the pipeline's shape, never measured;
* **a doubt about the reading**: the session's risk-assessment skill tells
  it to challenge a signal it does not believe. There is nobody to send the
  challenge to, so a ``challenge`` in its answer is an escalation
  (``unresolved_challenge``), never ``monitor``;
* **still unequal**: one schema retry and one skill retry redo the whole
  job rather than one stage; the call cap is sized for the largest scope
  in the database rather than for the notice at hand.
"""

from __future__ import annotations

from typing import Any

from pydantic import ValidationError

from scm import logic
from scm.tools import SupplyChainTools

from scm_agents import prompts, validator
from scm_agents.config import (
    PER_ITEM_TOOL_CALLS, REVISABLE_STAGES, SIGNAL_MAX_TOOL_CALLS, SINGLE_LLM,
    SINGLE_LLM_SESSION_EQUIVALENTS, TOOL_CALL_SLACK, VALIDATOR, RunConfig,
)
from scm_agents.orchestrator import (
    AgentFailure, RunContext, Scenario, agent_escalation, ask_agent, conclude_commit,
    failure_escalation, validator_escalation,
)
from scm_agents.schemas import (
    Finding, PlanPayload, RiskPayload, RunResult, SignalPayload, SinglePayload,
)
from scm_agents.sdk_runner import AgentSpec, QueryFn
from scm_agents.skills import ROLE_SKILLS
from scm_agents.toolbox import ActionRefused, role_tools


def largest_scope(database: Any) -> int:
    """Most open orders any single supplier, port or region has: the upper
    bound on the per-order work one notice can need."""
    with SupplyChainTools(database) as master:
        return max((len(master.find_affected_orders(e["entity_type"], e["entity_id"])["orders"])
                    for e in master.list_entities()), default=0)


class Declarations:
    """``propose_plan``: the validator, inside the session."""

    def __init__(self, ctx: RunContext) -> None:
        self.ctx, self.count = ctx, 0
        # The pipeline's allowance: one revision per stage, per round.
        self.limit = 1 + len(REVISABLE_STAGES) * ctx.cfg.revision_rounds
        self.passed: tuple[SignalPayload, RiskPayload, PlanPayload] | None = None

    def __call__(self, args: dict[str, Any]) -> dict[str, Any]:
        ctx = self.ctx
        if self.passed is not None:
            raise ActionRefused("a plan has already passed; submit it or finish")
        if self.count >= self.limit:
            raise ActionRefused(f"no declarations left (limit {self.limit}); return status "
                                f"'escalate' instead of declaring again")
        self.count += 1
        left = self.limit - self.count
        try:
            signal = SignalPayload.model_validate(args["signal"])
            risk = RiskPayload.model_validate(args["risk"])
            plan = PlanPayload.model_validate(args["plan"])
        except ValidationError as exc:
            findings = [Finding(code="schema_invalid", message=f"{'.'.join(map(str, e['loc']))}: "
                                                               f"{e['msg']}") for e in exc.errors()]
            ctx.trace.emit("declaration", VALIDATOR, round=self.count, passed=False,
                           findings=[f.model_dump() for f in findings])
            return {"passed": False, "findings": [f.model_dump() for f in findings],
                    "declarations_left": left}
        reports = [validator.validate_signal(signal, ctx.toolbox)]
        if signal.status == "ok" and reports[0].passed:
            reports.append(validator.validate_risk(signal, risk, ctx.toolbox))
            if risk.status == "ok" and reports[1].passed:
                reports.append(validator.validate_plan(signal, risk, plan, ctx.toolbox))
        for report in reports:
            report.round = self.count - 1
            ctx.validated(report)
        errors = [f for r in reports for f in r.errors]
        complete = len(reports) == 3 and plan.status == "ok"
        if not errors and complete:
            self.passed = (signal, risk, plan)
            ctx.signal, ctx.risk, ctx.plan = signal, risk, plan
            ctx.toolbox.authorize([r.model_dump() for r in plan.recommendations])
            ctx.gate.context = {"signal": signal, "risk": risk, "plan": plan}
        if self.count > 1:
            ctx.interactions["revision_rounds"]["plan"] += 1
        ctx.trace.emit("declaration", VALIDATOR, round=self.count, complete=complete,
                       passed=not errors and complete, findings=[f.model_dump() for f in errors])
        return {"passed": not errors and complete, "findings": [f.model_dump() for f in errors],
                "declarations_left": left,
                "note": "" if complete else "nothing to submit: a part escalates or is missing"}


async def run_single_llm(cfg: RunConfig, scenario: Scenario, *, query_fn: QueryFn | None = None,
                         write_trace: bool = True, input_fn: Any = input,
                         print_fn: Any = print) -> RunResult:
    ctx = RunContext.open(cfg, SINGLE_LLM, scenario, write_trace=write_trace,
                          input_fn=input_fn, print_fn=print_fn)
    try:
        return await _run(ctx, query_fn)
    except Exception as exc:  # noqa: BLE001 - a crash is an escalation, with the cause recorded
        detail = f"{type(exc).__name__}: {exc}"
        ctx.trace.emit("error", SINGLE_LLM, detail=detail)
        return ctx.finish("escalate", error=detail, escalation={
            "source": SINGLE_LLM, "code": "internal_error", "detail": detail})


async def _run(ctx: RunContext, query_fn: QueryFn | None) -> RunResult:
    cfg = ctx.cfg
    declared = Declarations(ctx)
    ctx.toolbox.plan_checker = declared
    # Cap: the notice step's cap, three per-order steps (assess, options,
    # submit) for the largest scope in the database, and the declarations.
    cap = (SIGNAL_MAX_TOOL_CALLS + 3 * PER_ITEM_TOOL_CALLS * largest_scope(cfg.database)
           + declared.limit + TOOL_CALL_SLACK)
    spec = AgentSpec(
        name=SINGLE_LLM, phase="main",
        system_prompt=prompts.system_prompt(prompts.SINGLE_LLM_PROMPT, ROLE_SKILLS[SINGLE_LLM]),
        tool_names=role_tools(SINGLE_LLM, memory=cfg.memory_mode == "on"),
        output_model=SinglePayload, model=cfg.model_for(SINGLE_LLM), max_tool_calls=cap,
        skills=ROLE_SKILLS[SINGLE_LLM], timeout_factor=SINGLE_LLM_SESSION_EQUIVALENTS)
    answer = await ask_agent(ctx, spec, prompts.single_user_prompt(ctx.run_id, ctx.scenario.event_id),
                             query_fn)
    if isinstance(answer, AgentFailure):
        if ctx.toolbox.actions and declared.passed:
            # The session died after committing something: report the ledger.
            return conclude_commit(ctx, declared.passed[2], None,
                                   error=f"session failed ({answer.code}): {answer.detail}")
        return ctx.finish("escalate", escalation=failure_escalation(SINGLE_LLM, answer),
                          error=answer.detail)

    signal, risk, plan = answer.signal, answer.risk, answer.plan
    ctx.claimed = {"signal": signal, "risk": risk, "plan": plan}
    ctx.handoff(answer.signal, SINGLE_LLM, VALIDATOR)
    if signal.status == "escalate":
        ctx.validated(validator.validate_signal(signal, ctx.toolbox))
        return ctx.finish("escalate", proposed="escalate",
                          escalation=agent_escalation(SINGLE_LLM, signal))
    if risk is not None and risk.status == "challenge":
        # The session doubts its own reading and has no one to put the
        # doubt to: that is a dispute left standing, i.e. a human's case.
        ctx.interactions["challenges"] += 1
        ctx.interactions["challenge_resolution"] = "unresolved"
        return ctx.finish("escalate", proposed="escalate", escalation={
            "source": SINGLE_LLM, "code": "unresolved_challenge",
            "detail": risk.challenge.detail, "challenge": risk.challenge.model_dump(),
            "reply": None})
    for part in (risk, plan):
        if part is not None and part.status == "escalate":
            return ctx.finish("escalate", proposed="escalate",
                              escalation=agent_escalation(SINGLE_LLM, part))
    # The final answer is checked like any hand-off; only what a declaration
    # passed was ever allowed to reach the checkpoint.
    ctx.signal = ctx.risk = ctx.plan = None
    reports = [ctx.validated(validator.validate_signal(signal, ctx.toolbox))]
    if reports[-1].passed:
        ctx.signal = signal
    if reports[-1].passed and risk is not None:
        reports.append(ctx.validated(validator.validate_risk(signal, risk, ctx.toolbox)))
        if reports[-1].passed and plan is not None:
            ctx.risk = risk
            reports.append(ctx.validated(validator.validate_plan(signal, risk, plan, ctx.toolbox)))
            if reports[-1].passed:
                ctx.plan = plan
    proposed = plan.proposed_outcome if plan is not None else None
    failed = next((r for r in reports if not r.passed), None)
    if failed is not None:
        return ctx.finish("escalate", proposed=proposed, escalation=validator_escalation(failed))
    n_orders = len(signal.affected_orders)
    n_at_risk = sum(a.at_risk for a in risk.assessments) if risk is not None else 0
    expected = logic.event_outcome(n_orders, n_at_risk)
    if (risk is None and n_orders) or (plan is None and n_at_risk):
        return ctx.finish("escalate", proposed=proposed, escalation={
            "source": VALIDATOR, "code": "incomplete_answer",
            "detail": "orders are exposed or at risk but the risk / plan part is missing"})
    if plan is None or not plan.recommendations:
        return ctx.finish(plan.proposed_outcome if plan is not None else expected,
                          proposed=proposed or expected)
    same = declared.passed is not None and (
        {(r.po_id, r.option, r.supplier_id) for r in plan.recommendations}
        == {(r.po_id, r.option, r.supplier_id) for r in declared.passed[2].recommendations})
    if not same:
        return ctx.finish("escalate", proposed=proposed, escalation={
            "source": VALIDATOR, "code": "undeclared_plan",
            "detail": "the final plan is not the plan that passed propose_plan; nothing "
                      "outside a passed declaration can be committed"})
    return conclude_commit(ctx, plan, answer.commit)
