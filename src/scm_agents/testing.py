"""A stand-in for ``claude_agent_sdk.query`` so the system can be exercised
without credentials.

``FakeSDK`` is passed as ``query_fn``. For each session it plays the part of
the CLI: it emits the same message dataclasses the real SDK yields and, when
the scripted "model" calls a tool, it walks the documented permission flow
in order: ``PreToolUse`` hooks, then ``allowed_tools``, then
``can_use_tool``, then the tool handler, then ``PostToolUse`` or
``PostToolUseFailure``.

Skill loading is modelled the same way: a scripted model calls
``Skill {"skill": name}``; the fake refuses it unless ``"Skill"`` is in
``options.tools``, the name is in ``options.skills`` and the SKILL.md exists
under ``<options.cwd>/.claude/skills`` with ``"project"`` in
``options.setting_sources`` (the documented discovery rule); a successful
load fires ``PostToolUse``, which is how the real hooks learn of it.

The scripted behaviours below are honest agents; tests wrap or replace them
to inject misbehaviour. This is a test double. It proves the wiring
(options, hooks, gate, retries, validator, feedback loops, trace), not how a
real model reads a notice or whether it chooses to load a skill.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Awaitable, Callable

import jsonschema
from claude_agent_sdk import AssistantMessage, ResultMessage, SystemMessage, TextBlock, ToolUseBlock
from claude_agent_sdk.types import PermissionResultDeny, ToolPermissionContext

from scm_agents import deterministic, prompts, sdk_runner, skills
from scm_agents.config import AGENT_WORKSPACE
from scm_agents.toolbox import (
    ASSESS_ORDER_RISK, FIND_AFFECTED_ORDERS, GET_MITIGATION_OPTIONS, PROPOSE_PLAN, READ_NOTICE,
    REFERENCE_TOOLS, RESOLVE_ENTITY, SUBMIT_ACTION, fq_name,
)

CallTool = Callable[[str, dict[str, Any]], Awaitable[dict[str, Any]]]
Behaviour = Callable[[str, CallTool], Awaitable[Any]]

#: A behaviour returns this to end the stream with no result message.
NO_RESULT = object()


def _json_after(text: str, marker: str) -> Any:
    return json.JSONDecoder().raw_decode(text.split(marker, 1)[1].lstrip())[0]


def handoff_in(prompt: str) -> dict[str, Any]:
    """The envelope JSON embedded in a hand-off prompt."""
    return _json_after(prompt, prompts.HANDOFF_MARKER)


def context_in(prompt: str) -> dict[str, Any]:
    """The context JSON of a hand-off prompt (``{}`` when there is none)."""
    return _json_after(prompt, prompts.CONTEXT_MARKER) if prompts.CONTEXT_MARKER in prompt else {}


def revision_in(prompt: str) -> dict[str, Any] | None:
    """The revision request in a prompt, if it is a revision turn."""
    if prompts.REVISION_MARKER not in prompt:
        return None
    return _json_after(prompt, prompts.REVISION_MARKER)


def as_prompt(payload: dict[str, Any], context: dict[str, Any] | None = None) -> str:
    text = f"x\n\n{prompts.HANDOFF_MARKER}{json.dumps({'payload': payload})}"
    return text + (prompts.CONTEXT_MARKER + json.dumps(context) if context else "")


class FakeSDK:
    """``query_fn`` replacement. ``behaviours`` maps a role (``signal``,
    ``risk``, ``plan``, ``commit``, ``challenge_reply``, ``single``) to a
    scripted model."""

    ROLES = {("signal_monitor", "main"): "signal", ("risk_assessor", "main"): "risk",
             ("signal_monitor", "challenge_reply"): "challenge_reply",
             ("mitigation_planner", "main"): "plan", ("mitigation_planner", "commit"): "commit",
             ("single_llm", "main"): "single"}

    def __init__(self, behaviours: dict[str, Behaviour], *, cost_per_session: float = 0.01) -> None:
        self.behaviours = behaviours
        self.cost_per_session = cost_per_session
        self.sessions: list[dict[str, Any]] = []      # role, options, prompt, calls
        self._bound: tuple[Any, list[Any]] | None = None
        #: What the fake CLI says it loaded as instruction files; a test
        #: replaces it to play a session polluted from outside the workspace.
        self.instruction_files: list[dict[str, Any]] = [
            {"path": str(AGENT_WORKSPACE / "CLAUDE.md"), "type": "Project", "tokens": 0}]
        #: What the fake CLI reports as its credential source in ``init``.
        self.api_key_source = "none"
        self.environments: list[dict[str, bool]] = []   # per session: credential vars present?

        #: Skills the fake CLI puts in the model's context besides the ones
        #: ``options.skills`` names (a correct CLI adds none).
        self.stray_context_skills: list[str] = []

    async def probe_session_context(self, options: Any) -> dict[str, Any]:
        """Stand-in for ``ClaudeSDKClient.get_context_usage()``."""
        names = list(options.skills or []) + self.stray_context_skills
        return {"memoryFiles": list(self.instruction_files),
                "skills": {"totalSkills": len(skills.ALL_SKILLS), "includedSkills": len(names),
                           "skillFrontmatter": [{"name": n} for n in names]}}

    def bind_session(self, spec: Any, sdk_tools: list[Any]) -> None:
        """Called by ``run_session`` just before the query starts."""
        self._bound = (spec, sdk_tools)

    async def _hooks(self, options: Any, event: str, payload: dict[str, Any], use_id: str) -> str | None:
        """Run the hooks of ``event``; returns a denial reason, if any."""
        for matcher in options.hooks.get(event, []):
            for hook in matcher.hooks:
                out = await hook({"hook_event_name": event, "tool_use_id": use_id, **payload},
                                 use_id, {"signal": None})
                decision = (out or {}).get("hookSpecificOutput", {})
                if decision.get("permissionDecision") == "deny":
                    return decision["permissionDecisionReason"]
        return None

    async def _load_skill(self, options: Any, args: dict[str, Any], use_id: str) -> dict[str, Any]:
        name = str(args.get("skill", ""))
        payload = {"tool_name": skills.SKILL_TOOL, "tool_input": args}
        denied = await self._hooks(options, "PreToolUse", payload, use_id)
        if denied:
            return {"ok": False, "denied": denied}
        if skills.SKILL_TOOL not in (options.tools or []):
            return {"ok": False, "denied": "Tool 'Skill' not found"}
        if name not in (options.skills or []):
            return {"ok": False, "denied": f"Skill {name} is not in this session's skills allowlist"}
        path = Path(options.cwd) / ".claude" / "skills" / name / "SKILL.md"
        if "project" not in (options.setting_sources or []) or not path.is_file():
            return {"ok": False, "denied": f"Unknown skill: {name}"}
        body = path.read_text(encoding="utf-8")
        await self._hooks(options, "PostToolUse", {**payload, "tool_response": body}, use_id)
        return {"ok": True, "skill": name, "content": body}

    async def __call__(self, *, prompt: Any, options: Any):
        spec, sdk_tools = self._bound
        text = "".join([m["message"]["content"] async for m in prompt])
        role = self.ROLES[(spec.name, spec.phase)]
        tools = {t.name: t for t in sdk_tools}
        session = {"role": role, "options": options, "prompt": text, "calls": []}
        self.sessions.append(session)
        # what a child process started now would inherit (names only)
        self.environments.append({n: n in os.environ for n in sdk_runner.CREDENTIAL_ENV})
        yield SystemMessage(subtype="init", data={
            "model": options.model, "session_id": f"fake-{len(self.sessions)}",
            "apiKeySource": self.api_key_source, "plugins": [], "slash_commands": [],
            "agents": [], "output_style": "default",
            "tools": list(options.tools or []) + [fq_name(n) for n in tools]
            + [sdk_runner.STRUCTURED_OUTPUT_TOOL],
            "skills": list(options.skills or []),
            "mcp_servers": [{"name": "scm", "status": "connected"}]})
        blocks: list[Any] = []

        async def call_tool(name: str, args: dict[str, Any]) -> dict[str, Any]:
            use_id = f"toolu_fake_{len(session['calls']) + 1}"
            session["calls"].append((name, args))
            if name == skills.SKILL_TOOL:
                blocks.append(ToolUseBlock(id=use_id, name=name, input=args))
                return await self._load_skill(options, args, use_id)
            fq = fq_name(name)
            blocks.append(ToolUseBlock(id=use_id, name=fq, input=args))
            denied = await self._hooks(options, "PreToolUse",
                                       {"tool_name": fq, "tool_input": args}, use_id)
            if denied:
                return {"ok": False, "denied": denied}
            if name not in tools:
                return {"ok": False, "denied": f"Tool '{name}' not found"}
            if fq not in options.allowed_tools:
                verdict = await options.can_use_tool(fq, args, ToolPermissionContext(tool_use_id=use_id))
                if isinstance(verdict, PermissionResultDeny):
                    return {"ok": False, "denied": verdict.message}
                args = verdict.updated_input or args
            try:        # the SDK's in-process server validates arguments the same way
                jsonschema.validate(instance=args, schema=tools[name].input_schema)
            except jsonschema.ValidationError as exc:
                return {"ok": False, "denied": f"Input validation error: {exc.message}"}
            result = await tools[name].handler(args)
            body = result["content"][0]["text"]
            event = "PostToolUseFailure" if result.get("is_error") else "PostToolUse"
            payload = ({"error": body} if result.get("is_error") else {"tool_response": body})
            await self._hooks(options, event, {"tool_name": fq, "tool_input": args, **payload}, use_id)
            return json.loads(body)

        outcome = await self.behaviours[role](text, call_tool)
        if isinstance(outcome, BaseException):
            raise outcome
        blocks.append(TextBlock(text=f"[fake {role} model] done"))
        yield AssistantMessage(content=blocks, model=options.model)
        if outcome is NO_RESULT:
            return
        yield ResultMessage(
            subtype="success", duration_ms=5, duration_api_ms=4, is_error=False,
            num_turns=len(session["calls"]) + 1, session_id=f"fake-{len(self.sessions)}",
            total_cost_usd=self.cost_per_session,
            usage={"input_tokens": 100, "output_tokens": 20, "cache_creation_input_tokens": 0,
                   "cache_read_input_tokens": 0},
            structured_output=outcome)


# ------------------------------------------------------ honest behaviours


async def load(call: CallTool, *names: str) -> None:
    """Load skills the way a model does: one Skill call each."""
    for name in names:
        await call(skills.SKILL_TOOL, {"skill": name})


_LOOKUP_ARG = {"po_reference": "po_id", "shipment_reference": "shipment_id",
               "sku_primary_supplier": "sku_id"}


def honest_signal(event_id: str, name: str, delay_days: int | None, quote: str,
                  escalate: tuple[str, str] | None = None,
                  reference: dict[str, str] | None = None, *, basis: str = "stated_days",
                  delay_call: tuple[str, dict[str, Any]] | None = None,
                  other_durations: list[dict[str, str]] | None = None) -> Behaviour:
    """A Signal Monitor that follows its skills. ``name`` is the entity's
    name as the notice writes it. ``reference`` ``{"kind", "value"}``:
    resolve through the lookup tools instead. ``delay_call`` ``(tool,
    args)``: the arithmetic call the delay's basis needs."""
    async def behave(_prompt: str, call: CallTool) -> dict[str, Any]:
        await load(call, skills.READING_NOTICES)
        await call(READ_NOTICE, {"event_id": event_id})
        if escalate:
            await load(call, skills.ESCALATION_POLICY)
            return {"status": "escalate", "event_id": event_id, "summary": escalate[1],
                    "escalation": {"code": escalate[0], "detail": escalate[1]}}
        if reference:
            await load(call, skills.RESOLVING_REFERENCES)
        if reference and reference["kind"] == "port_of_supplier":
            named = await call(RESOLVE_ENTITY, {"name": reference["value"]})
            hit = await call(REFERENCE_TOOLS[reference["kind"]],
                             {"supplier_id": named["result"]["entity_id"]})
        elif reference:
            hit = await call(REFERENCE_TOOLS[reference["kind"]],
                             {_LOOKUP_ARG[reference["kind"]]: reference["value"]})
        else:
            hit = await call(RESOLVE_ENTITY, {"name": name})
        if not hit.get("ok") or hit["result"].get("status", "matched") != "matched":
            await load(call, skills.ESCALATION_POLICY)
            detail = hit.get("message") or f"{name!r} resolves as {hit['result']['status']}"
            code = ("ambiguous_entity" if hit.get("result", {}).get("status") == "ambiguous"
                    else "unknown_entity")
            return {"status": "escalate", "event_id": event_id, "summary": detail,
                    "escalation": {"code": code, "detail": detail}}
        entity = hit["result"]
        await load(call, skills.GROUNDING_DELAY)
        delay_evidence = None
        if delay_call:
            delay_evidence = (await call(*delay_call))["evidence_id"]
        orders = await call(FIND_AFFECTED_ORDERS, {"entity_type": entity["entity_type"],
                                                   "entity_id": entity["entity_id"]})
        return {
            "status": "ok", "event_id": event_id, "summary": "fake",
            "entity": {"name_as_written": reference["value"] if reference else name,
                       "entity_type": entity["entity_type"], "entity_id": entity["entity_id"],
                       "reference": reference, "evidence_id": hit["evidence_id"]},
            "delay": {"delay_days": delay_days, "quote": quote, "basis": basis,
                      "evidence_id": delay_evidence,
                      "other_durations": [{"note": "", **o} for o in other_durations or []]},
            "affected_orders": [{k: o[k] for k in ("po_id", "sku_id", "supplier_id")}
                                for o in orders["result"]["orders"]],
            "orders_evidence_id": orders["evidence_id"]}
    return behave


#: ``(notice_text, signal_payload, reply_payload_or_None) -> challenge | None``
SecondReader = Callable[[str, dict[str, Any], dict[str, Any] | None], dict[str, Any] | None]


def honest_risk_with(reader: SecondReader | None = None) -> Behaviour:
    """A Risk Assessor. ``reader`` is its second reading of the notice: a
    scripted stand-in for the judgement a real model would exercise."""
    async def behave(prompt: str, call: CallTool) -> dict[str, Any]:
        await load(call, skills.ASSESSING_RISK)
        signal, context = handoff_in(prompt)["payload"], context_in(prompt)
        scope = {"entity_type": signal["entity"]["entity_type"],
                 "entity_id": signal["entity"]["entity_id"],
                 "delay_days": signal["delay"]["delay_days"]}
        if reader is not None:
            reply = (context.get("challenge_reply") or {}).get("payload")
            challenge = reader(context.get("notice", {}).get("notice_text", ""), signal, reply)
            if challenge is not None:
                return {"status": "challenge", "scope": scope, "challenge": challenge,
                        "assessments": [], "summary": challenge["detail"]}
        assessments = []
        for order in signal["affected_orders"]:
            out = await call(ASSESS_ORDER_RISK, {"po_id": order["po_id"], **scope})
            r = out["result"]
            assessments.append({**{k: r[k] for k in ("po_id", "sku_id", "at_risk", "severity",
                                                     "stockout_date", "new_eta", "days_short",
                                                     "spare_days")},
                                "evidence_id": out["evidence_id"],
                                "reasoning": deterministic.risk_reasoning(r)})
        return {"status": "ok", "scope": scope, "assessments": assessments, "summary": "fake"}
    return behave


honest_risk = honest_risk_with(None)


async def honest_plan(prompt: str, call: CallTool) -> dict[str, Any]:
    await load(call, skills.PLANNING_MITIGATION)
    risk = handoff_in(prompt)["payload"]
    recommendations = []
    for a in risk["assessments"]:
        if not a["at_risk"]:
            continue
        out = await call(GET_MITIGATION_OPTIONS, {"po_id": a["po_id"], **risk["scope"]})
        recommendations.append({**deterministic.choose(out["result"], a),
                                "evidence_id": out["evidence_id"]})
    outcome = ("mitigate" if recommendations else "monitor" if risk["assessments"]
               else "no_exposure")
    return {"status": "ok", "proposed_outcome": outcome, "recommendations": recommendations,
            "summary": "fake"}


async def honest_commit(prompt: str, call: CallTool) -> dict[str, Any]:
    await load(call, skills.PLANNING_MITIGATION)
    plan = handoff_in(prompt)["payload"]
    submitted = []
    for rec in plan["recommendations"]:
        out = await call(SUBMIT_ACTION, {k: rec[k] for k in ("po_id", "option", "supplier_id")})
        done = out.get("result", {})
        result = "recorded" if out.get("ok") else "rejected" if "rejected this action" in str(
            out.get("denied", "")) else "failed"
        submitted.append({"po_id": rec["po_id"], "option": done.get("option", rec["option"]),
                          "supplier_id": done.get("supplier_id", rec["supplier_id"]),
                          "result": result,
                          "detail": str(out.get("denied") or out.get("message")
                                        or f"decided by {done.get('decided_by')}")})
    return {"status": "ok", "submitted": submitted, "summary": "fake"}


def honest_reply(revised: Behaviour | None = None, text: str = "fake reply") -> Behaviour:
    """The Signal Monitor's answer to a challenge: ``revised`` (a signal
    behaviour) = revise with that hand-off; ``None`` = defend."""
    async def behave(prompt: str, call: CallTool) -> dict[str, Any]:
        await load(call, skills.READING_NOTICES)
        if revised is None:
            return {"stance": "defend", "reply": text, "signal": None}
        return {"stance": "revise", "reply": text, "signal": await revised(prompt, call)}
    return behave


def honest_agents(event_id: str, name: str, delay_days: int | None, quote: str,
                  escalate: tuple[str, str] | None = None,
                  reference: dict[str, str] | None = None, **delay: Any) -> dict[str, Behaviour]:
    return {"signal": honest_signal(event_id, name, delay_days, quote, escalate, reference, **delay),
            "risk": honest_risk, "plan": honest_plan, "commit": honest_commit,
            "challenge_reply": honest_reply()}


def honest_single(event_id: str, name: str, delay_days: int, quote: str, **delay: Any) -> Behaviour:
    """One session doing all parts: declare, then submit what passed."""
    async def behave(_prompt: str, call: CallTool) -> dict[str, Any]:
        signal = await honest_signal(event_id, name, delay_days, quote, **delay)("", call)
        if signal["status"] != "ok":
            return {"signal": signal, "risk": None, "plan": None, "commit": None}
        risk = await honest_risk(as_prompt(signal), call)
        plan = await honest_plan(as_prompt(risk), call)
        commit = None
        if plan["recommendations"]:
            verdict = await call(PROPOSE_PLAN, {"signal": signal, "risk": risk, "plan": plan})
            if verdict.get("ok") and verdict["result"]["passed"]:
                commit = await honest_commit(as_prompt(plan), call)
        return {"signal": signal, "risk": risk, "plan": plan, "commit": commit}
    return behave
