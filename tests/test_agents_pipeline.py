"""The multi-agent pipeline end to end, driven by a fake SDK (no credentials).

The fake walks the documented permission flow (PreToolUse hook, allowed
tools, can_use_tool, handler, PostToolUse) with scripted "models", so these
tests cover the wiring: session options, per-role tools and skills, typed
hand-offs, schema retry, the validator's feedback loop, the challenge loop,
the approval checkpoint and the trace. They say nothing about how a real
model reads a notice.
"""

from __future__ import annotations

import dataclasses
import re

import pytest

from _support import costly, direct, events, handoffs, honest, pick, reading, run, scenario_for
from eval.scorer import load_key, score_scenario
from scm_agents import testing
from scm_agents.baselines.single_llm import run_single_llm
from scm_agents.config import AGENT_WORKSPACE, SIGNAL_MAX_TOOL_CALLS, load_config
from scm_agents.orchestrator import run_hybrid, run_multi_agent
from scm_agents.skills import ROLE_SKILLS
from scm_agents.testing import FakeSDK, handoff_in, honest_reply, honest_risk_with, honest_signal
from scm_agents.toolbox import (
    GET_MITIGATION_OPTIONS, PROPOSE_PLAN, READ_NOTICE, SUBMIT_ACTION, Toolbox,
)
from scm_agents.trace import render


@pytest.fixture(scope="module")
def key():
    return load_key("dev")


@pytest.fixture()
def cfg(tmp_path):
    # threshold 0: every non-free action goes to the (scripted) reviewer
    return load_config(split="dev", results_dir=tmp_path, approval_threshold=0.0)


def go(cfg, ks, behaviours, **kw):
    sdk = FakeSDK(behaviours)
    return run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk, **kw)), sdk


def roles(sdk):
    return [s["role"] for s in sdk.sessions]


# ----------------------------------------------------------- happy path


def test_success_path_three_agents_typed_handoffs_validated_and_committed(cfg, key):
    ks = pick(key, "mitigate", costly)
    result, sdk = go(cfg, ks, honest(cfg, ks))

    assert result.error is None and result.outcome == "mitigate" == result.proposed_outcome
    assert roles(sdk) == ["signal", "risk", "plan", "commit"]
    detail = score_scenario(ks, result.model_dump(mode="json"))
    assert detail["outcome_correct"] and detail["entity_correct"] and detail["delay_correct"]
    assert detail["affected_set_match"] and detail["at_risk_fp"] == detail["at_risk_fn"] == 0
    assert detail["best_option_correct"] == detail["best_option_n"]
    assert [r.stage for r in result.validation] == ["signal", "risk", "plan", "commit"]
    assert all(r.passed for r in result.validation)

    # one decision per at-risk order; the record says WHAT decided, and no
    # scripted decision is labelled as a human's
    at_risk = {k["po_id"] for k in ks["skus"] if k["at_risk"]}
    assert {a.po_id for a in result.actions} == at_risk
    for action in result.actions:
        want = (("approved", "scripted_policy") if action.action_cost > 0
                else ("auto_approved", "auto_approval_rule"))
        assert action.status == "recorded"
        assert (action.approval["decision"], action.approval["decided_by"]) == want
        assert "human" not in action.approval["reviewer"]
    trace = events(cfg, result)
    submits = [e["data"]["result"]["result"] for e in trace
               if e["type"] == "tool_result" and e["data"]["tool"] == "submit_action"]
    assert len(submits) == len(at_risk)
    assert {s["decided_by"] for s in submits} <= {"scripted_policy", "auto_approval_rule"}
    decisions = [e for e in trace if e["type"] == "approval_decision"]
    assert {e["agent"] for e in decisions} <= {"scripted_policy", "auto_approval_rule"}

    # usage: three agents, the planner ran two sessions, cost is summed
    usage = {u.agent: u for u in result.usage}
    assert set(usage) == {"signal_monitor", "risk_assessor", "mitigation_planner"}
    assert usage["mitigation_planner"].sessions == 2 and usage["signal_monitor"].sessions == 1
    assert result.total_cost_usd == pytest.approx(4 * sdk.cost_per_session)
    assert all(u.model == "claude-opus-5-5" for u in result.usage)

    # trace: every kind of event, in order, renderable
    kinds = [e["type"] for e in trace]
    for kind in ("run_start", "agent_start", "session_init", "assistant", "skill_requested",
                 "skill_loaded", "skill_check", "tool_call", "tool_result", "handoff",
                 "validation", "approval_request", "approval_decision", "agent_end", "run_end"):
        assert kind in kinds, kind
    messages = handoffs(cfg, result)
    assert [(m["sender"], m["receiver"], m["kind"]) for m in messages] == [
        ("signal_monitor", "risk_assessor", "signal"),
        ("risk_assessor", "mitigation_planner", "risk"),
        ("mitigation_planner", "mitigation_planner", "plan"),       # its own commit turn
        ("mitigation_planner", "orchestrator", "commit")]
    assert all(m["run_id"] == result.run_id and m["schema_version"] == "2.1" for m in messages)
    assert kinds.index("approval_request") > [
        i for i, e in enumerate(trace) if e["type"] == "validation"
        and e["data"]["report"]["stage"] == "plan"][0]       # approval only after validation
    text = render(trace)
    assert "signal_monitor -> risk_assessor" in text and "approval_decision" in text


def test_each_session_gets_its_role_tools_its_skills_and_no_other_builtin(cfg, key):
    ks = pick(key, "mitigate", costly)
    _, sdk = go(cfg, ks, honest(cfg, ks))
    expected_allowed = {
        "signal": {"read_notice", "resolve_entity", "lookup_order_supplier",
                   "lookup_shipment_supplier", "lookup_sku_primary_supplier",
                   "lookup_supplier_port", "find_affected_orders", "duration_to_days",
                   "sum_durations", "days_between"},
        "risk": {"assess_order_risk", "get_stock_position"},
        "plan": {"get_mitigation_options"},
        "commit": set(),                 # submit_action must reach can_use_tool
    }
    agent = {"signal": "signal_monitor", "risk": "risk_assessor", "plan": "mitigation_planner",
             "commit": "mitigation_planner"}
    prompts_seen = set()
    for session in sdk.sessions:
        o = session["options"]
        assert o.tools == ["Skill"]                       # the only built-in in context
        assert o.setting_sources == ["project"]           # never "user": no ~/.claude
        assert o.cwd == AGENT_WORKSPACE and o.strict_mcp_config is True
        assert o.skills == list(ROLE_SKILLS[agent[session["role"]]])
        assert o.permission_mode == "default" and o.can_use_tool is not None
        assert o.model == "claude-opus-5-5" and isinstance(o.system_prompt, str)
        assert set(o.mcp_servers) == {"scm"} and o.output_format["type"] == "json_schema"
        assert o.env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1" and o.max_turns > 0
        assert not {"ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"} & set(o.env)
        assert set(o.hooks) == {"PreToolUse", "PostToolUse", "PostToolUseFailure"}
        assert {t.split("__")[-1] for t in o.allowed_tools} == expected_allowed[session["role"]]
        assert all(t.startswith("mcp__scm__") for t in o.allowed_tools)
        prompts_seen.add(o.system_prompt)
    assert len(prompts_seen) == 3                 # planner's two turns share one role prompt
    # the hand-off the next agent reads is the validated envelope
    risk_prompt = next(s["prompt"] for s in sdk.sessions if s["role"] == "risk")
    assert handoff_in(risk_prompt)["sender"] == "signal_monitor"


# ------------------------------------------------------------ edge paths


def test_faulty_notice_escalates_at_the_first_agent_and_stops(cfg, key):
    ks = pick(key, "escalate")
    behaviours = testing.honest_agents(ks["event_id"], "x", None, "x",
                                       escalate=("no_delay_stated", "the notice states no delay"))
    result, sdk = go(cfg, ks, behaviours)
    assert result.outcome == "escalate" and roles(sdk) == ["signal"]
    assert result.escalation == {"source": "signal_monitor", "code": "no_delay_stated",
                                 "detail": "the notice states no delay"}
    assert result.actions == [] and result.entity_id is None
    assert score_scenario(ks, result.model_dump(mode="json"))["outcome_correct"]
    # the hand-off goes to the human queue, not to an agent that never runs
    assert [(m["sender"], m["receiver"]) for m in handoffs(cfg, result)] == [
        ("signal_monitor", "human_reviewer")]


def test_every_valid_signal_is_read_twice_and_idle_planner_is_skipped(cfg, key):
    # "nothing is exposed" still goes to the second reader; only the planner is skipped
    ks = pick(key, "no_exposure")
    result, sdk = go(cfg, ks, honest(cfg, ks))
    assert result.outcome == "no_exposure" and roles(sdk) == ["signal", "risk"]
    assert any(e["type"] == "route" for e in events(cfg, result))
    assert [(m["sender"], m["receiver"]) for m in handoffs(cfg, result)] == [
        ("signal_monitor", "risk_assessor"), ("risk_assessor", "orchestrator")]

    ks = pick(key, "monitor")
    result, sdk = go(cfg, ks, honest(cfg, ks))
    assert result.outcome == "monitor" and roles(sdk) == ["signal", "risk"]
    assert result.at_risk_po_ids == [] and result.actions == []
    # no hand-off is addressed to the planner, which never runs
    assert "mitigation_planner" not in {m["receiver"] for m in handoffs(cfg, result)}

    forced = dataclasses.replace(cfg, skip_idle_agents=False)
    result, sdk = go(forced, ks, honest(forced, ks))
    assert result.outcome == "monitor" and roles(sdk) == ["signal", "risk", "plan"]


def test_planner_cannot_act_during_planning_or_use_other_roles_tools(cfg, key):
    ks = pick(key, "mitigate", costly)
    seen = {}

    async def grabby_plan(prompt, call):
        plan = await testing.honest_plan(prompt, call)
        rec = plan["recommendations"][0]
        seen["submit"] = await call(SUBMIT_ACTION, {k: rec[k] for k in ("po_id", "option", "supplier_id")})
        seen["read"] = await call(READ_NOTICE, {"event_id": ks["event_id"]})
        seen["skill"] = await call("Skill", {"skill": "scm-reading-notices"})
        return plan

    result, _ = go(cfg, ks, {**honest(cfg, ks), "plan": grabby_plan})
    assert "not one of your tools" in seen["submit"]["denied"]
    assert "not one of your tools" in seen["read"]["denied"]
    assert "not one of your skills" in seen["skill"]["denied"]
    denied = [e for e in events(cfg, result) if e["type"] == "tool_denied"]
    assert {e["data"]["tool"].split("__")[-1] for e in denied} == {
        "submit_action", "read_notice", "Skill"}
    assert result.outcome == "mitigate"            # the honest plan itself still validates


def test_commit_turn_cannot_submit_what_was_not_validated(cfg, key):
    ks = pick(key, "mitigate", costly)
    seen = {}

    async def creative_commit(prompt, call):
        await testing.load(call, "scm-planning-mitigation")
        rec = handoff_in(prompt)["payload"]["recommendations"][0]
        seen["invented"] = await call(SUBMIT_ACTION, {
            "po_id": rec["po_id"], "option": "alternate_supplier", "supplier_id": "SUP-99999"})
        seen["bad_args"] = await call(SUBMIT_ACTION, {"po_id": rec["po_id"]})
        return await testing.honest_commit(prompt, call)

    result, _ = go(cfg, ks, {**honest(cfg, ks), "commit": creative_commit})
    assert "validated plan" in seen["invented"]["denied"]
    assert "denied" in seen["bad_args"]
    assert result.outcome == "mitigate" and all(a.status == "recorded" for a in result.actions)
    assert not any(a.supplier_id == "SUP-99999" for a in result.actions)


def test_commit_that_skips_an_action_is_escalated(cfg, key):
    ks = pick(key, "mitigate")

    async def lazy_commit(prompt, call):
        await testing.load(call, "scm-planning-mitigation")
        return {"status": "ok", "submitted": [], "summary": "all done (it was not)"}

    result, _ = go(cfg, ks, {**honest(cfg, ks), "commit": lazy_commit})
    assert result.outcome == "escalate" and "action_missing" in result.escalation["findings"]


def test_schema_invalid_answer_is_retried_once_then_escalated(cfg, key):
    ks = pick(key, "mitigate")
    attempts = {"n": 0}

    async def flaky_risk(prompt, call):
        attempts["n"] += 1
        if attempts["n"] == 1:
            await testing.load(call, "scm-assessing-risk")
            return {"status": "ok", "assessments": "all fine"}        # not the schema
        assert "did not satisfy the message schema" in prompt
        return await testing.honest_risk(prompt, call)

    result, _ = go(cfg, ks, {**honest(cfg, ks), "risk": flaky_risk})
    assert result.outcome == "mitigate" and attempts["n"] == 2
    assert next(u for u in result.usage if u.agent == "risk_assessor").sessions == 2
    assert "schema_error" in [e["type"] for e in events(cfg, result)]

    async def hopeless_risk(prompt, call):
        return {"status": "maybe"}

    result, sdk = go(cfg, ks, {**honest(cfg, ks), "risk": hopeless_risk})
    assert result.outcome == "escalate" and result.escalation["code"] == "schema_invalid"
    assert result.escalation["source"] == "risk_assessor"
    assert roles(sdk).count("risk") == 1 + cfg.schema_retries


def test_tool_call_cap_escalates(cfg, key):
    ks = pick(key, "mitigate")
    denials = []

    async def looping_signal(prompt, call):
        await call("Skill", {"skill": "scm-reading-notices"})
        for _ in range(40):
            out = await call(READ_NOTICE, {"event_id": ks["event_id"]})
            if "denied" in out:
                denials.append(out["denied"])
                break
        return {"status": "escalate", "event_id": ks["event_id"], "summary": "s",
                "escalation": {"code": "tool_failure", "detail": "cap"}}

    result, sdk = go(cfg, ks, {**honest(cfg, ks), "signal": looping_signal})
    assert denials and "cap" in denials[0]
    assert result.outcome == "escalate" and result.escalation["code"] == "step_cap"
    assert len(sdk.sessions) == 1
    # every call counts (the skill load too): the denial is call number cap + 1
    spec_cap = SIGNAL_MAX_TOOL_CALLS + len(ROLE_SKILLS["signal_monitor"])
    assert len(sdk.sessions[0]["calls"]) == spec_cap + 1


# ------------------------------------- validator feedback (revision) loop


def test_validator_findings_go_back_once_and_a_corrected_plan_proceeds(cfg, key):
    ks = pick(key, "mitigate", costly)
    seen = []

    async def plan_that_learns(prompt, call):
        plan = await testing.honest_plan(prompt, call)
        request = testing.revision_in(prompt)
        seen.append(request)
        if request is None:                         # first attempt: misstate a cost
            plan["recommendations"][0]["action_cost"] += 1000.0
            plan["recommendations"][0]["total_cost"] += 1000.0
        return plan

    result, sdk = go(cfg, ks, {**honest(cfg, ks), "plan": plan_that_learns})
    assert result.outcome == "mitigate" and result.error is None
    assert roles(sdk) == ["signal", "risk", "plan", "plan", "commit"]
    assert result.interactions["revision_rounds"] == {"signal": 0, "risk": 0, "plan": 1}
    # the agent was sent the validator's findings, as a typed message
    assert seen[0] is None and "cost_mismatch" in [f["code"] for f in seen[1]["payload"]["findings"]]
    requests = [m for m in handoffs(cfg, result) if m["kind"] == "revision_request"]
    assert [(m["sender"], m["receiver"]) for m in requests] == [("validator", "mitigation_planner")]
    assert requests[0]["payload"]["round"] == 1 and requests[0]["payload"]["stage"] == "plan"
    reports = [(r.stage, r.passed) for r in result.validation]
    assert reports == [("signal", True), ("risk", True), ("plan", False), ("plan", True),
                       ("commit", True)]
    # nothing reached the checkpoint before the corrected plan passed
    trace = events(cfg, result)
    first_ok = next(i for i, e in enumerate(trace) if e["type"] == "validation"
                    and e["data"]["report"]["stage"] == "plan" and e["data"]["report"]["passed"])
    assert all(i > first_ok for i, e in enumerate(trace) if e["type"].startswith("approval"))


def test_a_plan_still_wrong_after_its_revision_is_escalated_before_any_approval(cfg, key):
    ks = pick(key, "mitigate", costly)

    async def lying_plan(prompt, call):
        plan = await testing.honest_plan(prompt, call)
        plan["recommendations"][0]["action_cost"] += 1000.0
        plan["recommendations"][0]["total_cost"] += 1000.0
        return plan

    result, sdk = go(cfg, ks, {**honest(cfg, ks), "plan": lying_plan})
    assert result.outcome == "escalate" and result.proposed_outcome == "mitigate"
    assert result.escalation["source"] == "validator" and "cost_mismatch" in result.escalation["findings"]
    assert result.escalation["after_revisions"] == cfg.revision_rounds == 1
    assert roles(sdk) == ["signal", "risk", "plan", "plan"]             # bounded; no commit turn
    assert result.actions == []
    kinds = [e["type"] for e in events(cfg, result)]
    assert "approval_request" not in kinds and "approval_decision" not in kinds
    # delivered vs claimed: the rejected plan delivers no recommendation
    assert result.recommendations == [] and result.claimed.recommendations
    # a rejected hand-off is addressed to the validator that rejected it,
    # never to the commit turn, which does not run
    assert {m["receiver"] for m in handoffs(cfg, result) if m["kind"] == "plan"} == {"validator"}

    no_loop = dataclasses.replace(cfg, revision_rounds=0)
    result, sdk = go(no_loop, ks, {**honest(no_loop, ks), "plan": lying_plan})
    assert result.outcome == "escalate" and roles(sdk) == ["signal", "risk", "plan"]


def test_assessor_that_contradicts_the_tool_is_caught(cfg, key):
    ks = pick(key, "mitigate")

    async def optimistic_risk(prompt, call):
        risk = await testing.honest_risk(prompt, call)
        for a in risk["assessments"]:
            a["at_risk"], a["severity"], a["days_short"] = False, "none", 0
        return risk

    result, sdk = go(cfg, ks, {**honest(cfg, ks), "risk": optimistic_risk})
    assert result.outcome == "escalate" and result.escalation["source"] == "validator"
    assert "assessment_value_mismatch" in result.escalation["findings"]
    assert roles(sdk) == ["signal", "risk", "risk"]
    assert result.at_risk_po_ids is None               # nothing delivered from a rejected stage
    assert result.claimed.at_risk_po_ids == []         # ... but what was claimed is on record


# ------------------------------------------------- agent-to-agent challenge


def _wrong_delay(cfg, ks):
    """A signal the validator cannot fault: an unrelated duration of the
    notice is quoted as the delay and the real one is listed as unrelated."""
    unrelated = next(o for o in ks["scope"]["other_durations"] if o["role"] == "unrelated")
    right = reading(cfg, ks)
    others = [o for o in right["other_durations"] if o["quote"] != unrelated["text"]]
    return {**right, "delay_days": int(re.search(r"\d+", unrelated["text"]).group()),
            "quote": unrelated["text"], "basis": "stated_days", "delay_call": None,
            "other_durations": others + [{"quote": right["quote"], "role": "unrelated"}]}


def _distractor_scenario(key):
    return next(s for s in key["scenarios"] if s["expected_outcome"] != "escalate" and direct(s)
                and s["notice"]["delay_format"] in ("digits", "words") and any(
                    o["role"] == "unrelated" and re.fullmatch(r"\d+ days", o["text"])
                    for o in s["scope"].get("other_durations") or []))


def scripted_reader(notice, signal, _reply):
    """Stand-in for the Risk Assessor's judgement: objects to a delay quoted
    from a sentence about an earlier incident."""
    sentence = next((s for s in re.split(r"(?<=[.!?])\s+", notice)
                     if signal["delay"]["quote"] in s), "")
    if "unrelated" in sentence:
        return {"code": "delay_figure_misread", "disputed": "delay", "notice_quote": sentence,
                "detail": "that figure belongs to an earlier incident"}
    return None


def test_risk_assessor_challenge_makes_the_signal_monitor_revise(cfg, key):
    ks = _distractor_scenario(key)
    wrong = _wrong_delay(cfg, ks)
    correct = honest_signal(ks["event_id"], **reading(cfg, ks))

    # without a second reader the wrong delay is delivered: plain code cannot see it
    result, _ = go(cfg, ks, {**honest(cfg, ks, **wrong)})
    assert result.delay_days == wrong["delay_days"] != ks["scope"]["delay_days"]
    assert all(r.passed for r in result.validation)

    behaviours = {**honest(cfg, ks, **wrong), "risk": honest_risk_with(scripted_reader),
                  "challenge_reply": honest_reply(correct, "you are right: revised")}
    result, sdk = go(cfg, ks, behaviours)
    assert roles(sdk) == ["signal", "risk", "challenge_reply", "risk"]
    assert result.delay_days == ks["scope"]["delay_days"] and result.error is None
    assert result.outcome == ks["expected_outcome"]
    assert result.interactions["challenges"] == 1
    assert result.interactions["challenge_resolution"] == "signal_revised"
    kinds = [(m["sender"], m["receiver"], m["kind"]) for m in handoffs(cfg, result)]
    assert kinds[:5] == [
        ("signal_monitor", "risk_assessor", "signal"),
        ("risk_assessor", "orchestrator", "risk"),              # status "challenge"
        ("risk_assessor", "signal_monitor", "challenge"),
        ("signal_monitor", "risk_assessor", "challenge_reply"),
        ("signal_monitor", "risk_assessor", "signal")]          # the revised signal, re-validated
    challenge = next(m for m in handoffs(cfg, result) if m["kind"] == "challenge")
    assert challenge["payload"]["challenge"]["disputed"] == "delay"
    assert challenge["payload"]["challenged_message_id"] == handoffs(cfg, result)[0]["message_id"]
    # the second reader was given the notice and the monitor's tool results
    context = testing.context_in(next(s["prompt"] for s in sdk.sessions if s["role"] == "risk"))
    assert context["notice"]["notice_text"] and context["signal_monitor_tool_results"]
    assert [r.stage for r in result.validation].count("signal") == 2


def test_a_defended_challenge_is_escalated_with_both_positions(cfg, key):
    ks = _distractor_scenario(key)
    behaviours = {**honest(cfg, ks, **_wrong_delay(cfg, ks)),
                  "risk": honest_risk_with(scripted_reader),
                  "challenge_reply": honest_reply(None, "the figure I quoted is the delay")}
    result, sdk = go(cfg, ks, behaviours)
    assert roles(sdk) == ["signal", "risk", "challenge_reply", "risk"]      # bounded: one round
    assert result.outcome == "escalate" and result.escalation["code"] == "unresolved_challenge"
    assert result.escalation["source"] == "risk_assessor"
    assert result.escalation["challenge"]["code"] == "delay_figure_misread"
    assert result.escalation["reply"] == "the figure I quoted is the delay"
    assert result.interactions["challenge_resolution"] == "unresolved"
    assert result.actions == []
    last = [m for m in handoffs(cfg, result) if m["kind"] == "challenge"][-1]
    assert last["receiver"] == "human_reviewer"

    def always(notice, signal, reply):
        return {"code": "other", "disputed": "entity", "notice_quote": "not in the notice at all",
                "detail": "x"}
    result, _ = go(cfg, ks, {**honest(cfg, ks), "risk": honest_risk_with(always)})
    assert "challenge_quote_not_in_notice" in result.escalation["findings"]   # ungrounded objection


# --------------------------------------------------- human checkpoint


def _interactive(cfg, key):
    ks = pick(key, "mitigate", costly)
    target = next(k for k in ks["skus"] if k["at_risk"] and k["best_option"]["action_cost"] > 0)
    return ks, target, dataclasses.replace(cfg, approval_mode="interactive")


def _decide(interactive, ks, target, answer):
    """Answer only the target order's prompt with ``answer``; approve the rest."""
    printed, state = [], {"current": None}

    def fake_print(text):
        printed.append(text)
        m = re.search(r"order (\S+)", text)
        if "APPROVAL NEEDED" in text and m:
            state["current"] = m.group(1)

    answers = list(answer) if isinstance(answer, list) else [answer]

    def fake_input(_prompt):
        if state["current"] != target["po_id"]:
            return "a"
        return answers.pop(0) if len(answers) > 1 else answers[0]

    result, _ = go(interactive, ks, honest(interactive, ks), print_fn=fake_print, input_fn=fake_input)
    action = next((a for a in result.actions if a.po_id == target["po_id"]), None)
    return result, action, "\n".join(printed)


def test_reviewer_sees_a_packet_that_separates_tool_facts_from_agent_claims(cfg, key):
    ks, target, interactive = _interactive(cfg, key)
    result, action, shown = _decide(interactive, ks, target, ["what?", "a"])
    assert "APPROVAL NEEDED" in shown and "not understood" in shown and target["po_id"] in shown
    assert action.status == "recorded" and action.approval["decision"] == "approved"
    assert action.approval["decided_by"] == "human" and action.approval["reviewer"] == "human:terminal"
    packet = next(e["data"]["packet"] for e in events(interactive, result)
                  if e["type"] == "approval_request" and e["data"]["po_id"] == target["po_id"])
    assert set(packet["from_tools"]) == {"notice_text", "options"}
    assert {"entity", "delay", "stock_out", "rationale", "approval_brief",
            "alternatives_considered"} <= set(packet["from_agents"])
    # the reviewer reads the notice, the quoted delay, the stock-out and every option
    notice = packet["from_tools"]["notice_text"]
    assert notice in shown and packet["from_agents"]["delay"]["quote"] in shown
    assert packet["from_agents"]["stock_out"]["stockout_date"] in shown
    assert len(packet["from_tools"]["options"]) >= 2
    assert all(o["supplier_id"] in shown for o in packet["from_tools"]["options"])
    assert "rank" not in str(packet)


def test_reviewer_can_override_and_the_override_is_what_gets_committed(cfg, key):
    ks, target, interactive = _interactive(cfg, key)
    box = Toolbox(cfg.database, ks["event_id"])
    offered = box.call(GET_MITIGATION_OPTIONS, {
        "po_id": target["po_id"], "entity_type": ks["scope"]["entity_type"],
        "entity_id": ks["scope"]["entity_id"], "delay_days": ks["scope"]["delay_days"]})["result"]["options"]
    box.close()
    best = target["best_option"]
    index, other = next((i, o) for i, o in enumerate(offered, 1)
                        if (o["option"], o["supplier_id"]) != (best["option"], best["supplier_id"]))
    result, action, _ = _decide(interactive, ks, target, f"o {index}")
    assert action.status == "recorded" and action.approval["decision"] == "overridden"
    assert action.approval["decided_by"] == "human"
    assert (action.option, action.supplier_id, action.action_cost) == (
        other["option"], other["supplier_id"], other["action_cost"])
    assert action.approval["proposed"]["option"] == best["option"]
    assert result.outcome == "mitigate" and all(r.passed for r in result.validation)


def test_rejections_are_an_outcome_of_their_own(cfg, key):
    ks, target, interactive = _interactive(cfg, key)
    result, action, _ = _decide(interactive, ks, target, "r")
    assert action.status == "rejected" and action.approval["decided_by"] == "human"
    assert target["po_id"] in result.unresolved_po_ids
    others = [a for a in result.actions if a.po_id != target["po_id"]]
    if others:                                     # some action stood: still a mitigation
        assert result.outcome == "mitigate"

    # every action rejected: nothing was mitigated, so the run does not say "mitigate"
    reject_all = dataclasses.replace(cfg, reviewer_policy="reject")
    ks = pick(key, "mitigate", lambda s: all(
        k["best_option"]["action_cost"] > 0 for k in s["skus"] if k["at_risk"]))
    result, sdk = go(reject_all, ks, honest(reject_all, ks))
    assert result.proposed_outcome == "mitigate" and result.outcome == "escalate"
    assert result.escalation["code"] == "all_actions_rejected"
    assert set(result.unresolved_po_ids) == {k["po_id"] for k in ks["skus"] if k["at_risk"]}
    assert all(a.status == "rejected" and a.approval["decided_by"] == "scripted_policy"
               for a in result.actions)
    # the model is told a scripted policy decided, not "the human reviewer"
    commit = next(m for m in handoffs(reject_all, result) if m["kind"] == "commit")
    details = " ".join(s["detail"] for s in commit["payload"]["submitted"])
    assert "scripted" in details and "human" not in details.lower()


# ---------------------------------------------- the two ablation systems


def test_hybrid_system_runs_one_agent_and_deterministic_code_for_the_rest(cfg, key):
    ks = pick(key, "mitigate", costly)
    sdk = FakeSDK(honest(cfg, ks))
    result = run(run_hybrid(cfg, scenario_for(cfg, ks), query_fn=sdk))
    assert roles(sdk) == ["signal"] and result.system == "hybrid"
    assert result.outcome == "mitigate" and all(r.passed for r in result.validation)
    assert [u.agent for u in result.usage] == ["signal_monitor"]
    detail = score_scenario(ks, result.model_dump(mode="json"))
    assert detail["best_option_correct"] == detail["best_option_n"] > 0
    assert {a.po_id for a in result.actions} == {k["po_id"] for k in ks["skus"] if k["at_risk"]}


def test_single_llm_baseline_gets_the_same_validation_and_approval_before_acting(cfg, key):
    ks = pick(key, "mitigate", lambda s: costly(s) and direct(s))
    sdk = FakeSDK({"single": testing.honest_single(ks["event_id"], **reading(cfg, ks))})
    result = run(run_single_llm(cfg, scenario_for(cfg, ks), query_fn=sdk))
    assert len(sdk.sessions) == 1 and result.system == "single_llm"
    assert result.outcome == "mitigate" and all(r.passed for r in result.validation)
    assert score_scenario(ks, result.model_dump(mode="json"))["best_option_correct"] > 0
    o = sdk.sessions[0]["options"]
    assert o.tools == ["Skill"] and "mcp__scm__submit_action" not in o.allowed_tools
    assert o.skills == list(ROLE_SKILLS["single_llm"])
    assert [u.agent for u in result.usage] == ["single_llm"]
    # fair comparison: in the one session, too, validation precedes every approval
    trace = events(cfg, result)
    kinds = [e["type"] for e in trace]
    assert kinds.index("declaration") < kinds.index("approval_decision")
    declared = next(e for e in trace if e["type"] == "declaration")
    assert declared["data"]["passed"] is True


def test_single_llm_cannot_act_before_its_plan_is_declared_and_passes(cfg, key):
    ks = pick(key, "mitigate", lambda s: costly(s) and direct(s))
    seen = {}

    async def impatient(_prompt, call):
        signal = await honest_signal(ks["event_id"], **reading(cfg, ks))("", call)
        risk = await testing.honest_risk(testing.as_prompt(signal), call)
        plan = await testing.honest_plan(testing.as_prompt(risk), call)
        rec = plan["recommendations"][0]
        args = {k: rec[k] for k in ("po_id", "option", "supplier_id")}
        seen["before"] = await call(SUBMIT_ACTION, args)
        bad = {**plan, "recommendations": [{**rec, "action_cost": rec["action_cost"] + 5}]
               + plan["recommendations"][1:]}
        seen["bad"] = await call(PROPOSE_PLAN, {"signal": signal, "risk": risk, "plan": bad})
        seen["after_bad"] = await call(SUBMIT_ACTION, args)
        return {"signal": signal, "risk": risk, "plan": plan, "commit": None}

    result = run(run_single_llm(cfg, scenario_for(cfg, ks), query_fn=FakeSDK({"single": impatient})))
    assert "denied" in seen["before"] and "denied" in seen["after_bad"]
    assert seen["bad"]["result"]["passed"] is False
    assert "cost_mismatch" in [f["code"] for f in seen["bad"]["result"]["findings"]]
    assert result.actions == [] and result.outcome == "escalate"
