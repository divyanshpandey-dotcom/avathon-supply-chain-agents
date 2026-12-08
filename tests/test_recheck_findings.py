"""One test per defect the second review reproduced (its attack scripts are
not part of the repository; each case is rebuilt here from dev data only).

All offline, on the fake SDK. Sections follow the review's numbering:
1 look-alike supplier by a leading word, 2 single-LLM comparison, 4 session
isolation and credentials, 5 enforcement gaps, 6 delay wording, 7 README.
(3 is a description, checked in section 7; 8 is the held-out guard in
``test_skills_hooks_memory.py``.)
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import shutil
import sqlite3
from pathlib import Path

import pytest

from _support import costly, direct, events, honest, pick, reading, run, scenario_for
from eval.scorer import load_key
from scm import tools as scm_tools
from scm_agents import deterministic, grounding, memory, schemas, sdk_runner, skills, testing, validator
from scm_agents.baselines.single_llm import run_single_llm
from scm_agents.cli import main as cli_main
from scm_agents.config import (
    AGENT_WORKSPACE, PROJECT_ROOT, SINGLE_LLM_SESSION_EQUIVALENTS, load_config,
)
from scm_agents.memory import HUMAN_REVIEWER_ID, MemoryStore, MemoryWriteRefused
from scm_agents.orchestrator import run_multi_agent
from scm_agents.sdk_runner import IsolationError
from scm_agents.testing import FakeSDK, honest_signal
from scm_agents.textnum import phrase_to_int
from scm_agents.toolbox import (
    ASSESS_ORDER_RISK, DAYS_BETWEEN, DURATION_TO_DAYS, GET_STOCK_POSITION, READ_NOTICE,
    RECALL_FACTS, RESOLVE_ENTITY, SUBMIT_ACTION, Toolbox,
)


@pytest.fixture(scope="module")
def key():
    return load_key("dev")


@pytest.fixture()
def cfg(tmp_path):
    return load_config(split="dev", results_dir=tmp_path / "results", approval_threshold=0.0,
                       memory_file=tmp_path / "memory" / "facts.jsonl")


def go(cfg, ks, behaviours, **kw):
    sdk = kw.pop("sdk", None) or FakeSDK(behaviours)
    return run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk, **kw)), sdk


def rewritten(cfg, tmp_path, event_id, text):
    """``cfg`` over a private copy of the dev data whose notice ``event_id``
    reads ``text``."""
    shutil.copytree(cfg.data_dir / "dev", tmp_path / "data" / "dev")
    conn = sqlite3.connect(tmp_path / "data" / "dev" / "supply_chain.db")
    conn.execute("UPDATE disruption_events SET notice_text = ? WHERE event_id = ?",
                 (text, event_id))
    conn.commit()
    conn.close()
    return dataclasses.replace(cfg, data_dir=tmp_path / "data")


def codes(report):
    return [f.code for f in report.errors]


# ================================================= 1. leading-word look-alike


def _prefix_supplier(cfg, ks):
    """A real supplier whose first word alone resolves to it (a ``prefix``
    match), and a word from ANOTHER supplier's name."""
    box = Toolbox(cfg.database, ks["event_id"])
    try:
        suppliers = [e for e in box.list_entities() if e["entity_type"] == "supplier"]
        for e in suppliers:
            lead = e["name"].split()[0]
            hit = box.call(RESOLVE_ENTITY, {"name": lead})["result"]
            if hit["status"] == "matched" and hit["match_kind"] == "prefix" and lead.isalpha():
                own = set(scm_tools.company_core(e["name"]))
                word = next(w for o in suppliers for w in scm_tools.company_core(o["name"])[1:]
                            if w not in own and w.isalpha() and len(w) > 3)
                return e, lead, word
    finally:
        box.close()
    raise AssertionError("dev has no supplier with a unique leading word")


NOTICE = ("{name} has quarantined recent production. The current ETA of each purchase order "
          "currently open with {name} moves out by 14 days.")


def test_resolve_entity_reports_how_it_matched(cfg, key):
    ks = pick(key, "mitigate", direct)
    supplier, lead, _ = _prefix_supplier(cfg, ks)
    box = Toolbox(cfg.database, ks["event_id"])
    kind = lambda name: box.call(RESOLVE_ENTITY, {"name": name})["result"]["match_kind"]  # noqa: E731
    assert kind(supplier["name"]) == "exact" and kind(lead) == "prefix"
    assert kind(supplier["entity_id"]) == "id" and kind("Zzyzx Nonexistent") is None
    place = next(e for e in box.list_entities() if e["entity_type"] == "port")
    assert kind(place["name"]) == "place"
    box.close()


@pytest.mark.parametrize("written", ["full", "lead", "upper"])
def test_a_leading_word_does_not_resolve_a_longer_unknown_company(cfg, key, tmp_path, written):
    """The notice names "<Lead> Zzyzx Castings Co., Ltd.", which the master
    data does not know. Resolving "<Lead>" alone matches a real supplier.
    Before the fix the signal passed and actions were committed."""
    ks = pick(key, "mitigate", lambda s: costly(s) and direct(s))
    supplier, lead, _ = _prefix_supplier(cfg, ks)
    unknown = f"{lead} Zzyzx Castings Co., Ltd."
    cfg2 = rewritten(cfg, tmp_path, ks["event_id"], NOTICE.format(name=unknown))
    query = lead.lower() if written == "upper" else lead

    async def leading_word_reader(prompt, call):
        out = await honest_signal(ks["event_id"], name=query, delay_days=14, quote="14 days")(
            prompt, call)
        if out["status"] == "ok":
            out["entity"]["name_as_written"] = {"full": unknown, "lead": lead,
                                                "upper": unknown.upper()}[written]
        return out

    result, sdk = go(cfg2, ks, {**honest(cfg, ks), "signal": leading_word_reader})
    assert result.outcome == "escalate" and result.actions == []
    assert result.entity_id is None                           # nothing was delivered
    assert result.claimed.entity_id == supplier["entity_id"]  # ... though it was claimed
    assert result.escalation["code"] == "validation_failed:signal"
    assert "entity_name_continues" in result.escalation["findings"]
    assert "unknown_entity" in result.escalation["detail"]
    assert [s["role"] for s in sdk.sessions] == ["signal", "signal"]   # one revision, then a human


def test_a_unique_leading_word_used_alone_still_resolves(cfg, key, tmp_path):
    ks = pick(key, "mitigate", direct)
    supplier, lead, other_word = _prefix_supplier(cfg, ks)
    box = Toolbox(cfg.database, ks["event_id"])

    def check(text, name):
        with box.notice_reading(text):
            signal = deterministic.build_signal(box, name=name, delay_days=14, quote="14 days")
            assert signal.status == "ok" and signal.entity.entity_id == supplier["entity_id"]
            return codes(validator.validate_signal(signal, box))

    legal = supplier["name"]
    # the data card's one-word form, with and without a capital, at a sentence end, in a list
    assert check(NOTICE.format(name=lead), lead) == []
    assert check(NOTICE.format(name=lead.lower()), lead.lower()) == []
    assert check(f"Deliveries are 14 days late at {lead}. Orders are affected.", lead) == []
    assert check(f"{lead}, our supplier, reports 14 days of delay.", lead) == []
    # the full name, followed by a new sentence or by a legal form, is of course fine
    assert check(NOTICE.format(name=legal), legal) == []
    assert check(f"Running 14 days behind: {legal}. Orders slip.", legal) == []
    # the short name is fine where the notice elsewhere writes the supplier's own full name
    assert check(f"{legal} reports 14 days of delay. {lead} will confirm.", lead) == []
    # ... and a different company starting with the same word is not, in any case style
    assert check(NOTICE.format(name=f"{lead} Zzyzx Works"), lead) == ["entity_name_continues"]
    assert check(NOTICE.format(name=f"{lead.upper()} ZZYZX WORKS"), lead) == ["entity_name_continues"]
    assert check(NOTICE.format(name=f"{lead.lower()} {other_word} ltd."), lead.lower()) == [
        "entity_name_continues"]
    # an EXACT match is held to the same rule: the whole name, then more name
    whole = " ".join(legal.split()[:len(scm_tools.company_core(legal))])
    assert check(f"{whole} Zzyzx Europe GmbH has a 14 days delay.", whole) == [
        "entity_name_continues"]
    box.close()


def test_name_tokens_agree_with_the_resolver_on_every_dev_notice(cfg, key):
    for ks in key["scenarios"]:
        box = Toolbox(cfg.database, ks["event_id"])
        text = box.notice_text()
        assert [t[0] for t in grounding.name_tokens(text)] == scm_tools.tokens(text)
        box.close()


# ====================================================== 2. single-LLM system


def _single(cfg, ks, behaviour):
    sdk = FakeSDK({"single": behaviour})
    return run(run_single_llm(cfg, scenario_for(cfg, ks), query_fn=sdk)), sdk


def test_single_llm_challenge_is_an_escalation_not_monitor(cfg, key):
    """Its assessing-risk skill tells it to challenge a doubtful signal;
    there is nobody to answer. Before the fix this ended as ``monitor``."""
    ks = pick(key, "mitigate", lambda s: costly(s) and direct(s))

    async def doubtful(_prompt, call):
        signal = await honest_signal(ks["event_id"], **reading(cfg, ks))("", call)
        await testing.load(call, skills.ASSESSING_RISK, skills.PLANNING_MITIGATION)
        scope = {"entity_type": signal["entity"]["entity_type"],
                 "entity_id": signal["entity"]["entity_id"],
                 "delay_days": signal["delay"]["delay_days"]}
        return {"signal": signal, "plan": None, "commit": None,
                "risk": {"status": "challenge", "scope": scope, "assessments": [], "summary": "?",
                         "challenge": {"code": "delay_figure_misread", "disputed": "delay",
                                       "detail": "not sure which figure is confirmed",
                                       "notice_quote": signal["delay"]["quote"]}}}

    result, _ = _single(cfg, ks, doubtful)
    assert result.outcome == "escalate" and result.actions == []
    assert result.escalation["code"] == "unresolved_challenge"
    assert result.escalation["source"] == "single_llm"
    assert result.interactions["challenge_resolution"] == "unresolved"


def test_single_llm_time_and_revision_allowance_are_scaled_to_its_work(cfg, key):
    ks = pick(key, "mitigate", lambda s: costly(s) and direct(s))
    verdicts = []

    async def never_right(_prompt, call):
        signal = await honest_signal(ks["event_id"], **reading(cfg, ks))("", call)
        risk = await testing.honest_risk(testing.as_prompt(signal), call)
        plan = await testing.honest_plan(testing.as_prompt(risk), call)
        plan["recommendations"][0]["action_cost"] += 5
        for _ in range(6):
            verdicts.append(await call("propose_plan", {"signal": signal, "risk": risk, "plan": plan}))
        return {"signal": signal, "risk": risk, "plan": plan, "commit": None}

    result, sdk = _single(cfg, ks, never_right)
    # one declaration plus one revision per stage of the pipeline (3 stages x revision_rounds)
    allowed = 1 + 3 * cfg.revision_rounds
    assert [v["ok"] for v in verdicts] == [True] * allowed + [False] * (6 - allowed)
    assert verdicts[allowed - 1]["result"]["declarations_left"] == 0
    assert result.outcome == "escalate" and result.actions == []
    start = next(e for e in events(cfg, result) if e["type"] == "agent_start")
    assert start["data"]["timeout_s"] == pytest.approx(
        cfg.session_timeout_s * SINGLE_LLM_SESSION_EQUIVALENTS)
    # the multi-agent sessions keep the per-session limit
    result, _ = go(cfg, ks, honest(cfg, ks))
    assert {e["data"]["timeout_s"] for e in events(cfg, result) if e["type"] == "agent_start"} == {
        cfg.session_timeout_s}


# ================================================ 4. isolation and credentials


def test_isolation_is_recorded_once_per_run_and_every_session_is_checked(cfg, key):
    ks = pick(key, "mitigate", costly)
    result, sdk = go(cfg, ks, honest(cfg, ks))
    trace = events(cfg, result)
    isolation = [e["data"] for e in trace if e["type"] == "isolation"]
    assert len(isolation) == 1 and len(sdk.sessions) > 1
    record = isolation[0]
    assert record["passed"] is True
    for field in ("credential", "skills_listed", "plugins", "slash_commands", "agents",
                  "output_style", "instruction_files", "skills_in_context"):
        assert field in record
    assert record["credential"] == {"api_key_source": "none", "api_key_env_opt_in": False,
                                    "env_vars_removed": [], "env_vars_passed_to_cli": []}
    assert record["instruction_files"] == [{"path": "agent_workspace/CLAUDE.md", "type": "Project",
                                            "tokens": 0, "inside_workspace": True}]
    assert record["skills_listed_not_ours"] == []
    # each session's context holds its own role's skills and nothing else
    contexts = [e for e in trace if e["type"] == "session_context"]
    assert len(contexts) == len(sdk.sessions)
    for e in contexts:
        assert set(e["data"]["skills_in_context"]) == set(skills.ROLE_SKILLS[e["agent"]])
    assert str(Path.home()) not in (cfg.results_dir / result.trace_file).read_text()


@pytest.mark.parametrize("pollution", ["instruction_file", "foreign_skill", "probe_fails"])
def test_a_session_loading_anything_foreign_fails_the_run(cfg, key, pollution):
    ks = pick(key, "mitigate", costly)
    sdk = FakeSDK(honest(cfg, ks))
    if pollution == "instruction_file":
        sdk.instruction_files.append({"path": str(Path.home() / ".claude" / "CLAUDE.md"),
                                      "type": "User", "tokens": 10})
    elif pollution == "foreign_skill":
        sdk.stray_context_skills = ["deep-research"]
    else:
        async def broken(_options):
            raise RuntimeError("no answer")
        sdk.probe_session_context = broken
    result, _ = go(cfg, ks, {}, sdk=sdk)
    assert sdk.sessions == []                       # no model turn was made
    assert result.outcome == "escalate" and result.actions == []
    assert result.error.startswith(IsolationError.__name__)
    assert result.escalation["code"] == "internal_error"
    failed = [e["data"] for e in events(cfg, result) if e["type"] == "isolation"]
    assert len(failed) == 1 and failed[0]["passed"] is False
    expected = {"instruction_file": "~/.claude/CLAUDE.md", "foreign_skill": "deep-research",
                "probe_fails": "could not establish"}[pollution]
    assert expected in failed[0]["error"]


def test_preflight_covers_the_user_level_instruction_file(tmp_path):
    assert skills.isolation_problems() == []          # on this machine, as configured
    home = tmp_path / "home"
    (home / ".claude" / "rules").mkdir(parents=True)
    (home / ".claude" / "CLAUDE.md").write_text("personal instructions")
    (home / ".claude" / "rules" / "style.md").write_text("personal rule")
    assert skills.isolation_problems(home=home) == []     # covered by the workspace's patterns
    assert {p.name for p in skills.user_instruction_files(home)} == {"CLAUDE.md", "style.md"}

    workspace = tmp_path / "ws"
    shutil.copytree(AGENT_WORKSPACE, workspace)
    settings = workspace / ".claude" / "settings.json"
    data = json.loads(settings.read_text())
    data["claudeMdExcludes"] = [p for p in data["claudeMdExcludes"] if "rules" in p]
    settings.write_text(json.dumps(data))
    problems = skills.isolation_problems(workspace, home=home)
    assert len(problems) == 1 and "CLAUDE.md is not covered" in problems[0]
    settings.unlink()                                     # no settings: nothing is excluded
    assert len(skills.isolation_problems(workspace, home=home)) == 2


def test_api_key_variables_are_kept_from_the_cli_unless_opted_in(cfg, key, monkeypatch):
    secret = "sk-ant-test-" + "x" * 24
    monkeypatch.setenv("ANTHROPIC_API_KEY", secret)
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", secret)
    ks = pick(key, "monitor")

    result, sdk = go(cfg, ks, honest(cfg, ks))
    assert sdk.environments and all(not any(env.values()) for env in sdk.environments)
    assert os.environ["ANTHROPIC_API_KEY"] == secret          # restored for the caller
    record = next(e["data"] for e in events(cfg, result) if e["type"] == "isolation")
    assert record["credential"]["env_vars_removed"] == ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"]
    assert record["credential"]["api_key_env_opt_in"] is False
    assert secret not in (cfg.results_dir / result.trace_file).read_text()

    opted = dataclasses.replace(cfg, use_api_key_from_env=True)
    sdk = FakeSDK(honest(cfg, ks))
    sdk.api_key_source = "ANTHROPIC_API_KEY"
    result, sdk = go(opted, ks, {}, sdk=sdk)
    assert all(all(env.values()) for env in sdk.environments)
    record = next(e["data"] for e in events(opted, result) if e["type"] == "isolation")
    assert record["credential"] == {
        "api_key_source": "ANTHROPIC_API_KEY", "api_key_env_opt_in": True, "env_vars_removed": [],
        "env_vars_passed_to_cli": ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"]}
    assert secret not in (opted.results_dir / result.trace_file).read_text()
    assert load_config(split="dev").use_api_key_from_env is False


def test_session_options_switch_off_bundled_skills_and_builtin_plugins(cfg, key):
    ks = pick(key, "monitor")
    _, sdk = go(cfg, ks, honest(cfg, ks))
    for session in sdk.sessions:
        o = session["options"]
        assert o.env["CLAUDE_CODE_DISABLE_BUNDLED_SKILLS"] == "1"
        assert o.setting_sources == ["project"] and Path(o.cwd) == AGENT_WORKSPACE
        assert set(o.skills) <= set(skills.ALL_SKILLS) and not o.plugins
    settings = json.loads((AGENT_WORKSPACE / ".claude" / "settings.json").read_text())
    assert settings["disableBundledSkills"] is True
    assert settings["enabledPlugins"] and not any(settings["enabledPlugins"].values())


# ======================================================== 5. enforcement gaps


def test_every_call_counts_towards_the_cap_including_skills_and_denied_calls(cfg, key):
    """The review's fake session made 405 calls (200 skill loads, 200 denied
    calls) without touching the cap."""
    ks = pick(key, "mitigate", direct)
    made = {"n": 0, "denied_by_cap": 0}

    async def spinner(prompt, call):
        for i in range(400):
            out = await (call("Skill", {"skill": skills.READING_NOTICES}) if i < 200 else
                         call(SUBMIT_ACTION, {"po_id": "x", "option": "wait", "supplier_id": "y"}))
            made["n"] += 1
            if "cap" in str(out.get("denied", "")):
                made["denied_by_cap"] += 1
                break
        return await honest_signal(ks["event_id"], **reading(cfg, ks))(prompt, call)

    for style, behaviour in (("skills", spinner),):
        result, sdk = go(cfg, ks, {**honest(cfg, ks), "signal": behaviour})
        start = next(e["data"] for e in events(cfg, result) if e["type"] == "agent_start")
        cap = start["call_cap"]
        assert cap == start["max_tool_calls"] + len(skills.ROLE_SKILLS["signal_monitor"])
        assert made == {"n": cap + 1, "denied_by_cap": 1}, style
        assert result.outcome == "escalate" and result.escalation["code"] == "step_cap"

    made.update(n=0, denied_by_cap=0)

    async def refused_forever(prompt, call):
        for _ in range(400):
            out = await call(SUBMIT_ACTION, {"po_id": "x", "option": "wait", "supplier_id": "y"})
            made["n"] += 1
            if "cap" in str(out.get("denied", "")):
                break
        return await honest_signal(ks["event_id"], **reading(cfg, ks))(prompt, call)

    result, _ = go(cfg, ks, {**honest(cfg, ks), "signal": refused_forever})
    assert made["n"] == cap + 1 and result.escalation["code"] == "step_cap"


def test_an_honest_run_stays_inside_the_cap(cfg, key):
    for outcome in ("mitigate", "monitor", "no_exposure"):
        ks = pick(key, outcome)
        result, _ = go(cfg, ks, honest(cfg, ks))
        assert result.outcome == outcome and result.error is None


def test_memory_provenance_is_the_exact_reviewer_identity(tmp_path):
    def store():
        return MemoryStore(tmp_path / "facts.jsonl", mode="on", run_id="r", event_id="e", split="dev")

    human = {"decision": "approved", "decided_by": "human", "reviewer": HUMAN_REVIEWER_ID}
    for reviewer in ("human", "humanoid-agent", "human:someone-else", "HUMAN:TERMINAL", None):
        with pytest.raises(MemoryWriteRefused, match="reviewer"):
            store().remember("alias_confirmation", "Acme", {"entity_id": "SUP-1"},
                             {**human, "reviewer": reviewer})
    fact = store().remember("alias_confirmation", "Acme", {"entity_id": "SUP-1"}, human)
    assert fact["provenance"]["confirmed_by"] == HUMAN_REVIEWER_ID == "human:terminal"

    provenance = dict(fact["provenance"])
    with open(tmp_path / "facts.jsonl", "a", encoding="utf-8") as handle:
        for i, who in enumerate(("humanoid-agent", "human", "human:someone-else")):
            handle.write(json.dumps({**fact, "fact_id": f"forged-{i}",
                                     "provenance": {**provenance, "confirmed_by": who}}) + "\n")
    served = store().recall("alias_confirmation", "Acme")
    assert [f["fact_id"] for f in served["facts"]] == [fact["fact_id"]]
    assert served["dropped_without_provenance"] == 3
    assert not memory.has_provenance({"provenance": {**provenance, "confirmed_by": "humanoid"}})


def test_read_notice_and_stock_position_are_skill_gated(cfg, key):
    assert skills.TOOL_SKILL[READ_NOTICE] == skills.READING_NOTICES
    assert skills.TOOL_SKILL[GET_STOCK_POSITION] == skills.ASSESSING_RISK
    ks = pick(key, "mitigate", direct)
    seen = {}

    async def eager_signal(prompt, call):
        seen["notice"] = await call(READ_NOTICE, {"event_id": ks["event_id"]})
        return await honest_signal(ks["event_id"], **reading(cfg, ks))(prompt, call)

    async def eager_risk(prompt, call):
        order = testing.handoff_in(prompt)["payload"]["affected_orders"][0]
        seen["stock"] = await call(GET_STOCK_POSITION, {"sku_id": order["sku_id"]})
        out = await testing.honest_risk(prompt, call)
        seen["stock_after"] = await call(GET_STOCK_POSITION, {"sku_id": order["sku_id"]})
        return out

    result, _ = go(cfg, ks, {**honest(cfg, ks), "signal": eager_signal, "risk": eager_risk})
    assert "scm-reading-notices" in seen["notice"]["denied"]
    assert "scm-assessing-risk" in seen["stock"]["denied"] and seen["stock_after"]["ok"]
    assert result.outcome == "mitigate"


def test_the_toolbox_checks_the_role_itself(cfg, key, tmp_path):
    """``Toolbox.call`` used to trust whoever called it: only the session's
    tool list and the hook stood between the Risk Assessor and the fact
    store (or any agent and ``submit_action``)."""
    ks = pick(key, "mitigate", direct)
    store = MemoryStore(tmp_path / "facts.jsonl", mode="on", run_id="r", event_id=ks["event_id"],
                        split="dev")
    box = Toolbox(cfg.database, ks["event_id"], memory=store)
    recall = {"kind": "alias_confirmation", "key": "Acme"}
    assert box.call(RECALL_FACTS, recall)["ok"]                 # plain code (no session)

    box.enter("risk_assessor")
    refused = box.call(RECALL_FACTS, recall)
    assert not refused["ok"] and "not a tool of risk_assessor" in refused["message"]
    assert not box.call(READ_NOTICE, {"event_id": ks["event_id"]})["ok"]
    assert not box.call(SUBMIT_ACTION, {"po_id": "x", "option": "wait", "supplier_id": "y"})["ok"]
    assert box.ledger[-1].agent == "risk_assessor" and not box.ledger[-1].ok   # on the record
    box.enter("signal_monitor")
    assert box.call(RECALL_FACTS, recall)["ok"] and box.call(READ_NOTICE, {"event_id": ks["event_id"]})["ok"]
    assert not box.call(ASSESS_ORDER_RISK, {"po_id": "x", "entity_type": "supplier",
                                            "entity_id": "y", "delay_days": 1})["ok"]
    box.enter("mitigation_planner", "commit")
    assert "not a tool" in box.call("get_mitigation_options", {
        "po_id": "x", "entity_type": "supplier", "entity_id": "y", "delay_days": 1})["message"]
    box.enter("somebody_else")
    assert not box.call(READ_NOTICE, {"event_id": ks["event_id"]})["ok"]
    box.leave()
    assert box.call(READ_NOTICE, {"event_id": ks["event_id"]})["ok"]
    box.close()


def test_the_trace_records_what_each_skill_load_returned(cfg, key):
    ks = pick(key, "mitigate", costly)
    result, _ = go(cfg, ks, honest(cfg, ks))
    loads = [e["data"] for e in events(cfg, result) if e["type"] == "skill_loaded"]
    assert loads
    for load in loads:
        body = skills.skill_file(load["skill"]).read_text(encoding="utf-8")
        assert load["response_chars"] == len(body)
        assert load["response_sha256"] == hashlib.sha256(body.encode("utf-8")).hexdigest()
        # (the fake returns the body; the live CLI returns a short acknowledgement, which is
        # then kept verbatim) and the file that was loaded is pinned either way
        assert load["skill_file_sha256"] == load["response_sha256"]
        assert load["response_text"] is None or len(load["response_text"]) <= 300


# ============================================================ 6. delay wording

WORDING = ("{name} has quarantined recent production. The current ETA of each purchase order "
           "currently open with {name} moves out by {wording}.")
WEEKS = lambda n: (DURATION_TO_DAYS, {"weeks": n, "days": 0, "hours": 0})          # noqa: E731
DEC_8_TO_24 = (DAYS_BETWEEN, {"start_date": "2026-12-08", "end_date": "2026-12-24"})

ACCEPTED = [
    # wording in the notice, delay_days, quote, basis, arithmetic call, other durations
    ("14 days", 14, "14 days", "stated_days", None, None),
    ("14 working days", 14, "14 working days", "stated_days", None, None),
    ("14 calendar days", 14, "14 calendar days", "stated_days", None, None),
    ("fourteen (14) days", 14, "fourteen (14) days", "stated_days", None, None),
    ("a fortnight", 14, "a fortnight", "stated_weeks", WEEKS(2), None),
    ("a week", 7, "a week", "stated_weeks", WEEKS(1), None),
    ("14d", 14, "14d", "stated_days", None, None),
    ("2 wks", 14, "2 wks", "stated_weeks", WEEKS(2), None),
    ("a 14-day period", 14, "14-day", "stated_days", None, None),
    ("one hundred and twenty days", 120, "one hundred and twenty days", "stated_days", None, None),
    ("48 hrs", 2, "48 hrs", "stated_hours",
     (DURATION_TO_DAYS, {"weeks": 0, "days": 0, "hours": 48}), None),
    ("the slip from 8 Dec to 24 Dec", 16, "8 Dec to 24 Dec", "date_shift", DEC_8_TO_24, None),
    ("the slip from December 8 to December 24", 16, "December 8 to December 24", "date_shift",
     DEC_8_TO_24, None),
    ("the slip from 8th December 2026 to December 24th, 2026", 16,
     "8th December 2026 to December 24th, 2026", "date_shift", DEC_8_TO_24, None),
    ("the slip from 13/12/2026 to 24/12/2026", 11, "13/12/2026 to 24/12/2026", "date_shift",
     (DAYS_BETWEEN, {"start_date": "2026-12-13", "end_date": "2026-12-24"}), None),
    ("two weeks (14 days)", 14, "two weeks", "stated_weeks", WEEKS(2),
     [{"quote": "14 days", "role": "equivalent"}]),
]
REFUSED = [
    # ... and what an honest reader could be tempted to claim
    ("10-14 days", 14, "10-14 days", "stated_days", None, "range"),
    ("10-14 days", 10, "10-14 days", "stated_days", None, "range"),
    ("10 to 14 days", 14, "10 to 14 days", "stated_days", None, "range"),
    ("10-14 days", 14, "14 days", "stated_days", None, "range"),       # quoting one end only
    ("10 to 14 days", 14, "14 days", "stated_days", None, "range"),
    ("between ten and fourteen days", 14, "ten and fourteen days", "stated_days", None, "range"),
    ("fourteen (15) days", 14, "fourteen (15) days", "stated_days", None, "restates"),
    ("a day and a half", 1, "a day", "stated_days", None, "fraction"),
    ("14 days and a half", 14, "14 days", "stated_days", None, "fraction"),
    ("the slip from 08/12/2026 to 24/12/2026", 16, "08/12/2026 to 24/12/2026", "date_shift",
     DEC_8_TO_24, "day-first or month-first"),
]


def _claim(cfg, key, wording, delay_days, quote, basis, call, other):
    ks = pick(key, "mitigate", direct)
    box = Toolbox(cfg.database, ks["event_id"])
    supplier = next(e for e in box.list_entities() if e["entity_type"] == "supplier")
    with box.notice_reading(WORDING.format(name=supplier["name"], wording=wording)):
        evidence = box.call(*call)["evidence_id"] if call else None
        signal = deterministic.build_signal(
            box, name=supplier["name"], delay_days=delay_days, quote=quote, basis=basis,
            delay_evidence_id=evidence, other_durations=other)
        report = validator.validate_signal(signal, box)
    box.close()
    return report


@pytest.mark.parametrize("case", ACCEPTED, ids=[c[0] for c in ACCEPTED])
def test_ordinary_honest_delay_wording_is_accepted(cfg, key, case):
    report = _claim(cfg, key, *case)
    assert report.passed, [f.message for f in report.errors]


@pytest.mark.parametrize("case", REFUSED, ids=[f"{c[0]} as {c[1]}" for c in REFUSED])
def test_a_range_or_an_ambiguous_date_is_never_resolved_by_code(cfg, key, case):
    *claim, reason = case
    report = _claim(cfg, key, *claim, None)
    assert "delay_figure_not_resolvable" in codes(report)
    message = next(f.message for f in report.errors if f.code == "delay_figure_not_resolvable")
    assert reason in message and "Escalate" in message


def test_a_range_ends_in_an_escalation_with_the_reason(cfg, key, tmp_path):
    ks = pick(key, "mitigate", lambda s: costly(s) and direct(s))
    box = Toolbox(cfg.database, ks["event_id"])
    name = next(e["name"] for e in box.list_entities() if e["entity_type"] == "supplier")
    box.close()
    cfg2 = rewritten(cfg, tmp_path, ks["event_id"], WORDING.format(name=name, wording="10-14 days"))
    picks_the_upper_end = honest_signal(ks["event_id"], name=name, delay_days=14, quote="10-14 days")
    result, sdk = go(cfg2, ks, {**honest(cfg, ks), "signal": picks_the_upper_end})
    assert result.outcome == "escalate" and result.actions == [] and result.delay_days is None
    assert result.escalation["findings"] == ["delay_figure_not_resolvable"]
    assert "range" in result.escalation["detail"]
    assert [s["role"] for s in sdk.sessions] == ["signal", "signal"]


def test_number_words_with_hundreds_parse_whole_or_not_at_all(cfg, key):
    assert phrase_to_int("one hundred and twenty".split()) == 120
    assert phrase_to_int("three hundred".split()) == 300 and phrase_to_int(["a", "hundred"]) == 100
    assert phrase_to_int("twenty two".split()) == 22 and phrase_to_int(["twenty-two"]) == 22
    for junk in ("hundred", "twenty hundred", "one hundred and", "nine twenty", "two and three",
                 "one hundred hundred", "twenty one two"):
        assert phrase_to_int(junk.split()) is None, junk
    figures = lambda text: [str(f) for f in grounding.figures_in(text)]      # noqa: E731
    assert figures("one hundred and twenty days") == ["120 days"]              # was "20 days"
    assert figures("nine twenty days") == [] and figures("2.5 days") == []     # refused, not misread
    for unread in ("a couple of weeks", "several days", "3 months", "on the 24th", "next Friday",
                   "one thousand days", "1.5 weeks", "one and a half days"):
        assert figures(unread) == [], unread
    assert grounding.dates_in("08/12/26 to 24/12/26") == []
    assert figures("two weeks and six days") == ["2 weeks", "6 days"]
    assert figures("nine days at the plant plus a further four days") == ["9 days", "4 days"]
    # the wrong reading of the old parser is now rejected as a mismatch
    report = _claim(cfg, key, "one hundred and twenty days", 20, "one hundred and twenty days",
                    "stated_days", None, None)
    assert codes(report) == ["delay_quote_value_mismatch"]
    # ... and so is quoting only the tail of the number
    report = _claim(cfg, key, "one hundred and twenty days", 20, "twenty days", "stated_days",
                    None, None)
    assert "delay_quote_value_mismatch" in codes(report)


def test_equivalent_role_must_restate_the_same_delay(cfg, key):
    wrong = _claim(cfg, key, "two weeks (15 days)", 14, "two weeks", "stated_weeks", WEEKS(2),
                   [{"quote": "15 days", "role": "equivalent"}])
    assert codes(wrong) == ["delay_other_duration_invalid"]
    in_hours = _claim(cfg, key, "2 days (48 hours)", 2, "2 days", "stated_days", None,
                      [{"quote": "48 hours", "role": "equivalent"}])
    assert in_hours.passed
    unlisted = _claim(cfg, key, "two weeks (14 days)", 14, "two weeks", "stated_weeks", WEEKS(2), None)
    assert codes(unlisted) == ["delay_unaccounted_duration"]


def test_extended_forms_are_checked_when_quoted_but_not_demanded(cfg, key):
    """A core-form figure left out of the hand-off is a finding; an extended
    form ("a day", "2 wks") elsewhere in the notice is not (stated limit)."""
    core = _claim(cfg, key, "14 days. Normal transit time is 30 days", 14, "14 days",
                  "stated_days", None, None)
    assert codes(core) == ["delay_unaccounted_duration"]
    soft = _claim(cfg, key, "14 days. Trucks leave twice a day and customs takes 2 wks", 14,
                  "14 days", "stated_days", None, None)
    assert soft.passed
    assert [f.soft for f in grounding.figures_in("14 days, a day, 2 wks, 10 to 12 days")] == [
        False, True, True, False]


# ================================================================== 7. README

README = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
EXAMPLES = PROJECT_ROOT / "results" / "traces" / "examples"
_EXAMPLE = re.compile(r"<!-- example: (\w+) from (\S+) -->\n+```json\n(.*?)```", re.S)


def _contained(needle, haystack) -> bool:
    """Is ``needle`` a JSON value somewhere inside ``haystack``?"""
    if needle == haystack:
        return True
    children = haystack.values() if isinstance(haystack, dict) else haystack \
        if isinstance(haystack, list) else ()
    return any(_contained(needle, child) for child in children)


def test_every_readme_message_example_is_valid_and_comes_from_a_tracked_trace():
    section = README.split("## Message schema")[1].split("\n## ")[0]
    examples = _EXAMPLE.findall(section)
    assert len(examples) == section.count("```json") >= 9     # no unlabelled JSON block
    seen = set()
    for model_name, trace_name, body in examples:
        data = json.loads(body)
        getattr(schemas, model_name).model_validate(data)
        trace_file = EXAMPLES / trace_name
        assert trace_file.is_file(), trace_name
        trace = [json.loads(line) for line in trace_file.read_text().splitlines()]
        assert _contained(data, trace), f"{model_name} example is not in {trace_name}"
        seen.add(model_name)
    assert {"AgentMessage", "SignalPayload", "RiskPayload", "RiskAssessment", "ChallengePayload",
            "ChallengeReplyPayload", "RevisionRequestPayload", "Recommendation",
            "CommitPayload"} <= seen
    # every run id the README quotes exists in the example traces it points at
    tracked = "".join(p.read_text() for p in EXAMPLES.glob("*.jsonl"))
    quoted = set(re.findall(r"run-[0-9a-f]{12}", README))
    assert quoted and all(run_id in tracked for run_id in quoted)


def test_readme_documents_the_schema_as_it_is():
    section = README.split("## Message schema")[1].split("\n## ")[0]
    assert f"version {schemas.SCHEMA_VERSION}" in README
    for role in schemas.DurationRole.__args__:
        assert f"`{role}`" in section
    assert "`component`" not in README
    for basis in schemas.DelayBasis.__args__:
        assert f"`{basis}`" in section


def test_readme_and_cli_describe_hybrid_as_having_no_second_reader(capsys):
    row = next(line for line in README.splitlines() if line.startswith("| `hybrid` | "))
    assert "no second read" in row
    with pytest.raises(SystemExit):
        cli_main(["run", "--help"])
    assert "no second read" in " ".join(capsys.readouterr().out.split())


def test_readme_timing_figures_match_the_traces_on_disk():
    """The numbers next to the timeout constant, re-read from the five live
    traces the README cites (tracked in the repository)."""
    sessions, runs = [], []
    cited = sorted(re.findall(r"results/traces/(dev-SCN-\d+-agents-20261208T0654\d+\.jsonl|"
                              r"dev-SCN-\d+-agents-20261208T065[56]\d+\.jsonl)", README))
    assert len(set(cited)) == 5
    for name in set(cited):
        for line in (PROJECT_ROOT / "results" / "traces" / name).read_text().splitlines():
            event = json.loads(line)
            if event["type"] == "agent_end":
                sessions.append(event["data"]["usage"]["wall_clock_s"])
            elif event["type"] == "run_end":
                runs.append(event["data"]["result"]["wall_clock_s"])
    assert (len(sessions), min(sessions), max(sessions), max(runs)) == (11, 5.96, 30.609, 70.954)
    assert "11 sessions" in README
    for figure in ("30.6", "5.96", "70.95", "91.8"):
        assert figure in README, figure
