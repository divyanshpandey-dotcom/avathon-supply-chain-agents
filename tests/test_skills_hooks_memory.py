"""Skills, hooks and memory: the three SDK features the design leans on.

All offline. The fake SDK models skill discovery the way the SDK documents
it (``Skill`` in ``tools``, the name in ``skills``, a SKILL.md under
``<cwd>/.claude/skills`` with the ``project`` setting source). What a real
model does with a skill, and whether it chooses to load one unprompted, is
not something these tests can show.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import sqlite3
from collections import Counter

import pytest

from _support import costly, direct, events, honest, pick, reading, run, scenario_for
from eval.scorer import load_key
from scm.tools import company_core
from scm_agents import memory, prompts, skills, testing, validator
from scm_agents.config import AGENT_WORKSPACE, PROJECT_ROOT, RunConfig, load_config
from scm_agents.memory import MemoryStore, MemoryWriteRefused
from scm_agents.orchestrator import run_multi_agent
from scm_agents.schemas import SignalPayload
from scm_agents.sdk_runner import IsolationError, skill_name
from scm_agents.testing import FakeSDK, honest_signal
from scm_agents.toolbox import (
    FIND_AFFECTED_ORDERS, RECALL_FACTS, RESOLVE_ENTITY, TOOL_SPECS, role_tools,
)


@pytest.fixture(scope="module")
def key():
    return load_key("dev")


@pytest.fixture()
def cfg(tmp_path):
    return load_config(split="dev", results_dir=tmp_path, approval_threshold=0.0,
                       memory_file=tmp_path / "memory" / "facts.jsonl")


def go(cfg, ks, behaviours, **kw):
    sdk = FakeSDK(behaviours)
    return run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk, **kw)), sdk


# ====================================================================== skills


def test_every_skill_is_one_self_contained_file_with_valid_frontmatter():
    on_disk = sorted(p.name for p in skills.SKILLS_DIR.iterdir() if p.is_dir())
    assert on_disk == sorted(skills.ALL_SKILLS)
    for name in skills.ALL_SKILLS:
        folder = skills.SKILLS_DIR / name
        # supporting files could only be read with Read / Bash, which no agent has
        assert [p.name for p in folder.iterdir()] == ["SKILL.md"]
        meta = skills.frontmatter(name)
        assert meta["name"] == name and len(meta["description"]) > 20
        assert re.fullmatch(r"[a-z0-9-]+", name)


def test_each_role_sees_only_its_own_skills_and_every_role_can_escalate():
    roles = {r: set(s) for r, s in skills.ROLE_SKILLS.items() if r != "single_llm"}
    assert set().union(*roles.values()) == set(skills.ALL_SKILLS)
    shared = set.intersection(*roles.values())
    assert shared == {skills.ESCALATION_POLICY}
    for a in roles:
        for b in roles:
            if a != b:
                assert roles[a] & roles[b] == shared
    # required skills are loadable by the role that needs them
    for (agent, _phase), required in skills.REQUIRED_SKILLS.items():
        assert set(required) <= set(skills.ROLE_SKILLS[agent])
    # every gated tool is gated by a skill its role can load
    for role, tools in (("signal_monitor", role_tools("signal_monitor")),
                        ("risk_assessor", role_tools("risk_assessor")),
                        ("mitigation_planner", role_tools("mitigation_planner")
                         + role_tools("mitigation_planner:commit"))):
        for tool in tools:
            if tool in skills.TOOL_SKILL:
                assert skills.TOOL_SKILL[tool] in skills.ROLE_SKILLS[role], tool


def test_system_prompts_are_short_and_name_the_skills_instead_of_repeating_them():
    for agent, template in (("signal_monitor", prompts.SIGNAL_MONITOR_PROMPT),
                            ("risk_assessor", prompts.RISK_ASSESSOR_PROMPT),
                            ("mitigation_planner", prompts.MITIGATION_PLANNER_PROMPT)):
        prompt = prompts.system_prompt(template, skills.ROLE_SKILLS[agent])
        bodies = [skills.skill_file(n).read_text(encoding="utf-8") for n in skills.ROLE_SKILLS[agent]]
        assert all(name in prompt for name in skills.ROLE_SKILLS[agent])
        assert len(prompt) < sum(len(b) for b in bodies)
        assert "Skill" in prompt and "system reminder" in prompt.lower()


def test_trace_records_which_agent_loaded_which_skill_and_when(cfg, key):
    ks = pick(key, "mitigate", costly)
    result, sdk = go(cfg, ks, honest(cfg, ks))
    trace = events(cfg, result)
    loaded = [(e["agent"], e["data"]["phase"], e["data"]["skill"]) for e in trace
              if e["type"] == "skill_loaded"]
    called = [(s["options"].system_prompt and s["role"], args["skill"])
              for s in sdk.sessions for name, args in s["calls"] if name == "Skill"]
    assert len(loaded) == len(called) > 0
    assert ("signal_monitor", "main", skills.READING_NOTICES) in loaded
    assert ("risk_assessor", "main", skills.ASSESSING_RISK) in loaded
    assert ("mitigation_planner", "commit", skills.PLANNING_MITIGATION) in loaded
    assert all(e["t_rel_s"] >= 0 and e["seq"] > 0 for e in trace if e["type"] == "skill_loaded")
    # one check per hand-off: required vs loaded, by the validator
    checks = [e for e in trace if e["type"] == "skill_check"]
    assert len(checks) == len(sdk.sessions) and all(e["data"]["passed"] for e in checks)
    assert all(e["agent"] == "validator" for e in checks)
    # per-session summary on agent_end, and the SDK's own list on session_init
    ends = [e["data"]["skills_loaded"] for e in trace if e["type"] == "agent_end"]
    assert all(ends)
    inits = [e["data"]["skills"] for e in trace if e["type"] == "session_init"]
    assert inits[0] == list(skills.ROLE_SKILLS["signal_monitor"])


def test_hook_refuses_a_domain_tool_until_its_skill_is_loaded(cfg, key):
    ks = pick(key, "mitigate", costly)
    seen = {}

    async def eager(prompt, call):
        seen["early"] = await call(RESOLVE_ENTITY, {"name": "anything"})
        return await honest(cfg, ks)["signal"](prompt, call)

    result, _ = go(cfg, ks, {**honest(cfg, ks), "signal": eager})
    assert "Load the skill scm-reading-notices" in seen["early"]["denied"]
    denied = next(e for e in events(cfg, result) if e["type"] == "tool_denied")
    assert denied["data"]["tool"] == "resolve_entity" and "has not been loaded" in denied["data"]["reason"]
    # the refused call never reached the tool: nothing in the evidence ledger for it
    calls = [e["data"]["tool"] for e in events(cfg, result) if e["type"] == "tool_call"]
    assert calls[0] == "read_notice"
    assert result.outcome == "mitigate"


def test_handoff_without_the_required_skill_is_retried_once_then_escalated(cfg, key):
    ks = pick(key, "mitigate", costly)
    case_signal = {}

    async def capture(prompt, call):
        case_signal["v"] = await honest(cfg, ks)["signal"](prompt, call)
        return case_signal["v"]
    go(cfg, ks, {**honest(cfg, ks), "signal": capture})

    prompts_seen = []

    async def from_memory(prompt, _call):
        """A well-formed hand-off produced without loading any skill."""
        prompts_seen.append(prompt)
        return case_signal["v"]

    result, sdk = go(cfg, ks, {**honest(cfg, ks), "signal": from_memory})
    assert result.outcome == "escalate" and result.escalation["code"] == "skill_not_loaded"
    assert result.escalation["source"] == "signal_monitor"
    assert len(sdk.sessions) == 1 + cfg.skill_retries == 2
    assert result.interactions["skill_retries"] == 1
    assert "scm-reading-notices" in prompts_seen[1] and prompts_seen[1] != prompts_seen[0]
    checks = [e["data"] for e in events(cfg, result) if e["type"] == "skill_check"]
    assert [c["passed"] for c in checks] == [False, False] and checks[0]["missing"]
    assert result.entity_id is None                       # nothing delivered

    attempts = {"n": 0}

    async def learns(prompt, call):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return case_signal["v"]
        return await honest(cfg, ks)["signal"](prompt, call)

    result, sdk = go(cfg, ks, {**honest(cfg, ks), "signal": learns})
    assert result.outcome == "mitigate" and result.interactions["skill_retries"] == 1


def test_isolation_preflight_fails_closed(tmp_path, cfg, key, monkeypatch):
    assert skills.isolation_problems() == []              # the checked-in workspace is clean
    settings = json.loads((AGENT_WORKSPACE / ".claude" / "settings.json").read_text())
    assert settings["autoMemoryEnabled"] is False
    assert any("CLAUDE.md" in g for g in settings["claudeMdExcludes"])
    assert not (AGENT_WORKSPACE / ".claude" / "settings.local.json").exists()

    workspace = tmp_path / "outer" / "inner" / "agent_workspace"
    (workspace / ".claude" / "skills").mkdir(parents=True)
    problems = skills.isolation_problems(workspace, home=tmp_path / 'nobody')
    assert any("CLAUDE.md" in p for p in problems) and any("missing" in p for p in problems)
    for name in skills.ALL_SKILLS:
        (workspace / ".claude" / "skills" / name).mkdir()
        (workspace / ".claude" / "skills" / name / "SKILL.md").write_text("---\nname: x\n---\n")
    (workspace / "CLAUDE.md").write_text("conventions")
    assert skills.isolation_problems(workspace, home=tmp_path / 'nobody') == []
    (tmp_path / "outer" / "CLAUDE.md").write_text("someone else's instructions")
    problems = skills.isolation_problems(workspace, home=tmp_path / 'nobody')
    assert len(problems) == 1 and "would be loaded into every agent session" in problems[0]

    # a session refuses to start rather than run with foreign instructions
    monkeypatch.setattr(skills, "isolation_problems", lambda *_: ["x/CLAUDE.md would be loaded"])
    ks = pick(key, "mitigate")
    result, sdk = go(cfg, ks, honest(cfg, ks))
    assert sdk.sessions == [] and result.outcome == "escalate"
    assert IsolationError.__name__ in result.error and result.escalation["code"] == "internal_error"


def test_skill_tool_input_is_read_under_any_documented_key():
    assert skill_name({"skill": "a"}) == skill_name({"name": "a"}) == skill_name({"command": "/a"}) == "a"
    assert skill_name(None) == "" and skill_name({}) == ""


def _database(split: str) -> sqlite3.Connection:
    return sqlite3.connect(f"file:{load_config(split=split).database}?mode=ro", uri=True)


def _notices(split: str) -> list[str]:
    conn = _database(split)
    try:
        return [text for (text,) in conn.execute("SELECT notice_text FROM disruption_events")]
    finally:
        conn.close()


def _word_runs(text: str, n: int) -> dict[str, int]:
    """Every run of ``n`` words in ``text`` -> the line its first word is on."""
    words = [(m.group().lower(), text.count("\n", 0, m.start()) + 1)
             for m in re.finditer(r"[A-Za-z]+", text)]
    runs: dict[str, int] = {}
    for i in range(len(words) - n + 1):
        runs.setdefault(" ".join(w for w, _ in words[i:i + n]), words[i][1])
    return runs


#: Length of a word run that counts as held-out wording when it occurs in a
#: SINGLE held-out notice. Runs shared by two or more held-out notices (a
#: template) are caught from four words on; for a single notice four- and
#: five-word runs of ordinary English collide with prose by chance, so the
#: bar is six.
SINGLE_NOTICE_RUN = 6
_ID = re.compile(r"\b[A-Z]{2,4}-\d{2,}\b")


def _heldout_only_wording() -> dict[int, set[str]]:
    """``{run length: runs}`` that occur in held-out notices and in no dev
    notice: four-word runs shared by at least two held-out notices, and
    ``SINGLE_NOTICE_RUN``-word runs of any one held-out notice."""
    dev, heldout = _notices("dev"), _notices("heldout")
    wording: dict[int, set[str]] = {}
    for n, at_least in ((4, 2), (SINGLE_NOTICE_RUN, 1)):
        counts = Counter(run for text in heldout for run in _word_runs(text, n))
        in_dev = {run for text in dev for run in _word_runs(text, n)}
        wording[n] = {run for run, k in counts.items() if k >= at_least} - in_dev
    return wording


def _heldout_only_names_and_ids() -> tuple[set[str], set[str]]:
    """Supplier names (as word runs, legal form aside) and record ids that
    exist in the held-out database or notices and nowhere in dev's."""
    def names_and_ids(split: str) -> tuple[set[str], set[str]]:
        conn = _database(split)
        try:
            names = {" ".join(company_core(name)) for (name,) in conn.execute(
                "SELECT name FROM suppliers")}
            ids = {str(value) for table, column in (
                ("suppliers", "supplier_id"), ("skus", "sku_id"), ("purchase_orders", "po_id"),
                ("shipments", "shipment_id"), ("disruption_events", "event_id"))
                for (value,) in conn.execute(f"SELECT {column} FROM {table}")}
        finally:
            conn.close()
        for text in _notices(split):
            ids |= set(_ID.findall(text))
        return names, ids
    (dev_names, dev_ids), (held_names, held_ids) = names_and_ids("dev"), names_and_ids("heldout")
    return {n for n in held_names - dev_names if " " in n}, held_ids - dev_ids


def _guarded_files() -> dict[str, str]:
    """Everything a model, a developer iterating on prompts, or a reader of
    the documentation sees: the workspace, all code but the notice generator
    (which has to contain the templates), the tests, the evaluation code, the
    README and the data card. NOT the held-out answer key and wording notes
    (``eval/keys/heldout/``), which are the scorer's side."""
    files: dict[str, str] = {}
    paths = [p for p in AGENT_WORKSPACE.rglob("*") if p.is_file()]
    paths += [p for p in (PROJECT_ROOT / "src").rglob("*.py") if "scm_datagen" not in p.parts]
    paths += [p for folder in ("tests", "eval") for p in (PROJECT_ROOT / folder).glob("*.py")]
    paths += [PROJECT_ROOT / "README.md", PROJECT_ROOT / "data" / "DATA_CARD.md"]
    for path in paths:
        files[path.relative_to(PROJECT_ROOT).as_posix()] = path.read_text(encoding="utf-8")
    # what the SDK is handed at run time, as built (not only as written)
    files["<prompts>"] = "\n".join(v for k, v in vars(prompts).items()
                                   if isinstance(v, str) and k.isupper())
    files["<tool specs>"] = "\n".join(spec.description + json.dumps(spec.input_schema)
                                      for spec in TOOL_SPECS.values())
    return files


def _fingerprint(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def heldout_leaks() -> list[str]:
    """``file:line kind sha256-prefix`` for every held-out-only run, supplier
    name or id found in a guarded file. Never the content itself."""
    wording = _heldout_only_wording()
    names, ids = _heldout_only_names_and_ids()
    assert wording[4], "the held-out split is expected to have phrasing of its own"
    by_length = {n: {name for name in names if len(name.split()) == n}
                 for n in {len(name.split()) for name in names}}
    leaks = []
    for file, text in sorted(_guarded_files().items()):
        for n, runs in wording.items():
            leaks += [f"{file}:{line} {n}-word run {_fingerprint(run)}"
                      for run, line in _word_runs(text, n).items() if run in runs]
        folded = re.sub(r"[.&]", lambda m: "" if m.group() == "." else " and ", text)
        for n, wanted in by_length.items():
            leaks += [f"{file}:{line} supplier name {_fingerprint(run)}"
                      for run, line in _word_runs(folded, n).items() if run in wanted]
        leaks += [f"{file}:{text.count(chr(10), 0, m.start()) + 1} record id "
                  f"{_fingerprint(m.group())}" for m in _ID.finditer(text) if m.group() in ids]
    return leaks


def test_nothing_outside_the_scorer_carries_heldout_wording_names_or_ids():
    """Held-out discipline, as far as plain code can hold it. No prompt,
    skill, tool description, workspace file, source file, test, evaluation
    script, the README or the data card may contain

    * a four-word run found in two or more held-out notices and in no dev
      notice (template wording), or a six-word run of any single held-out
      notice that no dev notice has;
    * the name of a supplier that exists only in the held-out master data;
    * a record id (PO, SKU, shipment, supplier, event) that exists only in
      the held-out data.

    A failure names file, line and a hash of the offending text, never the
    text. What this cannot catch: a paraphrase, a single distinctive word, a
    name of one word, or an idea taken from a held-out notice."""
    leaks = heldout_leaks()
    assert not leaks, f"{len(leaks)} held-out-only items in guarded files:\n" + "\n".join(leaks)


def test_the_heldout_guard_notices_a_planted_leak(monkeypatch, tmp_path):
    """The guard is only worth its name if it fires. A phrase and a supplier
    name are planted (synthetic, not from the held-out data) and must be
    reported by location and hash, without the text."""
    import test_skills_hooks_memory as this
    monkeypatch.setattr(this, "_heldout_only_wording", lambda: {
        4: {"zzyzx quartz flange embargo"}, SINGLE_NOTICE_RUN: set()})
    monkeypatch.setattr(this, "_heldout_only_names_and_ids",
                        lambda: ({"zzyzx quartz"}, {"PO-99999"}))
    monkeypatch.setattr(this, "_guarded_files", lambda: {
        "README.md": "clean line\nthe Zzyzx Quartz flange embargo, see PO-99999\n"})
    leaks = this.heldout_leaks()
    assert [leak.rsplit(" ", 1)[0] for leak in leaks] == [
        "README.md:2 4-word run", "README.md:2 supplier name", "README.md:2 record id"]
    assert not any("zzyzx" in leak.lower() or "99999" in leak for leak in leaks)


# ======================================================================= hooks


def test_hooks_enforce_and_observe_and_a_crashing_hook_blocks_the_call(cfg, key):
    ks = pick(key, "mitigate", costly)
    result, sdk = go(cfg, ks, honest(cfg, ks))
    options = sdk.sessions[0]["options"]
    assert set(options.hooks) == {"PreToolUse", "PostToolUse", "PostToolUseFailure"}
    for matchers in options.hooks.values():
        assert len(matchers) == 1 and matchers[0].matcher is None        # every tool
        if hasattr(matchers[0], "on_failure"):
            assert matchers[0].on_failure == "block"
    # observation: every tool call of the fake model is in the trace, with its result
    trace = events(cfg, result)
    n_calls = sum(1 for s in sdk.sessions for name, _ in s["calls"] if name != "Skill")
    assert len([e for e in trace if e["type"] == "tool_call"]) == n_calls
    assert len([e for e in trace if e["type"] in ("tool_result", "tool_failure")]) == n_calls


# ====================================================================== memory


HUMAN = {"decision": "approved", "decided_by": "human", "reviewer": "human:terminal"}


def _store(tmp_path, emitted=None, **over):
    emit = (lambda type_, agent=None, **data: emitted.append((type_, agent, data))) \
        if emitted is not None else None
    return MemoryStore(tmp_path / "facts.jsonl", **{
        "mode": "on", "run_id": "run-abc", "event_id": "EVT-1", "split": "dev", "emit": emit,
        **over})


def test_memory_is_written_only_on_a_human_decision_with_full_provenance(tmp_path):
    emitted = []
    store = _store(tmp_path, emitted)
    for decision in ({**HUMAN, "decided_by": "scripted_policy"},
                     {**HUMAN, "decided_by": "auto_approval_rule"},
                     {**HUMAN, "decided_by": "system_refusal"},
                     {**HUMAN, "decided_by": "signal_monitor"},          # an agent's own conclusion
                     {**HUMAN, "decision": "rejected"},
                     {"decision": "approved"}):
        with pytest.raises(MemoryWriteRefused):
            store.remember("alias_confirmation", "Acme Ltd", {"entity_id": "SUP-1"}, decision)
    with pytest.raises(MemoryWriteRefused):
        store.remember("free_text_note", "x", {}, HUMAN)
    assert memory.read_facts(store.path) == []
    assert [e[0] for e in emitted] == ["memory_write_refused"] * 7

    fact = store.remember("alias_confirmation", "  ACME   Ltd ", {"entity_id": "SUP-1"}, HUMAN)
    assert fact["key"] == "acme ltd" and memory.has_provenance(fact)
    assert fact["provenance"]["confirmed_by"] == "human:terminal"
    assert (fact["provenance"]["run_id"], fact["provenance"]["event_id"]) == ("run-abc", "EVT-1")
    assert emitted[-1][0] == "memory_write" and memory.read_facts(store.path) == [fact]


def test_memory_is_never_written_from_the_heldout_split_or_an_evaluation(tmp_path):
    with pytest.raises(MemoryWriteRefused, match="heldout"):
        _store(tmp_path, split="heldout").remember("alias_confirmation", "x", {}, HUMAN)
    with pytest.raises(ValueError, match="evaluation"):
        _store(tmp_path, evaluation=True)
    with pytest.raises(ValueError, match="memory must be off"):
        RunConfig(evaluation=True, memory_mode="on")
    with pytest.raises(ValueError, match="memory must be off"):
        load_config(memory_mode="on", evaluation=True)
    off = _store(tmp_path, mode="off", evaluation=True)
    assert off.remember("alias_confirmation", "x", {}, HUMAN) is None
    assert not (tmp_path / "facts.jsonl").exists()
    assert RunConfig().memory_mode == "off"               # off unless asked for


def test_recall_serves_only_facts_with_provenance_and_is_always_traced(tmp_path):
    emitted = []
    store = _store(tmp_path, emitted)
    good = store.remember("alias_confirmation", "Acme", {"entity_id": "SUP-1"}, HUMAN)
    with open(store.path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"fact_id": "fact-x", "kind": "alias_confirmation", "key": "acme",
                                 "value": {"entity_id": "SUP-2"}}) + "\n")
        handle.write(json.dumps({"fact_id": "fact-y", "kind": "alias_confirmation", "key": "acme",
                                 "value": {"entity_id": "SUP-3"},
                                 "provenance": {"confirmed_by": "signal_monitor", "run_id": "r",
                                                "event_id": "e", "decision": "approved",
                                                "recorded_at": "t"}}) + "\n")
    out = store.recall("alias_confirmation", "ACME", agent="signal_monitor")
    assert out["facts"] == [good] and out["dropped_without_provenance"] == 2
    assert "not evidence" in out["note"]
    read = emitted[-1]
    assert read[0] == "memory_read" and read[1] == "signal_monitor"
    assert read[2]["fact_ids"] == [good["fact_id"]] and read[2]["dropped_without_provenance"] == 2


def test_memory_reset_restores_the_fixed_checked_in_state(tmp_path):
    assert memory.INITIAL_STATE.is_file() and memory.read_facts(memory.INITIAL_STATE) == []
    store = _store(tmp_path)
    store.remember("alias_confirmation", "Acme", {"entity_id": "SUP-1"}, HUMAN)
    assert len(memory.read_facts(store.path)) == 1
    assert memory.reset(store.path) == 0 and memory.read_facts(store.path) == []


def test_memory_end_to_end_human_writes_agent_reads_validator_wants_fresh_evidence(cfg, key):
    ks = pick(key, "mitigate", lambda s: costly(s) and direct(s))
    on = dataclasses.replace(cfg, memory_mode="on", approval_mode="interactive")
    written = ks["scope"]["name_as_written"]

    # memory off (the default): no recall tool at all, nothing written
    result, sdk = go(cfg, ks, honest(cfg, ks))
    assert all("recall_confirmed_facts" not in " ".join(s["options"].allowed_tools)
               for s in sdk.sessions)
    assert not cfg.memory_file.exists()
    assert not any(e["type"].startswith("memory") for e in events(cfg, result))

    # a scripted policy "approval" confirms nothing
    scripted = dataclasses.replace(cfg, memory_mode="on")
    result, _ = go(scripted, ks, honest(scripted, ks))
    assert result.outcome == "mitigate" and memory.read_facts(cfg.memory_file) == []

    # a human approval at the checkpoint does, with who / which run
    result, sdk = go(on, ks, honest(on, ks), input_fn=lambda _p: "a", print_fn=lambda *_: None)
    facts = memory.read_facts(cfg.memory_file)
    assert facts and all(memory.has_provenance(f) for f in facts)
    alias = next(f for f in facts if f["kind"] == "alias_confirmation")
    assert alias["key"] == memory.key_of(written)
    assert alias["value"]["entity_id"] == ks["scope"]["entity_id"]
    assert alias["provenance"]["run_id"] == result.run_id
    assert alias["provenance"]["confirmed_by"] == "human:terminal"
    writes = [e for e in events(on, result) if e["type"] == "memory_write"]
    assert len(writes) == len(facts)
    # who may read: the monitor and the planner; never the second reader
    by_role = {s["role"]: " ".join(s["options"].allowed_tools) for s in sdk.sessions}
    assert RECALL_FACTS in by_role["signal"] and RECALL_FACTS in by_role["plan"]
    assert RECALL_FACTS not in by_role["risk"] and RECALL_FACTS not in by_role["commit"]

    # next run: the monitor recalls the fact (traced) and still resolves the entity itself
    seen = {}

    async def recalls(prompt, call):
        await testing.load(call, skills.READING_NOTICES)
        seen["recall"] = await call(RECALL_FACTS, {"kind": "alias_confirmation", "key": written})
        return await honest_signal(ks["event_id"], **reading(on, ks))(prompt, call)

    result, _ = go(on, ks, {**honest(on, ks), "signal": recalls},
                   input_fn=lambda _p: "a", print_fn=lambda *_: None)
    assert seen["recall"]["result"]["facts"][0]["fact_id"] == alias["fact_id"]
    reads = [e for e in events(on, result) if e["type"] == "memory_read"]
    assert reads and reads[0]["agent"] == "signal_monitor"
    assert reads[0]["data"]["fact_ids"] == [alias["fact_id"]]
    assert result.outcome == "mitigate"

    # ... and a hand-off that cites the recalled fact INSTEAD of resolving is rejected
    async def trusts_memory(prompt, call):
        await testing.load(call, skills.READING_NOTICES, skills.GROUNDING_DELAY)
        signal = await honest_signal(ks["event_id"], **reading(on, ks))(prompt, call)
        recalled = await call(RECALL_FACTS, {"kind": "alias_confirmation", "key": written})
        signal["entity"]["evidence_id"] = recalled["evidence_id"]
        return signal

    result, _ = go(on, ks, {**honest(on, ks), "signal": trusts_memory},
                   input_fn=lambda _p: "a", print_fn=lambda *_: None)
    assert result.outcome == "escalate"
    assert "remembered_fact_not_evidence" in result.escalation["findings"]


def test_a_human_override_is_remembered_and_shown_as_context_not_as_a_rule(cfg, key):
    ks = pick(key, "mitigate", lambda s: costly(s) and direct(s))
    on = dataclasses.replace(cfg, memory_mode="on", approval_mode="interactive")
    result, _ = go(on, ks, honest(on, ks), input_fn=lambda _p: "o 2", print_fn=lambda *_: None)
    facts = memory.read_facts(cfg.memory_file)
    overrides = [f for f in facts if f["kind"] == "reviewer_override"]
    overridden = [a for a in result.actions if a.approval["decision"] == "overridden"]
    assert len(overrides) == len(overridden) > 0
    assert all(f["provenance"]["decision"] == "overridden" and memory.has_provenance(f)
               for f in overrides)
    # the validator still requires rule 8's option from a plan: memory changes no check
    assert all(r.passed for r in result.validation)


def test_recall_tool_is_refused_when_memory_is_off(cfg, key):
    ks = pick(key, "mitigate", costly)
    seen = {}

    async def asks(prompt, call):
        seen["recall"] = await call(RECALL_FACTS, {"kind": "alias_confirmation", "key": "x"})
        return await honest(cfg, ks)["signal"](prompt, call)

    go(cfg, ks, {**honest(cfg, ks), "signal": asks})
    assert "not one of your tools" in seen["recall"]["denied"]
    assert RECALL_FACTS not in role_tools("signal_monitor")
    assert RECALL_FACTS in role_tools("signal_monitor", memory=True)
    assert RECALL_FACTS not in role_tools("risk_assessor", memory=True)


def test_validator_rejects_a_recall_result_cited_as_any_evidence(cfg, key, tmp_path):
    from scm_agents.toolbox import Toolbox
    ks = pick(key, "mitigate", direct)
    store = _store(tmp_path)
    box = Toolbox(cfg.database, ks["event_id"], memory=store)
    recalled = box.call(RECALL_FACTS, {"kind": "alias_confirmation", "key": "x"})
    scope = ks["scope"]
    orders = box.call(FIND_AFFECTED_ORDERS, {"entity_type": scope["entity_type"],
                                             "entity_id": scope["entity_id"]})
    right = reading(cfg, ks)
    signal = SignalPayload.model_validate({
        "status": "ok", "event_id": ks["event_id"], "summary": "s",
        "entity": {"name_as_written": scope["name_as_written"], "entity_type": scope["entity_type"],
                   "entity_id": scope["entity_id"], "reference": None,
                   "evidence_id": recalled["evidence_id"]},
        "delay": {"delay_days": scope["delay_days"], "quote": right["quote"],
                  "basis": right["basis"], "evidence_id": None, "other_durations": []},
        "affected_orders": [{k: o[k] for k in ("po_id", "sku_id", "supplier_id")}
                            for o in orders["result"]["orders"]],
        "orders_evidence_id": orders["evidence_id"]})
    assert "remembered_fact_not_evidence" in {
        f.code for f in validator.validate_signal(signal, box).errors}
    box.close()
