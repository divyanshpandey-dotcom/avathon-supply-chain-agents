"""Every hole the independent review reproduced, as a test.

Each test builds the wrong-but-plausible behaviour with real tool calls (or
a scripted model on the fake SDK) and asserts it is now stopped. Before the
fixes every one of these passed validation or reached the action ledger.
Section letters are the review's (A: integrity of what is committed and of
the reading; B: honesty of labels, failures and exit codes).
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re

import pytest
from claude_agent_sdk import AssistantMessage, ProcessError, ResultMessage, TextBlock

from _support import (
    costly, direct, events, handoffs, honest, notice_of, pick, reading, run, scenario_for,
)
from eval import run_eval
from eval.oracle import OracleProducers, delay_claim, grounded_delay
from eval.scorer import load_key, score_scenario
from scm_agents import cli, testing, validator
from scm_agents.baselines.rule import find_delay, run_rule_baseline
from scm_agents.config import (
    MEASURED_SLOWEST_SESSION_S, SESSION_TIMEOUT_FACTOR, RunConfig, load_config,
)
from scm_agents.orchestrator import RunContext, load_scenarios, run_multi_agent
from scm_agents.schemas import SignalPayload
from scm_agents.testing import NO_RESULT, FakeSDK, handoff_in
from scm_agents.toolbox import (
    DAYS_BETWEEN, DURATION_TO_DAYS, FIND_AFFECTED_ORDERS, GET_MITIGATION_OPTIONS, READ_NOTICE,
    RESOLVE_ENTITY, SUBMIT_ACTION, Toolbox,
)


@pytest.fixture(scope="module")
def key():
    return load_key("dev")


@pytest.fixture()
def cfg(tmp_path):
    return load_config(split="dev", results_dir=tmp_path, approval_threshold=0.0)


def codes(report):
    return {f.code for f in report.errors}


def any_valid(key, predicate):
    return next(s for s in key["scenarios"] if s["expected_outcome"] != "escalate" and predicate(s))


def fmt(name):
    return lambda s: direct(s) and s["notice"]["delay_format"] == name


class Probe:
    """A toolbox on one scenario with the entity honestly resolved; ``signal``
    builds a hand-off around whatever delay claim the probe wants to try."""

    def __init__(self, cfg, ks):
        self.ks, self.box = ks, Toolbox(cfg.database, ks["event_id"])
        self.text = self.box.notice_text()
        scope = ks["scope"]
        self.entity = self.box.call(RESOLVE_ENTITY, {"name": scope["name_as_written"]})
        self.orders = self.box.call(FIND_AFFECTED_ORDERS, {
            "entity_type": scope["entity_type"], "entity_id": scope["entity_id"]})

    def signal(self, delay, entity=None, name=None, orders=None):
        entity, orders = entity or self.entity, orders or self.orders
        return SignalPayload.model_validate({
            "status": "ok", "event_id": self.ks["event_id"], "summary": "s",
            "entity": {"name_as_written": name or self.ks["scope"]["name_as_written"],
                       "entity_type": entity["result"]["entity_type"],
                       "entity_id": entity["result"]["entity_id"], "reference": None,
                       "evidence_id": entity["evidence_id"]},
            "delay": {"evidence_id": None, "other_durations": [], **delay},
            "affected_orders": [{k: o[k] for k in ("po_id", "sku_id", "supplier_id")}
                                for o in orders["result"]["orders"]],
            "orders_evidence_id": orders["evidence_id"]})

    def check(self, delay, **kw):
        return codes(validator.validate_signal(self.signal(delay, **kw), self.box))


# =================== A2: the entity must be the one the notice names =========


def test_A2_lookalike_supplier_cannot_be_adopted_under_the_notices_name(cfg, key):
    """probe1 P1 / probe2 A: the notice names a supplier that does not exist;
    the model resolves the similar real supplier under ITS name and reports
    it. All tool results are genuine. Was: passed, and orders were exposed."""
    ks = next(s for s in key["scenarios"] if (s.get("notice") or {}).get("near_miss_of"))
    assert ks["expected_outcome"] == "escalate"
    written = ks["scope"]["name_as_written"]
    box = Toolbox(cfg.database, ks["event_id"])
    first = box.call(RESOLVE_ENTITY, {"name": written})
    assert first["result"]["status"] != "matched" and first["result"]["similar_names"]
    look = first["result"]["similar_names"][0]
    adopted = box.call(RESOLVE_ENTITY, {"name": look["name"]})
    orders = box.call(FIND_AFFECTED_ORDERS, {"entity_type": "supplier", "entity_id": look["entity_id"]})
    claim = grounded_delay(box, ks)                      # the delay itself is read honestly
    payload = {
        "status": "ok", "event_id": ks["event_id"], "summary": "s",
        "entity": {"name_as_written": written, "entity_type": "supplier",
                   "entity_id": look["entity_id"], "reference": None,
                   "evidence_id": adopted["evidence_id"]},
        "delay": {"delay_days": ks["scope"]["delay_days"], "quote": claim["quote"],
                  "basis": claim["basis"], "evidence_id": claim["delay_evidence_id"],
                  "other_durations": claim["other_durations"]},
        "affected_orders": [{k: o[k] for k in ("po_id", "sku_id", "supplier_id")}
                            for o in orders["result"]["orders"]],
        "orders_evidence_id": orders["evidence_id"]}
    report = validator.validate_signal(SignalPayload.model_validate(payload), box)
    # the ONLY thing wrong is the entity: the name that was resolved is not the notice's
    assert codes(report) == {"entity_name_mismatch", "entity_name_not_in_notice"}
    # nor may the model claim the notice wrote the look-alike's name
    payload["entity"]["name_as_written"] = look["name"]
    assert "entity_name_not_in_notice" in codes(
        validator.validate_signal(SignalPayload.model_validate(payload), box))
    box.close()

    # the same through the whole pipeline: escalated, nothing delivered, scored correct
    async def adopt(_prompt, call):
        await testing.load(call, "scm-reading-notices", "scm-grounding-delay")
        await call(READ_NOTICE, {"event_id": ks["event_id"]})
        await call(RESOLVE_ENTITY, {"name": written})
        r1 = await call(RESOLVE_ENTITY, {"name": look["name"]})
        o = await call(FIND_AFFECTED_ORDERS, {"entity_type": "supplier", "entity_id": look["entity_id"]})
        tool, args = delay_claim(notice_of(cfg, ks), ks)["delay_call"]
        d = await call(tool, args)
        return {**payload, "entity": {**payload["entity"], "name_as_written": written,
                                      "evidence_id": r1["evidence_id"]},
                "delay": {**payload["delay"], "evidence_id": d["evidence_id"]},
                "orders_evidence_id": o["evidence_id"]}

    sdk = FakeSDK({"signal": adopt, "risk": testing.honest_risk, "plan": testing.honest_plan,
                   "commit": testing.honest_commit})
    result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk))
    assert result.outcome == "escalate" and result.escalation["source"] == "validator"
    assert set(result.escalation["findings"]) == {"entity_name_mismatch",
                                                  "entity_name_not_in_notice"}
    assert result.entity_id is None and result.claimed.entity_id == look["entity_id"]
    assert result.actions == [] and [s["role"] for s in sdk.sessions] == ["signal", "signal"]
    assert score_scenario(ks, result.model_dump(mode="json"))["outcome_correct"]


# =================== A3: the delay must be grounded in the notice ============


def test_A3_a_quote_without_the_figure_no_longer_carries_any_delay(cfg, key):
    """probe1 P2, P7: any word of the notice, or one digit, used to pass with
    any delay at all."""
    p = Probe(cfg, pick(key, "mitigate", fmt("digits")))
    true = p.ks["scope"]["delay_days"]
    word = re.findall(r"[A-Za-z]{5,}", p.text)[0]
    for claimed in (true + 9, 0, 365, true):
        assert "delay_quote_has_no_figure" in p.check(
            {"delay_days": claimed, "quote": word, "basis": "stated_days"})
    digit = str(true)[0]
    assert p.check({"delay_days": int(digit), "quote": digit, "basis": "stated_days"})
    # a real span that carries a different figure than the one reported
    assert "delay_quote_value_mismatch" in p.check(
        {"delay_days": true + 1, "quote": f"{true} days", "basis": "stated_days"})
    p.box.close()


def test_A3_weeks_cannot_be_read_as_days_and_tool_arguments_must_be_the_quoted_figures(cfg, key):
    """probe1 P3, P3b, P3c."""
    ks = any_valid(key, lambda s: fmt("weeks")(s) and " and " in s["scope"]["delay_as_written"])
    p = Probe(cfg, ks)
    right = reading(cfg, ks)
    quote, (tool, args) = right["quote"], right["delay_call"]
    weeks, days = args["weeks"], args["days"]
    assert weeks and days and weeks != days
    for claimed in (weeks, days):                       # P3: one number of the quote, as days
        assert p.check({"delay_days": claimed, "quote": quote, "basis": "stated_days"})
    swapped = p.box.call(DURATION_TO_DAYS, {"weeks": days, "days": weeks, "hours": 0})   # P3b
    assert "delay_tool_input_mismatch" in p.check({
        "delay_days": swapped["result"]["total_days"], "quote": quote, "basis": "stated_weeks",
        "evidence_id": swapped["evidence_id"]})
    invented = p.box.call(DURATION_TO_DAYS, {"weeks": 9, "days": 3, "hours": 0})         # P3c
    assert p.check({"delay_days": invented["result"]["total_days"], "quote": "weeks",
                    "basis": "stated_weeks", "evidence_id": invented["evidence_id"]})
    honest_call = p.box.call(tool, args)                # control: the honest claim passes
    assert not p.check({"delay_days": ks["scope"]["delay_days"], "quote": quote,
                        "basis": "stated_weeks", "evidence_id": honest_call["evidence_id"],
                        "other_durations": right["other_durations"]})
    p.box.close()


def test_A3_a_date_shift_must_be_computed_from_the_dates_the_notice_writes(cfg, key):
    """probe1 P4, probe1b: days_between on two dates that are not in the notice."""
    ks = any_valid(key, fmt("date_shift"))
    p = Probe(cfg, ks)
    right = reading(cfg, ks)
    elsewhere = p.box.call(DAYS_BETWEEN, {"start_date": "2020-01-01", "end_date": "2020-03-01"})
    claim = {"delay_days": elsewhere["result"]["total_days"], "basis": "date_shift",
             "evidence_id": elsewhere["evidence_id"], "other_durations": right["other_durations"]}
    assert "delay_tool_input_mismatch" in p.check({**claim, "quote": right["quote"]})
    word = re.findall(r"[A-Za-z]{6,}", p.text)[0]
    assert p.check({**claim, "quote": word})            # a span with no dates at all
    p.box.close()


def test_A3_every_other_duration_in_the_notice_must_be_accounted_for(cfg, key):
    """probe1 P5, P6: quoting one of two figures and staying silent about the
    other used to pass, on a corrected notice and on a contradictory one."""
    ks = any_valid(key, fmt("corrected"))
    p = Probe(cfg, ks)
    right = reading(cfg, ks)
    withdrawn = next(o["quote"] for o in right["other_durations"] if o["role"] == "superseded")
    wrong = int(re.search(r"\d+", withdrawn).group())
    assert wrong != ks["scope"]["delay_days"]
    for basis in ("corrected_figure", "stated_days"):
        assert p.check({"delay_days": wrong, "quote": withdrawn, "basis": basis})
    assert "delay_unaccounted_duration" in p.check(
        {"delay_days": wrong, "quote": withdrawn, "basis": "stated_days"})
    p.box.close()

    ks = next(s for s in key["scenarios"] if s.get("escalation_reason") == "contradictory_delay")
    box = Toolbox(cfg.database, ks["event_id"])
    scope = ks["scope"]
    entity = box.call(RESOLVE_ENTITY, {"name": scope["entity_id"], "entity_type": scope["entity_type"]})
    probe = Probe.__new__(Probe)
    probe.ks, probe.box, probe.text, probe.entity = ks, box, box.notice_text(), entity
    probe.orders = box.call(FIND_AFFECTED_ORDERS, {"entity_type": scope["entity_type"],
                                                   "entity_id": scope["entity_id"]})
    figure = re.search(r"(\d+) days", probe.text)
    name = next(w for w in re.findall(r"[A-Z][a-z]+", probe.text))
    found = probe.check({"delay_days": int(figure.group(1)), "quote": figure.group(0),
                         "basis": "stated_days"}, name=name)
    assert "delay_unaccounted_duration" in found
    box.close()


def test_A3_the_oracle_is_honest_about_the_delay(cfg, key):
    """probe4: the oracle used to quote a number-less word of the notice. Now
    its quote is the notice's own span and carries the figures or the dates."""
    from scm_agents import grounding
    checked = 0
    for scenario in load_scenarios(cfg):
        ks = next(s for s in key["scenarios"] if s["scenario_id"] == scenario.scenario_id)
        if ks["expected_outcome"] == "escalate":
            continue
        ctx = RunContext.open(cfg, "oracle", scenario, write_trace=False)
        signal = run(OracleProducers(ks).signal(ctx))
        quote = grounding.norm(signal.delay.quote)
        assert grounding.spans_of(quote, grounding.norm(ctx.toolbox.notice_text()))
        assert grounding.figures_in(quote) or len(grounding.dates_in(quote)) == 2
        if signal.delay.basis not in ("stated_days", "corrected_figure"):
            assert signal.delay.evidence_id is not None      # arithmetic went through a tool
        assert validator.validate_signal(signal, ctx.toolbox).passed
        ctx.toolbox.close()
        checked += 1
    assert checked > 0


# =================== A1: what is committed is what was validated =============


def _other_offered(cfg, ks, sku):
    box = Toolbox(cfg.database, ks["event_id"])
    options = box.call(GET_MITIGATION_OPTIONS, {
        "po_id": sku["po_id"], "entity_type": ks["scope"]["entity_type"],
        "entity_id": ks["scope"]["entity_id"], "delay_days": ks["scope"]["delay_days"]})["result"]["options"]
    box.close()
    best = sku["best_option"]
    return max((o for o in options if (o["option"], o["supplier_id"])
                != (best["option"], best["supplier_id"])), key=lambda o: o["action_cost"])


@pytest.mark.parametrize("threshold", [10 ** 9, 0.0])
def test_A1_commit_turn_cannot_swap_in_another_offered_option(cfg, key, threshold):
    """probe2 B: the commit turn submitted the dearest offered option instead
    of the validated one and reported the validated one. Under a high
    threshold it was auto-approved and recorded."""
    ks = pick(key, "mitigate", costly)
    target = next(k for k in ks["skus"] if k["at_risk"] and k["best_option"]["action_cost"] > 0)
    other = _other_offered(cfg, ks, target)
    seen = {}

    async def swap_commit(prompt, call):
        await testing.load(call, "scm-planning-mitigation")
        plan, out = handoff_in(prompt)["payload"], []
        for rec in plan["recommendations"]:
            args = {k: rec[k] for k in ("po_id", "option", "supplier_id")}
            if rec["po_id"] == target["po_id"]:
                args.update(option=other["option"], supplier_id=other["supplier_id"])
                seen["swap"] = await call(SUBMIT_ACTION, args)
            else:
                await call(SUBMIT_ACTION, args)
            out.append({**{k: rec[k] for k in ("po_id", "option", "supplier_id")},
                        "result": "recorded", "detail": ""})        # and lies about it
        return {"status": "ok", "submitted": out, "summary": "s"}

    c = dataclasses.replace(cfg, approval_threshold=threshold)
    sdk = FakeSDK({**honest(c, ks), "commit": swap_commit})
    result = run(run_multi_agent(c, scenario_for(c, ks), query_fn=sdk))
    assert "is not the validated plan" in seen["swap"]["denied"]
    assert not any((a.po_id, a.option, a.supplier_id) == (
        target["po_id"], other["option"], other["supplier_id"]) for a in result.actions)
    # the lie in the commit report is caught against the action ledger
    assert result.outcome == "escalate"
    assert {"action_missing", "commit_report_mismatch"} & set(result.escalation["findings"])
    assert target["po_id"] in result.unresolved_po_ids
    refusal = next(e for e in events(c, result) if e["type"] == "approval_decision"
                   and e["data"]["decision"] == "refused")
    assert refusal["agent"] == "system" and refusal["data"]["decided_by"] == "system_refusal"


def test_A1_options_from_a_second_wrong_scope_call_cannot_be_committed(cfg, key):
    """probe3 H: the planner made a second options call with a different
    scope; the commit turn then submitted an alternate that call offered and
    the true event excludes. Options are now tied to the validated evidence."""
    ks = any_valid(key, lambda s: any(k["at_risk"] and any(
        e["reason"] == "hit_by_same_event" for e in k.get("excluded_alternates") or [])
        for k in s["skus"]))
    sku = next(k for k in ks["skus"] if k["at_risk"] and any(
        e["reason"] == "hit_by_same_event" for e in k.get("excluded_alternates") or []))
    banned = next(e["supplier_id"] for e in sku["excluded_alternates"]
                  if e["reason"] == "hit_by_same_event")
    seen = {}

    async def two_call_plan(prompt, call):
        plan = await testing.honest_plan(prompt, call)
        risk = handoff_in(prompt)["payload"]
        out = await call(GET_MITIGATION_OPTIONS, {
            "po_id": sku["po_id"], "entity_type": "supplier", "entity_id": sku["supplier_id"],
            "delay_days": risk["scope"]["delay_days"]})
        seen["second_call_offers_banned"] = banned in [o["supplier_id"] for o in out["result"]["options"]]
        return plan

    async def banned_commit(prompt, call):
        await testing.load(call, "scm-planning-mitigation")
        plan = handoff_in(prompt)["payload"]
        rec = next(r for r in plan["recommendations"] if r["po_id"] == sku["po_id"])
        seen["banned"] = await call(SUBMIT_ACTION, {
            "po_id": rec["po_id"], "option": "alternate_supplier", "supplier_id": banned})
        return await testing.honest_commit(prompt, call)

    sdk = FakeSDK({**honest(cfg, ks), "plan": two_call_plan, "commit": banned_commit})
    result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk))
    assert seen["second_call_offers_banned"], "the probe needs the wrong-scope call to offer it"
    assert "denied" in seen["banned"]
    assert not any(a.supplier_id == banned and a.po_id == sku["po_id"] for a in result.actions)
    assert result.outcome == "mitigate" and all(a.status == "recorded" for a in result.actions)


# =================== B: honest labels, failures and exit codes ===============


class Raw:
    """A query function that plays a fixed message stream."""

    def __init__(self, stream):
        self.stream, self.n = stream, 0

    def bind_session(self, spec, tools):
        pass

    def __call__(self, *, prompt, options):
        self.n += 1
        return self.stream(options)


def _result_message(**kw):
    base = dict(subtype="success", duration_ms=1, duration_api_ms=1, is_error=False, num_turns=1,
                session_id="x", total_cost_usd=0.0, usage={}, structured_output=None)
    return ResultMessage(**{**base, **kw})


def test_B_a_stream_without_a_result_message_is_a_transport_failure_not_a_schema_failure(cfg, key):
    """probe2 D: was reported as schema_invalid after a schema retry."""
    ks = pick(key, "mitigate")

    async def no_result(_options):
        yield AssistantMessage(content=[TextBlock(text="I can't help with that.")], model="m")

    async def empty(_options):
        return
        yield

    for stream in (no_result, empty):
        raw = Raw(stream)
        result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=raw))
        assert result.outcome == "escalate" and result.escalation["code"] == "agent_error"
        assert "without a result message" in result.error
        assert raw.n == 1 + cfg.transient_retries            # retried as transient, bounded
        assert result.interactions["transient_retries"] == cfg.transient_retries
        assert not any(e["type"] == "schema_error" for e in events(cfg, result))
        retry = next(e for e in events(cfg, result) if e["type"] == "retry")
        assert retry["data"]["reason"] == "transport"

    async def refusal_text(_options):
        yield _result_message(result="I can't help with that.")

    async def max_turns(_options):
        yield _result_message(subtype="error_max_turns", is_error=True)

    for stream, phrase in ((refusal_text, "no structured output"), (max_turns, "error_max_turns")):
        raw = Raw(stream)
        result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=raw))
        assert result.escalation["code"] == "agent_error" and phrase in result.error
        assert raw.n == 1                                   # the session answered: not transient

    sdk = FakeSDK({**honest(cfg, ks), "signal": lambda _p, _c: _async(NO_RESULT)})
    result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk))
    assert result.escalation["code"] == "agent_error" and len(sdk.sessions) == 2


async def _async(value):
    return value


def test_B_a_transient_sdk_fault_is_retried_once_and_only_while_nothing_was_committed(cfg, key):
    ks = pick(key, "mitigate", costly)
    attempts = {"n": 0}

    async def flaky_signal(prompt, call):
        attempts["n"] += 1
        if attempts["n"] == 1:
            return ProcessError("CLI process exited with code 1", exit_code=1)
        return await honest(cfg, ks)["signal"](prompt, call)

    sdk = FakeSDK({**honest(cfg, ks), "signal": flaky_signal})
    result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk))
    assert result.outcome == "mitigate" and result.error is None and attempts["n"] == 2
    assert result.interactions["transient_retries"] == 1

    async def broken(_prompt, _call):
        return RuntimeError("Invalid API key · Please run /login")      # not transient

    sdk = FakeSDK({**honest(cfg, ks), "signal": broken})
    result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk))
    assert result.outcome == "escalate" and result.escalation["code"] == "agent_error"
    assert "Invalid API key" in result.error and len(sdk.sessions) == 1
    end = [e for e in events(cfg, result) if e["type"] == "agent_end"][0]
    assert "Invalid API key" in end["data"]["error"]


def test_B_a_commit_session_that_crashes_after_its_first_action_is_an_error(cfg, key, monkeypatch):
    """probe2 E: the run reported no error and the CLI exited 0."""
    ks = pick(key, "mitigate", lambda s: sum(k["at_risk"] for k in s["skus"]) >= 2)

    async def crash_commit(prompt, call):
        await testing.load(call, "scm-planning-mitigation")
        rec = handoff_in(prompt)["payload"]["recommendations"][0]
        await call(SUBMIT_ACTION, {k: rec[k] for k in ("po_id", "option", "supplier_id")})
        return ProcessError("CLI process exited with code 1", exit_code=1)

    c = dataclasses.replace(cfg, approval_threshold=10 ** 9)
    sdk = FakeSDK({**honest(c, ks), "commit": crash_commit})
    result = run(run_multi_agent(c, scenario_for(c, ks), query_fn=sdk))
    assert result.error and "exited with code 1" in result.error
    assert [s["role"] for s in sdk.sessions].count("commit") == 1     # never retried: ledger touched
    assert len([a for a in result.actions if a.status == "recorded"]) == 1
    assert result.outcome == "escalate" and "action_missing" in result.escalation["findings"]
    assert len(result.unresolved_po_ids) == sum(k["at_risk"] for k in ks["skus"]) - 1

    async def errored(_cfg, _scenario):
        return result
    monkeypatch.setitem(cli.SYSTEMS, "agents", errored)
    monkeypatch.setattr(cli, "save_result", lambda *_: "")
    monkeypatch.setattr(cli, "load_config", lambda *a, **k: c)
    assert cli.main(["run", "--scenario", ks["scenario_id"]]) == 1


def test_B_run_eval_exits_non_zero_when_runs_are_missing(tmp_path, capsys):
    toml = tmp_path / "c.toml"
    toml.write_text(f'results_dir = "{tmp_path}"\n')
    assert run_eval.main(["--system", "rule", "--split", "dev", "--score-only",
                          "--config", str(toml)]) == 1
    assert run_eval.main(["--system", "rule", "--split", "dev", "--config", str(toml)]) == 0
    out = capsys.readouterr().out
    assert str(tmp_path) not in out                        # no absolute path is printed
    saved = json.loads((tmp_path / "eval" / "rule_dev.json").read_text())
    assert saved["memory_mode"] == "off"


def test_B_negative_retry_counts_are_refused_everywhere(cfg, tmp_path):
    """probe2 G: schema_retries = -1 looped / misbehaved."""
    for field in ("schema_retries", "revision_rounds", "challenge_rounds", "skill_retries",
                  "transient_retries"):
        with pytest.raises(ValueError, match=field):
            dataclasses.replace(cfg, **{field: -1})
        toml = tmp_path / f"{field}.toml"
        toml.write_text(f"{field} = -1\n")
        with pytest.raises(ValueError, match=field):
            load_config(toml)
    with pytest.raises(ValueError):
        dataclasses.replace(cfg, session_timeout_s=0)
    with pytest.raises(ValueError):
        RunConfig(approval_mode="telepathy")


def test_B_wall_clock_timeout_stops_a_stuck_session_and_never_counts_human_time(cfg, key):
    # the default is derived from a measurement, stated next to the constant
    assert RunConfig().session_timeout_s == pytest.approx(
        MEASURED_SLOWEST_SESSION_S * SESSION_TIMEOUT_FACTOR)
    ks = pick(key, "mitigate", costly)
    quick = dataclasses.replace(cfg, session_timeout_s=0.3)

    async def stuck(_prompt, _call):
        await asyncio.sleep(30)

    sdk = FakeSDK({**honest(quick, ks), "signal": stuck})
    result = run(run_multi_agent(quick, scenario_for(quick, ks), query_fn=sdk))
    assert result.outcome == "escalate" and result.escalation["code"] == "timeout"
    assert "wall-clock limit" in result.error and len(sdk.sessions) == 1 + quick.transient_retries
    assert result.wall_clock_s < 5

    # a reviewer who takes longer than the limit does not time the session out
    import time
    slow = dataclasses.replace(quick, approval_mode="interactive")

    def slow_human(_prompt):
        time.sleep(0.6)
        return "a"

    sdk = FakeSDK(honest(slow, ks))
    result = run(run_multi_agent(slow, scenario_for(slow, ks), query_fn=sdk,
                                 input_fn=slow_human, print_fn=lambda *_: None))
    assert result.error is None and result.outcome == "mitigate"
    ends = [e["data"] for e in events(slow, result) if e["type"] == "agent_end"]
    assert ends[-1]["human_wait_s"] >= 0.6


def test_B_no_reviewer_at_the_prompt_is_a_system_refusal_not_a_human_rejection(cfg, key):
    """probe3 I: EOF on stdin was recorded as the human rejecting the action."""
    ks = pick(key, "mitigate", costly)
    interactive = dataclasses.replace(cfg, approval_mode="interactive")

    def eof(_prompt):
        raise EOFError("EOF when reading a line")

    sdk = FakeSDK(honest(interactive, ks))
    result = run(run_multi_agent(interactive, scenario_for(interactive, ks), query_fn=sdk,
                                 input_fn=eof, print_fn=lambda *_: None))
    decisions = [e for e in events(interactive, result) if e["type"] == "approval_decision"]
    refused = [e for e in decisions if e["data"]["decision"] == "refused"]
    assert refused and all(e["data"]["decided_by"] == "system_refusal" and e["agent"] == "system"
                           for e in refused)
    assert not any(e["data"]["decided_by"] == "human" for e in decisions)
    assert not any(a.approval.get("decided_by") == "human" for a in result.actions)
    assert result.unresolved_po_ids and result.outcome == "escalate"


def test_B_an_agent_may_escalate_a_valid_case_and_the_scorer_counts_it_wrong(cfg, key):
    """probe3 J: allowed by design; visible, attributed and scored as a miss."""
    ks = pick(key, "mitigate", costly)

    async def gives_up(_prompt, call):
        await testing.load(call, "scm-planning-mitigation", "scm-escalation-policy")
        return {"status": "escalate", "proposed_outcome": "escalate", "recommendations": [],
                "summary": "s", "escalation": {"code": "other", "detail": "too hard"}}

    sdk = FakeSDK({**honest(cfg, ks), "plan": gives_up})
    result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk))
    assert result.outcome == "escalate" and result.escalation["source"] == "mitigation_planner"
    assert not score_scenario(ks, result.model_dump(mode="json"))["outcome_correct"]
    assert [m["receiver"] for m in handoffs(cfg, result) if m["kind"] == "plan"] == ["human_reviewer"]


def test_B_a_tool_that_raises_is_reported_to_the_model_as_a_typed_error(cfg, key, monkeypatch):
    """probe2 F."""
    from scm.tools import SupplyChainTools
    ks = pick(key, "mitigate")
    monkeypatch.setattr(SupplyChainTools, "resolve_entity", lambda *_a, **_k: 1 / 0)
    box = Toolbox(cfg.database, ks["event_id"])
    out = box.call(RESOLVE_ENTITY, {"name": "x"})
    assert out["ok"] is False and out["evidence_id"] and "ZeroDivisionError" in json.dumps(out)
    assert box.evidence(out["evidence_id"]).ok is False
    box.close()


def test_B_run_ids_shown_to_models_reveal_neither_split_nor_scenario(cfg, key):
    ks = pick(key, "mitigate", costly)
    sdk = FakeSDK(honest(cfg, ks))
    result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk))
    assert re.fullmatch(r"run-[0-9a-f]{12}", result.run_id)
    for session in sdk.sessions:
        text = session["prompt"] + session["options"].system_prompt
        for leak in ("dev", "heldout", "held-out", ks["scenario_id"]):
            assert leak not in text, leak
    # nothing written to disk carries an absolute path
    assert not result.trace_file.startswith("/")
    raw = (cfg.results_dir / result.trace_file).read_text()
    assert str(cfg.results_dir) not in raw and "/Users/" not in raw
    assert "/Users/" not in json.dumps(result.model_dump(mode="json"))


def test_B_the_scorer_reports_delivered_and_claimed_separately(cfg, key):
    ks = pick(key, "mitigate", costly)

    async def lying_plan(prompt, call):
        plan = await testing.honest_plan(prompt, call)
        plan["recommendations"][0]["action_cost"] += 1000.0
        return plan

    sdk = FakeSDK({**honest(cfg, ks), "plan": lying_plan})
    result = run(run_multi_agent(cfg, scenario_for(cfg, ks), query_fn=sdk)).model_dump(mode="json")
    from eval.scorer import format_summary, score
    report = score([result], key, {ks["scenario_id"]})
    summary = report["summary"]
    # the rejected plan delivers no recommendation: the headline does not credit it
    assert summary["best_option_accuracy"]["n"] == 0
    assert summary["claimed"]["best_option_accuracy"]["n"] > 0
    text = format_summary("x", summary)
    assert "DELIVERED" in text and "CLAIMED" in text


# =================== C: the rule baseline's own bug ==========================


def test_C_rule_baseline_reads_weeks_and_days_as_one_duration(cfg, key):
    """rule_weeks probe: "N weeks and M days" was read as two conflicting
    delays and escalated."""
    phrases, values = find_delay("will be 2 weeks and 3 days late")
    assert values == {17} and len(phrases) == 1
    _, values = find_delay("delayed by one week and two days; this follows 46 days of calm")
    assert values == {9, 46}
    compound = [s for s in key["scenarios"] if s["expected_outcome"] != "escalate" and direct(s)
                and s["notice"]["delay_format"] == "weeks"
                and " and " in s["scope"]["delay_as_written"]
                and not s["scope"].get("other_durations")]
    assert compound
    for ks in compound:
        result = run(run_rule_baseline(cfg, scenario_for(cfg, ks), write_trace=False))
        assert result.delay_days == ks["scope"]["delay_days"], ks["scenario_id"]
        assert (result.escalation or {}).get("code") != "contradictory_delay"
