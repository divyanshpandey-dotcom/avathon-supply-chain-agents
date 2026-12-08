"""Schemas, validator, fault injection, scorer and the oracle / rule
baselines. No model, no credentials, no hard-coded data values."""

from __future__ import annotations

import asyncio
import dataclasses
import json
import re
from pathlib import Path

import jsonschema
import pytest
from pydantic import ValidationError

from eval import fault_injection
from eval.oracle import run_oracle
from eval.scorer import load_key, score, score_scenario
from scm_agents import deterministic, validator
from scm_agents.baselines.rule import find_delay, run_rule_baseline
from scm_agents.config import DEFAULT_MODEL, load_config
from scm_agents.orchestrator import load_scenarios
from scm_agents.schemas import (
    AgentMessage, CommitPayload, PlanPayload, RiskPayload, SignalPayload, SinglePayload,
    output_schema, wrap,
)
from scm_agents.textnum import numbers_in
from scm_agents.toolbox import SUBMIT_ACTION, Toolbox
from scm_agents.trace import read_trace, render

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture()
def cfg(tmp_path):
    return load_config(split="dev", results_dir=tmp_path)


@pytest.fixture(scope="module")
def key():
    return load_key("dev")


def pick(key, outcome, predicate=lambda s: True):
    return next(s for s in key["scenarios"] if s["expected_outcome"] == outcome and predicate(s))


def scenario_for(cfg, key_scenario):
    return next(s for s in load_scenarios(cfg) if s.scenario_id == key_scenario["scenario_id"])


def run(coro):
    return asyncio.run(coro)


# ------------------------------------------------------------- schemas


def test_output_schemas_are_valid_draft7_and_closed():
    for model in (SignalPayload, RiskPayload, PlanPayload, CommitPayload, SinglePayload):
        schema = output_schema(model)
        jsonschema.Draft7Validator.check_schema(schema)
        assert schema["additionalProperties"] is False
        assert "status" in json.dumps(schema)


def test_signal_payload_coherence_rules():
    with pytest.raises(ValidationError):
        SignalPayload(status="ok", event_id="E", summary="s")             # ok without claims
    with pytest.raises(ValidationError):
        SignalPayload(status="escalate", event_id="E", summary="s")       # escalate without reason
    with pytest.raises(ValidationError):
        SignalPayload(status="escalate", event_id="E", summary="s",
                      escalation={"code": "made_up_code", "detail": "d"})
    with pytest.raises(ValidationError):
        SignalPayload(status="escalate", event_id="E", summary="s", surprise=1,
                      escalation={"code": "other", "detail": "d"})
    ok = SignalPayload(status="escalate", event_id="E", summary="s",
                       escalation={"code": "no_delay_stated", "detail": "d"})
    assert ok.entity is None and ok.affected_orders == []


def test_plan_payload_coherence_rules():
    with pytest.raises(ValidationError):
        PlanPayload(status="escalate", proposed_outcome="mitigate", summary="s",
                    escalation={"code": "other", "detail": "d"})
    with pytest.raises(ValidationError):
        PlanPayload(status="ok", proposed_outcome="mitigate", summary="s",
                    escalation={"code": "other", "detail": "d"})
    with pytest.raises(ValidationError):
        PlanPayload(status="ok", proposed_outcome="celebrate", summary="s")


def test_envelope_is_added_by_code_and_checked():
    payload = SignalPayload(status="escalate", event_id="E", summary="s",
                            escalation={"code": "other", "detail": "d"})
    message = wrap(payload, run_id="run-1", sender="signal_monitor", receiver="risk_assessor", seq=1)
    assert (message.run_id, message.sender, message.receiver, message.kind, message.status) == (
        "run-1", "signal_monitor", "risk_assessor", "signal", "escalate")
    assert message.message_id == "run-1:01:signal"
    round_trip = AgentMessage.model_validate(message.model_dump(mode="json"))
    assert round_trip == message
    with pytest.raises(ValidationError):
        AgentMessage(**{**message.model_dump(), "kind": "plan"})


def test_numbers_in_text():
    assert numbers_in("will arrive 10 days later") == [10]
    assert numbers_in("two weeks and six days") == [2, 6]
    assert numbers_in("twenty-two days, previously 13") == [22, 13]
    assert numbers_in("no figure here") == []


def test_config_defaults_and_overrides(tmp_path):
    cfg = load_config()
    assert {a.model for a in cfg.agents.values()} == {DEFAULT_MODEL} == {"claude-opus-5-5"}
    assert cfg.approval_mode == "scripted" and cfg.approval_threshold > 0
    toml = tmp_path / "c.toml"
    toml.write_text('approval_threshold = 10\n[agents.risk_assessor]\nmodel = "other-model"\n')
    cfg = load_config(toml, split="dev", approval_mode="interactive")
    assert cfg.approval_threshold == 10 and cfg.model_for("risk_assessor") == "other-model"
    assert cfg.model_for("signal_monitor") == DEFAULT_MODEL and cfg.approval_mode == "interactive"
    toml.write_text("no_such_key = 1\n")
    with pytest.raises(ValueError):
        load_config(toml)


# ----------------------------------------------------------- validator


@pytest.fixture()
def case(cfg, key):
    """Correct hand-offs for a dev scenario with an at-risk order."""
    ks = pick(key, "mitigate")
    built, ctx = run(fault_injection.build_case(cfg, scenario_for(cfg, ks), ks))
    yield built
    ctx.toolbox.close()


def test_correct_handoffs_pass_every_stage(case):
    assert validator.validate_signal(case.signal, case.toolbox).passed
    assert validator.validate_risk(case.signal, case.risk, case.toolbox).passed
    report = validator.validate_plan(case.signal, case.risk, case.plan, case.toolbox)
    assert report.passed and report.findings == []


def test_brief_faults_are_each_caught_with_a_specific_code(case):
    expected = {
        fault_injection.fake_po_id: "unknown_po",
        fault_injection.altered_cost: "cost_mismatch",
        fault_injection.dropped_at_risk_product: "recommendation_missing",
        fault_injection.contradicting_severity: "severity_contradiction",
    }
    for fault, code in expected.items():
        tampered = case.copy()
        fault(tampered)
        assert code in fault_injection.validate_all(tampered), fault.__name__


def test_a_cited_tool_result_that_never_happened_is_detected(case):
    tampered = case.copy()
    tampered.risk.assessments[0].evidence_id = "ev-7777"
    report = validator.validate_risk(tampered.signal, tampered.risk, tampered.toolbox)
    assert [f.code for f in report.errors] == ["evidence_not_found"]


def test_evidence_from_a_failed_call_is_rejected(case):
    failed = case.toolbox.call("get_mitigation_options", {
        "po_id": "PO-NOPE", **case.risk.scope.model_dump()})
    tampered = case.copy()
    tampered.plan.recommendations[0].evidence_id = failed["evidence_id"]
    assert "evidence_is_error" in fault_injection.validate_all(tampered)


def test_escalated_signal_passes_but_unsupported_reason_is_flagged(case):
    payload = deterministic.escalated_signal(case.toolbox.event_id, "ambiguous_entity", "x")
    report = validator.validate_signal(payload, case.toolbox)
    assert report.passed and [f.code for f in report.findings] == ["escalation_unsupported"]
    wrong_event = payload.model_copy(update={"event_id": "EVT-OTHER"})
    assert not validator.validate_signal(wrong_event, case.toolbox).passed


def test_fault_injection_harness_catches_everything_it_claims_to(cfg):
    report = run(fault_injection.run(cfg))
    controls = report["controls"]
    assert controls["valid_clean_passes"] == controls["valid_scenarios"] > 0
    assert controls["at_risk_scenarios"] > 0 and controls["reference_scenarios"] > 0
    names = {f["fault"] for f in report["validator_faults"]}
    assert {"fake_po_id", "altered_cost", "dropped_at_risk_product", "contradicting_severity",
            "lookalike_supplier_adopted", "delay_quote_is_the_entity_name",
            "delay_tool_called_with_other_figures", "delay_read_from_distractor"} <= names
    limits = [f for f in report["validator_faults"] if f["expected"] == "not_caught"]
    for fault in report["validator_faults"]:
        assert fault["applicable"] > 0, fault
        if fault["expected"] != "not_caught":
            assert fault["flagged_with_expected_code"] == fault["applicable"], fault
    # the stated limits are real: each one does get through at least once
    assert len(limits) >= 4 and all(f["flagged"] < f["applicable"] for f in limits)
    for table in ("gate_faults", "guard_faults"):
        assert report[table] and all(g["stopped"] == g["applicable"] > 0 for g in report[table])
    reader = report["second_reader"]
    control = reader.pop("control_correct_signal")
    assert control["correct_result"] == control["applicable"] and not control.get("challenged")
    assert set(reader) == {"distractor_relabelled_as_delay", "wrong_entity_resolved_consistently",
                           "port_reference_read_as_the_supplier"}
    for name, row in reader.items():
        assert row["challenged"] > 0, name
        assert row["revised_and_correct"] == row["defended_and_escalated"] == row["challenged"]
        # without the second reader these wrong signals are delivered
        assert row["wrong_signal_delivered_unread"] > 0, name
    assert fault_injection.passed(report)
    text = fault_injection.format_report(report)
    assert "STATED LIMIT" in text and "SCRIPTED" in text


# ------------------------------------------------- gate (code-only path)


def test_action_gate_thresholds_and_scripted_policies(cfg, key):
    ks = pick(key, "mitigate", lambda s: any(
        k["at_risk"] and k["best_option"]["action_cost"] > 0 for k in s["skus"]))
    costly = next(k for k in ks["skus"] if k["at_risk"] and k["best_option"]["action_cost"] > 0)
    cost = costly["best_option"]["action_cost"]

    def actions(threshold, policy):
        c = dataclasses.replace(cfg, approval_threshold=threshold, reviewer_policy=policy)
        result = run(run_oracle(c, scenario_for(c, ks), key=key, write_trace=False))
        return result, next(a for a in result.actions if a.po_id == costly["po_id"])

    result, action = actions(cost, "reject")                     # at the threshold: not above it
    assert action.status == "recorded" and action.approval["decision"] == "auto_approved"
    assert action.approval["decided_by"] == "auto_approval_rule"

    result, action = actions(cost - 0.01, "approve")
    assert action.status == "recorded" and action.approval["decision"] == "approved"
    assert action.approval["decided_by"] == "scripted_policy"
    assert action.approval["reviewer"] == "scripted_policy:approve"
    assert action.action_cost == cost and result.outcome == "mitigate"

    result, action = actions(cost - 0.01, "reject")
    assert action.status == "rejected" and action.approval["decision"] == "rejected"
    assert costly["po_id"] in result.unresolved_po_ids and result.proposed_outcome == "mitigate"
    recorded = [a for a in result.actions if a.status == "recorded"]
    assert result.outcome == ("mitigate" if recorded else "escalate")

    result, action = actions(cost - 0.01, "override_wait")
    assert (action.status, action.option, action.action_cost) == ("recorded", "wait", 0.0)
    assert action.approval["decision"] == "overridden"
    assert action.approval["proposed"]["option"] == costly["best_option"]["option"]


def test_submit_action_cannot_run_twice_for_one_order(case):
    box: Toolbox = case.toolbox
    rec = case.plan.recommendations[0]
    args = {"po_id": rec.po_id, "option": rec.option, "supplier_id": rec.supplier_id}
    box.authorize([r.model_dump() for r in case.plan.recommendations])
    box.approvals[rec.po_id] = {"decision": "approved", "decided_by": "scripted_policy", "final": {
        "option": rec.option, "supplier_id": rec.supplier_id}}
    assert box.call(SUBMIT_ACTION, args)["ok"]
    again = box.call(SUBMIT_ACTION, args)
    assert not again["ok"] and "already decided" in again["message"]
    assert len(box.actions) == 1


# ------------------------------------------------- scorer and baselines


def test_oracle_reaches_full_marks_on_dev_and_traces_render(cfg, key):
    runs = []
    for scenario in load_scenarios(cfg):
        result = run(run_oracle(cfg, scenario, key=key, write_trace=scenario.scenario_id.endswith("1")))
        runs.append(result.model_dump(mode="json"))
    summary = score(runs, key)["summary"]
    for metric in ("entity_accuracy", "delay_accuracy", "affected_set_match", "at_risk_precision",
                   "at_risk_recall", "best_option_accuracy", "outcome_accuracy",
                   "escalation_precision", "escalation_recall"):
        assert summary[metric]["value"] == 1.0 and summary[metric]["d"] > 0, metric
    assert summary["n_missing"] == 0 and summary["validator_catches"]["runs_escalated_by_validator"] == 0
    assert summary["cost_usd_total"] == 0
    traced = [r for r in runs if r["trace_file"]]
    assert not any(r["trace_file"].startswith("/") for r in traced)
    events = read_trace(cfg.results_dir / traced[0]["trace_file"])
    assert events[0]["type"] == "run_start" and events[-1]["type"] == "run_end"
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert "run_end" in render(events)


def test_rule_baseline_is_scored_and_is_worse_than_the_oracle(cfg, key):
    runs = [run(run_rule_baseline(cfg, s, write_trace=False)).model_dump(mode="json")
            for s in load_scenarios(cfg)]
    summary = score(runs, key)["summary"]
    assert summary["n_missing"] == 0 and summary["n_errors"] == 0
    assert 0 < summary["outcome_accuracy"]["value"] < 1
    assert summary["delay_accuracy"]["value"] < 1     # it cannot read every notice
    # whatever it does propose is internally consistent: the validator never fires
    assert summary["validator_catches"]["runs_escalated_by_validator"] == 0


def test_rule_baseline_duration_regex():
    phrases, values = find_delay("previously 13 days, now two weeks; 83 days ago")
    assert [p[2] for p in phrases] == ["13 days", "two weeks", "83 days"] and values == {13, 14, 83}


def test_scorer_counts_missing_and_wrong_runs(cfg, key):
    valid = pick(key, "mitigate")
    faulty = pick(key, "escalate")
    assert score([], key)["summary"]["outcome_accuracy"]["n"] == 0
    assert score([], key)["summary"]["n_missing"] == len(key["scenarios"])

    good = run(run_oracle(cfg, scenario_for(cfg, valid), key=key, write_trace=False)).model_dump(mode="json")
    detail = score_scenario(valid, good)
    assert detail["outcome_correct"] and detail["entity_correct"] and detail["delay_correct"]
    assert detail["best_option_correct"] == detail["best_option_n"] > 0 and detail["at_risk_fn"] == 0

    wrong_delay = {**good, "delay_days": good["delay_days"] + 1}
    assert not score_scenario(valid, wrong_delay)["delay_correct"]
    dropped = {**good, "recommendations": good["recommendations"][1:],
               "at_risk_po_ids": good["at_risk_po_ids"][1:]}
    d = score_scenario(valid, dropped)
    assert d["at_risk_fn"] == 1 and d["best_option_correct"] == d["best_option_n"] - 1
    swapped = json.loads(json.dumps(good))
    swapped["recommendations"][0]["option"] = "definitely_not_best"
    assert score_scenario(valid, swapped)["best_option_correct"] == detail["best_option_n"] - 1

    # validator escalations are split into real catches and false alarms
    false_alarm = {**good, "outcome": "escalate", "escalation": {"source": "validator", "code": "x"}}
    assert score_scenario(valid, false_alarm)["validator_catch"] == "false_alarm"
    # ... judged on what the agents CLAIMED (a rejected hand-off delivers nothing)
    claimed_wrong = {**good["claimed"], "delay_days": good["delay_days"] + 1}
    real = {**good, "delay_days": None, "claimed": claimed_wrong, "outcome": "escalate",
            "escalation": {"source": "validator", "code": "x"}}
    assert score_scenario(valid, real)["validator_catch"] == "real_error"
    assert not score_scenario(valid, real)["delay_correct"]

    # escalating a valid notice hurts precision; missing a faulty one hurts recall
    escalated_valid = {**good, "outcome": "escalate",
                       "escalation": {"source": "signal_monitor", "code": "no_delay_stated"}}
    missed_faulty = {**good, "scenario_id": faulty["scenario_id"], "outcome": "monitor"}
    summary = score([escalated_valid, missed_faulty], key,
                    {valid["scenario_id"], faulty["scenario_id"]})["summary"]
    assert summary["escalation_precision"] == {"value": 0.0, "n": 0, "d": 1}
    assert summary["escalation_recall"] == {"value": 0.0, "n": 0, "d": 1}
    assert summary["outcome_accuracy"]["d"] == 2


# --------------------------------------------------------- separation


def test_agent_package_never_touches_the_answer_keys():
    pattern = re.compile(r"answer_key|eval[/.\\]keys|from eval|import eval")
    offenders = [p.name for p in (ROOT / "src" / "scm_agents").rglob("*.py")
                 if pattern.search(p.read_text(encoding="utf-8"))]
    assert offenders == []
    assert not any(p.name == "answer_key.json" for p in (ROOT / "data").rglob("*"))
