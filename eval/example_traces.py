"""Write three example traces in the CURRENT message schema, without a model.

    python -m eval.example_traces

The "models" are the scripted behaviours of ``scm_agents.testing`` on the
fake SDK, told the right answer from the dev answer key. These traces show
exactly what the orchestrator, hooks, validator, checkpoint and trace writer
do and what every message looks like. They do NOT show how a real model
reads a notice. Every file says so in its ``run_start`` event
(``system = "agents_scripted"``).

* ``success_path``: a notice that ends in approved mitigation actions.
* ``edge_path``: the Signal Monitor reports an unrelated duration as the
  delay; the Risk Assessor (a scripted keyword reader) challenges it; the
  Signal Monitor revises; the run ends on the corrected reading.
* ``revision_path``: the Mitigation Planner misstates a cost; the validator
  sends the hand-off back once with the finding; the corrected plan passes.

The README's message examples are copied from these files and a test checks
that they still match (``tests/test_recheck_findings.py``): after
regenerating the traces, update the README's examples and run ids.

Output: ``results/traces/examples/<name>.jsonl`` and a rendered ``.txt``.
"""

from __future__ import annotations

import asyncio
import sys
from dataclasses import replace

from scm_agents.config import load_config
from scm_agents.orchestrator import AgentProducers, RunContext, load_scenarios, run_guarded
from scm_agents.testing import (
    FakeSDK, honest_commit, honest_plan, honest_reply, honest_risk_with, honest_signal,
    revision_in,
)
from scm_agents.toolbox import Toolbox
from scm_agents.trace import read_trace, render

from eval.fault_injection import Case, _misreadings, keyword_reader
from eval.oracle import honest_kwargs
from eval.scorer import load_key

MISREADING = "distractor_relabelled_as_delay"


async def plan_with_a_wrong_cost_once(prompt, call):
    """A planner that overstates one action cost by 1,000 until the validator
    tells it so."""
    plan = await honest_plan(prompt, call)
    if revision_in(prompt) is None:
        plan["recommendations"][0]["action_cost"] += 1000.0
    return plan


async def _play(cfg, scenario, signal, reader, reply, plan=honest_plan):
    fake = FakeSDK({"signal": signal, "risk": honest_risk_with(reader), "plan": plan,
                    "commit": honest_commit, "challenge_reply": reply})
    ctx = RunContext.open(cfg, "agents_scripted", scenario)
    return await run_guarded(ctx, AgentProducers(fake))


async def build(cfg) -> dict[str, str]:
    key = {s["scenario_id"]: s for s in load_key(cfg.split)["scenarios"]}
    written: dict[str, str] = {}
    for scenario in load_scenarios(cfg):
        ks = key[scenario.scenario_id]
        if ks["expected_outcome"] == "escalate" or len(written) == 3:
            continue
        box = Toolbox(cfg.database, ks["event_id"])
        right = honest_kwargs(box.notice(), ks)
        wrong = _misreadings(Case(None, None, None, box, ks)).get(MISREADING)
        box.close()
        correct = honest_signal(ks["event_id"], **right)
        costly = any(s["at_risk"] and s["best_option"]["action_cost"] > cfg.approval_threshold
                     for s in ks["skus"])
        if "success_path" not in written and ks["expected_outcome"] == "mitigate" and costly:
            result = await _play(cfg, scenario, correct, keyword_reader, honest_reply())
            written["success_path"] = result.trace_file
            result = await _play(cfg, scenario, correct, keyword_reader, honest_reply(),
                                 plan_with_a_wrong_cost_once)
            if result.interactions["revision_rounds"]["plan"] == 1 and result.outcome == "mitigate":
                written["revision_path"] = result.trace_file
        elif "edge_path" not in written and wrong and ks["scope"].get("reference") is None \
                and ks["notice"]["delay_format"] in ("digits", "words"):
            result = await _play(cfg, scenario, honest_signal(ks["event_id"], **wrong),
                                 keyword_reader,
                                 honest_reply(correct, "Agreed: that figure is an earlier "
                                                       "incident. Hand-off revised."))
            if result.interactions["challenge_resolution"] == "signal_revised":
                written["edge_path"] = result.trace_file
    return written


def main() -> int:
    cfg = replace(load_config(split="dev"), evaluation=True)
    written = asyncio.run(build(cfg))
    folder = cfg.results_dir / "traces" / "examples"
    folder.mkdir(parents=True, exist_ok=True)
    for name, relative in written.items():
        source = cfg.results_dir / relative
        scenario_id = relative.split("-")[1] + "-" + relative.split("-")[2]
        target = folder / f"{name}_{scenario_id}_scripted.jsonl"
        source.replace(target)
        (target.with_suffix(".txt")).write_text(render(read_trace(target)) + "\n", encoding="utf-8")
        print(f"{name}: results/traces/examples/{target.name} (+ .txt)")
    return 0 if len(written) == 3 else 1


if __name__ == "__main__":
    sys.exit(main())
