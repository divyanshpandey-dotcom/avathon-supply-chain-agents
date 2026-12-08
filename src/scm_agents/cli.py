"""Run one or more scenarios through a system.

    python -m scm_agents run --split dev --scenario SCN-001 --interactive
    python -m scm_agents run --system rule --split dev --all
    python -m scm_agents memory show | reset
    python -m scm_agents.trace results/traces/<file>.jsonl

``agents``, ``hybrid`` and ``single_llm`` call the model through the Claude Agent SDK and
use the logged-in Claude subscription. ``ANTHROPIC_API_KEY`` / ``ANTHROPIC_AUTH_TOKEN`` are
kept from the CLI unless the config file sets ``use_api_key_from_env = true`` (see README).
``rule`` needs nothing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from scm_agents import memory
from scm_agents.config import RunConfig, load_config
from scm_agents.orchestrator import Scenario, load_scenarios
from scm_agents.schemas import RunResult
from scm_agents.systems import LLM_SYSTEMS, SYSTEMS, save_result


def summarise(result: RunResult) -> str:
    lines = [
        f"scenario {result.scenario_id} ({result.event_id})  system={result.system}  run={result.run_id}",
        f"  outcome: {result.outcome}" + (f"  (proposed: {result.proposed_outcome})"
                                           if result.proposed_outcome != result.outcome else ""),
    ]
    if result.escalation:
        lines.append(f"  escalation: [{result.escalation.get('source')}] "
                     f"{result.escalation.get('code')}: {result.escalation.get('detail')}")
    lines.append(f"  entity: {result.entity_type} {result.entity_id}   delay: {result.delay_days} days")
    lines.append(f"  affected orders: {result.affected_po_ids}   at risk: {result.at_risk_po_ids}")
    for action in result.actions:
        lines.append(f"  action {action.po_id}: {action.option} via {action.supplier_id} "
                     f"cost {action.action_cost} -> {action.status} "
                     f"[{action.approval.get('decision')}, decided by "
                     f"{action.approval.get('decided_by')}]")
    if result.unresolved_po_ids:
        lines.append(f"  at-risk orders left without a recorded action: {result.unresolved_po_ids}")
    i = result.interactions
    if i:
        lines.append(f"  interactions: revisions {i.get('revision_rounds')}  challenges "
                     f"{i.get('challenges')} ({i.get('challenge_resolution')})  skill retries "
                     f"{i.get('skill_retries')}  transient retries {i.get('transient_retries')}")
    for report in result.validation:
        flag = "passed" if report.passed else "FAILED"
        lines.append(f"  validator[{report.stage} r{report.round}]: {flag} "
                     + ", ".join(f"{f.level}:{f.code}" for f in report.findings))
    for u in result.usage:
        lines.append(f"  usage {u.agent:<19} model={u.model} sessions={u.sessions} turns={u.num_turns} "
                     f"tool_calls={u.tool_calls} in={u.input_tokens} out={u.output_tokens} "
                     f"cache_read={u.cache_read_input_tokens} cache_write={u.cache_creation_input_tokens} "
                     f"cost=${u.cost_usd:.4f} wall={u.wall_clock_s:.1f}s")
    lines.append(f"  total: cost=${result.total_cost_usd:.4f} (SDK-reported estimate)  "
                 f"wall={result.wall_clock_s:.1f}s")
    if result.error:
        lines.append(f"  ERROR: {result.error}")
    if result.trace_file:
        lines.append(f"  trace: {result.trace_file}")
    return "\n".join(lines)


async def run_many(system: str, cfg: RunConfig, scenarios: list[Scenario]) -> list[RunResult]:
    results = []
    for scenario in scenarios:
        result = await SYSTEMS[system](cfg, scenario)
        save_result(cfg, result)
        print(summarise(result), flush=True)
        results.append(result)
    return results


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="scm_agents", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run scenarios through one system")
    run.add_argument("--system", default="agents", choices=sorted(SYSTEMS),
                     help="agents: three agents, second reader, feedback loops. "
                          "hybrid: the Signal Monitor agent, then plain code for risk, plan and "
                          "commit; it has no second reading of the notice, no Risk Assessor and "
                          "no Planner, so it removes two things at once. "
                          "single_llm: one session with every tool and skill. rule: no LLM.")
    run.add_argument("--split", default="dev")
    run.add_argument("--scenario", action="append", default=[], help="scenario id (repeatable)")
    run.add_argument("--all", action="store_true", help="every scenario of the split")
    run.add_argument("--interactive", action="store_true",
                     help="ask on the terminal for approvals (default: scripted reviewer)")
    run.add_argument("--reviewer-policy", choices=("approve", "reject", "override_wait"))
    run.add_argument("--threshold", type=float, help="approval threshold (action cost)")
    run.add_argument("--config", help="TOML file with overrides")
    run.add_argument("--memory", action="store_true",
                     help="let agents read human-confirmed facts from earlier runs and let an "
                          "interactive human decision add one (dev split only; never in eval)")
    mem = sub.add_parser("memory", help="show or reset the human-confirmed fact store")
    mem.add_argument("action", choices=("show", "reset"))
    args = parser.parse_args(argv)
    if args.command == "memory":
        path = RunConfig().memory_file
        if args.action == "reset":
            print(f"memory reset to the checked-in initial state: {memory.reset(path)} facts")
        else:
            for fact in memory.read_facts(path):
                print(json.dumps(fact))
        return 0

    cfg = load_config(args.config, split=args.split, approval_threshold=args.threshold,
                      approval_mode="interactive" if args.interactive else None,
                      reviewer_policy=args.reviewer_policy,
                      memory_mode="on" if args.memory else None)
    scenarios = load_scenarios(cfg)
    if not args.all:
        wanted = {s.upper() for s in args.scenario}
        unknown = wanted - {s.scenario_id.upper() for s in scenarios}
        if not wanted or unknown:
            parser.error(f"give --scenario <id> (unknown: {sorted(unknown)}) or --all")
        scenarios = [s for s in scenarios if s.scenario_id.upper() in wanted]
    elif args.system in LLM_SYSTEMS and args.interactive:
        parser.error("--all with --interactive would prompt for every scenario; pick scenarios")
    results = asyncio.run(run_many(args.system, cfg, scenarios))
    return 1 if any(r.error for r in results) else 0


if __name__ == "__main__":
    sys.exit(main())
