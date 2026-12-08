"""Run a system over a split and score it.

    python -m eval.run_eval --system oracle --split dev
    python -m eval.run_eval --system rule --split dev
    python -m eval.run_eval --system agents --split dev --confirm-llm-spend
    python -m eval.run_eval --system agents --split dev --score-only

``agents``, ``hybrid`` and ``single_llm`` spend model tokens: they refuse to
run without ``--confirm-llm-spend``. Memory is always off here (a scored run
must not depend on, or add to, facts from earlier runs), and the reviewer is
always the scripted policy, recorded as ``decided_by: scripted_policy``.
Exit status: 0 only when every scenario has a result and none ended with an
error; 1 otherwise. ``--score-only`` scores the result files already in
``results/runs/<system>/<split>/`` without running anything.
Writes ``results/eval/<system>_<split>.json`` (summary + per-scenario detail).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys

from scm_agents.config import RunConfig, load_config
from scm_agents.orchestrator import load_scenarios
from scm_agents.systems import LLM_SYSTEMS, SYSTEMS, load_results, save_result

from eval.oracle import run_oracle
from eval.scorer import format_summary, load_key, score

ALL_SYSTEMS = {**SYSTEMS, "oracle": run_oracle}


async def run_system(system: str, cfg: RunConfig, scenario_ids: set[str] | None,
                     write_trace: bool) -> list[dict]:
    runs = []
    for scenario in load_scenarios(cfg):
        if scenario_ids is not None and scenario.scenario_id not in scenario_ids:
            continue
        result = await ALL_SYSTEMS[system](cfg, scenario, write_trace=write_trace)
        save_result(cfg, result)
        runs.append(result.model_dump(mode="json"))
        print(f"  {scenario.scenario_id}: {result.outcome}"
              + (f"  ERROR {result.error}" if result.error else ""), flush=True)
    return runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--system", required=True, choices=sorted(ALL_SYSTEMS))
    parser.add_argument("--split", default="dev")
    parser.add_argument("--scenario", action="append", help="restrict to these scenario ids")
    parser.add_argument("--score-only", action="store_true")
    parser.add_argument("--confirm-llm-spend", action="store_true")
    parser.add_argument("--reviewer-policy", choices=("approve", "reject", "override_wait"))
    parser.add_argument("--threshold", type=float)
    parser.add_argument("--config")
    parser.add_argument("--traces", action="store_true",
                        help="write trace files for no-LLM systems too (LLM systems always do)")
    args = parser.parse_args(argv)

    # Batch evaluation never prompts (scripted policy) and never uses memory.
    cfg = load_config(args.config, split=args.split, approval_threshold=args.threshold,
                      approval_mode="scripted", reviewer_policy=args.reviewer_policy,
                      memory_mode="off", evaluation=True)
    scenario_ids = set(args.scenario) if args.scenario else None
    if args.score_only:
        runs = load_results(cfg, args.system)   # scenarios without a file count as missing
    else:
        if args.system in LLM_SYSTEMS and not args.confirm_llm_spend:
            parser.error(f"{args.system} calls the model for every scenario; "
                         f"pass --confirm-llm-spend to run it")
        runs = asyncio.run(run_system(args.system, cfg, scenario_ids,
                                      write_trace=args.traces or args.system in LLM_SYSTEMS))
    report = score(runs, load_key(cfg.split), scenario_ids)
    report.update(system=args.system, approval_mode="scripted policy (no human)",
                  memory_mode=cfg.memory_mode,
                  reviewer_policy=cfg.reviewer_policy, approval_threshold=cfg.approval_threshold,
                  models={k: v.model for k, v in cfg.agents.items()} if args.system in LLM_SYSTEMS else None)
    # A run restricted with --scenario is a smoke check, not an evaluation:
    # it gets its own file name so it is never mistaken for the full split.
    partial = scenario_ids is not None
    report.update(partial=partial, scenarios_scored=sorted(d["scenario_id"] for d in report["scenarios"]))
    out = cfg.results_dir / "eval" / (
        f"{args.system}_{cfg.split}{'_partial' if partial else ''}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    label = f"{args.system} on {cfg.split}" + (
        f" (PARTIAL: {len(report['scenarios'])} selected scenarios)" if partial else "")
    print(format_summary(label, report["summary"]))
    print(f"  detail: {out.relative_to(cfg.results_dir.parent) if out.is_relative_to(cfg.results_dir.parent) else out.name}")
    failed = report["summary"]["n_errors"] + report["summary"]["n_missing"]
    if failed:
        print(f"  FAILED: {report['summary']['n_errors']} scenarios ended with an error, "
              f"{report['summary']['n_missing']} have no result", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
