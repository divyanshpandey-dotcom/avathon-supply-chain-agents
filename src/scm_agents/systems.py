"""Registry of runnable systems behind one interface:
``async run(cfg, scenario, *, write_trace=True, ...) -> RunResult``.

The oracle is registered by ``eval/`` (it reads the answer key, which
nothing in this package is allowed to do).
"""

from __future__ import annotations

import json
from typing import Any, Awaitable, Callable

from scm_agents.baselines.rule import run_rule_baseline
from scm_agents.baselines.single_llm import run_single_llm
from scm_agents.config import RunConfig
from scm_agents.orchestrator import run_hybrid, run_multi_agent
from scm_agents.schemas import RunResult

SystemFn = Callable[..., Awaitable[RunResult]]

#: The ablation ladder, all behind this one interface and one scorer:
#: ``agents`` (three agents, second reader, feedback loops), ``hybrid``
#: (Signal Monitor agent + plain code for risk / plan / commit: it drops the
#: Risk Assessor's second reading of the notice AS WELL AS the later agents,
#: so a difference to ``agents`` cannot be attributed to either alone; the
#: variant that keeps the second reader does not exist yet),
#: ``single_llm`` (one session with every tool and skill), ``rule`` (no LLM).
SYSTEMS: dict[str, SystemFn] = {
    "agents": run_multi_agent,
    "hybrid": run_hybrid,
    "single_llm": run_single_llm,
    "rule": run_rule_baseline,
}
#: Systems that spend model tokens.
LLM_SYSTEMS = frozenset({"agents", "hybrid", "single_llm"})


def save_result(cfg: RunConfig, result: RunResult) -> str:
    """Write ``results/runs/<system>/<split>/<scenario>.json`` (latest run wins)."""
    folder = cfg.results_dir / "runs" / result.system / result.split
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{result.scenario_id}.json"
    path.write_text(json.dumps(result.model_dump(mode="json"), indent=1), encoding="utf-8")
    return str(path)


def load_results(cfg: RunConfig, system: str) -> list[dict[str, Any]]:
    folder = cfg.results_dir / "runs" / system / cfg.split
    return [json.loads(p.read_text(encoding="utf-8")) for p in sorted(folder.glob("*.json"))]
