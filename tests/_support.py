"""Shared helpers for the agent tests (imported as ``_support``)."""

from __future__ import annotations

import asyncio
from typing import Any

from eval.oracle import honest_kwargs
from scm_agents.orchestrator import load_scenarios
from scm_agents.testing import (
    Behaviour, honest_commit, honest_plan, honest_reply, honest_risk, honest_signal,
)
from scm_agents.toolbox import Toolbox
from scm_agents.trace import read_trace


def run(coro):
    return asyncio.run(coro)


def pick(key, outcome, predicate=lambda s: True):
    return next(s for s in key["scenarios"] if s["expected_outcome"] == outcome and predicate(s))


def scenario_for(cfg, ks):
    return next(s for s in load_scenarios(cfg) if s.scenario_id == ks["scenario_id"])


def notice_of(cfg, ks) -> dict[str, Any]:
    box = Toolbox(cfg.database, ks["event_id"])
    try:
        return box.notice()
    finally:
        box.close()


def reading(cfg, ks) -> dict[str, Any]:
    """``honest_signal`` keyword arguments for a correct reading of ``ks``."""
    return honest_kwargs(notice_of(cfg, ks), ks)


def honest(cfg, ks, **over: Any) -> dict[str, Behaviour]:
    """Honest scripted agents for a valid key scenario. The test may read the
    key; the agents get what a careful reader would extract: the name as
    written (or the reference), the delay, its span and its arithmetic."""
    return {"signal": honest_signal(ks["event_id"], **{**reading(cfg, ks), **over}),
            "risk": honest_risk, "plan": honest_plan, "commit": honest_commit,
            "challenge_reply": honest_reply()}


def costly(s) -> bool:
    return any(k["at_risk"] and k["best_option"]["action_cost"] > 0 for k in s["skus"])


def direct(s) -> bool:
    return not s["scope"].get("reference")


def events(cfg, result) -> list[dict[str, Any]]:
    return read_trace(cfg.results_dir / result.trace_file)


def handoffs(cfg, result) -> list[dict[str, Any]]:
    return [e["data"]["message"] for e in events(cfg, result) if e["type"] == "handoff"]
