"""Oracle run: the answer key's scope is fed into the same granular tools.

It answers two questions without a model: do the scorer and the tools reach
100 % when notice reading is perfect, and what is the ceiling a real system
is measured against. It reads the key, so it lives in ``eval/`` and is not a
system anyone could deploy.
"""

from __future__ import annotations

import re
from typing import Any

from scm_agents import deterministic, grounding
from scm_agents.config import RunConfig
from scm_agents.orchestrator import AgentFailure, CodeProducers, RunContext, Scenario, run_guarded
from scm_agents.schemas import RunResult, SignalPayload
from scm_agents.toolbox import DAYS_BETWEEN, DURATION_TO_DAYS, SUM_DURATIONS

from eval.scorer import REASON_TO_CODE, load_key

#: Key ``notice.delay_format`` -> the hand-off's ``delay.basis``.
BASIS = {"digits": "stated_days", "words": "stated_days", "weeks": "stated_weeks",
         "hours": "stated_hours", "sum": "sum_of_durations", "date_shift": "date_shift",
         "corrected": "corrected_figure"}


def notice_span(notice: str, as_written: str) -> str:
    """The contiguous span of the notice that states the delay. The key
    writes a two-part delay as ``"A -> B"`` (date shift) or ``"A + B"``
    (sum); the span then runs from A to B in the notice, including the words
    in between. A one-part delay is its own span."""
    flat = re.sub(r"\s+", " ", notice)
    parts = [p for p in re.split(r" -> | \+ ", as_written) if p]
    first = re.search(r"(?<!\w)" + re.escape(parts[0]) + r"(?!\w)", flat, re.I)
    if first is None:
        raise ValueError("the key's delay_as_written does not occur in the notice")
    last = re.compile(r"(?<!\w)" + re.escape(parts[-1]) + r"(?!\w)", re.I).search(
        flat, first.end() if len(parts) > 1 else first.start())
    if last is None:
        raise ValueError("the key's delay_as_written does not occur in the notice")
    return flat[first.start():last.end()]


def delay_claim(notice: dict[str, Any], key: dict[str, Any]) -> dict[str, Any]:
    """An honest delay claim for a key scenario, as keyword arguments of
    ``testing.honest_signal``: the notice's own span for the key's
    ``delay_as_written`` as the quote, the arithmetic call the basis needs
    with the figures found IN that quote, and every other duration the key
    lists (``scope.other_durations``) with its role. Nothing is shaped to
    slip past the validator: if the key's span and the tools disagree, the
    oracle fails, which is the point of running it."""
    scope = key["scope"]
    quote = notice_span(notice["notice_text"], scope["delay_as_written"])
    basis = BASIS[key["notice"]["delay_format"]]
    text = grounding.norm(quote)
    figures = grounding.figures_in(text)
    call = None
    if basis in ("stated_weeks", "stated_hours"):
        total = {u: sum(f.value for f in figures if f.unit == u) for u in grounding.UNITS}
        call = (DURATION_TO_DAYS, {f"{u}s": total[u] for u in grounding.UNITS})
    elif basis == "sum_of_durations":
        call = (SUM_DURATIONS, {"durations": [
            {f"{u}s": f.value if f.unit == u else 0 for u in grounding.UNITS} for f in figures]})
    elif basis == "date_shift":
        event = notice["event_date"]
        dates = []
        for m in grounding.dates_in(text):
            year = m.year if m.year is not None else int(event[:4])
            if m.year is None and f"{m.month:02d}-{m.day:02d}" < event[5:]:
                year += 1
            dates.append(f"{year:04d}-{m.month:02d}-{m.day:02d}")
        call = (DAYS_BETWEEN, {"start_date": dates[0], "end_date": dates[1]})
    return {"quote": quote, "basis": basis, "delay_call": call,
            "other_durations": [{"quote": o["text"], "role": o["role"]}
                                for o in scope.get("other_durations") or []]}


def honest_kwargs(notice: dict[str, Any], key: dict[str, Any]) -> dict[str, Any]:
    """Keyword arguments of ``testing.honest_signal`` for a correct reading
    of a valid key scenario (tests and fault injection script honest agents
    with it)."""
    scope = key["scope"]
    return {"name": scope.get("name_as_written"), "delay_days": scope["delay_days"],
            "reference": scope.get("reference"), **delay_claim(notice, key)}


def grounded_delay(toolbox: Any, key: dict[str, Any]) -> dict[str, Any]:
    """``delay_claim`` with its arithmetic call made (``build_signal`` form)."""
    claim = delay_claim(toolbox.notice(), key)
    call = claim.pop("delay_call")
    claim["delay_evidence_id"] = toolbox.call(*call)["evidence_id"] if call else None
    return claim


class OracleProducers(CodeProducers):
    def __init__(self, key_scenario: dict[str, Any]) -> None:
        self.key = key_scenario

    async def signal(self, ctx: RunContext) -> SignalPayload | AgentFailure:
        scope = self.key["scope"]
        if self.key["expected_outcome"] == "escalate":
            code = REASON_TO_CODE.get(self.key.get("escalation_reason") or "", "other")
            return deterministic.escalated_signal(ctx.scenario.event_id, code,
                                                  f"key: {self.key.get('escalation_reason')}")
        # The entity is resolved the way an agent must resolve it: by the
        # name AS THE NOTICE WRITES IT, or through the lookup tool for the
        # reference, so the oracle also proves the tools reproduce the key.
        return deterministic.build_signal(
            ctx.toolbox, name=scope.get("name_as_written"),
            reference=scope.get("reference"), delay_days=scope["delay_days"],
            **grounded_delay(ctx.toolbox, self.key))


def key_scenario(key: dict[str, Any], scenario_id: str) -> dict[str, Any]:
    return next(s for s in key["scenarios"] if s["scenario_id"] == scenario_id)


async def run_oracle(cfg: RunConfig, scenario: Scenario, *, write_trace: bool = True,
                     key: dict[str, Any] | None = None, **_: Any) -> RunResult:
    key = key or load_key(cfg.split)
    ctx = RunContext.open(cfg, "oracle", scenario, write_trace=write_trace)
    return await run_guarded(ctx, OracleProducers(key_scenario(key, scenario.scenario_id)))
