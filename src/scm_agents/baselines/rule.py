"""No-LLM rule baseline: regular expressions read the notice, the same
granular tools do the rest.

Entity: the master-data entity whose name occurs earliest in the notice text
(suppliers by name without legal form, ports and regions by name).
Delay: the single distinct duration written as ``<number> day(s)``,
``<number> week(s)`` or ``<number> week(s) and <number> day(s)`` (one
duration, converted by ``duration_to_days``); none, or several distinct
values, escalate. It is deliberately naive: it has no idea which entity the
notice says is *not* affected, cannot read a date shift, a corrected figure,
hours or a sum, and misses shortened names. When no master-data name occurs
it follows a single PO / shipment / SKU id through the lookup tools; a port
identified through a supplier it reads as the supplier. That is the point: it
shows what the notice-understanding step is worth.

It is NOT the strongest possible non-LLM reader. ``scm_datagen.shortcuts.
TemplateParser`` is a parser written with knowledge of the generator's own
templates; the data card reports what that scores on each split. This
baseline deliberately knows nothing about the templates.
"""

from __future__ import annotations

import re
from typing import Any

from scm.tools import company_core, place_core, tokens

from scm_agents import deterministic
from scm_agents.config import RunConfig
from scm_agents.orchestrator import (
    AgentFailure, CodeProducers, RunContext, Scenario, run_guarded,
)
from scm_agents.schemas import RunResult, SignalPayload
from scm_agents.textnum import word_to_int
from scm_agents.toolbox import DURATION_TO_DAYS, READ_NOTICE

_REFERENCE = re.compile(r"\b(PO|SHP|SKU)-\d+\b")
_REFERENCE_KIND = {"PO": "po_reference", "SHP": "shipment_reference",
                   "SKU": "sku_primary_supplier"}
_NUMBER = r"(\d+|[a-z]+(?:-[a-z]+)?)"
_DURATION = re.compile(rf"\b{_NUMBER}[- ](day|week)s?\b", re.I)
#: "three weeks and two days": ONE duration, not two.
_COMPOUND = re.compile(rf"\b{_NUMBER}[- ]weeks?(?:,? and|,)? {_NUMBER}[- ]days?\b", re.I)


def find_entity(text: str, entities: list[dict[str, str]]) -> tuple[dict[str, str], str] | None:
    """Entity whose normalised name occurs earliest in ``text``, with that
    name as its tokens occur in the text."""
    words = tokens(text)
    best: tuple[int, dict[str, str], str] | None = None
    for entity in entities:
        kind = entity["entity_type"]
        core = company_core(entity["name"]) if kind == "supplier" else place_core(entity["name"], kind)
        for i in range(len(words) - len(core) + 1):
            if words[i:i + len(core)] == core:
                if best is None or i < best[0]:
                    best = (i, entity, " ".join(core))
                break
    return (best[1], best[2]) if best else None


def find_delay(text: str) -> tuple[list[tuple[int, int, str]], set[int]]:
    """All durations as ``(weeks, days, matched text)`` and the distinct
    values in days. A weeks-and-days phrase is one duration."""
    found, taken = [], []
    for match in _COMPOUND.finditer(text):
        weeks, days = word_to_int(match.group(1)), word_to_int(match.group(2))
        if weeks is not None and days is not None:
            found.append((weeks, days, match.group(0)))
            taken.append(match.span())
    for match in _DURATION.finditer(text):
        number = word_to_int(match.group(1))
        inside = any(s <= match.start() and match.end() <= e for s, e in taken)
        if number is not None and not inside:
            week = match.group(2).lower() == "week"
            found.append((number if week else 0, 0 if week else number, match.group(0)))
    return found, {w * 7 + d for w, d, _ in found}


class RuleProducers(CodeProducers):
    async def signal(self, ctx: RunContext) -> SignalPayload | AgentFailure:
        notice = ctx.toolbox.call(READ_NOTICE, {"event_id": ctx.scenario.event_id})
        if not notice["ok"]:
            return AgentFailure("agent_error", notice["message"])
        text = notice["result"]["notice_text"]
        entity = find_entity(text, ctx.toolbox.list_entities())
        phrases, values = find_delay(text)
        reference = None
        if entity is None:
            ids = sorted({m.group(0) for m in _REFERENCE.finditer(text)})
            if len(ids) == 1:
                reference = {"kind": _REFERENCE_KIND[ids[0].split("-")[0]], "value": ids[0]}
        if entity is None and reference is None:
            return deterministic.escalated_signal(
                ctx.scenario.event_id, "unknown_entity", "no master-data name occurs in the notice")
        if len(values) != 1:
            code = "no_delay_stated" if not values else "conflicting_delays"
            return deterministic.escalated_signal(
                ctx.scenario.event_id, code, f"duration phrases found: {[p[2] for p in phrases]}")
        weeks, days, quote = phrases[0]
        kwargs: dict[str, Any] = {"basis": "stated_days"}
        if weeks:
            converted = ctx.toolbox.call(DURATION_TO_DAYS, {"weeks": weeks, "days": days, "hours": 0})
            kwargs = {"basis": "stated_weeks", "delay_evidence_id": converted["evidence_id"]}
        named = ({"name": entity[1], "entity_type": entity[0]["entity_type"]} if entity
                 else {"name": None})
        return deterministic.build_signal(
            ctx.toolbox, reference=reference, delay_days=values.pop(), quote=quote,
            **named, **kwargs)


async def run_rule_baseline(cfg: RunConfig, scenario: Scenario, *, write_trace: bool = True,
                            **_: Any) -> RunResult:
    ctx = RunContext.open(cfg, "rule", scenario, write_trace=write_trace)
    return await run_guarded(ctx, RuleProducers())
