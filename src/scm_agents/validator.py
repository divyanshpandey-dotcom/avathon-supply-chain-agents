"""Deterministic checks on hand-offs. Plain code, no LLM.

Each check compares a claim in a message with (a) the evidence ledger, i.e.
what the tools actually returned in this run, and (b) the text of the notice.
Any ``error`` finding stops the hand-off: it goes back to the agent once for
a revision (``RunConfig.revision_rounds``) and, if it still fails, to a human.

Finding codes (stable; the fault-injection harness asserts on them):

* evidence: ``evidence_not_found``, ``evidence_wrong_tool``,
  ``evidence_is_error``, ``remembered_fact_not_evidence``
* signal, entity: ``event_mismatch``, ``entity_unverified``,
  ``entity_name_not_in_notice``, ``entity_name_mismatch``,
  ``entity_name_continues`` (the notice writes a longer name than the one
  that was matched: a leading word shared with another company),
  ``entity_reference_mismatch``, ``entity_reference_not_in_notice``
* signal, orders: ``orders_scope_mismatch``, ``affected_orders_mismatch``,
  ``order_field_mismatch``
* signal, delay: ``delay_out_of_range``, ``delay_quote_not_in_notice``,
  ``delay_quote_has_no_figure``, ``delay_quote_value_mismatch``,
  ``delay_tool_input_mismatch``, ``delay_arithmetic_unverified``,
  ``delay_unaccounted_duration``, ``delay_other_duration_invalid``,
  ``delay_figure_not_resolvable`` (a range, a number restated differently,
  or an all-numeric date whose day / month order is open: never resolved by
  code, the case goes to a human),
  ``escalation_unsupported`` (warning)
* risk: ``scope_altered``, ``assessment_missing``, ``assessment_unknown_po``,
  ``assessment_duplicate``, ``assessment_scope_mismatch``,
  ``assessment_value_mismatch``, ``severity_contradiction``,
  ``challenge_quote_not_in_notice``
* plan: ``unknown_po``, ``recommendation_missing``,
  ``recommendation_not_at_risk``, ``recommendation_duplicate``,
  ``options_scope_mismatch``, ``option_not_offered``, ``cost_mismatch``,
  ``date_mismatch``, ``id_mismatch``, ``not_cheapest_option``,
  ``alternatives_incomplete``, ``approval_brief_missing``,
  ``outcome_mismatch``
* commit: ``action_missing``, ``action_unplanned``,
  ``action_differs_from_plan``, ``commit_report_mismatch``

What plain code checks about the delay, and what it cannot
-----------------------------------------------------------
Checked: the quote is a span of the notice (on word boundaries); it contains
the figures its basis needs (one ``N days`` figure for ``stated_days``; the
week / hour figure for ``stated_weeks`` / ``stated_hours``; at least two
figures for a sum; exactly two dates for a date shift); the reported delay is
that figure, or the total of the arithmetic tool called with exactly those
numbers in exactly those units (dates: same day and month, and the year when
written); and every other duration figure in the notice (core forms, see ``grounding.py``) is
listed in ``other_durations`` with a role, where a ``superseded`` figure is
allowed only with basis ``corrected_figure`` and that basis requires one,
and an ``equivalent`` figure (the same delay restated, "two weeks (14
days)") must convert to exactly the reported delay.

NOT checkable here, because it needs reading comprehension:

1. *which* of two figures is the confirmed one and which is withdrawn (the
   withdrawn figure quoted as the delay, with the confirmed one listed as
   ``superseded``, passes);
2. whether two figures are a withdrawn / confirmed pair at all, rather than
   two unconfirmed figures that must be escalated (convention 2 of the data
   card), or two durations that add up;
3. whether a duration listed as ``unrelated`` really is (a true delay
   labelled ``unrelated`` while a distractor is quoted passes);
4. whether a date pair is the old and new date of the milestone, and
   whether a delay written only as two dates was overlooked (only duration
   figures must be accounted for: a notice carries many dates that are not
   a delay, so a distractor duration quoted from a date-shift notice passes);
5. whether the named or looked-up entity is the one the notice says is
   affected (an entity the notice names as NOT affected passes), including a
   supplier named only in order to point at its port.

Those are the Risk Assessor's job as second reader (``challenge``) and the
human reviewer's (the approval packet shows the quote and every listed
duration).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import replace
from datetime import date
from typing import Any

from scm import logic
from scm import tools as scm_tools
from scm.tools import MAX_DELAY_DAYS

from scm_agents import grounding
from scm_agents.schemas import (
    CommitPayload, Finding, PlanPayload, RiskPayload, SignalPayload, ValidationReport,
)
from scm_agents.toolbox import (
    ASSESS_ORDER_RISK, DAYS_BETWEEN, DURATION_TO_DAYS, FIND_AFFECTED_ORDERS,
    APPROVED_DECISIONS, GET_MITIGATION_OPTIONS, LOOKUP_SUPPLIER_PORT, OVERRIDE_DECIDERS,
    RECALL_FACTS, REFERENCE_TOOLS, RESOLVE_ENTITY, SUM_DURATIONS, EvidenceRecord, Toolbox,
)

_CENT_TOLERANCE = 0.005
_RISK_VALUE_FIELDS = ("sku_id", "at_risk", "severity", "stockout_date", "new_eta",
                      "days_short", "spare_days")


class _Report:
    def __init__(self, stage: str) -> None:
        self.stage, self.findings = stage, []

    def add(self, code: str, message: str, subject: str | None = None,
            level: str = "error") -> None:
        self.findings.append(Finding(code=code, message=message, subject=subject, level=level))

    def done(self) -> ValidationReport:
        return ValidationReport(
            stage=self.stage, findings=self.findings,
            passed=not any(f.level == "error" for f in self.findings))


def _evidence(report: _Report, toolbox: Toolbox, evidence_id: str | None, tool: str,
              subject: str) -> EvidenceRecord | None:
    """The cited record if it exists, came from ``tool`` and succeeded."""
    record = toolbox.evidence(evidence_id)
    if record is None:
        report.add("evidence_not_found",
                   f"cited evidence {evidence_id!r} is not a tool result of this run", subject)
    elif record.tool == RECALL_FACTS:
        report.add("remembered_fact_not_evidence",
                   f"{evidence_id} is a recalled fact from an earlier run; a remembered fact is "
                   f"context, never evidence: establish the claim with this run's {tool}", subject)
    elif record.tool != tool:
        report.add("evidence_wrong_tool",
                   f"{evidence_id} is a {record.tool} result, expected {tool}", subject)
    elif not record.ok:
        report.add("evidence_is_error",
                   f"{evidence_id} is a failed {tool} call ({record.result.get('error_type')})",
                   subject)
    else:
        return record
    return None


def _same_money(a: Any, b: Any) -> bool:
    try:
        return abs(float(a) - float(b)) < _CENT_TOLERANCE
    except (TypeError, ValueError):
        return False


# ---------------------------------------------------------------- signal


def validate_signal(signal: SignalPayload, toolbox: Toolbox) -> ValidationReport:
    report = _Report("signal")
    if signal.event_id.casefold() != toolbox.event_id.casefold():
        report.add("event_mismatch",
                   f"message is about {signal.event_id}, the run is about {toolbox.event_id}")
    notice_raw = toolbox.notice_text()
    notice = grounding.norm(notice_raw)
    if signal.status == "escalate":
        _check_escalation(report, signal, toolbox, notice)
        return report.done()

    entity, delay = signal.entity, signal.delay
    if entity.reference is None:
        _check_named_entity(report, toolbox, entity, notice_raw)
    else:
        _check_reference(report, toolbox, entity, notice_raw)

    record = _evidence(report, toolbox, signal.orders_evidence_id, FIND_AFFECTED_ORDERS, "orders")
    if record is not None:
        r = record.result
        if (r["entity_type"], r["entity_id"]) != (entity.entity_type, entity.entity_id):
            report.add("orders_scope_mismatch",
                       f"orders were looked up for {r['entity_type']} {r['entity_id']}, not for "
                       f"the claimed entity {entity.entity_type} {entity.entity_id}", "orders")
        truth = {o["po_id"]: o for o in r["orders"]}
        claimed = {o.po_id: o for o in signal.affected_orders}
        if set(truth) != set(claimed) or len(claimed) != len(signal.affected_orders):
            report.add("affected_orders_mismatch",
                       f"claimed orders {sorted(claimed)} differ from the tool result "
                       f"{sorted(truth)}", "orders")
        for po_id in set(truth) & set(claimed):
            if (claimed[po_id].sku_id, claimed[po_id].supplier_id) != (
                    truth[po_id]["sku_id"], truth[po_id]["supplier_id"]):
                report.add("order_field_mismatch",
                           f"{po_id}: sku / supplier differ from the tool result", po_id)

    _check_delay(report, toolbox, delay, notice)
    return report.done()


def _check_escalation(report: _Report, signal: SignalPayload, toolbox: Toolbox,
                      notice: str) -> None:
    """An escalation is always allowed; these are warnings that it does not
    look supported by what the tools returned or by the notice."""
    code = signal.escalation.code
    wanted = {"unknown_entity": "unknown", "ambiguous_entity": "ambiguous"}.get(code)
    supported = any(r.tool == RESOLVE_ENTITY and r.ok and r.result["status"] == wanted
                    for r in toolbox.ledger)
    if code == "unknown_entity":
        # a reference that does not exist in the tables is also "unknown"
        supported = supported or any(
            r.tool in REFERENCE_TOOLS.values() and not r.ok
            and r.result.get("category") == "not_found" for r in toolbox.ledger)
    if wanted and not supported:
        report.add("escalation_unsupported",
                   f"escalation {code} but no resolve_entity call returned {wanted!r} and "
                   f"no reference lookup failed as not found", level="warning")
    figures = grounding.figures_in(notice)
    if code == "no_delay_stated" and figures:
        report.add("escalation_unsupported",
                   f"escalation no_delay_stated but the notice contains "
                   f"{', '.join(map(str, figures))}", level="warning")
    open_reading = (any(f.issue for f in figures)
                    or any(d.ambiguous for d in grounding.dates_in(notice)))
    if code == "conflicting_delays" and not open_reading and len(
            {(f.value, f.unit) for f in figures}) < 2:
        report.add("escalation_unsupported",
                   "escalation conflicting_delays but the notice does not contain two "
                   "different duration figures, a range or an ambiguous date", level="warning")


def _check_named_entity(report: _Report, toolbox: Toolbox, entity: Any, notice: str) -> None:
    """An entity the notice names: the cited ``resolve_entity`` call must
    have matched the claimed id, and the name it was asked about must be the
    name written in the notice (not a look-alike the model substituted)."""
    record = _evidence(report, toolbox, entity.evidence_id, RESOLVE_ENTITY, "entity")
    if record is None:
        return
    r = record.result
    if r["status"] != "matched" or (r["entity_type"], r["entity_id"]) != (
            entity.entity_type, entity.entity_id):
        report.add("entity_unverified",
                   f"claims {entity.entity_type} {entity.entity_id}; {record.evidence_id} "
                   f"says status {r['status']}, {r['entity_type']} {r['entity_id']}", "entity")
    queried = str(record.args.get("name", ""))
    for label, name in (("the name resolved", queried),
                        ("name_as_written", entity.name_as_written)):
        if not grounding.word_run(name, notice):
            report.add("entity_name_not_in_notice",
                       f"{label}, {name!r}, does not occur in the notice", "entity")
    if not (grounding.word_run(queried, entity.name_as_written)
            or grounding.word_run(entity.name_as_written, queried)):
        report.add("entity_name_mismatch",
                   f"{record.evidence_id} resolved {queried!r}, the message says the notice "
                   f"writes {entity.name_as_written!r}", "entity")
    _check_name_continuation(report, toolbox, record, notice)


def _name_vocabulary(toolbox: Toolbox) -> frozenset[str]:
    """Words that occur in supplier names of the master data (legal forms
    and connectives aside): what a company name is made of in this run."""
    words = {w for e in toolbox.list_entities() if e["entity_type"] == scm_tools.SUPPLIER
             for w in scm_tools.company_core(e["name"])}
    return frozenset(words - scm_tools.LEGAL_SUFFIX_TOKENS - {"and", "of", "the"})


def _check_name_continuation(report: _Report, toolbox: Toolbox, record: EvidenceRecord,
                             notice: str) -> None:
    """A ``resolve_entity`` match on fewer words than the notice writes is
    not a match: "Osgood" resolves to a real supplier by its leading word
    while the notice names "Osgood Castings Co., Ltd.", a company the master
    data does not know. The words after the queried name in the notice must
    be the matched entity's own, or not part of a name at all (a unique
    leading word used alone, "Osgood has halted ...", still resolves)."""
    r = record.result
    if r.get("status") != "matched" or r.get("match_kind") == scm_tools.MATCH_ID:
        return
    queried, kind = str(record.args.get("name", "")), r["entity_type"]
    if kind == scm_tools.SUPPLIER:
        query_core, matched_core = scm_tools.company_core(queried), scm_tools.company_core(r["name"])
        skip = scm_tools.LEGAL_SUFFIX_TOKENS
    else:
        query_core = matched_core = scm_tools.place_core(queried, kind)
        skip = frozenset({kind})
    written = grounding.name_continuation(query_core, matched_core, notice, skip=skip,
                                          vocabulary=_name_vocabulary(toolbox))
    if written is not None:
        report.add("entity_name_continues",
                   f"{record.evidence_id} matched {queried!r} to {r['name']!r} "
                   f"({r.get('match_kind')} match), but the notice writes {written!r}: the "
                   f"words that follow are not that entity's name. A leading word shared "
                   f"with another name is not a match. Resolve the full name the notice "
                   f"writes; if that is unknown, escalate with code unknown_entity", "entity")


def _check_reference(report: _Report, toolbox: Toolbox, entity: Any, notice: str) -> None:
    """An entity derived from a reference: the cited lookup must be the tool
    for that kind of reference, must have been asked about the reference the
    message states, must have returned the claimed entity, and the reference
    must be in the notice. For ``port_of_supplier`` the lookup takes a
    supplier id, so the chain back to the supplier's *name* is checked too:
    a ``resolve_entity`` call for that name must have matched that supplier."""
    ref = entity.reference
    record = _evidence(report, toolbox, entity.evidence_id, REFERENCE_TOOLS[ref.kind], "entity")
    if record is None:
        return
    r = record.result
    if (r["entity_type"], r["entity_id"]) != (entity.entity_type, entity.entity_id):
        report.add("entity_unverified",
                   f"claims {entity.entity_type} {entity.entity_id}; {record.evidence_id} "
                   f"returned {r['entity_type']} {r['entity_id']}", "entity")
    if not grounding.word_run(ref.value, notice):
        report.add("entity_reference_not_in_notice",
                   f"the reference {ref.value!r} does not occur in the notice", "entity")
    if record.tool == LOOKUP_SUPPLIER_PORT:
        named = [x for x in toolbox.ledger
                 if x.tool == RESOLVE_ENTITY and x.ok and x.result["status"] == "matched"
                 and x.result["entity_type"] == "supplier"
                 and x.result["entity_id"] == r["supplier_id"]
                 and grounding.norm(" ".join(scm_tools.tokens(str(x.args.get("name", "")))))
                 == grounding.norm(" ".join(scm_tools.tokens(ref.value)))]
        if named:
            _check_name_continuation(report, toolbox, named[0], notice)
        else:
            report.add("entity_reference_mismatch",
                       f"{record.evidence_id} looked up the port of {r['supplier_id']}, but no "
                       f"resolve_entity call matched the stated supplier name {ref.value!r} to "
                       f"that supplier", "entity")
    elif grounding.norm(r["reference_value"]) != grounding.norm(ref.value):
        report.add("entity_reference_mismatch",
                   f"the message states reference {ref.value!r}; {record.evidence_id} looked up "
                   f"{r['reference_value']!r}", "entity")


def _event_years(toolbox: Toolbox) -> tuple[int, ...]:
    """Years a date written without a year may fall in: the notice's own
    year or the next (a delay never reaches back before the notice)."""
    year = date.fromisoformat(toolbox.notice()["event_date"]).year
    return (year, year + 1)


def _check_delay(report: _Report, toolbox: Toolbox, delay: Any, notice: str) -> None:
    add = lambda code, message: report.add(code, message, "delay")        # noqa: E731
    if not 0 <= delay.delay_days <= MAX_DELAY_DAYS:
        add("delay_out_of_range", f"delay {delay.delay_days} is outside 0..{MAX_DELAY_DAYS} days")
    quote = grounding.norm(delay.quote)
    spans = grounding.spans_of(quote, notice)
    if not spans:
        add("delay_quote_not_in_notice",
            f"the quoted delay text {delay.quote!r} is not a span of the notice")
    # Figures are read IN the notice, where the quote stands, not from the
    # quote on its own: the words before it can change what a number means
    # ("between ten and | fourteen days"). And a quote may not cut through a
    # figure of the notice: "14 days" out of "10-14 days", or "twenty days"
    # out of "one hundred and twenty days", reads another number than the
    # notice states.
    in_notice = grounding.figures_in(notice)
    cut = [[f for f in in_notice if f.start < end and start < f.end
            and not (start <= f.start and f.end <= end)] for start, end in spans]
    at = next((span for span, broken in zip(spans, cut) if not broken), spans[0] if spans else None)
    figures = (grounding.figures_in(quote) if at is None else
               [replace(f, start=f.start - at[0], end=f.end - at[0]) for f in in_notice
                if at[0] <= f.start and f.end <= at[1]])
    by_unit = {u: [f.value for f in figures if f.unit == u] for u in grounding.UNITS}
    found = ", ".join(map(str, figures)) or "no duration figure"
    basis = delay.basis
    if spans and all(cut):
        for f in cut[0]:
            if f.issue == "range":
                add("delay_figure_not_resolvable",
                    f"the quoted text {delay.quote!r} is part of a range in the notice ({f}); "
                    f"a range has no single delay and neither end is picked for you. "
                    f"Escalate with code conflicting_delays and say that the notice gives a "
                    f"range")
            else:
                add("delay_quote_value_mismatch",
                    f"the quoted text {delay.quote!r} cuts through the figure the notice "
                    f"writes ({f}); quote the whole figure")
    for f in figures:
        if f.issue == "range":
            add("delay_figure_not_resolvable",
                f"the quoted text {delay.quote!r} states a range ({f}); a range has no "
                f"single delay and neither end is picked for you. Escalate with code "
                f"conflicting_delays and say that the notice gives a range")
        elif f.issue == "fraction":
            add("delay_figure_not_resolvable",
                f"the notice writes a fraction of a unit at {delay.quote!r} (a half); delays "
                f"are whole days and nothing is rounded for you. Escalate with code "
                f"conflicting_delays and say that the notice gives a fractional figure")
        elif f.issue:
            add("delay_figure_not_resolvable",
                f"the quoted text {delay.quote!r} writes a number in words and restates it "
                f"differently in digits. Escalate with code conflicting_delays")

    if basis == "stated_days":
        if not figures:
            add("delay_quote_has_no_figure",
                f"the quote {delay.quote!r} contains no '<number> days' figure")
        elif len(figures) != 1 or figures[0].unit != "day":
            add("delay_quote_value_mismatch",
                f"a stated_days quote must contain exactly one figure, in days; "
                f"{delay.quote!r} contains {found}")
        elif figures[0].value != delay.delay_days:
            add("delay_quote_value_mismatch",
                f"delay {delay.delay_days} is not the figure in the quoted text ({found})")
    elif basis == "corrected_figure":
        if not by_unit["day"]:
            add("delay_quote_has_no_figure",
                f"the quote {delay.quote!r} contains no '<number> days' figure")
        elif by_unit["week"] or by_unit["hour"] or delay.delay_days not in by_unit["day"]:
            add("delay_quote_value_mismatch",
                f"delay {delay.delay_days} is not a days figure in the quoted text ({found})")
    elif basis in ("stated_weeks", "stated_hours"):
        unit = "week" if basis == "stated_weeks" else "hour"
        if not by_unit[unit]:
            add("delay_quote_has_no_figure",
                f"the quote {delay.quote!r} contains no figure in {unit}s ({found})")
        record = _evidence(report, toolbox, delay.evidence_id, DURATION_TO_DAYS, "delay")
        if record is not None:
            given = {u: record.result[f"{u}s"] for u in grounding.UNITS}
            written = {u: sum(by_unit[u]) for u in grounding.UNITS}
            if given != written or any(len(v) > 1 for v in by_unit.values()):
                add("delay_tool_input_mismatch",
                    f"duration_to_days was called with {given}; the quoted text states {found}")
            _check_total(report, record, delay)
    elif basis == "sum_of_durations":
        if len(figures) < 2:
            add("delay_quote_has_no_figure",
                f"a sum needs both durations in the quote; {delay.quote!r} contains {found}")
        record = _evidence(report, toolbox, delay.evidence_id, SUM_DURATIONS, "delay")
        if record is not None:
            given = Counter((u, part[f"{u}s"]) for part in record.result["parts"]
                            for u in grounding.UNITS if part[f"{u}s"])
            if given != Counter((f.unit, f.value) for f in figures):
                add("delay_tool_input_mismatch",
                    f"sum_durations was called with {sorted(given.elements())}; the quoted "
                    f"text states {found}")
            _check_total(report, record, delay)
    elif basis == "date_shift":
        dates = grounding.dates_in(quote)
        for d in dates:
            if d.ambiguous:
                add("delay_figure_not_resolvable",
                    f"the date {quote[d.start:d.end]!r} in the quote can be read day-first "
                    f"or month-first ({d.day}/{d.month} or {d.month}/{d.day}); the order is "
                    f"not guessed. Escalate with code other and say which date is ambiguous")
        if len(dates) != 2:
            add("delay_quote_has_no_figure",
                f"a date shift needs exactly the old and the new date in the quote; "
                f"{delay.quote!r} contains {len(dates)} dates")
        record = _evidence(report, toolbox, delay.evidence_id, DAYS_BETWEEN, "delay")
        if record is not None:
            given = [date.fromisoformat(record.result[k]) for k in ("start_date", "end_date")]
            years = _event_years(toolbox)
            if len(dates) == 2 and not any(d.ambiguous for d in dates) and not all(
                    m.matches(d, years) for m, d in zip(dates, given)):
                add("delay_tool_input_mismatch",
                    f"days_between was called with {given[0]} and {given[1]}; those are not "
                    f"the two dates in the quoted text {delay.quote!r}")
            _check_total(report, record, delay)

    _check_other_durations(report, delay, notice, spans, figures)


def _check_total(report: _Report, record: EvidenceRecord, delay: Any) -> None:
    if record.result["total_days"] != delay.delay_days:
        report.add("delay_arithmetic_unverified",
                   f"{record.evidence_id} computed {record.result['total_days']} days, the "
                   f"message says {delay.delay_days}", "delay")


def _check_other_durations(report: _Report, delay: Any, notice: str,
                           quote_spans: list[tuple[int, int]],
                           quote_figures: list[grounding.Figure]) -> None:
    """Every duration figure in the notice is either inside the delay quote
    or listed in ``other_durations``; roles agree with the basis."""
    covered = list(quote_spans)
    for other in delay.other_durations:
        text = grounding.norm(other.quote)
        spans = grounding.spans_of(text, notice)
        if not spans or not grounding.figures_in(text):
            report.add("delay_other_duration_invalid",
                       f"other duration {other.quote!r} is not a span of the notice that "
                       f"contains a duration figure", "delay")
            continue
        if grounding.overlap(spans, quote_spans):
            report.add("delay_other_duration_invalid",
                       f"other duration {other.quote!r} overlaps the delay quote", "delay")
            continue
        covered += spans
        if other.role == "equivalent":
            stated = grounding.figures_in(text)
            days = _whole_days(stated[0]) if len(stated) == 1 and not stated[0].issue else None
            if days != delay.delay_days:
                report.add("delay_other_duration_invalid",
                           f"{other.quote!r} is listed as equivalent to the delay but states "
                           f"{', '.join(map(str, stated))}, which is not {delay.delay_days} "
                           f"days; a different figure is a conflict or unrelated, not an "
                           f"equivalent", "delay")
    # Only core-form figures are demanded (see grounding.py): an extended
    # form ("a day", "2 wks") is checked when quoted, not when left out.
    missing = [f for f in grounding.required_figures(notice)
               if not grounding.inside(f, covered)]
    if missing and quote_spans:
        report.add("delay_unaccounted_duration",
                   f"the notice also states {', '.join(sorted({str(f) for f in missing}))}; "
                   f"each must be in the delay quote or listed in other_durations with its "
                   f"role", "delay")
    superseded = [o for o in delay.other_durations if o.role == "superseded"]
    in_quote = {f.value for f in quote_figures if f.unit == "day"} - {delay.delay_days}
    if delay.basis == "corrected_figure" and not (superseded or in_quote):
        report.add("delay_other_duration_invalid",
                   "basis corrected_figure needs the withdrawn figure: inside the quote or "
                   "listed in other_durations as superseded", "delay")
    if delay.basis != "corrected_figure" and superseded:
        report.add("delay_other_duration_invalid",
                   f"a superseded figure is listed but the basis is {delay.basis}; a withdrawn "
                   f"figure next to a confirmed one is basis corrected_figure", "delay")


def _whole_days(figure: grounding.Figure) -> int | None:
    """A figure in whole days by the fixed conversions the arithmetic tool
    uses (7 days a week, 24 hours a day); ``None`` for a part-day."""
    if figure.unit == "week":
        return figure.value * scm_tools.DAYS_PER_WEEK
    if figure.unit == "hour":
        return (figure.value // scm_tools.HOURS_PER_DAY
                if figure.value % scm_tools.HOURS_PER_DAY == 0 else None)
    return figure.value


# ------------------------------------------------------------------ risk


def _scope_of(signal: SignalPayload) -> tuple[str, str, int]:
    return signal.entity.entity_type, signal.entity.entity_id, signal.delay.delay_days


def validate_risk(signal: SignalPayload, risk: RiskPayload, toolbox: Toolbox) -> ValidationReport:
    report = _Report("risk")
    scope = _scope_of(signal)
    if (risk.scope.entity_type, risk.scope.entity_id, risk.scope.delay_days) != scope:
        report.add("scope_altered",
                   f"assessor reports scope {risk.scope.model_dump()}, it was handed {scope}")
    if risk.status == "escalate":
        return report.done()
    if risk.status == "challenge":
        quote = grounding.norm(risk.challenge.notice_quote)
        if not grounding.spans_of(quote, grounding.norm(toolbox.notice_text())):
            report.add("challenge_quote_not_in_notice",
                       f"the challenge quotes {risk.challenge.notice_quote!r}, which is not a "
                       f"span of the notice", "challenge")
        return report.done()

    affected = {o.po_id for o in signal.affected_orders}
    seen: set[str] = set()
    for a in risk.assessments:
        if a.po_id in seen:
            report.add("assessment_duplicate", f"{a.po_id} is assessed more than once", a.po_id)
            continue
        seen.add(a.po_id)
        if a.po_id not in affected:
            report.add("assessment_unknown_po",
                       f"{a.po_id} is not one of the affected orders handed over", a.po_id)
            continue
        if a.at_risk != (a.severity != "none"):
            report.add("severity_contradiction",
                       f"{a.po_id}: at_risk={a.at_risk} contradicts severity {a.severity!r}",
                       a.po_id)
        record = _evidence(report, toolbox, a.evidence_id, ASSESS_ORDER_RISK, a.po_id)
        if record is None:
            continue
        r = record.result
        if r["po_id"] != a.po_id or (r["entity_type"], r["entity_id"], r["delay_days"]) != scope:
            report.add("assessment_scope_mismatch",
                       f"{a.po_id}: {record.evidence_id} was computed for order {r['po_id']}, "
                       f"{r['entity_type']} {r['entity_id']}, delay {r['delay_days']}; expected "
                       f"this order and scope {scope}", a.po_id)
            continue
        wrong = [f for f in _RISK_VALUE_FIELDS if getattr(a, f) != r[f]]
        if wrong:
            report.add("assessment_value_mismatch",
                       f"{a.po_id}: " + ", ".join(
                           f"{f} claimed {getattr(a, f)!r}, tool returned {r[f]!r}" for f in wrong),
                       a.po_id)
    for po_id in sorted(affected - seen):
        report.add("assessment_missing", f"affected order {po_id} was not assessed", po_id)
    return report.done()


# ------------------------------------------------------------------ plan


def best_offered(options: list[dict[str, Any]]) -> dict[str, Any]:
    """The option rule 8 of the data card selects: lowest total cost, then
    earliest arrival, then expedite < alternate supplier < wait, then lowest
    supplier id. Computed here, never handed to the model."""
    return scm_tools.selection_order(options)[0]


def validate_plan(signal: SignalPayload, risk: RiskPayload, plan: PlanPayload,
                  toolbox: Toolbox) -> ValidationReport:
    report = _Report("plan")
    if plan.status == "escalate":
        return report.done()
    scope = _scope_of(signal)
    affected = {o.po_id: o for o in signal.affected_orders}
    at_risk = {a.po_id for a in risk.assessments if a.at_risk}

    seen: set[str] = set()
    for rec in plan.recommendations:
        po = rec.po_id
        if po in seen:
            report.add("recommendation_duplicate", f"{po} has more than one recommendation", po)
            continue
        seen.add(po)
        if po not in affected:
            report.add("unknown_po", f"{po} is not an affected order of this event"
                       + ("" if toolbox.canonical_po(po) else " and does not exist"), po)
            continue
        if po not in at_risk:
            report.add("recommendation_not_at_risk",
                       f"{po} was assessed as not at risk but has a recommendation", po)
        if rec.sku_id != affected[po].sku_id:
            report.add("id_mismatch", f"{po}: sku {rec.sku_id} is not the order's SKU "
                       f"{affected[po].sku_id}", po)
        record = _evidence(report, toolbox, rec.evidence_id, GET_MITIGATION_OPTIONS, po)
        if record is None:
            continue
        r = record.result
        if r["po_id"] != po or (r["entity_type"], r["entity_id"], r["delay_days"]) != scope:
            report.add("options_scope_mismatch",
                       f"{po}: {record.evidence_id} was computed for order {r['po_id']}, "
                       f"{r['entity_type']} {r['entity_id']}, delay {r['delay_days']}; expected "
                       f"this order and scope {scope}", po)
            continue
        offered = next((o for o in r["options"]
                        if (o["option"], o["supplier_id"]) == (rec.option, rec.supplier_id)), None)
        if offered is None:
            report.add("option_not_offered",
                       f"{po}: {rec.option} with {rec.supplier_id} is not among the options the "
                       f"tool returned", po)
            continue
        for name in ("action_cost", "total_cost"):
            if not _same_money(getattr(rec, name), offered[name]):
                report.add("cost_mismatch",
                           f"{po}: {name} claimed {getattr(rec, name)}, tool returned "
                           f"{offered[name]}", po)
        if rec.arrival_date != offered["arrival_date"]:
            report.add("date_mismatch", f"{po}: arrival_date claimed {rec.arrival_date}, tool "
                       f"returned {offered['arrival_date']}", po)
        if rec.residual_shortage_days != offered["residual_shortage_days"]:
            report.add("date_mismatch",
                       f"{po}: residual_shortage_days claimed {rec.residual_shortage_days}, tool "
                       f"returned {offered['residual_shortage_days']}", po)
        best = best_offered(r["options"])
        if (best["option"], best["supplier_id"]) != (rec.option, rec.supplier_id):
            report.add("not_cheapest_option",
                       f"{po}: chose {rec.option} with {rec.supplier_id} (total "
                       f"{offered['total_cost']}, arrives {offered['arrival_date']}); under the "
                       f"selection rule (lowest total cost, then earliest arrival, then "
                       f"expedite before alternate supplier before wait, then lowest supplier "
                       f"id) the choice is {best['option']} with {best['supplier_id']} (total "
                       f"{best['total_cost']}, arrives {best['arrival_date']})", po)
        _check_alternatives(report, rec, r["options"])
        if not rec.approval_brief.strip() or not rec.rationale.strip():
            report.add("approval_brief_missing",
                       f"{po}: rationale and approval_brief must both be written; the human "
                       f"reviewer decides from them", po)
    for po in sorted(at_risk - seen):
        report.add("recommendation_missing",
                   f"at-risk order {po} has no recommendation", po)

    expected = logic.event_outcome(len(affected), len(at_risk))
    if plan.proposed_outcome != expected:
        report.add("outcome_mismatch",
                   f"proposed outcome {plan.proposed_outcome!r}; {len(affected)} affected and "
                   f"{len(at_risk)} at-risk orders give {expected!r}")
    return report.done()


def _check_alternatives(report: _Report, rec: Any, options: list[dict[str, Any]]) -> None:
    """The planner must account for every option it did not choose, with the
    total cost the tool returned for it."""
    others = {(o["option"], o["supplier_id"]): o for o in options
              if (o["option"], o["supplier_id"]) != (rec.option, rec.supplier_id)}
    listed = {(a.option, a.supplier_id): a for a in rec.alternatives_considered}
    if set(listed) != set(others) or len(listed) != len(rec.alternatives_considered):
        report.add("alternatives_incomplete",
                   f"{rec.po_id}: alternatives_considered lists {sorted(listed)}; the tool "
                   f"offered {sorted(others)} besides the chosen option", rec.po_id)
    for key in set(listed) & set(others):
        if not _same_money(listed[key].total_cost, others[key]["total_cost"]):
            report.add("cost_mismatch",
                       f"{rec.po_id}: alternative {key[0]} with {key[1]} total_cost claimed "
                       f"{listed[key].total_cost}, tool returned {others[key]['total_cost']}",
                       rec.po_id)


# ---------------------------------------------------------------- commit


def validate_commit(plan: PlanPayload, commit: CommitPayload | None,
                    toolbox: Toolbox) -> ValidationReport:
    """After the commit turn. The action ledger (written by ``submit_action``
    and the checkpoint, not by a model) is compared with the validated plan,
    and the planner's commit report with the ledger:

    * every planned action has a decision on record, and nothing else has;
    * a recorded action is the validated (option, supplier) unless a reviewer
      overrode it, and then it is exactly the reviewer's choice;
    * the commit report says, per order, what the ledger says.
    """
    report = _Report("commit")
    planned = {r.po_id: (r.option, r.supplier_id) for r in plan.recommendations}
    ledger = {a.po_id: a for a in toolbox.actions}
    for po in sorted(set(planned) - set(ledger)):
        report.add("action_missing", f"{po} is in the validated plan but no action or "
                   f"rejection was recorded", po)
    for po in sorted(set(ledger) - set(planned)):
        report.add("action_unplanned", f"an action was recorded for {po}, which is not in the "
                   f"validated plan", po)
    for po in sorted(set(ledger) & set(planned)):
        action = ledger[po]
        decision = action.approval.get("decision")
        final = action.approval.get("final") or {}
        expected = planned[po]
        if action.status == "recorded":
            if decision == "overridden" and action.approval.get("decided_by") in OVERRIDE_DECIDERS:
                expected = (final.get("option"), final.get("supplier_id"))
            if decision not in APPROVED_DECISIONS or (action.option, action.supplier_id) != expected:
                report.add("action_differs_from_plan",
                           f"{po}: recorded {action.option} with {action.supplier_id} under "
                           f"decision {decision!r}; the validated plan and the checkpoint "
                           f"allow only {expected[0]} with {expected[1]}", po)
    if commit is not None:
        reported = {s.po_id: s for s in commit.submitted}
        for po in sorted(set(planned) | set(reported)):
            said, action = reported.get(po), ledger.get(po)
            truth = action.status if action is not None else "failed"
            if said is None:
                report.add("commit_report_mismatch",
                           f"{po}: the commit report does not mention it; the ledger says "
                           f"{truth}", po)
            elif said.result != truth:
                report.add("commit_report_mismatch",
                           f"{po}: the commit report says {said.result}, the ledger says "
                           f"{truth}", po)
            elif truth == "recorded" and (said.option, said.supplier_id) != (
                    action.option, action.supplier_id):
                report.add("commit_report_mismatch",
                           f"{po}: the commit report says {said.option} with "
                           f"{said.supplier_id}; the ledger recorded {action.option} with "
                           f"{action.supplier_id}", po)
    return report.done()
