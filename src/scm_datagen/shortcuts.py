"""Cheap baselines that a lazy system could use instead of doing the task.

Each one is scored against the answer key next to the majority-class
baseline. They are printed with every generation and bounded in
``validate``; they are not part of the business rules.
"""

from __future__ import annotations

import itertools
import re
import statistics
from collections import Counter
from datetime import date
from typing import Any, Callable, Sequence

from scm import logic

Row = dict[str, Any]
DELAY_ERRORS = (1, 2, 3)


def sku_rows(key: Row) -> list[Row]:
    """One row per assessed SKU with the quantities the shortcuts look at."""
    rows = []
    sim = date.fromisoformat(key["meta"]["sim_date"])
    for sc in key["scenarios"]:
        for sku in sc["skus"]:
            stockout = date.fromisoformat(sku["stockout_date"])
            eta = date.fromisoformat(sku["current_eta"])
            rows.append({
                "scenario_id": sc["scenario_id"],
                "delay": sc["scope"]["delay_days"],
                "slack": (stockout - eta).days,       # spare days with zero delay
                "cover": (stockout - sim).days,
                "eta": (eta - sim).days,
                "at_risk": sku["at_risk"],
                "days_short": sku["days_short"],
                "spare_days": sku["spare_days"],
                "criticality": sku["criticality"],
                "best": sku["best_option"]["option"],
            })
    return rows


def share(hits: int, total: int) -> float:
    return round(hits / total, 4) if total else 0.0


def majority_share(labels: Sequence[Any]) -> float:
    return share(max(Counter(labels).values()), len(labels)) if labels else 0.0


def best_threshold(values: Sequence[float], labels: Sequence[bool]) -> Row:
    """Best in-sample rule ``label iff value <= t`` or ``value >= t``.

    Tuned on the answers themselves, so it is an optimistic upper bound on
    what a threshold rule could score.
    """
    best: Row = {"accuracy": 0.0, "rule": None}
    for t in sorted(set(values)):
        for name, test in (("<=", lambda v, t=t: v <= t), (">=", lambda v, t=t: v >= t)):
            hits = sum(test(v) == y for v, y in zip(values, labels))
            if share(hits, len(labels)) > best["accuracy"]:
                best = {"accuracy": share(hits, len(labels)), "rule": f"at risk iff x {name} {t}"}
    return best


def held_out_threshold(rows: list[Row], feature: str) -> float:
    """Accuracy of the threshold rule when it is tuned on all other scenarios
    and applied to the one left out: what the shortcut is worth to a system
    that cannot peek at the answers it is scored on."""
    hits = 0
    for scenario_id in sorted({r["scenario_id"] for r in rows}):
        train = [r for r in rows if r["scenario_id"] != scenario_id]
        rule = best_threshold([r[feature] for r in train], [r["at_risk"] for r in train])["rule"]
        sign, threshold = rule.split()[-2], float(rule.split()[-1])
        for r in (r for r in rows if r["scenario_id"] == scenario_id):
            predicted = r[feature] <= threshold if sign == "<=" else r[feature] >= threshold
            hits += predicted == r["at_risk"]
    return share(hits, len(rows))


def _accuracy(rows: list[Row], predict: Callable[[Row], bool]) -> float:
    return share(sum(predict(r) == r["at_risk"] for r in rows), len(rows))


def label_shortcuts(rows: list[Row]) -> Row:
    """Shortcuts for the per-SKU at-risk label."""
    labels = [r["at_risk"] for r in rows]
    delays = sorted({r["delay"] for r in rows})
    by_constant = {k: _accuracy(rows, lambda r, k=k: r["slack"] < k)
                   for k in range(0, max(delays) + 2)}
    best_k = max(by_constant, key=lambda k: (by_constant[k], -k))
    median = int(statistics.median(r["delay"] for r in rows))
    notice_free = {name: best_threshold([r[name] for r in rows], labels)
                   for name in ("slack", "cover", "eta")}
    flips = {}
    for k in DELAY_ERRORS:
        plus = sum((r["slack"] < r["delay"] + k) != r["at_risk"] for r in rows)
        minus = sum((r["slack"] < max(0, r["delay"] - k)) != r["at_risk"] for r in rows)
        flips[f"+{k}"], flips[f"-{k}"] = plus, minus
        flips[f"either_{k}"] = plus + minus    # disjoint: + flips safe, - flips at-risk
    return {
        "n_skus": len(rows),
        "majority_baseline": majority_share(labels),
        "zero_delay_rule": _accuracy(rows, lambda r: r["slack"] < 0),
        "notice_free_threshold": notice_free,
        "notice_free_best": max(v["accuracy"] for v in notice_free.values()),
        "notice_free_held_out": held_out_threshold(rows, "slack"),
        "constant_delay_best": {"delay": best_k, "accuracy": by_constant[best_k]},
        "constant_delay_median": {"delay": median, "accuracy": by_constant[median]},
        "delay_only_threshold": best_threshold([r["delay"] for r in rows], labels),
        "delay_error_label_flips": flips,
    }


def option_shortcuts(rows: list[Row]) -> Row:
    """Shortcuts for the best option of at-risk SKUs."""
    risky = [r for r in rows if r["at_risk"]]
    by_level: dict[str, Counter] = {}
    for r in risky:
        by_level.setdefault(r["criticality"], Counter())[r["best"]] += 1
    hits = sum(max(c.values()) for c in by_level.values())
    return {
        "n_at_risk": len(risky),
        "majority_baseline": majority_share([r["best"] for r in risky]),
        "criticality_only_rule": share(hits, len(risky)),
        "winners_by_criticality": {k: dict(sorted(v.items()))
                                   for k, v in sorted(by_level.items())},
    }


def outcome_shortcuts(scenarios: list[Row]) -> Row:
    """Shortcuts for the scenario-level outcome."""
    truth = [sc["expected_outcome"] for sc in scenarios]

    def no_arithmetic(sc: Row) -> str:
        if sc["category"] == "data_fault":
            return logic.ESCALATE
        return logic.MITIGATE if sc["affected_po_ids"] else logic.NO_EXPOSURE

    needs = [sc for sc in scenarios if sc["skus"]]
    needs_truth = [sc["expected_outcome"] for sc in needs]
    is_mitigate = [t == logic.MITIGATE for t in needs_truth]
    by_scope: dict[str, Counter] = {}
    for sc in needs:
        by_scope.setdefault(sc["scope"]["entity_type"], Counter())[sc["expected_outcome"]] += 1
    return {
        "n_scenarios": len(scenarios),
        "majority_baseline": majority_share(truth),
        "no_arithmetic_rule": share(
            sum(no_arithmetic(sc) == sc["expected_outcome"] for sc in scenarios),
            len(scenarios)),
        "needing_arithmetic": {
            "n_scenarios": len(needs),
            "majority_baseline": majority_share(needs_truth),
            "no_arithmetic_rule": share(sum(is_mitigate), len(needs)),
            "scope_type_rule": share(sum(max(c.values()) for c in by_scope.values()),
                                     len(needs)),
            "order_count_threshold": best_threshold(
                [len(sc["skus"]) for sc in needs], is_mitigate)["accuracy"],
            "delay_only_threshold": best_threshold(
                [sc["scope"]["delay_days"] for sc in needs], is_mitigate)["accuracy"],
            **twin_rules(needs),
        },
    }


def twin_rules(needs: list[Row]) -> Row:
    """Shortcuts that exploit matched mitigate / monitor scenarios.

    ``group_median_delay_rule``: inside each (scope type, event type) group,
    call a scenario ``mitigate`` iff its delay is above the group's median
    delay. ``longer_of_similar_pair_rule``: a scenario that has a partner of
    the same scope and event type with a delay 1-3 days away is called
    ``mitigate`` if it is the longer of the two and ``monitor`` if the
    shorter; scenarios without such a partner are scored as a coin flip.
    """
    groups: dict[tuple[str, str], list[Row]] = {}
    for sc in needs:
        groups.setdefault((sc["scope"]["entity_type"], sc["event_type"]), []).append(sc)
    median_hits, pair_hits, paired = 0, 0.0, 0
    for members in groups.values():
        delays = [sc["scope"]["delay_days"] for sc in members]
        median = statistics.median(delays)
        for sc in members:
            delay, harmful = sc["scope"]["delay_days"], sc["expected_outcome"] == logic.MITIGATE
            median_hits += (delay > median) == harmful
            longer = any(1 <= delay - d <= 3 for d in delays)
            shorter = any(1 <= d - delay <= 3 for d in delays)
            if longer != shorter:
                paired += 1
                pair_hits += longer == harmful
            else:
                pair_hits += 0.5
    return {
        "group_median_delay_rule": share(median_hits, len(needs)),
        "longer_of_similar_pair_rule": share(pair_hits, len(needs)),
        "scenarios_with_a_similar_pair": paired,
    }


def outcome_flips(key: Row, rows: list[Row]) -> Row:
    """Scenario outcomes that change when the delay is misread by k days."""
    flips = {}
    by_scenario: dict[str, list[Row]] = {}
    for r in rows:
        by_scenario.setdefault(r["scenario_id"], []).append(r)
    for k in DELAY_ERRORS:
        for sign in (1, -1):
            changed = 0
            for members in by_scenario.values():
                truth = any(r["at_risk"] for r in members)
                wrong = any(r["slack"] < max(0, r["delay"] + sign * k) for r in members)
                changed += truth != wrong
            flips[f"{'+' if sign > 0 else '-'}{k}"] = changed
    return flips


# --------------------------------------------------------------------------
# A template-aware notice parser fitted on one dataset's wording
# --------------------------------------------------------------------------

_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
          "fourteen fifteen sixteen seventeen eighteen nineteen twenty").split()
_MONTHS = ("January February March April May June July August September October November "
           "December").split()
_NUMBER = r"(?:\d+|[A-Za-z]+(?:-[a-z]+)?)"
_DURATION = rf"({_NUMBER} (?:week|day|hour)s?(?: and {_NUMBER} days?)?)"
_DATE = r"(\d{4}-\d{2}-\d{2}|\d{1,2} [A-Z][a-z]+(?: \d{4})?)"
_UNIT_DAYS = {"week": 7.0, "day": 1.0, "hour": 1 / 24}
_TOKEN = re.compile(r"\w+|[^\w\s]")
#: Tokens kept before an entity name (preferred size first; one token after)
#: and either side of a delay phrase.
ENTITY_LEFT_SIZES, DELAY_CONTEXT = (2, 1), (1, 1)
MAX_ENTITY_CHARS = 90
#: Captures tried per learned "before" match (a name may contain an "after" token).
MAX_ENTITY_CAPTURES = 6


def _number(token: str) -> int | None:
    token = token.lower()
    if token.isdigit():
        return int(token)
    if token in _WORDS:
        return _WORDS.index(token)
    match = re.fullmatch(r"(twenty|thirty)(?:-(\w+))?", token)
    if match and (match.group(2) is None or match.group(2) in _WORDS):
        tens = {"twenty": 20, "thirty": 30}[match.group(1)]
        return tens + (_WORDS.index(match.group(2)) if match.group(2) else 0)
    return None


def _duration_days(phrase: str) -> int | None:
    total = 0.0
    for number, unit in re.findall(rf"({_NUMBER}) (week|day|hour)", phrase):
        value = _number(number)
        if value is None:
            return None
        total += value * _UNIT_DAYS[unit]
    return int(total) if total == int(total) else None


def _date(text: str, year: int) -> date | None:
    if "-" in text:
        try:
            return date.fromisoformat(text)
        except ValueError:
            return None
    bits = text.split()
    if bits[1] not in _MONTHS:
        return None
    return date(int(bits[2]) if len(bits) == 3 else year, _MONTHS.index(bits[1]) + 1,
                int(bits[0]))


def _context(tokens: list[str]) -> str:
    return r"\s*".join(re.escape(t) for t in tokens)


def _around(text: str, start: int, end: int, size: tuple[int, int]) -> tuple[str, str] | None:
    """Regex for the ``size`` tokens before and after ``text[start:end]``."""
    left = _TOKEN.findall(text[:start])[-size[0]:]
    right = _TOKEN.findall(text[end:])[:size[1]]
    if len(left) < size[0] or len(right) < size[1]:
        return None
    return _context(left), _context(right)


class TemplateParser:
    """Entity and delay extraction learned from the wording of one dataset.

    ``fit`` sees notices with their answers (the entity as written, the kind
    of reference, the delay as written) and keeps the words around them as
    regular expressions: two tokens (and, as a fallback, one token) before
    and one token after every entity mention, one token either side of every
    delay phrase, and the text between the two dates of a date shift.
    ``read`` tries every learned "before" with every learned "after" (so
    sentence patterns recombine freely, case-insensitively for entities) and
    lets the matches vote; a captured name counts only if it resolves to an
    entity, and one-token contexts are used only when no two-token context
    found one. It knows the number words, the
    ``day`` / ``week`` / ``hour`` units, the two date forms (``4 December``,
    ``2026-12-04``) and the two-durations-that-add-up pattern of the fitting
    data and nothing else: it is the parser a diligent engineer could write
    from the fitting split alone, not a strawman and not a language model.
    """

    def __init__(self) -> None:
        #: Per context size: Counter of (left context, reference kind).
        self.entity_left: dict[int, Counter] = {n: Counter() for n in ENTITY_LEFT_SIZES}
        self.entity_right: Counter = Counter()
        self.delay_left: Counter = Counter()
        self.delay_right: Counter = Counter()
        self.date_shift: Counter = Counter()   # (left, middle)
        self.sum_parts: Counter = Counter()    # (left, middle) around two durations

    def fit(self, corpus: list[Row]) -> "TemplateParser":
        for item in corpus:
            text, kind = item["notice_text"], (item["reference"] or {}).get("kind")
            for match in re.finditer(re.escape(item["name_as_written"]), text):
                for size in ENTITY_LEFT_SIZES:
                    context = _around(text, match.start(), match.end(), (size, 1))
                    if context:
                        self.entity_left[size][(context[0], kind)] += 1
                        self.entity_right[context[1]] += 1
            written = item["delay_as_written"]
            if item["delay_format"] == "date_shift":
                old, new = written.split(" -> ")
                start, end = text.find(old), text.find(new)
                if 0 <= start < end and re.fullmatch(_DATE, old):
                    left = _TOKEN.findall(text[:start])[-ENTITY_LEFT_SIZES[0]:]
                    middle = _TOKEN.findall(text[start + len(old):end])
                    self.date_shift[(_context(left), _context(middle))] += 1
            elif item["delay_format"] == "sum":
                first, second = written.split(" + ")
                start = text.find(first)
                end = text.find(second, start + len(first)) if start >= 0 else -1
                if 0 <= start < end:
                    left = _TOKEN.findall(text[:start])[-DELAY_CONTEXT[0]:]
                    middle = _TOKEN.findall(text[start + len(first):end])
                    self.sum_parts[(_context(left), _context(middle))] += 1
            elif written and re.fullmatch(_DURATION, written):
                for match in re.finditer(rf"\b{re.escape(written)}\b", text):
                    context = _around(text, match.start(), match.end(), DELAY_CONTEXT)
                    if context:
                        self.delay_left[context[0]] += 1
                        self.delay_right[context[1]] += 1
        return self

    def read(self, text: str, resolve: Callable[[str, str | None], tuple[str, str] | None],
             sim_date: date) -> tuple[tuple[str, str] | None, int | None]:
        """``((entity type, entity id) or None, delay in days or None)``.

        ``resolve(name, reference kind)`` maps a captured name to an entity
        (exact name resolution, or the table lookup for a reference kind).
        """
        entities: Counter = Counter()
        after = re.compile(r"\s*(?:" + "|".join(sorted(self.entity_right)) + ")", re.I)
        for size in ENTITY_LEFT_SIZES:
            for (left, kind), weight in self.entity_left[size].items():
                for match in re.finditer(left, text, re.I):
                    # Shortest capture that ends at a learned "after" and resolves.
                    ends = after.finditer(text, match.end(), match.end() + MAX_ENTITY_CHARS)
                    for end in itertools.islice(ends, MAX_ENTITY_CAPTURES):
                        found = resolve(text[match.end():end.start()].strip(), kind)
                        if found:
                            entities[found] += weight
                            break
            if entities:
                break
        delays: Counter = Counter()
        for left, weight in self.delay_left.items():
            for right, right_weight in self.delay_right.items():
                for match in re.finditer(rf"{left}\s*{_DURATION}\s*{right}", text):
                    value = _duration_days(match.group(1))
                    if value is not None:
                        delays[value] += weight * right_weight
        for (left, middle), weight in self.date_shift.items():
            for match in re.finditer(rf"{left}\s*{_DATE}\s*{middle}\s*{_DATE}", text):
                old, new = (_date(g, sim_date.year) for g in match.groups())
                if old and new:
                    delays[(new - old).days] += weight
        for (left, middle), weight in self.sum_parts.items():
            for match in re.finditer(rf"{left}\s*{_DURATION}\s*{middle}\s*{_DURATION}", text):
                parts = [_duration_days(g) for g in match.groups()]
                if None not in parts:
                    delays[sum(parts)] += weight
        entity = max(sorted(entities), key=lambda e: entities[e]) if entities else None
        delay = max(sorted(delays), key=lambda d: delays[d]) if delays else None
        return entity, delay
