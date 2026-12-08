"""Plain-code reading aids for tying a claim to the notice text.

Nothing here understands language. It finds, by regular expression:

* **duration figures**: a whole number (digits or an English number word,
  0-99) directly followed by ``day(s)``, ``week(s)`` or ``hour(s)``
  ("10 days", "twenty-two days", "a 3-day hold", "72 hours");
* **dates**: ISO ``YYYY-MM-DD`` and ``D Month [YYYY]``;
* **spans**: where a quoted string occurs in the notice, on word boundaries
  (so the quote ``3`` does not "occur" inside ``13 days``).

The validator uses these to check that a quoted delay is a real span of the
notice, that it contains the figures the claim rests on, that the arguments
of the arithmetic tool are those figures with those units, and that every
other duration in the notice has been accounted for. What it cannot check is
stated in ``validator.py`` and in the README ("Silent failures").
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from scm_agents.textnum import word_to_int

UNITS: tuple[str, ...] = ("week", "day", "hour")
MONTHS = ("january february march april may june july august september october november "
          "december").split()

_FIGURE = re.compile(r"(?<![\w-])(\d+|[a-z]+(?:-[a-z]+)?)[ -](day|week|hour)s?\b", re.I)
_ISO_DATE = re.compile(r"(?<![\w-])(\d{4})-(\d{2})-(\d{2})(?![\w-])")
_WRITTEN_DATE = re.compile(r"(?<![\w-])(\d{1,2}) (" + "|".join(MONTHS) + r")(?: (\d{4}))?\b", re.I)


@dataclass(frozen=True)
class Figure:
    value: int
    unit: str
    start: int
    end: int

    def __str__(self) -> str:
        return f"{self.value} {self.unit}{'' if self.value == 1 else 's'}"


@dataclass(frozen=True)
class DateMention:
    day: int
    month: int
    year: int | None      # None when the notice does not write the year
    start: int
    end: int

    def matches(self, when: date, allowed_years: tuple[int, ...]) -> bool:
        """Is ``when`` this written date? A date written without a year may
        fall in any of ``allowed_years``."""
        if (when.day, when.month) != (self.day, self.month):
            return False
        return when.year == self.year if self.year is not None else when.year in allowed_years


def norm(text: str) -> str:
    """Whitespace collapsed, case folded: the form quotes are compared in."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def figures_in(text: str) -> list[Figure]:
    """Every duration figure in ``text`` (already normalised), in order."""
    found = []
    position = 0
    while True:
        match = _FIGURE.search(text, position)
        if match is None:
            return found
        value = word_to_int(match.group(1))
        if value is None and "-" in match.group(1):
            # "ten-day": the unit was swallowed by the number-word pattern
            head, _, tail = match.group(1).rpartition("-")
            value = word_to_int(head) if tail.rstrip("s") in UNITS else None
        if value is not None:
            found.append(Figure(value, match.group(2).lower(), match.start(), match.end()))
            position = match.end()
        else:
            position = match.start() + 1


def dates_in(text: str) -> list[DateMention]:
    """Every date written in ``text`` (already normalised), in order."""
    found = []
    for m in _ISO_DATE.finditer(text):
        found.append(DateMention(int(m.group(3)), int(m.group(2)), int(m.group(1)),
                                 m.start(), m.end()))
    for m in _WRITTEN_DATE.finditer(text):
        found.append(DateMention(int(m.group(1)), MONTHS.index(m.group(2).lower()) + 1,
                                 int(m.group(3)) if m.group(3) else None, m.start(), m.end()))
    return sorted(found, key=lambda d: d.start)


def spans_of(quote: str, notice: str) -> list[tuple[int, int]]:
    """Where ``quote`` occurs in ``notice`` (both normalised), on word
    boundaries. An empty quote occurs nowhere."""
    if not quote:
        return []
    pattern = r"(?<!\w)" + re.escape(quote) + r"(?!\w)"
    return [(m.start(), m.end()) for m in re.finditer(pattern, notice)]


def inside(figure: Figure, spans: list[tuple[int, int]]) -> bool:
    return any(start <= figure.start and figure.end <= end for start, end in spans)


def overlap(a: list[tuple[int, int]], b: list[tuple[int, int]]) -> bool:
    return any(s1 < e2 and s2 < e1 for s1, e1 in a for s2, e2 in b)


def word_run(needle: str, haystack: str) -> bool:
    """Do the word tokens of ``needle`` occur, contiguously and in order, in
    ``haystack``? Case, punctuation and ``&`` / ``and`` are ignored, as in
    ``resolve_entity``. An empty needle never occurs."""
    def tokens(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.casefold().replace("&", " and ").replace(".", ""))
    n, h = tokens(needle), tokens(haystack)
    return bool(n) and any(h[i:i + len(n)] == n for i in range(len(h) - len(n) + 1))
