"""Plain-code reading aids for tying a claim to the notice text.

Nothing here understands language. It finds, by rule:

* **duration figures**: a whole number followed by a unit of time.

  *Core forms* (a figure of this form anywhere in the notice must be
  accounted for by the hand-off): digits or an English number phrase, 0-999
  ("10", "twenty-two", "one hundred and twenty"), directly followed by
  ``day(s)``, ``week(s)`` or ``hour(s)`` ("10 days", "a 3-day hold",
  "72 hours").

  *Extended forms* (``Figure.soft``; accepted when a hand-off quotes them,
  but an unlisted one elsewhere in the notice is not demanded, so that
  wording such as "twice a day" does not have to be explained away): an
  adjective from a closed list between number and unit ("14 working
  days"), a restated number ("fourteen (14) days"), ``a`` / ``an`` for one
  ("a week"), ``fortnight`` (two weeks), and the abbreviations ``14d``,
  ``48h``, ``2 wk(s)``, ``3 hr(s)``.

  *Not resolved* (``Figure.issue``): a **range** ("10-14 days", "10 to 14
  days", "between 10 and 14 days") is reported as ONE figure with
  ``issue == "range"``; a restated number that disagrees with its words
  ("fourteen (15) days") has ``issue == "inconsistent"``; a figure with a
  half attached ("a day and a half", "half a day") has ``issue ==
  "fraction"``. The validator
  refuses a delay quote containing either: the case goes to a human.

  A number phrase that is not one well-formed number, and a decimal
  ("2.5 days"), yield NO figure: a refusal, never a partial reading.

* **dates**: ISO ``YYYY-MM-DD``; day-first and month-first textual dates
  with full or abbreviated month names and an optional ordinal / year
  ("8 December 2026", "8th Dec", "December 8, 2026"); and all-numeric
  ``D/M/YYYY`` (also ``.`` or ``-``). An all-numeric date whose two leading
  numbers are both 1-12 and differ can be read day-first or month-first:
  it is returned with ``ambiguous = True`` and the validator refuses it.
* **spans**: where a quoted string occurs in the notice, on word boundaries
  (so the quote ``3`` does not "occur" inside ``13 days``).

The validator uses these to check that a quoted delay is a real span of the
notice, that it contains the figures the claim rests on, that the arguments
of the arithmetic tool are those figures with those units, and that every
other (core-form) duration in the notice has been accounted for. What it
cannot check is stated in ``validator.py`` and in the README.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

from scm_agents.textnum import is_number_word, phrase_to_int, word_to_int

UNITS: tuple[str, ...] = ("week", "day", "hour")
MONTHS = ("january february march april may june july august september october november "
          "december").split()
_MONTH_ABBREVIATIONS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "jun": 6, "jul": 7, "aug": 8,
                        "sep": 9, "sept": 9, "oct": 10, "nov": 11, "dec": 12}
_MONTH_NUMBER = {**{m: i + 1 for i, m in enumerate(MONTHS)}, **_MONTH_ABBREVIATIONS}
_MONTH = "(" + "|".join(sorted(_MONTH_NUMBER, key=len, reverse=True)) + r")\.?"
_ORDINAL = r"(?:st|nd|rd|th)?"

_UNIT_WORDS = {"day": "day", "days": "day", "week": "week", "weeks": "week",
               "hour": "hour", "hours": "hour"}
#: Abbreviations: accepted after digits only.
_UNIT_ABBREVIATIONS = {"wk": "week", "wks": "week", "hr": "hour", "hrs": "hour"}
#: One-letter units: accepted only attached to digits ("14d", "48h").
_UNIT_ATTACHED = {"d": "day", "h": "hour"}
_FORTNIGHT = {"fortnight", "fortnights"}
#: Adjectives that may stand between the number and the unit without
#: changing the number. "working" / "business" days are counted as days: the
#: dataset has no working-day calendar (data card, section 6, assumption 7).
ADJECTIVES = frozenset("working calendar business full whole consecutive additional extra "
                       "more further straight".split())
_RANGE_SEPARATORS = {"-", "–", "—", "/"}

_TOKEN = re.compile(r"\d+|[a-z]+", re.I)
_ISO_DATE = re.compile(r"(?<![\w-])(\d{4})-(\d{2})-(\d{2})(?![\w-])")
_DAY_FIRST_DATE = re.compile(
    r"(?<![\w/.-])(\d{1,2})" + _ORDINAL + r" " + _MONTH + r"(?:,? (\d{4}))?(?!\w)", re.I)
_MONTH_FIRST_DATE = re.compile(
    r"(?<!\w)" + _MONTH + r" (\d{1,2})" + _ORDINAL + r"(?![\w/.-]*\d)(?:,? (\d{4}))?(?!\w)", re.I)
_NUMERIC_DATE = re.compile(r"(?<![\w/.-])(\d{1,2})([/.-])(\d{1,2})\2(\d{4})(?![\w/-])")


@dataclass(frozen=True)
class Figure:
    value: int
    unit: str
    start: int
    end: int
    #: An extended form: checked when quoted, not demanded when unlisted.
    soft: bool = False
    #: ``"range"`` | ``"inconsistent"``: the text does not state one number.
    issue: str | None = None
    #: Lower end of a range (``value`` is then the upper end).
    low: int | None = None

    def __str__(self) -> str:
        unit = f"{self.unit}{'' if self.value == 1 else 's'}"
        if self.issue == "range":
            return f"{self.low} to {self.value} {unit} (a range)"
        if self.issue:
            return f"{self.value} {unit} ({self.issue})"
        return f"{self.value} {unit}"


@dataclass(frozen=True)
class DateMention:
    day: int
    month: int
    year: int | None      # None when the notice does not write the year
    start: int
    end: int
    #: All-numeric, and day / month could be either way round.
    ambiguous: bool = False

    def matches(self, when: date, allowed_years: tuple[int, ...]) -> bool:
        """Is ``when`` this written date? A date written without a year may
        fall in any of ``allowed_years``. An ambiguous date matches nothing."""
        if self.ambiguous or (when.day, when.month) != (self.day, self.month):
            return False
        return when.year == self.year if self.year is not None else when.year in allowed_years


def norm(text: str) -> str:
    """Whitespace collapsed, case folded: the form quotes are compared in."""
    return re.sub(r"\s+", " ", text).strip().casefold()


def _is_number(token: str) -> bool:
    return token.isdigit() or is_number_word(token)


def _number_ending_at(text: str, toks: list[re.Match], j: int) -> tuple[int, int, bool] | None:
    """The whole number whose last token is ``toks[j]``: ``(value, index of
    its first token, soft)``; ``None`` when there is no well-formed number."""
    if j < 0:
        return None
    word = toks[j].group().lower()
    sep = lambda a, b: text[toks[a].end():toks[b].start()]            # noqa: E731
    if word.isdigit():
        before = text[max(0, toks[j].start() - 2):toks[j].start()]
        if re.search(r"\d[.,]$", before):           # "2.5 days", "1,200 days": not a whole number here
            return None
        return int(word), j, False
    if word in ("a", "an"):
        return 1, j, True
    if not is_number_word(word):
        return None
    k = j
    while k > 0:
        previous = toks[k - 1].group().lower()
        if is_number_word(previous) and sep(k - 1, k) in (" ", "-"):
            k -= 1
        elif (previous == "and" and sep(k - 1, k) == " " and k > 1
              and toks[k - 2].group().lower() == "hundred" and sep(k - 2, k - 1) == " "):
            k -= 2
        else:
            break
    if toks[k].group().lower() == "hundred" and k > 0 and toks[k - 1].group().lower() == "a" \
            and sep(k - 1, k) == " ":
        k -= 1
    value = phrase_to_int([t.group() for t in toks[k:j + 1]])
    return None if value is None else (value, k, False)


def figures_in(text: str) -> list[Figure]:
    """Every duration figure in ``text`` (already normalised), in order.
    See the module docstring for the forms and for ``soft`` / ``issue``."""
    toks = list(_TOKEN.finditer(text))
    sep = lambda a, b: text[toks[a].end():toks[b].start()]            # noqa: E731
    found: list[Figure] = []
    for i, tok in enumerate(toks):
        word = tok.group().lower()
        if tok.end() < len(text) and re.match(r"\w", text[tok.end()]):
            continue                                  # "14d2", "days_": not a unit word
        soft, multiplier = False, 1
        if word in _UNIT_WORDS:
            unit = _UNIT_WORDS[word]
        elif word in _FORTNIGHT:
            unit, multiplier, soft = "week", 2, True
        elif word in _UNIT_ABBREVIATIONS and i > 0 and toks[i - 1].group().isdigit() \
                and sep(i - 1, i) in ("", " "):
            unit, soft = _UNIT_ABBREVIATIONS[word], True
        elif word in _UNIT_ATTACHED and i > 0 and toks[i - 1].group().isdigit() \
                and sep(i - 1, i) == "":
            unit, soft = _UNIT_ATTACHED[word], True
        else:
            continue
        if i == 0:
            continue
        j, issue = i - 1, None
        gap = sep(j, i)
        restated: int | None = None
        if gap == ") " and j > 0 and sep(j - 1, j) == " (" and (
                word_to_int(toks[j].group()) is not None):
            restated, j, soft = word_to_int(toks[j].group()), j - 1, True     # "fourteen (14) days"
        elif gap in (" ", "-") and toks[j].group().lower() in ADJECTIVES and j > 0 \
                and sep(j - 1, j) in (" ", "-"):
            j, soft = j - 1, True                                              # "14 working days"
        elif gap == "" and toks[j].group().isdigit():
            soft = True                                                        # "14d", "14days"
        elif gap not in (" ", "-"):
            continue
        number = _number_ending_at(text, toks, j)
        if number is None:
            continue
        value, k, article = number
        soft = soft or article
        if restated is not None and restated != value:
            issue = "inconsistent"
        start, low = toks[k].start(), None
        # a range: "10-14 days", "10 to 14 days", "10 or 14 days", "between 10 and 14 days"
        if k > 0 and _is_number(toks[k - 1].group()) and sep(k - 1, k).strip() in _RANGE_SEPARATORS:
            low_at = k - 1
        elif (k > 1 and sep(k - 1, k) == " " and sep(k - 2, k - 1) == " "
              and _is_number(toks[k - 2].group())
              and (toks[k - 1].group().lower() in ("to", "or")
                   or (toks[k - 1].group().lower() == "and" and k > 2
                       and toks[k - 3].group().lower() == "between"))):
            low_at = k - 2
        else:
            low_at = None
        if low_at is not None:
            lower = _number_ending_at(text, toks, low_at)
            if lower is None or lower[2]:
                continue
            soft = soft or text[toks[k].start() - 1] == "-"
            low, start, issue = lower[0], toks[lower[1]].start(), "range"
        if start > 0 and (text[start - 1] == "-" or re.match(r"\w", text[start - 1])):
            continue                                  # "PO-14 days", "x14 days"
        if issue is None and (re.match(r"\s+and\s+(?:a|one)\s+half\b", text[tok.end():], re.I)
                              or re.search(r"\bhalf\s+(?:of\s+)?$", text[:start], re.I)):
            issue = "fraction"                        # "a day and a half", "half a day"
        found.append(Figure(value * multiplier, unit, start, tok.end(), soft, issue, low))
    return found


def required_figures(text: str) -> list[Figure]:
    """The core-form figures of ``text``: those a hand-off must account for."""
    return [f for f in figures_in(text) if not f.soft]


def dates_in(text: str) -> list[DateMention]:
    """Every date written in ``text`` (already normalised), in order."""
    found: list[DateMention] = []

    def add(mention: DateMention) -> None:
        if not any(m.start < mention.end and mention.start < m.end for m in found):
            found.append(mention)

    for m in _ISO_DATE.finditer(text):
        add(DateMention(int(m.group(3)), int(m.group(2)), int(m.group(1)), m.start(), m.end()))
    for m in _DAY_FIRST_DATE.finditer(text):
        add(DateMention(int(m.group(1)), _MONTH_NUMBER[m.group(2).lower()],
                        int(m.group(3)) if m.group(3) else None, m.start(), m.end()))
    for m in _MONTH_FIRST_DATE.finditer(text):
        if m.group(1).lower() == "may" and not m.group(3) and not re.match(
                r"\d{1,2}(?:st|nd|rd|th)", text[m.start(2):]):
            continue                    # "may 3 days": the verb, not the month
        add(DateMention(int(m.group(2)), _MONTH_NUMBER[m.group(1).lower()],
                        int(m.group(3)) if m.group(3) else None, m.start(), m.end()))
    for m in _NUMERIC_DATE.finditer(text):
        a, b, year = int(m.group(1)), int(m.group(3)), int(m.group(4))
        if 1 <= a <= 12 and 1 <= b <= 12:
            add(DateMention(a, b, year, m.start(), m.end(), ambiguous=a != b))
        elif 1 <= b <= 12 and 12 < a <= 31:
            add(DateMention(a, b, year, m.start(), m.end()))            # day-first
        elif 1 <= a <= 12 and 12 < b <= 31:
            add(DateMention(b, a, year, m.start(), m.end()))            # month-first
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


_NAME_TOKEN = re.compile(r"&|[A-Za-z0-9]+(?:\.[A-Za-z0-9]+)*")


def name_tokens(text: str) -> list[tuple[str, int, int, str]]:
    """``(token, start, end, raw)`` for every word of ``text``, tokenised as
    ``resolve_entity`` does (case folded, dots inside abbreviations dropped,
    ``&`` read as ``and``), with positions in the ORIGINAL text."""
    return [("and" if m.group() == "&" else m.group().replace(".", "").casefold(),
             m.start(), m.end(), m.group()) for m in _NAME_TOKEN.finditer(text)]


def name_continuation(query_core: list[str], matched_core: list[str], notice: str, *,
                      skip: frozenset[str], vocabulary: frozenset[str]) -> str | None:
    """Does the notice write a LONGER name than the one that was matched?

    ``query_core`` are the words that were resolved, ``matched_core`` the
    words of the entity they matched (both without legal form). At every
    place the notice writes the queried words, the words that follow must be
    the rest of the matched entity's name (any part of it, in order), then
    optionally tokens from ``skip`` (legal forms, ``port`` / ``region``),
    and then something that is not part of a name. A following word counts
    as part of a name when it is separated by blanks only and starts with a
    capital letter, or, where the notice writes the queried name itself
    without a capital, when it is a word of some company name in the master
    data (``vocabulary``).

    Returns the offending words of the notice ("Osgood Castings"), or
    ``None`` when every occurrence is consistent. Plain code: it cannot see
    a different company in a notice written entirely in lower case with
    words unknown to the master data (stated limit, README).
    """
    toks = name_tokens(notice)
    words = [t[0] for t in toks]
    n = len(query_core)
    rest = matched_core[n:] if matched_core[:n] == query_core else []
    for i in range(len(words) - n + 1):
        if not n or words[i:i + n] != query_core:
            continue
        j, r = i + n, 0
        gap = lambda a: notice[toks[a - 1][2]:toks[a][1]]              # noqa: E731
        while j < len(toks) and r < len(rest) and words[j] == rest[r] and not gap(j).strip():
            j, r = j + 1, r + 1
        while j < len(toks) and words[j] in skip and not gap(j).strip(" .,"):
            j += 1
        if j >= len(toks) or gap(j).strip():
            continue                      # end of text, or punctuation ends the name
        raw = toks[j][3]
        written_with_capital = toks[i][3][:1].isupper()
        if raw[:1].isupper() or (not written_with_capital and words[j] in vocabulary):
            return notice[toks[i][1]:toks[j][2]]
    return None
