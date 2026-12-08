"""Reading whole numbers out of English text ("10", "ten", "twenty-two").

Used by the validator to check that a quoted delay phrase really contains
the number the agent reports, and by the rule baseline to read durations.
``word_to_int`` reads ONE token (0-99); ``phrase_to_int`` reads a number
phrase of several words up to 999 ("one hundred and twenty"). A phrase that
is not a well-formed number is ``None``: a refusal, never a partial reading
(reading "one hundred and twenty" as 20 would be worse than not reading it).
"""

from __future__ import annotations

import re

_UNITS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
          "fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70,
         "eighty": 80, "ninety": 90}
_TOKEN = re.compile(r"\d+|[a-z]+(?:-[a-z]+)?", re.I)


def word_to_int(token: str) -> int | None:
    """``"7"`` -> 7, ``"seven"`` -> 7, ``"twenty-two"`` -> 22, else ``None``."""
    token = token.lower()
    if token.isdigit():
        return int(token)
    if token in _UNITS:
        return _UNITS.index(token)
    head, _, tail = token.partition("-")
    if head in _TENS and (not tail or tail in _UNITS[1:10]):
        return _TENS[head] + (_UNITS.index(tail) if tail else 0)
    return None


def numbers_in(text: str) -> list[int]:
    """Every whole number written in ``text``, in order."""
    found = (word_to_int(t) for t in _TOKEN.findall(text))
    return [n for n in found if n is not None]


def is_number_word(token: str) -> bool:
    """A word that can be part of a spelled-out number (not ``and`` / ``a``)."""
    token = token.lower()
    return token in _UNITS or token in _TENS or token == "hundred"


def phrase_to_int(words: list[str]) -> int | None:
    """``["one", "hundred", "and", "twenty"]`` -> 120; ``["twenty", "two"]``
    -> 22; ``["14"]`` -> 14. 0-999. Anything that is not exactly one
    well-formed number is ``None``."""
    words = [w.lower() for w in words]
    if not words:
        return None
    if len(words) == 1 and words[0].isdigit():
        return int(words[0])
    if any(w.isdigit() for w in words):
        return None
    hundreds, rest = 0, words
    if "hundred" in rest:
        if rest.index("hundred") != 1 or not (rest[0] == "a" or rest[0] in _UNITS[1:10]):
            return None
        hundreds = 100 if rest[0] == "a" else _UNITS.index(rest[0]) * 100
        rest = rest[2:]
        if rest[:1] == ["and"]:
            rest = rest[1:]
            if not rest:
                return None
        if not rest:
            return hundreds
    if "and" in rest or "hundred" in rest or "a" in rest:
        return None
    if len(rest) == 1:
        value = word_to_int(rest[0])
    elif len(rest) == 2 and rest[0] in _TENS and rest[1] in _UNITS[1:10]:
        value = _TENS[rest[0]] + _UNITS.index(rest[1])
    else:
        value = None
    return None if value is None else hundreds + value
