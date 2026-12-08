"""Reading whole numbers out of English text ("10", "ten", "twenty-two").

Used by the validator to check that a quoted delay phrase really contains
the number the agent reports, and by the rule baseline to read durations.
Covers 0-99, which is the range a delay in days or weeks is written in.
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
