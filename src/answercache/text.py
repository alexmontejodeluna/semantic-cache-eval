"""Small text helpers shared by the checks and the grader."""

from __future__ import annotations

import re
import unicodedata

STOP = set(
    "a al ante con de del desde donde el ella en entre era es esta este fue ha hasta la las le lo los mas no o para "
    "pero por que se ser si sin sobre son su sus un una uno y ya como cuando muy tambien fueron".split()
)


def plain(text: str) -> str:
    text = unicodedata.normalize("NFD", text.replace("\ufeff", ""))
    return "".join(c for c in text if unicodedata.category(c) != "Mn").lower()


def words(text: str) -> list[str]:
    """Lower-case words without accents. A number keeps its digits together: 1.234 and 1 234 give 1234."""
    text = re.sub(r"(?<=\d)[.\u00a0 ](?=\d{3}\b)", "", plain(text))
    return re.findall(r"\d+(?:,\d+)?|[^\W\d_]+", text)


def content(text: str) -> list[str]:
    return [w for w in words(text) if w not in STOP]


def correct(answer: str, gold: str) -> bool:
    """The answer says what the reference says: its words in a row, or 70% of them when it has three or more that matter."""
    a, g = words(answer), words(gold)
    if any(a[i : i + len(g)] == g for i in range(len(a) - len(g) + 1)):
        return True
    rest = content(gold)
    return len(rest) >= 3 and sum(w in a for w in rest) / len(rest) >= 0.7
