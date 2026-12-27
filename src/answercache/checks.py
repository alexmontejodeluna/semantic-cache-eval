"""Is the stored answer an answer to THIS question? Everything that can stand between a look-alike and the customer.

`differences` is plain code: what one question has and the other one doesn't. `features` turns a pair into numbers and `Learned` is a
logistic regression over them. The judges (a local model that answers yes or no) are in `Judge`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .text import STOP, plain, words

# What a question asks for, by its interrogative. "What" and "which" can ask for anything and are left out.
KINDS = {
    "time": r"\bcuando\b|\ben que (?:mes|decada|momento|epoca)\b|\bque (?:ano|fecha|dia|siglo)\b|\bwhen\b|\bwhat (?:year|date|time|day)\b",
    "duration": r"\bcuanto tiempo\b|\bcuantos (?:anos|dias|meses|horas|minutos)\b|\bhow long\b|\bhow many (?:days|hours|weeks)\b",
    "place": r"\ba?donde\b|\ben que (?:pais|ciudad|lugar|sitio|estado|region)\b|\bque (?:pais|ciudad|lugar)\b|\bwhere\b|\bwhich (?:country|countries)\b",
    "person": r"\bquien(?:es)?\b|\bwho\b|\bwhom\b",
    "reason": r"\bpor que\b|\bwhy\b|\bcual (?:es|fue|era) (?:la razon|el motivo)\b",
    "amount": r"\bcuant[oa]s?\b|\bque (?:porcentaje|numero|cantidad)\b|\bhow (?:much|many)\b",
    "manner": r"\bcomo\b|\bhow (?:do|can|to|does|did|is)\b",
}
NEGATION = re.compile(r"\b(no|nunca|ningun[oa]?|sin|jamas|not|never|without|cannot|can't|won't|don't|didn't|isn't|doesn't|wasn't|haven't|hasn't)\b")
SMALL = {
    "uno": "1",
    "dos": "2",
    "tres": "3",
    "cuatro": "4",
    "cinco": "5",
    "seis": "6",
    "siete": "7",
    "ocho": "8",
    "nueve": "9",
    "diez": "10",
    "one": "1",
    "two": "2",
    "three": "3",
    "four": "4",
    "five": "5",
    "six": "6",
    "seven": "7",
    "eight": "8",
    "nine": "9",
    "ten": "10",
}
STOP_EN = set(
    "a an the of to in on at for from by with and or is are was were be been do does did can could i my me you your it its this that "
    "have has had will would there what which how when where why who if so as not no am im i'm".split()
)


@lru_cache(maxsize=100_000)
def kind(question: str) -> str:
    text = plain(question)
    for name, pattern in KINDS.items():
        if re.search(pattern, text):
            return name
    return "other"


@lru_cache(maxsize=100_000)
def numbers(question: str) -> frozenset[str]:
    return frozenset(SMALL.get(w, w) for w in words(question) if w[0].isdigit() or w in SMALL and w not in ("uno", "one"))


@lru_cache(maxsize=100_000)
def names(question: str) -> frozenset[str]:
    """Words with a capital letter that don't start a sentence, and codes such as AFC or H2O."""
    found = set()
    for m in re.finditer(r"[^\W_]+", question):
        w, before = m.group(0), question[: m.start()].rstrip(" \"'«“(¿¡")
        if w[0].isdigit() or len(w) < 2:
            continue
        starts = not before or before[-1] in ".?!:\n"
        if (w[0].isupper() and not starts) or (len(w) > 1 and w.isupper()):
            found.add(plain(w))
    return frozenset(w for w in found if w not in STOP and w not in STOP_EN)


def near(a: str, b: str) -> bool:
    """Same word but for a slip: two letters swapped, one more, one less or one changed."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1 or min(len(a), len(b)) < 4:
        return False
    if len(a) == len(b):
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        return len(diff) == 1 or len(diff) == 2 and a[diff[0]] == b[diff[1]] and a[diff[1]] == b[diff[0]]
    short, long = sorted((a, b), key=len)
    return any(long[:i] + long[i + 1 :] == short for i in range(len(long)))


def in_words(name: str, question: str) -> bool:
    return any(near(name, w) for w in _words(question))


@lru_cache(maxsize=100_000)
def _words(question: str) -> tuple[str, ...]:
    return tuple(words(question))


def differences(asked: str, stored: str) -> list[str]:
    """What one question has and the other one doesn't. An empty list is not a proof that they are the same."""
    out = []
    if numbers(asked) != numbers(stored):
        out.append("numbers")
    if any(not in_words(n, stored) for n in names(asked)) or any(not in_words(n, asked) for n in names(stored)):
        out.append("names")
    a, b = kind(asked), kind(stored)
    if a != b and "other" not in (a, b):
        out.append("question")
    if bool(NEGATION.search(plain(asked).replace("’", "'"))) != bool(NEGATION.search(plain(stored).replace("’", "'"))):
        out.append("negation")
    return out


# ---------------------------------------------------------------- numbers for a learned check

FEATURES = [
    "e5",
    "minilm",
    "shared",
    "missing",
    "added",
    "numbers",
    "names",
    "question",
    "question unknown",
    "negation",
    "length",
    "entails",
    "entailed",
    "contradicts",
]


def overlap(asked: str, stored: str) -> tuple[float, float, float]:
    """Share of the words that matter that both have, and how much of each one is not in the other. A slip doesn't make a word new."""
    a = {w for w in words(asked) if w not in STOP and w not in STOP_EN}
    b = {w for w in words(stored) if w not in STOP and w not in STOP_EN}
    if not a or not b:
        return 0.0, 1.0, 1.0
    a_in = sum(any(near(w, v) for v in b) for w in a)
    b_in = sum(any(near(w, v) for v in a) for w in b)
    return (a_in + b_in) / (len(a) + len(b)), 1 - b_in / len(b), 1 - a_in / len(a)


def features(asked: str, stored: str, e5: float, minilm: float, forward=(0.0, 1.0, 0.0), backward=(0.0, 1.0, 0.0)) -> list[float]:
    found = differences(asked, stored)
    return [
        e5,
        minilm,
        *overlap(asked, stored),
        *(float(k in found) for k in ("numbers", "names", "question")),
        float("other" in (kind(asked), kind(stored))),
        float("negation" in found),
        abs(math.log((1 + len(_words(asked))) / (1 + len(_words(stored))))),
        forward[0],
        backward[0],
        max(forward[2], backward[2]),
    ]


@dataclass
class Learned:
    """Logistic regression with its weights in a JSON file: a check that costs microseconds and can be read."""

    names: list[str]
    mean: list[float]
    sd: list[float]
    weights: list[float]
    bias: float

    def __call__(self, x) -> np.ndarray:
        x = np.atleast_2d(np.asarray(x, dtype=float))
        z = (x - np.asarray(self.mean)) / np.asarray(self.sd)
        return 1 / (1 + np.exp(-(z @ np.asarray(self.weights) + self.bias)))

    @classmethod
    def fit(cls, names, x, y, weight=None, penalty: float = 1.0) -> Learned:
        from scipy.optimize import minimize

        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        w = np.ones(len(y)) if weight is None else np.asarray(weight, dtype=float)
        mean, sd = x.mean(0), np.where(x.std(0) > 1e-9, x.std(0), 1.0)
        z = (x - mean) / sd

        def loss(p):
            s = z @ p[:-1] + p[-1]
            error = 1 / (1 + np.exp(-s)) - y
            return (w * (np.logaddexp(0, s) - y * s)).sum() + penalty * (p[:-1] ** 2).sum() / 2, np.append(
                z.T @ (w * error) + penalty * p[:-1], (w * error).sum()
            )

        p = minimize(loss, np.zeros(x.shape[1] + 1), jac=True, method="L-BFGS-B").x
        return cls(list(names), *(np.round(v, 6).tolist() for v in (mean, sd, p[:-1])), round(float(p[-1]), 6))


# ---------------------------------------------------------------- a model that says yes or no

ASK = {
    "es": (
        "Vas a leer dos preguntas de dos personas. Decide si piden exactamente el mismo dato, de modo que la misma respuesta sirva para "
        "las dos. Si preguntan por cosas distintas, aunque hablen del mismo tema, la respuesta es no. Contesta solo sí o no.",
        "Pregunta 1: {stored}\nPregunta 2: {asked}",
        ("sí", "no"),
    ),
    "en": (
        "You will read two messages from two customers of a bank. Decide if both have exactly the same problem or question, so that the "
        "same help article answers both. If they need different help, even on the same topic, the answer is no. Reply only yes or no.",
        "Message 1: {stored}\nMessage 2: {asked}",
        ("yes", "no"),
    ),
}


class Judge:
    def __init__(self, model, language: str = "es"):
        self.model, (self.system, self.user, self.choices) = model, ASK[language]

    def __call__(self, asked: str, stored: str) -> dict:
        out = self.model.ask(self.system, self.user.format(asked=asked, stored=stored), choices=self.choices)
        yes, no = (out["choices"][c] for c in self.choices)
        return {"score": round(yes / (yes + no), 6) if yes + no > 0 else 0.5, "said": out["answer"], "seconds": out["seconds"]}


# ---------------------------------------------------------------- ready to put in front of the customer


class FullCheck:
    """The learned check with everything it needs: a second encoder and an inference model. About a tenth of a second on two CPU cores."""

    name = "learned"

    def __init__(self, learned: Learned, threshold: float):
        from .embed import Encoder, Entailment

        self.learned, self.threshold, self.minilm, self.entails = learned, threshold, Encoder("minilm"), Entailment()

    def __call__(self, asked: str, stored: str, similarity: float) -> tuple[bool, float, list[str]]:
        a, b = self.minilm.questions([asked, stored])
        x = features(asked, stored, similarity, float(a @ b), self.entails(asked, stored), self.entails(stored, asked))
        score = float(self.learned(x)[0])
        return score >= self.threshold, score, differences(asked, stored) + (["score"] if score < self.threshold else [])
