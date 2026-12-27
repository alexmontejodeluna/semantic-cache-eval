"""Who asks what.

Two sets. In the first one (XQuAD in Spanish) people ask about the content of a company's documents, and several questions are
about the same paragraph: they look alike and have different answers. In the second (Banking77) they are real messages from the
customers of a bank, in English, labelled with what each one wants.
"""

from __future__ import annotations

import hashlib
import random
import re
from dataclasses import dataclass
from functools import lru_cache

from . import assets
from .text import plain

SEED = 20261227
DEV_TOPICS, DEV_PARAGRAPHS, PER_PARAGRAPH = 16, 3, 4  # topics kept for design, how many of their five paragraphs are used, questions of each one
FORMS = ("translated", "reworded", "hurried")  # three ways in which somebody else asks the same


@dataclass(frozen=True)
class Question:
    id: str
    text: str
    english: str
    gold: str
    topic: int
    paragraph: int
    part: str  # design or test
    half: int  # the cache holds one half of the questions of each paragraph; the other half is new to it


def clean(text: str) -> str:
    return text.replace("\ufeff", "").strip()


def seen_before() -> set[int]:
    """Paragraphs of the live traffic of ai-assistant-monitoring-eval. The reuse alarm and the question-type rule that are tested
    here were designed by looking at them, so they are not in the test set."""
    rng = random.Random(20261225)
    topics = list(range(48))
    rng.sample(topics, 8)
    return {t * 5 + i for t in topics for i in rng.sample(range(5), 2)}


@lru_cache
def documents() -> tuple[list[str], list[Question]]:
    """The paragraphs and the questions of the study: four per paragraph, two in each half."""
    import pyarrow.parquet as pq

    rows = pq.read_table(assets.get("xquad-es.parquet")).to_pylist()
    english = {r["id"]: clean(r["question"]) for r in pq.read_table(assets.get("xquad-en.parquet")).to_pylist()}
    paragraphs = list(dict.fromkeys(r["context"] for r in rows))
    number = {p: i for i, p in enumerate(paragraphs)}
    rng = random.Random(SEED)
    design = set(rng.sample(range(len(paragraphs) // 5), DEV_TOPICS))
    old = seen_before()
    by_paragraph: dict[int, list] = {}
    for r in rows:
        by_paragraph.setdefault(number[r["context"]], []).append(r)
    questions = []
    for p, some in sorted(by_paragraph.items()):
        part = "design" if p // 5 in design else "test"
        if part == "test" and p in old:
            continue
        for i, r in enumerate(rng.sample(some, min(PER_PARAGRAPH, len(some)))):
            questions.append(Question(r["id"], clean(r["question"]), english[r["id"]], clean(r["answers"]["text"][0]), p // 5, p, part, i % 2))
    return [clean(p) for p in paragraphs], [q for q in questions if q.part == "test" or q.paragraph % 5 < DEV_PARAGRAPHS]


def hurried(question: str) -> str:
    """The same question typed in a hurry on a phone: no accents, no capitals, no question marks and two slips."""
    text = re.sub(r"[¿?¡!.,;]", "", plain(question.replace("ñ", "\u0001").replace("Ñ", "\u0001"))).replace("\u0001", "ñ").split()
    rng = random.Random(hashlib.sha256(question.encode()).hexdigest())
    long = [i for i, w in enumerate(text) if len(w) >= 5 and w.isalpha()]
    for i in rng.sample(long, min(2, len(long))):
        at = rng.randrange(1, len(text[i]) - 2)
        w = text[i]
        text[i] = w[:at] + w[at + 1] + w[at] + w[at + 2 :]
    return " ".join(text)


# ---------------------------------------------------------------- bank

INTENTS = None


@dataclass(frozen=True)
class Message:
    text: str
    intent: int
    part: str
    half: int  # the cache holds messages about one half of the 77 intents; the other half is new to it


@lru_cache
def bank(stored: int = 8, incoming: int = 1500) -> tuple[list[Message], list[Message]]:
    """What is in the cache (messages of the training file) and what arrives (messages of the test file; the training file for design)."""
    import pyarrow.parquet as pq

    rng = random.Random(SEED + 1)
    train = pq.read_table(assets.get("banking77-train.parquet")).to_pylist()
    test = pq.read_table(assets.get("banking77-test.parquet")).to_pylist()
    intents = list(range(77))
    rng.shuffle(intents)
    half = {t: i % 2 for i, t in enumerate(intents)}
    by_intent: dict[int, list[str]] = {}
    for r in train:
        by_intent.setdefault(r["label"], []).append(" ".join(r["text"].split()))
    cache, design = [], []
    for t, texts in sorted(by_intent.items()):
        texts = rng.sample(sorted(set(texts)), len(set(texts)))
        cache += [Message(x, t, "cache", half[t]) for x in texts[:stored]]
        design += [Message(x, t, "design", half[t]) for x in texts[stored : stored + 8]]
    known = {m.text for m in cache}
    arrive = [Message(x, t, "test", half[t]) for x, t in sorted({(" ".join(r["text"].split()), r["label"]) for r in test}) if x not in known]
    return cache, design + rng.sample(arrive, incoming)
