"""Each request with the stored question that is closest to it: the moment in which a cache has to decide.

The cache holds the original questions of one half and then those of the other. A request is `known` when its question is stored (it arrives
in other words) and `new` when it isn't: then the only right thing to do is to ask the model. No request is word for word a stored question.
"""

from __future__ import annotations

import json

import numpy as np

from . import data
from .answers import forms
from .assets import ROOT
from .text import content, correct, words


def same_answer(a: data.Question, b: data.Question) -> bool:
    """Two questions of one paragraph with the same reference answer: reusing one for the other does no harm."""
    return a.paragraph == b.paragraph and (words(a.gold) == words(b.gold) or bool(content(a.gold)) and correct(a.gold, b.gold) and correct(b.gold, a.gold))


def documents(part: str, encoders: dict) -> list[dict]:
    questions = [q for q in data.documents()[1] if q.part == part]
    asked = forms()
    rows = []
    for half in (0, 1):
        stored = [q for q in questions if q.half == half]
        vectors = {k: e.questions([q.text for q in stored]) for k, e in encoders.items()}
        for q in questions:
            for form, text in asked[q.id].items():
                if q.half == half and form == "original":
                    continue
                mine = {k: e.questions([text])[0] for k, e in encoders.items()}
                near = vectors["e5"] @ mine["e5"]
                j = int(near.argmax())
                rows.append(
                    {
                        "id": q.id,
                        "form": form,
                        "cluster": q.paragraph,
                        "known": q.half == half,
                        "asked": text,
                        "stored": stored[j].text,
                        "stored_id": stored[j].id,
                        **{k: round(float(vectors[k][j] @ mine[k]), 6) for k in encoders},
                        "right": stored[j].id == q.id or same_answer(q, stored[j]),
                        "same_question": stored[j].id == q.id,
                    }
                )
    return rows


def bank(part: str, encoders: dict) -> list[dict]:
    cache, messages = data.bank()
    rows = []
    for half in (0, 1):
        stored = [m for m in cache if m.half == half]
        vectors = {k: e.questions([m.text for m in stored]) for k, e in encoders.items()}
        for i, m in enumerate(m for m in messages if m.part == part):
            mine = {k: e.questions([m.text])[0] for k, e in encoders.items()}
            j = int((vectors["e5"] @ mine["e5"]).argmax())
            rows.append(
                {
                    "id": f"{part}-{i}",
                    "form": "message",
                    "cluster": m.intent,
                    "known": m.half == half,
                    "asked": m.text,
                    "stored": stored[j].text,
                    "stored_id": stored[j].intent,
                    **{k: round(float(vectors[k][j] @ mine[k]), 6) for k in encoders},
                    "right": stored[j].intent == m.intent,
                    "same_question": stored[j].intent == m.intent,
                }
            )
    return rows


SETS = {"documents": documents, "bank": bank}


def path(name: str, part: str):
    return ROOT / "results" / f"pairs-{name}-{part}.jsonl"


def read(name: str, part: str) -> list[dict]:
    return [json.loads(line) for line in path(name, part).read_text(encoding="utf-8").splitlines()]


def summary(rows: list[dict]) -> str:
    known = [r for r in rows if r["known"]]
    return (
        f"{len(rows)} requests, {len(known)} known; the closest is the right one in {np.mean([r['right'] for r in known]):.1%} of the known "
        f"and in {np.mean([r['right'] for r in rows if not r['known']]):.1%} of the new"
    )
