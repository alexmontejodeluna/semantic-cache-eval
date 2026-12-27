"""Two ideas by Massimiliano Brighindi, proposed in ai-assistant-monitoring-eval (pull request 1), run on questions that he had not seen.

1. An alarm: keep the retrieval scores that came with each (length, confidence) of an answer and ring when the same answer comes back with
   other scores. `rings` follows his frozen rule: exact values, refusals skipped, the first 200 answers only fill the memory.
2. Which hits to review first: those in which the type of question (place, time or other) differs, and then the least similar ones.
"""

from __future__ import annotations

import json
import re

import numpy as np

from . import data, pairs
from .answers import OUT, forms
from .assets import ROOT
from .checks import Learned
from .study import SPEC, table
from .text import correct

WARMUP, HORIZON, STREAMS, LOOSE, BUDGET = 200, 1000, 1000, 0.90, 0.10
NEVER = HORIZON + 1


def rings(scores: np.ndarray, answers: np.ndarray, refused: np.ndarray) -> int:
    """First of the watched answers that rings, or NEVER. `scores`: best passage and margin; `answers`: length and confidence."""
    first: dict[tuple, tuple] = {}
    for i in range(len(scores)):
        if refused[i]:
            continue
        pair = tuple(scores[i])
        if first.setdefault(tuple(answers[i]), pair) != pair and i >= WARMUP:
            return i - WARMUP + 1
    return NEVER


def his_kind(question: str) -> str:
    if re.search(r"\bdónde\b", question.lower()):
        return "place"
    if re.search(r"\b(cuándo|en qué año)\b", question.lower()):
        return "time"
    return "other"


def streams(encoder) -> dict:
    questions = {q.id: q for q in data.documents()[1] if q.part == "test"}
    asked, rows = forms(), [json.loads(line) for line in OUT.read_text(encoding="utf-8").splitlines()]
    rows = [r for r in rows if r["form"] in asked[r["id"]]]
    n = len(rows)
    scores = np.array([[r["scores"][0], r["scores"][0] - r["scores"][2]] for r in rows], dtype=np.float32)
    signature = np.array([[np.log1p(r["words"]), r["confidence"]] for r in rows], dtype=np.float32)
    refused = np.array([r["refused"] for r in rows])
    ids = [r["id"] for r in rows]
    vectors = encoder.questions([asked[r["id"]][r["form"]] for r in rows])
    near = vectors @ vectors.T
    same = np.array([[a == b for b in ids] for a in ids])
    # Is the answer given to request j right for request i? By the reference answer, so an answer that was already wrong is not blamed on the cache.
    right = np.array([[correct(rows[j]["answer"], questions[i].gold) for j in range(n)] for i in ids])
    paragraph = np.array([questions[i].paragraph for i in ids])
    names = np.unique(paragraph)
    rng = np.random.default_rng(data.SEED)
    out = {k: [] for k in ("no cache", "right reuses only", "loose cache")}
    for _ in range(STREAMS):
        pool = np.concatenate([np.flatnonzero(paragraph == p) for p in rng.choice(names, len(names))])
        asks = pool[rng.integers(len(pool), size=WARMUP + HORIZON)]
        for name in out:
            stored = np.zeros(n, dtype=bool)
            served, harm, mended, hits = asks.copy(), np.zeros(len(asks), dtype=bool), 0, 0
            if name != "no cache":
                for t in range(WARMUP, len(asks)):  # the cache is switched on after the first 200 answers, and starts empty
                    i = asks[t]
                    ok = stored & (same[i] if name == "right reuses only" else near[i] >= LOOSE)
                    if ok.any():
                        j = int(np.where(ok, near[i], -2).argmax())
                        served[t], hits = j, hits + 1
                        harm[t] = right[i, i] and not right[i, j]
                        mended += right[i, j] and not right[i, i]
                    else:
                        stored[i] = True
            at = rings(scores[asks], signature[served], refused[served])
            out[name].append((at, hits, harm.sum(), mended, harm[WARMUP : WARMUP + min(at, HORIZON)].sum()))
    report = {}
    for name, values in out.items():
        v = np.array(values)
        report[name] = {
            "streams": STREAMS,
            "rang": int((v[:, 0] <= HORIZON).sum()),
            "median_answers_until_it_rings": float(np.median(v[:, 0])) if name != "no cache" else None,
            "hits": round(float(v[:, 1].mean()), 1),
            "spoiled": round(float(v[:, 2].mean()), 1),
            "mended": round(float(v[:, 3].mean()), 1),
            "spoiled_before_it_rings": float(np.median(v[:, 4])),
        }
    report["requests"] = {"distinct": n, "answered_right": round(float(np.mean([r["correct"] for r in rows])), 4)}
    return report


def review(hurried: bool = True) -> dict:
    """Wrong reuses found by reviewing 10% of the hits of the loose cache, with each way of choosing them. His patterns look for accents,
    which nobody types in a hurry, so it is also done without the requests typed that way."""
    rows = [r for r in pairs.read("documents", "test") if r["e5"] >= LOOSE and (hurried or r["form"] != "hurried")]
    wrong, similar = np.array([not r["right"] for r in rows]), np.array([r["e5"] for r in rows])
    differs = np.array([his_kind(r["asked"]) != his_kind(r["stored"]) for r in rows])
    spec = json.loads(SPEC.read_text(encoding="utf-8"))["documents"]
    learned = Learned(**spec["learned"])(table(rows))
    budget = round(BUDGET * len(rows))
    found = {"at random": budget * float(wrong.mean())}
    for name, key in (("least similar", (similar,)), ("type of question", (similar, ~differs)), ("learned check", (learned,))):
        found[name] = int(wrong[np.lexsort(key)[:budget]].sum())
    return {
        "hits": len(rows),
        "wrong": int(wrong.sum()),
        "reviewed": budget,
        "found": {k: round(v, 1) for k, v in found.items()},
        "type_differs": int(differs.sum()),
        "type_differs_and_wrong": int((differs & wrong).sum()),
    }


def main() -> None:
    from .embed import Encoder

    out = {"alarm": streams(Encoder("e5")), "review": review(), "review without hurried": review(hurried=False)}
    (ROOT / "results" / "alarm.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
