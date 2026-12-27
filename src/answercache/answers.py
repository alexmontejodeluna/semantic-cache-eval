"""The assistant behind the cache: it looks for three passages and a local 2B model answers from them.

It is asked every question of the test set, and one of its rewordings (picked at random), so a wrong answer that comes from the cache can be told from
one that the assistant would have given anyway.
"""

from __future__ import annotations

import json
import random
import re

import numpy as np

from . import data
from .assets import ROOT
from .llm import Model
from .text import correct, plain

ABSTAIN = "No consta en los documentos."
SYSTEM = (
    "Eres el asistente interno de una empresa. Lee los documentos y responde a la pregunta en español, con una sola frase breve. "
    f"Usa solo los documentos. Si ninguno habla de lo que se pregunta, responde exactamente: {ABSTAIN}"
)
SENTENCE = re.compile(r"(?<=[.!?…»”\"])\s+(?=[A-ZÁÉÍÓÚÑ¿¡\"«“\d])")
OUT = ROOT / "results" / "answers.jsonl"


def split(text: str, limit: int = 60) -> list[str]:
    """Whole sentences up to a number of words."""
    pieces, now = [], []
    for part in (s.split() for s in SENTENCE.split(text)):
        if now and len(now) + len(part) > limit:
            pieces.append(" ".join(now))
            now = []
        now = now + part
    return pieces + ([" ".join(now)] if now else [])


def forms() -> dict[str, dict[str, str]]:
    """Every way of asking each question. The rewordings that changed the meaning are out (data/review.json)."""
    dropped = json.loads((ROOT / "data" / "review.json").read_text(encoding="utf-8"))["changed the meaning"]
    out = {}
    for line in (ROOT / "data" / "rewordings.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        kept = {k: r[k] for k in ("translated", "reworded") if k not in dropped.get(r["id"], [])}
        out[r["id"]] = {"original": r["text"], **kept, "hurried": data.hurried(r["text"])}
    return out


def main(argv=None) -> None:
    from .embed import Encoder

    encoder = Encoder("e5")
    paragraphs, questions = data.documents()
    pieces = [p for text in paragraphs for p in split(text)]
    index = encoder.passages(pieces)
    model = Model("http://127.0.0.1:8080", "qwen3.5-2b-q4", ROOT / "work" / "answers-2b.jsonl", slot=0)
    asked = forms()
    todo = []
    for q in (q for q in questions if q.part == "test"):
        other = random.Random(f"{data.SEED}-{q.id}").choice([k for k in asked[q.id] if k != "original"])
        todo += [(q, "original"), (q, other)]
    done = {(r["id"], r["form"]) for r in map(json.loads, OUT.read_text(encoding="utf-8").splitlines())} if OUT.exists() else set()
    for i, (q, form) in enumerate(todo):
        if (q.id, form) in done:
            continue
        text = asked[q.id][form]
        scores = index @ encoder.questions([text])[0]
        best = np.argsort(-scores, kind="stable")[:3]
        user = "Documentos:\n" + "\n".join(f"[{k}] {pieces[j]}" for k, j in enumerate(best, 1)) + f"\n\nPregunta: {text}"
        out = model.ask(SYSTEM, user)
        row = {
            "id": q.id,
            "form": form,
            "scores": [round(float(scores[j]), 6) for j in best],
            "answer": out["answer"],
            "words": len(out["answer"].split()),
            "confidence": float(np.mean(out["logprobs"])),
            "seconds": out["seconds"],
            "refused": "no consta" in plain(out["answer"]),
            "correct": correct(out["answer"], q.gold),
        }
        with open(OUT, "a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        if i % 40 == 0:
            print(i, "of", len(todo), out["seconds"], out["answer"][:80], flush=True)


if __name__ == "__main__":
    main()
