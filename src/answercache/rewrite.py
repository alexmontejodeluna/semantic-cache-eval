"""The same question in somebody else's words, written by a local 4B model (Qwen3.5) and read afterwards one by one.

`translated`: XQuAD has each question in English and a person's translation into Spanish. The model translates it again, without
seeing the person's. `reworded`: the model writes how somebody else would ask the same in a chat.
"""

from __future__ import annotations

import json

from . import data
from .assets import ROOT
from .llm import Model

TRANSLATE = "Traduce al español de España la pregunta. Responde solo con la pregunta traducida."
REWORD = (
    "Otra persona quiere saber exactamente lo mismo que esta pregunta. Escribe su mensaje en un chat: con otras palabras y otro orden, "
    "corto y natural. Conserva nombres, cifras, fechas y lo que se pregunta (quién, cuándo, cuánto, dónde). No respondas a la pregunta. "
    "Escribe solo el mensaje."
)
OUT = ROOT / "data" / "rewordings.jsonl"


def main(argv=None) -> None:
    model = Model("http://127.0.0.1:8081", "qwen3.5-4b-q4", ROOT / "work" / "rewrite-4b.jsonl", slot=0)
    _, questions = data.documents()

    def one(q: data.Question) -> dict:
        texts = [model.ask(TRANSLATE, q.english, 80)["answer"], model.ask(REWORD, q.text, 80)["answer"]]
        return {
            "id": q.id,
            "part": q.part,
            "text": q.text,
            **{k: " ".join(t.split()).strip('"«»') for k, t in zip(("translated", "reworded"), texts, strict=True)},
        }

    rows = []
    for i, q in enumerate(sorted(questions, key=lambda q: q.part != "test"), 1):
        rows.append(one(q))
        if i % 20 == 0:
            print(i, "of", len(questions), flush=True)
    OUT.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
