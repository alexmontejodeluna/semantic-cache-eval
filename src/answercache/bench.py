"""Ask every check about every request and keep what it says: python -m answercache.bench documents design

Slow (it asks two language models); what is already answered is not asked again.
"""

from __future__ import annotations

import json
import sys
import time

from . import pairs
from .assets import ROOT
from .checks import Judge, differences
from .llm import Model

FLOOR = {"documents": 0.0, "bank": 0.0}  # below this similarity the language models are not asked: they would never be asked in production either


def main(argv=None) -> None:
    from .embed import Encoder, Entailment

    name, part, *judges = argv or sys.argv[1:]
    encoders = {k: Encoder(k) for k in ("e5", "minilm")}
    rows = pairs.SETS[name](part, encoders)
    print(name, part, pairs.summary(rows), flush=True)
    entails, known = Entailment(), {}
    spent = []
    for r in rows:
        r["differences"] = differences(r["asked"], r["stored"])
        key = (r["asked"], r["stored"])
        if key not in known:
            start = time.perf_counter()
            known[key] = [[round(x, 6) for x in entails(*key)], [round(x, 6) for x in entails(*key[::-1])]]
            spent.append(time.perf_counter() - start)
        r["entails"], r["entailed"] = known[key]
    print("entailment", sum(spent) / len(spent), "s per pair", flush=True)
    pairs.path(name, part).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    ports = {"2B": (8080, "qwen3.5-2b-q4"), "4B": (8081, "qwen3.5-4b-q4")}
    for size in judges or ("2B", "4B"):
        port, model = ports[size]
        judge = Judge(Model(f"http://127.0.0.1:{port}", model, ROOT / "work" / f"judge-{size.lower()}.jsonl", slot=0), "es" if name == "documents" else "en")
        for i, r in enumerate(rows):
            if r["e5"] >= FLOOR[name]:
                r["judge " + size] = judge(r["asked"], r["stored"])
            if i % 200 == 0:
                print(name, part, size, i, "of", len(rows), r.get("judge " + size), flush=True)
        pairs.path(name, part).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    print("DONE", name, part, flush=True)


if __name__ == "__main__":
    main()
