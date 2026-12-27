"""The README says what the results say.

python -m answercache.report --write   fills the tables of the README from results/
python -m answercache.report           fails if a table or one of the sentences with figures doesn't match (it runs in CI)
"""

from __future__ import annotations

import json
import re
import sys

from .assets import ROOT
from .study import ORDER

README = ROOT / "README.md"
LABEL = {
    "same words": "Same words",
    "similarity": "Similarity",
    "similarity + code": "Similarity + differences found by code",
    "learned": "Learned check",
    "judge 2B": "2B model as judge",
    "judge 4B": "4B model as judge",
    "learned + 4B": "Learned check + 4B judge",
}


def load(name: str) -> dict:
    return json.loads((ROOT / "results" / f"{name}.json").read_text(encoding="utf-8"))


def seconds(ms: float) -> str:
    return f"{ms / 1000:.1f} s" if ms >= 1000 else f"{ms:.0f} ms"


def cost(check: str, timing: dict) -> str:
    """What the check adds to a request, besides the vector of the question that every cache needs."""
    own = {
        "same words": 0.0,
        "similarity": timing["encode"],
        "similarity + code": timing["encode"] + timing["code"],
        "learned": timing["learned"],
        "judge 2B": timing["judge 2B"],
        "judge 4B": timing["judge 4B"],
        "learned + 4B": timing["learned"] + timing["judge 4B"],
    }
    return seconds(own[check]) if own[check] >= 1 else "–"


def table(metrics: dict, timing: dict) -> str:
    rows = ["| What says yes | Calls saved per 100 | Wrong answers per 100 | Added time |", "|---|---:|---:|---:|"]
    for k in ORDER:
        d = metrics["checks"][k]
        saved, wrong = (f"{d[f]:.1f} ({d[f + '_ci'][0]:.1f}–{d[f + '_ci'][1]:.1f})" for f in ("saved", "wrong"))
        label = f"**{LABEL[k]}** (chosen)" if k == metrics["decision"] else LABEL[k]
        rows.append(f"| {label} | {saved} | {wrong} | {cost(k, timing)} |")
    return "\n".join(rows)


def margin(metrics: dict) -> str:
    rows = ["| With the stricter threshold | Documents: saved | wrong | Bank: saved | wrong |", "|---|---:|---:|---:|---:|"]
    for k in ORDER[1:]:
        a, b = (metrics[s]["checks"][k]["with_margin"] for s in ("documents", "bank"))
        rows.append(
            f"| {LABEL[k]} | " + " | ".join(f"{d['saved']:.1f} | {d['wrong']:.1f} ({d['wrong_ci'][0]:.1f}–{d['wrong_ci'][1]:.1f})" for d in (a, b)) + " |"
        )
    return "\n".join(rows)


def alarm(result: dict) -> str:
    rows = [
        "| 1,000 streams of 1,000 requests | Streams in which it rang | Answers reused | Right without the cache, wrong with it | The other way round |",
        "|---|---:|---:|---:|---:|",
    ]
    names = {"no cache": "No cache", "right reuses only": "A cache that is always right", "loose cache": "A loose cache (similarity 0.90)"}
    for k, label in names.items():
        d = result["alarm"][k]
        rows.append(f"| {label} | {d['rang']:,} | {d['hits']:.0f} | {d['spoiled']:.0f} | {d['mended']:.0f} |")
    return "\n".join(rows)


def blocks() -> dict[str, str]:
    metrics, timing, result = load("metrics"), load("timing"), load("alarm")
    return {"documents": table(metrics["documents"], timing), "bank": table(metrics["bank"], timing), "margin": margin(metrics), "alarm": alarm(result)}


def fill(text: str) -> str:
    for name, body in blocks().items():
        text, n = re.subn(rf"(<!-- {name} -->\n).*?(<!-- /{name} -->)", lambda m, body=body: m[1] + body + "\n" + m[2], text, flags=re.S)
        if n != 1:
            raise SystemExit(f"README.md needs one block called {name}")
    return text


def sentences() -> list[str]:
    from .sentences import figures

    review, bank = (json.loads((ROOT / "data" / f"{name}.json").read_text(encoding="utf-8")) for name in ("review", "bank_review"))
    return figures(load("metrics"), load("timing"), load("alarm"), review, bank)


def main() -> None:
    text = README.read_text(encoding="utf-8")
    if "--write" in sys.argv:
        README.write_text(fill(text), encoding="utf-8")
        return
    flat = " ".join(text.split())
    missing = [s for s in sentences() if s not in flat]
    if text != fill(text):
        missing.append("a table: run python -m answercache.report --write")
    if missing:
        raise SystemExit("README.md doesn't say:\n- " + "\n- ".join(missing))
    print("README and results agree")


if __name__ == "__main__":
    main()
