"""Data of the web demo (docs/data.js): the curves of the test set, examples of each kind of request and the patterns of the check in code."""

from __future__ import annotations

import json
import random

import numpy as np

from . import checks, pairs
from .assets import ROOT
from .study import METRICS, SPEC, all_scores

DOCS, STEPS, EXAMPLES = ROOT / "docs", 60, 60
TRY = ROOT / "data" / "try.json"  # pairs of the test set that open the page, chosen by hand after measuring


def curve(rows: list[dict], score: np.ndarray, frozen: float) -> dict:
    """For a grid of thresholds, from strict to loose: of 100 known and of 100 new requests, how many are reused and how many of those are wrong."""
    known, right = np.array([r["known"] for r in rows]), np.array([r["right"] for r in rows])
    grid = np.unique(np.quantile(score[score >= 0], np.linspace(0, 1, STEPS)))[::-1]
    grid = np.unique(np.r_[grid, frozen])[::-1]
    points = []
    for t in grid:
        yes = score >= t
        points.append([round(float(100 * np.mean(x)), 2) for x in (yes[known], (yes & ~right)[known], yes[~known], (yes & ~right)[~known])])
    return {"grid": [round(float(t), 6) for t in grid], "points": points, "frozen": int(np.flatnonzero(grid == frozen)[0])}


def code() -> dict:
    """The patterns of the check in code, for the copy in JavaScript that runs in the page."""
    return {"kinds": checks.KINDS, "negation": checks.NEGATION.pattern, "small": checks.SMALL, "stop": sorted(checks.STOP | checks.STOP_EN)}


def tries(spec: dict) -> list[dict]:
    """What each check said of the pairs that open the page."""
    out = []
    for item in json.loads(TRY.read_text(encoding="utf-8")):
        rows = pairs.read(item["set"], "test")
        i = next(i for i, r in enumerate(rows) if (r["asked"], r["stored"]) == (item["asked"], item["stored"]))
        score = {k: float(s[i]) for k, s in all_scores(rows, spec[item["set"]]).items()}
        limit = spec[item["set"]]["thresholds"]
        said = {short: [round(score[k], 4), score[k] >= limit[k]] for short, k in (("similarity", "similarity"), ("learned", "learned"), ("judge", "judge 4B"))}
        out.append({"asked": item["asked"], "stored": item["stored"], "label": item["label"], "right": rows[i]["right"], **said})
    return out


def build() -> dict:
    timing = json.loads((ROOT / "results" / "timing.json").read_text(encoding="utf-8"))
    spec, metrics = json.loads(SPEC.read_text(encoding="utf-8")), json.loads(METRICS.read_text(encoding="utf-8"))
    out = {"sets": {}, "try": tries(spec), "start": "learned", "timing": timing, "code": code()}
    for name in pairs.SETS:
        rows = pairs.read(name, "test")
        score = all_scores(rows, spec[name])
        score.pop("same words")
        pick = random.Random(1)
        groups = {
            "right": [i for i, r in enumerate(rows) if r["right"]],
            "wrong": [i for i, r in enumerate(rows) if not r["right"]],
        }
        chosen = []
        for k, some in groups.items():
            # the wrong ones that some check would let through come first: they are the ones to look at
            some = sorted(some, key=lambda i: -max(np.mean(s <= s[i]) for s in score.values())) if k == "wrong" else pick.sample(some, len(some))
            chosen += some[:EXAMPLES]
        examples = [
            {
                "asked": rows[i]["asked"],
                "stored": rows[i]["stored"],
                "right": rows[i]["right"],
                "known": rows[i]["known"],
                "score": {k: round(float(s[i]), 6) for k, s in score.items()},
            }
            for i in chosen
        ]
        m = metrics[name]
        out["sets"][name] = {
            "curves": {k: curve(rows, s, spec[name]["thresholds"][k]) for k, s in score.items()},
            "examples": examples,
            "requests": m["requests"],
            "decision": m["decision"],
            "table": {k: {f: d[f] for f in ("saved", "saved_ci", "wrong", "wrong_ci")} for k, d in m["checks"].items()},
        }
    return out


def main() -> None:
    (DOCS / "data.js").write_text("const D = " + json.dumps(build(), ensure_ascii=False, separators=(",", ":")) + ";\n", encoding="utf-8")
    print("docs/data.js", (DOCS / "data.js").stat().st_size)


if __name__ == "__main__":
    main()
