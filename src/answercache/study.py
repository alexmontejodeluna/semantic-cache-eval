"""From what each check said to calls saved and wrong answers.

python -m answercache.study design   thresholds and learned check, from the design set -> data_spec/checks.json
python -m answercache.study test     everything else, with those thresholds -> results/metrics.json
"""

from __future__ import annotations

import json
import sys

import numpy as np

from . import pairs
from .assets import ROOT
from .cache import AnswerCache
from .checks import FEATURES, Learned, features

SPEC, METRICS = ROOT / "data_spec" / "checks.json", ROOT / "results" / "metrics.json"
BUDGET, MARGIN, SHARE, RESAMPLES, FOLDS = 1.0, 0.5, 0.5, 2000, 8  # wrong answers per 100 requests, the same with room to spare, share of known requests
ORDER = ["same words", "similarity", "similarity + code", "learned", "judge 2B", "judge 4B", "learned + 4B"]  # from the cheapest to the dearest
SHARES = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def column(rows: list[dict], name: str) -> np.ndarray:
    return np.array([r[name] for r in rows])


def table(rows: list[dict]) -> np.ndarray:
    return np.array([features(r["asked"], r["stored"], r["e5"], r["minilm"], r["entails"], r["entailed"]) for r in rows])


def with_judge(rows: list[dict], x: np.ndarray) -> np.ndarray:
    """The numbers of the learned check and one more: what the 4B judge says, as log-odds."""
    p = np.array([r["judge 4B"]["score"] for r in rows])
    return np.c_[x, np.log((p + 1e-4) / (1 - p + 1e-4))]


def scores(rows: list[dict], spec: dict, learned: np.ndarray, both: np.ndarray | None = None) -> dict[str, np.ndarray]:
    """One number per request and check; higher is "the same question"."""
    clean = np.array([not r["differences"] for r in rows])
    similar = column(rows, spec["encoder"])
    out = {
        "same words": np.array([float(AnswerCache._exact(r["asked"]) == AnswerCache._exact(r["stored"])) for r in rows]),
        "similarity": similar,
        "similarity + code": np.where(clean, similar, -1.0),
        "learned": learned,
    }
    for size in ("2B", "4B"):
        if "judge " + size in rows[0]:
            out["judge " + size] = np.array([r["judge " + size]["score"] for r in rows])
    if both is not None:
        out["learned + 4B"] = both
    return out


def all_scores(rows: list[dict], spec: dict) -> dict[str, np.ndarray]:
    """What every check says of these requests, with the weights of the design set."""
    x = table(rows)
    both = Learned(**spec["learned + 4B"])(with_judge(rows, x)) if "judge 4B" in rows[0] else None
    return scores(rows, spec, Learned(**spec["learned"])(x), both)


class Traffic:
    """Requests with weights: `share` of them are known."""

    def __init__(self, rows: list[dict], share: float = SHARE):
        self.known, self.right, self.cluster = column(rows, "known"), column(rows, "right"), column(rows, "cluster")
        self.weight = np.where(self.known, share / self.known.sum(), (1 - share) / (~self.known).sum()) * 100

    def rates(self, yes: np.ndarray) -> tuple[float, float]:
        return float(self.weight[yes].sum()), float(self.weight[yes & ~self.right].sum())

    def threshold(self, score: np.ndarray, budget: float = BUDGET) -> float:
        """The lowest one with at most `budget` wrong answers per 100 requests."""
        order = np.argsort(-score, kind="stable")
        s, wrong = score[order], np.cumsum(self.weight[order] * ~self.right[order])
        last = np.r_[s[1:] != s[:-1], True]  # a threshold lets in every request with the same score
        good = np.flatnonzero(last & (wrong <= budget + 1e-9))
        return float(s[good[-1]]) if len(good) else float("inf")


class Resamples:
    """Paragraphs (or intents) drawn again, always the same draws, so two checks can be compared on each one."""

    def __init__(self, traffic: Traffic, share: float = SHARE):
        names, self.at = np.unique(traffic.cluster, return_inverse=True)
        self.times = np.random.default_rng(1).multinomial(len(names), np.full(len(names), 1 / len(names)), size=RESAMPLES)
        self.traffic, self.share = traffic, share
        self.size = [np.bincount(self.at, weights=w, minlength=len(names)) for w in (traffic.known.astype(float), (~traffic.known).astype(float))]

    def rates(self, yes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        t, out = self.traffic, []
        for counted in (yes, yes & ~t.right):
            total = np.zeros(RESAMPLES)
            for part, size, share in ((t.known, self.size[0], self.share), (~t.known, self.size[1], 1 - self.share)):
                found = np.bincount(self.at, weights=(counted & part).astype(float), minlength=len(size))
                total += 100 * share * (self.times @ found) / (self.times @ size)
            out.append(total)
        return out[0], out[1]


def interval(values: np.ndarray) -> list[float]:
    return [round(float(v), 2) for v in np.percentile(values, [2.5, 97.5])]


def auc(score: np.ndarray, right: np.ndarray) -> float:
    a, b = score[right], score[~right]
    return float(np.mean((a[:, None] > b) + 0.5 * (a[:, None] == b)))


def crossfit(rows: list[dict], x: np.ndarray, weight: np.ndarray, names_of=FEATURES) -> np.ndarray:
    """The score of each request from a fit that did not see its topic (documents) or its intent (bank)."""
    y = column(rows, "right").astype(float)
    group = np.array([r["cluster"] // 5 if r["form"] != "message" else r["cluster"] for r in rows])
    names = np.unique(group)
    fold = dict(zip(names.tolist(), (np.random.default_rng(2).permutation(len(names)) % FOLDS).tolist(), strict=True))
    of = np.array([fold[g] for g in group.tolist()])
    out = np.empty(len(rows))
    for f in range(FOLDS):
        out[of == f] = Learned.fit(names_of, x[of != f], y[of != f], weight[of != f])(x[of == f])
    return out


def design() -> None:
    spec = {}
    for name in pairs.SETS:
        rows = pairs.read(name, "design")
        traffic, x = Traffic(rows), table(rows)
        right = traffic.right
        found = {e: traffic.rates(column(rows, e) >= traffic.threshold(column(rows, e))) for e in ("e5", "minilm")}
        encoder = max(found, key=lambda e: found[e][0])
        weight = traffic.weight / traffic.weight.mean()
        learned = Learned.fit(FEATURES, x, right, weight)
        cross = crossfit(rows, x, weight)
        more, names_of = with_judge(rows, x), [*FEATURES, "4B"]
        both = Learned.fit(names_of, more, right, weight)
        s = {"encoder": encoder, "learned": vars(learned), "learned + 4B": vars(both), "thresholds": {}, "with margin": {}, "design": {}}
        for check, score in scores(rows, s, cross, crossfit(rows, more, weight, names_of)).items():
            t = 1.0 if check == "same words" else traffic.threshold(score)
            saved, wrong = traffic.rates(score >= t)
            s["thresholds"][check] = t if np.isfinite(t) else 2.0
            strict = 1.0 if check == "same words" else traffic.threshold(score, MARGIN)
            s["with margin"][check] = strict if np.isfinite(strict) else 2.0
            s["design"][check] = {"saved": round(saved, 2), "wrong": round(wrong, 2), "auc": round(auc(score, right), 4)}
        s["design"]["by encoder"] = {e: [round(v, 2) for v in found[e]] for e in found}
        spec[name] = s
        print(name, "encoder", encoder, found)
        for k, d in s["design"].items():
            print(f"  {k:20} {d}", s["thresholds"].get(k, ""))
        print("  weights", dict(zip(FEATURES, learned.weights, strict=True)))
    SPEC.write_text(json.dumps(spec, indent=1) + "\n", encoding="utf-8")


def compare(checks: dict[str, tuple[np.ndarray, np.ndarray]]) -> tuple[str, dict]:
    """The decision rule: a dearer check stays only if it saves more than each cheaper one in 97.5% of the resamples."""
    names = [k for k in ORDER if k in checks]
    share = {a: {b: round(float(np.mean(checks[a][0] > checks[b][0])), 4) for b in names[:i]} for i, a in enumerate(names)}
    best = names[0]
    for a in names[1:]:
        if share[a][best] >= 0.975:
            best = a
    return best, share


def test() -> dict:
    spec, metrics = json.loads(SPEC.read_text(encoding="utf-8")), {}
    for name in pairs.SETS:
        rows = pairs.read(name, "test")
        traffic, s = Traffic(rows), spec[name]
        again = Resamples(traffic)
        score = all_scores(rows, s)
        out, drawn = {}, {}
        for check, values in score.items():
            yes = values >= s["thresholds"][check]
            saved, wrong = traffic.rates(yes)
            drawn[check] = again.rates(yes)
            kinds = {}
            if name == "documents":
                form = column(rows, "form")
                kinds = {f: round(float(yes[(form == f) & traffic.known].mean()), 4) for f in ("translated", "reworded", "hurried")}
            out[check] = {
                "threshold": s["thresholds"][check],
                "auc": round(auc(values, traffic.right), 4),
                "saved": round(saved, 2),
                "saved_ci": interval(drawn[check][0]),
                "wrong": round(wrong, 2),
                "wrong_ci": interval(drawn[check][1]),
                "hits": int(yes.sum()),
                "wrong_hits": int((yes & ~traffic.right).sum()),
                "known_reused": round(float(yes[traffic.known & traffic.right].mean()), 4),
                "new_reused": round(float(yes[~traffic.known].mean()), 4),
                "reused_by_form": kinds,
                "by_share": {str(p): [round(v, 2) for v in Traffic(rows, p).rates(yes)] for p in SHARES},
                "keeps_promise": bool(interval(drawn[check][1])[1] <= BUDGET),
            }
            strict = values >= s["with margin"][check]
            margin = again.rates(strict)
            (a, b) = traffic.rates(strict)
            out[check]["with_margin"] = {
                "saved": round(a, 2),
                "saved_ci": interval(margin[0]),
                "wrong": round(b, 2),
                "wrong_ci": interval(margin[1]),
                "keeps_promise": bool(interval(margin[1])[1] <= BUDGET),
            }
        best, share = compare(drawn)
        loose = column(rows, "e5") >= 0.90
        metrics[name] = {
            "requests": len(rows),
            "known": int(traffic.known.sum()),
            "new": int((~traffic.known).sum()),
            "clusters": len(np.unique(traffic.cluster)),
            "closest_right": round(float(traffic.right[traffic.known].mean()), 4),
            "encoder": s["encoder"],
            "checks": out,
            "saves_more_than": share,
            "decision": best,
            "loose": dict(zip(("saved", "wrong"), (round(v, 2) for v in traffic.rates(loose)), strict=True)),
        }
        print(name, "->", best)
        for k, d in out.items():
            print(f"  {k:20} saved {d['saved']:5.1f} {d['saved_ci']}  wrong {d['wrong']:4.2f} {d['wrong_ci']}  auc {d['auc']}  {d['reused_by_form']}")
        print("  similarity 0.90:", metrics[name]["loose"], " saves more than:", share)
    return metrics


if __name__ == "__main__":
    if sys.argv[1:] == ["design"]:
        design()
    else:
        METRICS.write_text(json.dumps(test(), indent=1) + "\n", encoding="utf-8")
