"""How long each check takes on this computer, against asking the model: python -m answercache.timing (with nothing else running)."""

from __future__ import annotations

import json
import statistics
import time

from . import pairs
from .answers import OUT
from .assets import ROOT
from .cache import AnswerCache, CodeCheck, Scope
from .checks import FullCheck, Learned, differences
from .study import SPEC


def median_ms(action, items) -> float:
    spent = []
    for item in items:
        start = time.perf_counter()
        action(item)
        spent.append(time.perf_counter() - start)
    return round(1000 * statistics.median(spent), 3)


def main() -> None:
    from .embed import Encoder

    rows = pairs.read("documents", "test")
    some = rows[:: len(rows) // 200][:200]
    encoder, spec = Encoder("e5"), json.loads(SPEC.read_text(encoding="utf-8"))["documents"]
    full = FullCheck(Learned(**spec["learned"]), spec["thresholds"]["learned"])
    out = {
        "encode": median_ms(lambda r: encoder.questions([r["asked"]]), some),
        "code": median_ms(lambda r: differences(r["asked"], r["stored"]), some),
        "learned": median_ms(lambda r: full(r["asked"], r["stored"], r["e5"]), some),
    }
    vectors = {}
    cache = AnswerCache(lambda t: vectors.setdefault(t, encoder.questions([t])[0]), CodeCheck(), personal=lambda t: False)
    scope = Scope("company")
    for i in range(10_000):  # ten thousand stored answers, to time the search
        text = rows[i % len(rows)]["stored"]
        vectors[f"{text} {i}"] = encoder.questions([text])[0] if i < len(rows) else vectors[f"{text} {i - len(rows)}"]
        with cache.lock:
            cache.db.execute(
                "INSERT INTO answers (scope, question, exact, answer, vector, expires) VALUES (?, ?, ?, ?, ?, ?)",
                (scope.key(), f"{text} {i}", str(i), "x", vectors[f"{text} {i}"].tobytes(), time.time() + 1e6),
            )
    for r in some:
        vectors[r["asked"]] = encoder.questions([r["asked"]])[0]
    cache.find(some[0]["asked"], scope)
    out["search in 10,000"] = median_ms(lambda r: cache.find(r["asked"], scope), some)
    for size in ("2B", "4B"):
        out["judge " + size] = round(1000 * statistics.median(r["judge " + size]["seconds"] for r in rows), 1)
    out["answer"] = round(1000 * statistics.median(json.loads(line)["seconds"] for line in OUT.read_text(encoding="utf-8").splitlines()), 1)
    (ROOT / "results" / "timing.json").write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(out)


if __name__ == "__main__":
    main()
