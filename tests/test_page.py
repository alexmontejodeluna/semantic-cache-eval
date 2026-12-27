import json
import shutil
import subprocess
from pathlib import Path

import pytest

from answercache.checks import differences
from answercache.demo import code

ROOT = Path(__file__).resolve().parents[1]
RUN = """
const pairs = JSON.parse(require("fs").readFileSync(0, "utf8"));
globalThis.D = { code: pairs.code };
const { differences } = require(process.argv[1]);
console.log(JSON.stringify(pairs.pairs.map(([a, b]) => differences(a, b))));
"""


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_the_check_of_the_page_says_the_same_as_the_one_in_python():
    rows = [json.loads(line) for line in (ROOT / "data" / "rewordings.jsonl").read_text(encoding="utf-8").splitlines()]
    pairs = [(r[k], other["text"]) for r, other in zip(rows, rows[1:] + rows[:1], strict=True) for k in ("text", "translated", "reworded")]
    pairs += [(r["text"], r[k]) for r in rows for k in ("translated", "reworded")]
    pairs += [("I haven't got my 2 cards", "I have got my two cards"), ("de 1.500 a 1 200", "de 1500 a 1200"), ("¿Qué es la ONU?", "que es la onu")]
    text = json.dumps({"code": code(), "pairs": pairs})
    out = subprocess.run(["node", "-e", RUN, str(ROOT / "docs" / "page.js")], input=text, capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert json.loads(out.stdout) == [differences(a, b) for a, b in pairs]
