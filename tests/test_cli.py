import json

import pytest

from answercache.cli import main


def test_compare(capsys):
    with pytest.raises(SystemExit) as done:
        main(["compare", "¿Dónde empieza el delta?", "¿Cuándo se formó el delta?"])
    assert done.value.code == 1
    assert json.loads(capsys.readouterr().out) == {"differences": ["question"], "asks for": ["place", "time"]}
