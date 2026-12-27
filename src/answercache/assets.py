"""Models and data: fixed revisions, checked by SHA-256 before use."""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SPEC = json.loads((ROOT / "data_spec" / "assets.json").read_text())
FOLDER = Path(os.environ.get("ANSWERCACHE_MODELS", ROOT / "models"))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(1 << 22):
            digest.update(block)
    return digest.hexdigest()


_checked: set[str] = set()


def get(name: str) -> Path:
    """Path of an asset. Downloads it once and refuses a file whose hash differs."""
    spec, path = SPEC[name], FOLDER / name
    if not path.exists():
        FOLDER.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(path.suffix + ".part")
        with urllib.request.urlopen(spec["url"], timeout=120) as source, open(part, "wb") as out:
            while block := source.read(1 << 22):
                out.write(block)
        part.rename(path)
    if name not in _checked:
        found = sha256(path)
        if found != spec["sha256"]:
            raise ValueError(f"{name}: SHA-256 is {found}, expected {spec['sha256']}")
        _checked.add(name)
    return path
