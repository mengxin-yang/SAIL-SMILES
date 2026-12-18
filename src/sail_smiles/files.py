"""Local manifests and immutable reference digests."""

import json
from pathlib import Path

from .indexed_corpus import sha256


def reference(name):
    return json.loads((Path(__file__).with_name("resources") / name).read_bytes())


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf8")
    tmp.replace(path)


def verify(path, expected):
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"{path.name}: SHA-256 {actual}, expected {expected}")
    return actual
