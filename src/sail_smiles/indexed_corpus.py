"""Read released SMILES without materializing a corpus-sized Python list."""

import bisect
import hashlib
import json
import mmap
import struct
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contained_path(root, name):
    root = Path(root).resolve()
    path = (root / name).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Manifest path escapes release: {name}")
    return path


class IndexedSmilesCorpus:
    def __init__(self, root):
        self.root = Path(root)
        self.ready = json.loads((self.root / "READY.json").read_text(encoding="utf-8"))
        if not self.ready["training_ready"]:
            raise ValueError("Corpus has not passed its release audit")
        self.shards = self.ready["shards"]
        self.ends = []
        total = 0
        for shard in self.shards:
            if shard["rows"] < 1:
                raise ValueError("Empty release shard")
            for key in ("smiles", "offsets"):
                contained_path(self.root, shard[key])
            total += shard["rows"]
            self.ends.append(total)
        if not total or total != self.ready["rows"]:
            raise ValueError("Manifest count mismatch")
        self._maps = {}

    def __len__(self):
        return self.ends[-1]

    def __getitem__(self, index):
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        number = bisect.bisect_right(self.ends, index)
        row = index - (self.ends[number - 1] if number else 0)
        if number not in self._maps:
            shard = self.shards[number]
            handles = [(self.root / shard[key]).open("rb") for key in ("smiles", "offsets")]
            self._maps[number] = (
                handles,
                [mmap.mmap(h.fileno(), 0, access=mmap.ACCESS_READ) for h in handles],
            )
        _, (smiles, offsets) = self._maps[number]
        start, end = struct.unpack_from("<QQ", offsets, row * 8)
        if not 0 <= start < end <= len(smiles) or smiles[end - 1 : end] != b"\n":
            raise ValueError("Invalid SMILES offset")
        return smiles[start : end - 1].decode("ascii")

    def __iter__(self):
        for shard in self.shards:
            with (self.root / shard["smiles"]).open("r", encoding="ascii") as handle:
                for line in handle:
                    yield line.rstrip("\n")

    def verify(self):
        for shard in self.shards:
            if not {shard["smiles"], shard["offsets"]}.issubset(shard["sha256"]):
                raise ValueError("Release manifest omits required file hashes")
            for name, expected in shard["sha256"].items():
                if sha256(contained_path(self.root, name)) != expected:
                    raise ValueError(f"Release hash mismatch: {name}")
            offsets = self.root / shard["offsets"]
            if offsets.stat().st_size != 8 * (shard["rows"] + 1):
                raise ValueError("Offset table length mismatch")

    def close(self):
        for handles, maps in self._maps.values():
            for mapping in maps:
                mapping.close()
            for handle in handles:
                handle.close()
        self._maps.clear()

    def __getstate__(self):
        return {**self.__dict__, "_maps": {}}
