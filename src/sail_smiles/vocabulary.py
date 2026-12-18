"""Recreate the exact vocabulary locally, including the archival BOM and CRLF."""

import hashlib
from pathlib import Path

from rdkit import Chem

VOCAB_SHA256 = "8c00f752f22b0ae51679c09c56c6e5a2a91bb019853e7b6860253f4e3f6b42c1"


def tokens():
    elements = {Chem.GetPeriodicTable().GetElementSymbol(i) for i in range(1, 119)}
    aromatic = set("b c n o p s as se".split())
    stereo = set("@ @@ @AL @OH @SP @TB @TH".split())
    return ["[PAD]", *sorted(elements | aromatic | stereo | set("#$%()*+-./0123456789:=[]\\"))]


def vocabulary_bytes():
    rows = ["id\ttoken", *(f"{i}\t{tok}" for i, tok in enumerate(tokens()))]
    data = ("\r\n".join(rows) + "\r\n").encode("utf-8-sig")
    if hashlib.sha256(data).hexdigest() != VOCAB_SHA256:
        raise ValueError("SMIRK vocabulary digest mismatch")
    return data


def write_vocab(path):
    Path(path).write_bytes(vocabulary_bytes())
