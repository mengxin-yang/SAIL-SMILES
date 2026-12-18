"""Validate individual molecules and bounded local samples; no full-corpus job."""

import csv
import hashlib
import importlib.metadata
import re
from pathlib import Path

from rdkit import Chem, rdBase
from smirk import SmirkTokenizerFast

VOCAB_SHA256 = "8c00f752f22b0ae51679c09c56c6e5a2a91bb019853e7b6860253f4e3f6b42c1"
KEY_PATTERN = re.compile(r"[A-Z]{14}-[A-Z]{10}-[A-Z]")


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class MoleculeScreen:
    def __init__(self, vocab_path, max_tokens=1024):
        if sha256(vocab_path) != VOCAB_SHA256:
            raise ValueError("Vocabulary differs from the frozen pretraining vocabulary")
        if rdBase.rdkitVersion != "2026.03.3" or importlib.metadata.version("smirk") != "0.2.0":
            raise ValueError("Require RDKit 2026.03.3 and SMIRK 0.2.0")
        with Path(vocab_path).open(encoding="utf-8", newline="") as handle:
            self.vocab = {row["token"] for row in csv.DictReader(handle, delimiter="\t")}
        self.tokenizer = SmirkTokenizerFast()
        self.max_tokens = max_tokens
        self.parser = Chem.SmilesParserParams()
        self.parser.parseName = False
        self.parser.allowCXSMILES = False

    def tokenize(self, smiles):
        tokens = self.tokenizer.tokenize(smiles)
        if "[UNK]" in tokens:
            # Match the existing training tokenizer's extended-aromatic fallback.
            mol = Chem.MolFromSmiles(smiles, self.parser)
            kekule = Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True, kekuleSmiles=True)
            tokens = self.tokenizer.tokenize(kekule)
        return tokens

    def screen(self, smiles):
        if not isinstance(smiles, str) or not smiles or any(c.isspace() for c in smiles):
            return None, "empty_or_whitespace"
        try:
            with rdBase.BlockLogs():
                mol = Chem.MolFromSmiles(smiles, self.parser)
            if mol is None or not mol.GetNumAtoms():
                return None, "parse_or_sanitize"
            if len(Chem.GetMolFrags(mol)) != 1:
                return None, "disconnected"
            if any(atom.GetAtomicNum() == 0 for atom in mol.GetAtoms()):
                return None, "dummy_atom"
            if any(atom.GetAtomMapNum() for atom in mol.GetAtoms()):
                return None, "atom_mapping"
            if any(atom.GetNumRadicalElectrons() for atom in mol.GetAtoms()):
                return None, "radical"
            canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
            with rdBase.BlockLogs():
                roundtrip = Chem.MolFromSmiles(canonical, self.parser)
                key = Chem.MolToInchiKey(mol)
            if (
                roundtrip is None
                or Chem.MolToSmiles(roundtrip, canonical=True, isomericSmiles=True) != canonical
            ):
                return None, "canonical_roundtrip"
            if not KEY_PATTERN.fullmatch(key or ""):
                return None, "inchi_failure"
            tokens = self.tokenize(canonical)
            if not tokens or any(token not in self.vocab for token in tokens):
                return None, "token_oov"
            if len(tokens) > self.max_tokens:
                return None, "token_length"
            with rdBase.BlockLogs():
                decoded = Chem.MolFromSmiles("".join(tokens), self.parser)
            if (
                decoded is None
                or Chem.MolToSmiles(decoded, canonical=True, isomericSmiles=True) != canonical
            ):
                return None, "token_roundtrip"
            return {
                "canonical_smiles": canonical,
                "inchikey": key,
                "connectivity_key": key.split("-")[0],
                "heavy_atoms": mol.GetNumHeavyAtoms(),
                "tokens": len(tokens),
                "formal_charge": Chem.GetFormalCharge(mol),
            }, "eligible"
        except (ValueError, RuntimeError):
            return None, "chemistry_or_tokenizer_error"
