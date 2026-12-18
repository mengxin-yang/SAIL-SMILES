from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from rdkit import Chem
from smirk import SmirkTokenizerFast


def load_smirk_tokenizer() -> SmirkTokenizerFast:
    return SmirkTokenizerFast()


def tokenize_smiles(
    smiles: str,
    tokenizer: str,
    spe: None = None,
    smirk: SmirkTokenizerFast | None = None,
) -> list[str]:
    if tokenizer != "smirk" or spe is not None:
        raise ValueError("The paper uses SMIRK only")
    tokens = smirk.tokenize(smiles)
    if "[UNK]" in tokens:
        # RDKit supports aromatic atoms such as [si] and [te] outside OpenSMILES.
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            raise ValueError(f"Invalid SMILES during SMIRK tokenization: {smiles}")
        kekule = Chem.MolToSmiles(mol, canonical=False, isomericSmiles=True, kekuleSmiles=True)
        tokens = smirk.tokenize(kekule)
        if "[UNK]" in tokens:
            raise ValueError(f"SMIRK cannot encode SMILES even in Kekule form: {smiles}")
    return tokens


class Vocabulary:
    def __init__(self, token_to_id: dict[str, int], id_to_token: list[str]):
        self.token_to_id = token_to_id
        self.id_to_token = id_to_token
        self.pad_id = token_to_id["PAD"] if "PAD" in token_to_id else token_to_id["[PAD]"]

    @classmethod
    def build(cls, token_sequences) -> "Vocabulary":
        token_set = set()
        for tokens in token_sequences:
            token_set.update(tokens)

        id_to_token = ["PAD"] + sorted(token_set)
        token_to_id = {token: idx for idx, token in enumerate(id_to_token)}
        return cls(token_to_id, id_to_token)

    @classmethod
    def load(cls, vocab_path: str | Path) -> "Vocabulary":
        id_to_token = []
        with Path(vocab_path).open("r", encoding="utf-8") as handle:
            next(handle)
            for line in handle:
                token_id, token = line.rstrip("\n").split("\t", 1)
                token_id = int(token_id)
                while len(id_to_token) <= token_id:
                    id_to_token.append("")
                id_to_token[token_id] = token

        token_to_id = {token: idx for idx, token in enumerate(id_to_token)}
        return cls(token_to_id, id_to_token)

    def __len__(self) -> int:
        return len(self.id_to_token)

    def encode(self, tokens: list[str], max_len: int) -> tuple[list[int], list[int]]:
        if len(tokens) > max_len:
            raise ValueError("Refusing token truncation")
        ids = [self.token_to_id[token] for token in tokens]
        mask = [1] * len(ids)
        pad_count = max_len - len(ids)
        ids += [self.pad_id] * pad_count
        mask += [0] * pad_count
        return ids, mask

    def to_dict(self) -> dict:
        return {"token_to_id": self.token_to_id, "id_to_token": self.id_to_token}

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")


def canonicalize_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    if mol is None or mol.GetNumAtoms() == 0:
        raise ValueError(f"Invalid or empty SMILES: {smiles}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def randomize_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(str(smiles))
    # An explicit per-view seed avoids inheriting hidden RDKit RNG state via fork.
    return Chem.MolToRandomSmilesVect(mol, 1, randomSeed=random.randrange(1, 2**31), isomericSmiles=True)[0]


class SmilesCollator:
    def __init__(
        self,
        vocab: Vocabulary,
        max_len: int,
        tokenizer: str,
        spe: None,
        smirk: SmirkTokenizerFast | None,
        view_mode: str,
        random_random_fraction: float,
        dynamic_padding: bool = False,
        strict_length: bool = False,
        augmentation_attempts: int = 8,
    ):
        self.vocab = vocab
        self.max_len = max_len
        self.dynamic_padding = dynamic_padding
        self.strict_length = strict_length
        self.tokenizer = tokenizer
        self.spe = spe
        self.smirk = smirk
        if max_len < 1 or augmentation_attempts < 1:
            raise ValueError("max_len and augmentation_attempts must be positive")
        self.augmentation_attempts = augmentation_attempts
        if view_mode not in {"canonical_random", "random_random", "mixed"}:
            raise ValueError(f"Unknown view_mode: {view_mode}")
        if not 0.0 <= random_random_fraction <= 1.0:
            raise ValueError("random_random_fraction must be between 0 and 1")
        self.view_mode = view_mode
        self.random_random_fraction = random_random_fraction

    def encode_smiles(self, smiles_list: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        input_ids = []
        attention_masks = []
        token_sequences = [tokenize_smiles(s, self.tokenizer, self.spe, self.smirk) for s in smiles_list]
        if self.strict_length and any(len(tokens) > self.max_len for tokens in token_sequences):
            raise ValueError("SMILES exceeds max_len; refusing silent token truncation")
        length = min(self.max_len, max(map(len, token_sequences))) if self.dynamic_padding else self.max_len

        for tokens in token_sequences:
            ids, mask = self.vocab.encode(tokens, length)
            input_ids.append(ids)
            attention_masks.append(mask)

        return torch.tensor(input_ids, dtype=torch.long), torch.tensor(
            attention_masks,
            dtype=torch.bool,
        )

    def validate_view(self, smiles: str, identity: str) -> None:
        if canonicalize_smiles(smiles) != identity:
            raise ValueError("Augmentation changed molecular identity")
        tokens = tokenize_smiles(smiles, self.tokenizer, self.spe, self.smirk)
        if not tokens or len(tokens) > self.max_len:
            raise ValueError("SMILES exceeds max_len or is empty; refusing token truncation")
        if any(t not in self.vocab.token_to_id or t in {"[UNK]", "UNK", "PAD", "[PAD]"} for t in tokens):
            raise ValueError("SMILES contains unknown or reserved tokens")
        decoded = "".join(tokens)
        if decoded != smiles and canonicalize_smiles(decoded) != identity:
            raise ValueError("Tokenization changed molecular identity")

    def safe_random_view(self, canonical: str, stats: dict[str, int]) -> str:
        stats["augmentation_requested_views"] += 1
        for _ in range(self.augmentation_attempts):
            stats["augmentation_attempts"] += 1
            try:
                view = randomize_smiles(canonical)
                self.validate_view(view, canonical)
                return view
            except (ValueError, RuntimeError):
                stats["augmentation_rejections"] += 1
        stats["augmentation_fallbacks"] += 1
        return canonical

    def make_views(self, canonical_smiles: list[str]) -> tuple[list[str], list[str], list[str]]:
        view_1 = []
        view_2 = []
        view_types = []
        self.augmentation_stats = dict.fromkeys(
            (
                "augmentation_requested_views",
                "augmentation_attempts",
                "augmentation_rejections",
                "augmentation_fallbacks",
            ),
            0,
        )

        for smiles in canonical_smiles:
            canonical = canonicalize_smiles(smiles)
            try:
                self.validate_view(canonical, canonical)
            except (ValueError, RuntimeError) as exc:
                raise ValueError(f"Canonical SMILES is not a safe fallback: {canonical}: {exc}") from exc
            random_first = self.view_mode == "random_random" or (
                self.view_mode == "mixed" and random.random() < self.random_random_fraction
            )
            view_1.append(
                self.safe_random_view(canonical, self.augmentation_stats) if random_first else canonical
            )
            view_2.append(self.safe_random_view(canonical, self.augmentation_stats))
            view_types.append("random_random" if random_first else "canonical_random")

        return view_1, view_2, view_types

    def __call__(self, batch: list[dict]) -> dict:
        canonical = [item["canonical_smiles"] for item in batch]
        view_1, view_2, view_types = self.make_views(canonical)

        input_ids_1, attention_mask_1 = self.encode_smiles(view_1)
        input_ids_2, attention_mask_2 = self.encode_smiles(view_2)
        fingerprints = np.array([item["fingerprint"] for item in batch], dtype=np.float32)

        return {
            "mol_ids": torch.tensor([item["mol_id"] for item in batch], dtype=torch.long),
            "input_ids_1": input_ids_1,
            "attention_mask_1": attention_mask_1,
            "input_ids_2": input_ids_2,
            "attention_mask_2": attention_mask_2,
            "fingerprints": torch.from_numpy(fingerprints),
            "scaffolds": [item["scaffold"] for item in batch],
            "canonical_smiles": canonical,
            "view_1_smiles": view_1,
            "view_2_smiles": view_2,
            "view_types": view_types,
            "augmentation_stats": dict(self.augmentation_stats),
        }


def move_batch_to_device(batch: dict, device: torch.device) -> dict:
    return {
        key: value.to(device) if isinstance(value, torch.Tensor) else value for key, value in batch.items()
    }
