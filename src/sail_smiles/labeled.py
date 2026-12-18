"""Original labeled records, missing-label handling, and train-only statistics."""

from __future__ import annotations

import random
from pathlib import Path
from typing import TypedDict, cast

import numpy as np
import pandas as pd
import torch
from numpy.typing import NDArray
from rdkit import Chem
from rdkit.Chem.Scaffolds import MurckoScaffold
from smirk import SmirkTokenizerFast
from torch.utils.data import Dataset

from .data import Vocabulary, canonicalize_smiles, tokenize_smiles

FloatArray = NDArray[np.float32]
BoolArray = NDArray[np.bool_]


def murcko_scaffold_smiles(smiles: str) -> str:
    mol = Chem.MolFromSmiles(smiles)
    scaffold = MurckoScaffold.GetScaffoldForMol(mol)
    # Pruning substituents can leave stale E/Z references on scaffold bonds.
    Chem.RemoveStereochemistry(scaffold)
    return Chem.MolToSmiles(scaffold, canonical=True, isomericSmiles=False)


class LabeledRecord(TypedDict):
    input_ids: list[int]
    attention_mask: list[int]
    labels: FloatArray
    label_mask: FloatArray
    smiles: str
    scaffold: str
    row_index: int


class SplitIndices(TypedDict):
    train: list[int]
    valid: list[int]
    test: list[int]


def read_table(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        return pd.read_excel(path)
    return pd.read_csv(path, encoding="utf-8-sig")


def convert_classification_labels(labels: FloatArray, mask: BoolArray, row_index: int) -> FloatArray:
    converted = np.array(labels, dtype=np.float32, copy=True)
    converted = np.asarray(np.where(np.equal(converted, -1.0), 0.0, converted), dtype=np.float32)

    valid_values = np.asarray(np.compress(mask, converted), dtype=np.float32)
    if int(np.size(valid_values)) == 0:
        return converted

    unique_values = {float(value) for value in np.unique(valid_values)}
    if not unique_values.issubset({0.0, 1.0}):
        raise ValueError(
            "Classification labels must be 0/1 or -1/1 after missing values are ignored. "
            f"row_index={row_index}, values={sorted(unique_values)}"
        )
    return converted


class LabeledSmilesDataset(Dataset):
    def __init__(
        self,
        data_path: str | Path,
        smiles_col: str,
        label_cols: list[str],
        task_type: str,
        vocab: Vocabulary,
        max_len: int,
        tokenizer: str,
        spe: None,
        smirk: SmirkTokenizerFast | None,
        drop_oov: bool,
        limit: int | None,
    ):
        df = read_table(data_path)
        if limit is not None:
            df = df.iloc[:limit].copy()

        self.raw_rows = int(len(df))
        self.records: list[LabeledRecord] = []
        self.invalid_smiles = 0
        self.oov_smiles = 0
        self.oov_dropped = 0
        self.empty_label_rows = 0
        self.oov_tokens: set[str] = set()

        for row_number, row in df.iterrows():
            row_index = int(row_number) if isinstance(row_number, int) else len(self.records)
            try:
                canonical = canonicalize_smiles(cast(str, row[smiles_col]))
            except (TypeError, ValueError, RuntimeError):
                self.invalid_smiles += 1
                continue

            label_values = pd.to_numeric(row.reindex(label_cols), errors="coerce").to_numpy(
                dtype=np.float32
            )
            labels = np.asarray(label_values, dtype=np.float32)
            label_mask_bool = np.asarray(np.logical_not(np.isnan(labels)), dtype=np.bool_)
            if not bool(np.any(label_mask_bool)):
                self.empty_label_rows += 1
                continue

            if task_type == "classification":
                labels = convert_classification_labels(labels, label_mask_bool, row_index)
            labels = np.asarray(np.nan_to_num(labels, nan=0.0), dtype=np.float32)

            tokens = tokenize_smiles(canonical, tokenizer, spe, smirk)
            missing = sorted(set(tokens).difference(vocab.token_to_id.keys()))
            if missing:
                self.oov_smiles += 1
                self.oov_tokens.update(missing)
                if drop_oov:
                    self.oov_dropped += 1
                    continue

            scaffold = murcko_scaffold_smiles(canonical)

            if len(tokens) > max_len:
                raise ValueError("Refusing overlength molecule")
            input_ids, attention_mask = vocab.encode(tokens, len(tokens))
            self.records.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                    "label_mask": np.asarray(label_mask_bool, dtype=np.float32),
                    "smiles": canonical,
                    "scaffold": scaffold,
                    "row_index": row_index,
                }
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> LabeledRecord:
        return self.records[idx]


def collate_labeled(batch: list[LabeledRecord], dynamic_padding: bool = True) -> dict[str, object]:
    length = max(len(item["input_ids"]) for item in batch)
    return {
        "input_ids": torch.tensor(
            [item["input_ids"] + [0] * (length - len(item["input_ids"])) for item in batch],
            dtype=torch.long,
        ),
        "attention_mask": torch.tensor(
            [item["attention_mask"] + [0] * (length - len(item["attention_mask"])) for item in batch],
            dtype=torch.bool,
        ),
        "labels": torch.tensor(np.stack([item["labels"] for item in batch]), dtype=torch.float32),
        "label_mask": torch.tensor(np.stack([item["label_mask"] for item in batch]), dtype=torch.float32),
        "smiles": [item["smiles"] for item in batch],
        "row_indices": [item["row_index"] for item in batch],
    }


def label_arrays_for_indices(
    dataset: LabeledSmilesDataset, indices: list[int]
) -> tuple[FloatArray, BoolArray]:
    labels = np.asarray(np.stack([dataset.records[index]["labels"] for index in indices]), dtype=np.float32)
    masks = np.asarray(
        np.stack([dataset.records[index]["label_mask"] for index in indices]), dtype=np.bool_
    )
    return labels, masks


def compute_regression_label_stats(
    dataset: LabeledSmilesDataset,
    train_indices: list[int],
    num_tasks: int,
) -> tuple[FloatArray, FloatArray]:
    labels, masks = label_arrays_for_indices(dataset, train_indices)
    means = np.zeros(num_tasks, dtype=np.float32)
    stds = np.ones(num_tasks, dtype=np.float32)

    for task_idx in range(num_tasks):
        valid = np.asarray(np.take(masks, task_idx, axis=1), dtype=np.bool_)
        values = np.asarray(np.compress(valid, np.take(labels, task_idx, axis=1)), dtype=np.float32)
        if int(np.size(values)) == 0:
            continue
        np.put(means, task_idx, float(np.mean(values)))
        std_value = float(np.std(values))
        np.put(stds, task_idx, std_value if std_value > 1e-12 else 1.0)
    return means, stds


def make_scaffold_split_indices(
    dataset: LabeledSmilesDataset,
    val_fraction: float,
    test_fraction: float,
    seed: int,
) -> SplitIndices:
    scaffold_groups: dict[str, list[int]] = {}
    for index, record in enumerate(dataset.records):
        scaffold = record["scaffold"]
        scaffold_groups.setdefault(scaffold, []).append(index)

    rng = random.Random(seed)
    groups = list(scaffold_groups.values())
    rng.shuffle(groups)
    groups.sort(key=len, reverse=True)

    dataset_size = len(dataset)
    train_cutoff = int(dataset_size * (1.0 - val_fraction - test_fraction))
    valid_cutoff = int(dataset_size * (1.0 - test_fraction))
    train_indices: list[int] = []
    valid_indices: list[int] = []
    test_indices: list[int] = []

    for group in groups:
        if len(train_indices) + len(group) <= train_cutoff:
            train_indices.extend(group)
        elif len(train_indices) + len(valid_indices) + len(group) <= valid_cutoff:
            valid_indices.extend(group)
        else:
            test_indices.extend(group)

    return {"train": train_indices, "valid": valid_indices, "test": test_indices}
