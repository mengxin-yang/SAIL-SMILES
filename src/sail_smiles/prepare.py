"""Rebuild the eleven paper cohorts and audit every ordered partition."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, rdBase

from .budgets import nested_subsets
from .data import load_smirk_tokenizer, tokenize_smiles
from .encode import vocabulary
from .files import atomic_json, reference, verify
from .labeled import (
    LabeledSmilesDataset,
    label_arrays_for_indices,
    make_scaffold_split_indices,
    murcko_scaffold_smiles,
    read_table,
)
from .protocol import SEEDS

DATASETS = reference("transfer.json")["datasets"]
CURVES = ("FreeSolv", "ESOL", "Lipophilicity", "BACE", "Tox21")


def make_splits(frame, kind):
    splits = {}
    if kind == "scaffold":
        records = [{"scaffold": murcko_scaffold_smiles(s)} for s in frame.SMILES]

        class ScaffoldRows:
            def __init__(self):
                self.records = records

            def __len__(self):
                return len(records)

        scaffold_data = ScaffoldRows()
    for seed in SEEDS:
        if kind == "random":
            indices = np.random.RandomState(seed).permutation(len(frame)).tolist()
            a, b = int(0.8 * len(frame)), int(0.9 * len(frame))
            split = dict(train=indices[:a], valid=indices[a:b], test=indices[b:])
        else:
            split = make_scaffold_split_indices(scaffold_data, 0.1, 0.1, seed)
        if any(not x for x in split.values()) or sorted(i for x in split.values() for i in x) != list(
            range(len(frame))
        ):
            raise ValueError("Invalid split coverage")
        splits[str(seed)] = split
    return splits


def metric_tasks(frame, labels, splits):
    eligible, counts = {}, {}
    for seed, split in splits.items():
        good = np.ones(len(labels), dtype=bool)
        counts[seed] = {}
        for part, indices in split.items():
            y = frame.iloc[indices][labels].to_numpy(dtype=float)
            positive, negative = (y == 1).sum(0), (y == 0).sum(0)
            good &= (positive > 0) & (negative > 0)
            counts[seed][part] = {
                "rows": len(indices),
                "positive": positive.tolist(),
                "negative": negative.tolist(),
                "missing": np.isnan(y).sum(0).tolist(),
            }
        eligible[seed] = np.flatnonzero(good).tolist()
        if not eligible[seed]:
            raise ValueError("No task has both classes across the frozen partitions")
    return eligible, counts


def prepare_small(raw_path, name, labels, task, legacy):
    pretrain_smiles, pretrain_keys, pretrain_connections = legacy
    tokenizer = load_smirk_tokenizer()
    vocab = vocabulary()
    raw = pd.read_csv(raw_path)
    records, exclusions = [], []
    with rdBase.BlockLogs():
        for source_row, row in raw.iterrows():
            smi = str(row["smiles"])
            mol = Chem.MolFromSmiles(smi)
            reason = None
            if mol is None or not mol.GetNumAtoms():
                reason = "invalid_smiles"
            else:
                canonical = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
                key = Chem.MolToInchiKey(mol)
                if not key:
                    reason = "no_inchikey"
            values = pd.to_numeric(row[labels], errors="raise")
            observed = values.dropna().to_numpy(dtype=float)
            if not np.isfinite(observed).all():
                raise ValueError(f"Nonfinite label: {name} row {source_row}")
            if task == "classification" and not set(observed).issubset({0.0, 1.0}):
                raise ValueError(f"Invalid binary label: {name} row {source_row}")
            if reason is None and not len(observed):
                reason = "all_labels_missing"
            if reason is None:
                try:
                    tokens = tokenize_smiles(canonical, "smirk", smirk=tokenizer)
                except ValueError:
                    reason = "tokenization_failure"
                else:
                    if set(tokens) - vocab.token_to_id.keys():
                        reason = "unknown_tokens"
                    elif len(tokens) > 1024:
                        reason = "overlength"
            if reason:
                exclusions.append({"source_row": int(source_row), "smiles": smi, "reason": reason})
                continue
            exact = canonical in pretrain_smiles or key in pretrain_keys
            connectivity = key.split("-")[0] in pretrain_connections
            records.append(
                {
                    "source_row": int(source_row),
                    "SMILES": canonical,
                    "inchikey": key,
                    "pretrain_exact_match": exact,
                    "pretrain_connectivity_match": connectivity,
                    "token_length": len(tokens),
                    **{label: values[label] for label in labels},
                }
            )
    full = pd.DataFrame(records)
    clean = full.loc[~(full.pretrain_exact_match | full.pretrain_connectivity_match)].reset_index(drop=True)

    return clean, pd.DataFrame(exclusions, columns=["source_row", "smiles", "reason"])


def prepare_large(raw_path, name, labels, task, legacy):
    frame = pd.read_csv(raw_path)
    values = frame[labels].apply(pd.to_numeric, errors="raise").to_numpy(dtype=np.float64)
    observed = values[~np.isnan(values)]
    if not np.isfinite(observed).all() or (
        task == "classification" and not set(np.unique(observed)).issubset({0.0, 1.0})
    ):
        raise ValueError("Invalid target values")
    old_smiles, old_keys, old_connectivity = legacy
    vocab = vocabulary()
    tokenizer = load_smirk_tokenizer()
    records, exclusions = [], []
    with rdBase.BlockLogs():
        for i, raw_smiles in enumerate(frame.smiles.astype(str)):
            mol = Chem.MolFromSmiles(raw_smiles)
            reason = None
            if mol is None or not mol.GetNumAtoms():
                reason = "invalid_smiles"
            elif np.isnan(values[i]).all():
                reason = "all_labels_missing"
            else:
                canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
                key = Chem.MolToInchiKey(mol)
                if not key:
                    reason = "no_inchikey"
                elif canonical in old_smiles or key in old_keys or key.split("-")[0] in old_connectivity:
                    reason = "pretrain_identity_or_connectivity_overlap"
                else:
                    try:
                        tokens = tokenize_smiles(canonical, "smirk", smirk=tokenizer)
                    except ValueError:
                        reason = "tokenization_failure"
                    else:
                        if set(tokens) - vocab.token_to_id.keys():
                            reason = "unknown_tokens"
                        elif len(tokens) > 1024:
                            reason = "overlength"
            if reason:
                exclusions.append({"source_row": i, "smiles": raw_smiles, "reason": reason})
            else:
                records.append(
                    {"source_row": i, "SMILES": canonical, "inchikey": key, "token_length": len(tokens)}
                )
            if i and i % 25000 == 0:
                print(f"PREPARE {name} {i}/{len(frame)}", flush=True)
    clean = pd.DataFrame(records)
    targets = pd.DataFrame(values[clean.source_row.to_numpy()], columns=labels)
    clean = pd.concat([clean, targets], axis=1)

    return clean, pd.DataFrame(exclusions, columns=["source_row", "smiles", "reason"])


def esol_frame(path, labels):
    dataset = load_records(path, labels, "regression")
    raw = read_table(path)
    assert len(dataset) == len(raw) == DATASETS["ESOL"]["rows"]
    assert [r["row_index"] for r in dataset.records] == list(range(len(raw)))
    frame = pd.DataFrame({"source_row": range(len(raw)), "SMILES": [r["smiles"] for r in dataset.records]})
    frame["inchikey"] = [Chem.MolToInchiKey(Chem.MolFromSmiles(s)) for s in frame.SMILES]
    for label in labels:
        frame[label] = raw[label].to_numpy()

    return frame


def load_records(path, labels, task):
    with rdBase.BlockLogs():
        dataset = LabeledSmilesDataset(
            path,
            "SMILES",
            labels,
            task,
            vocabulary(),
            1024,
            "smirk",
            None,
            load_smirk_tokenizer(),
            False,
            None,
        )
    if len(dataset) != dataset.raw_rows or dataset.oov_smiles:
        raise ValueError(f"Training loader would drop or alter rows in {path}")
    return dataset


def digest(indices):
    return hashlib.sha256(json.dumps(indices, separators=(",", ":")).encode("ascii")).hexdigest()


def check_split(indices, expected):
    if set(indices) != {"train", "valid", "test"}:
        raise ValueError("Wrong partitions")
    for key, rows in indices.items():
        if len(rows) != expected["counts"][key] or digest(rows) != expected["sha256"][key]:
            raise ValueError(f"Ordered split mismatch ({key})")


def load_legacy(path):
    import pyarrow.parquet as pq

    verify(path, reference("transfer.json")["legacy_sha256"])
    original = pq.read_table(path, columns=["smiles", "inchikey"]).to_pydict()
    keys = set(original["inchikey"])
    return set(original["smiles"]), keys, {k.split("-")[0] for k in keys}


def table_path(folder, name):
    return folder / ("BACE.xlsx" if name == "BACE" else "evaluation.csv")


def audit_table(folder, name):
    spec = DATASETS[name]
    path = table_path(folder, name)
    verify(path, spec["evaluation_sha256"])
    frame = read_table(path)
    if len(frame) != spec["rows"]:
        raise ValueError(f"Row count differs for {name}")
    splits = make_splits(frame, spec["split"])
    for seed in SEEDS:
        check_split(splits[str(seed)], spec["splits"][str(seed)])
    if spec["task"] == "classification":
        eligible, counts = metric_tasks(frame, spec["labels"], splits)
        for seed, values in eligible.items():
            if [i for i in range(len(spec["labels"])) if i not in values] != spec["splits"][seed][
                "drop_from_metric"
            ]:
                raise ValueError(f"Eligibility mismatch for {name}/{seed}")
        atomic_json(folder / "metric_tasks.json", eligible)
        atomic_json(folder / "label_counts.json", counts)
    atomic_json(folder / "splits.json", splits)
    if name in CURVES:
        dataset = load_records(path, spec["labels"], spec["task"])
        labels, masks = label_arrays_for_indices(dataset, list(range(len(dataset))))
        budgets = {}
        for seed in SEEDS:
            subsets, counts = nested_subsets(
                labels, masks, splits[str(seed)], seed, spec["task"] == "classification"
            )
            budgets[str(seed)] = {
                p: dict(**counts[p], train_sha256=digest(s["train"])) for p, s in subsets.items()
            }
            if {p: b["train_sha256"] for p, b in budgets[str(seed)].items()} != reference("budgets.json")[
                name
            ][str(seed)]:
                raise ValueError(f"Original nested training rows changed for {name}/{seed}")
        atomic_json(folder / "budgets.json", budgets)
    print(f"Verified {name}: {len(frame)} records, three ordered splits", flush=True)


def prepared(data, name, seed, percent=100):
    """Verify input bytes and partitions on every fit, even for existing cohorts."""
    spec = DATASETS[name]
    folder = data / name
    path = table_path(folder, name)
    verify(path, spec["evaluation_sha256"])
    dataset = load_records(path, spec["labels"], spec["task"])
    full = json.loads((folder / "splits.json").read_bytes())[str(seed)]
    expected = spec["splits"][str(seed)]
    check_split(full, expected)
    if percent == 100:
        split = full
    else:
        if name not in CURVES:
            raise ValueError("No learning curve for this dataset")
        labels, masks = label_arrays_for_indices(dataset, list(range(len(dataset))))
        subsets, _ = nested_subsets(labels, masks, full, seed, spec["task"] == "classification")
        split = subsets[str(percent)]
        if digest(split["train"]) != reference("budgets.json")[name][str(seed)][str(percent)]:
            raise ValueError("Changed label budget")
    selected = None
    if spec["task"] == "classification":
        selected = [i for i in range(len(spec["labels"])) if i not in expected["drop_from_metric"]]
    return dataset, split, selected


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--raw", type=Path, help="Local folder containing dataset subfolders")
    p.add_argument("--legacy", type=Path, help="Original 1M overlap-filter parquet, not the 5M model")
    p.add_argument("--data", type=Path, required=True, help="Prepared cohort root")
    p.add_argument("--dataset", choices=DATASETS, nargs="+", default=list(DATASETS))
    p.add_argument(
        "--audit-only",
        action="store_true",
        help="Use already prepared tables; reconstruct and verify splits",
    )
    args = p.parse_args()
    legacy = None
    if not args.audit_only:
        if not args.raw:
            p.error("Missing --raw")
        if set(args.dataset) - {"ESOL", "BACE"}:
            if not args.legacy:
                p.error("Missing --legacy for connectivity-filtered cohorts")
            legacy = load_legacy(args.legacy)
    for name in args.dataset:
        spec = DATASETS[name]
        folder = args.data / name
        if not args.audit_only:
            raw = args.raw / spec["source"]
            verify(raw, spec["raw_sha256"])
            folder.mkdir(parents=True, exist_ok=False)
            path = table_path(folder, name)
            if name == "BACE":
                shutil.copyfile(raw, path)
            elif name == "ESOL":
                esol_frame(raw, spec["labels"]).to_csv(path, index=False, lineterminator="\r\n")
            else:
                method = (
                    prepare_small
                    if name in {"FreeSolv", "Lipophilicity", "ClinTox", "Tox21"}
                    else prepare_large
                )
                clean, excluded = method(raw, name, spec["labels"], spec["task"], legacy)
                # The small cohorts were serialized on Windows, the large ones on Linux.
                clean.to_csv(path, index=False, lineterminator="\r\n" if method is prepare_small else "\n")
                excluded.to_csv(folder / "excluded.csv", index=False, lineterminator="\n")
        audit_table(folder, name)


if __name__ == "__main__":
    main()
