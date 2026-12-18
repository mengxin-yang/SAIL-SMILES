"""Filtered MoleculeACE cohorts, held-out compounds and signed differences."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from rdkit import Chem

from . import data
from .chemistry import NAMES as FINGERPRINTS
from .encode import embed, get_encoder, vocabulary
from .files import atomic_json, reference, verify
from .indexed_corpus import sha256
from .overlap import scan
from .prepare import digest, load_records
from .protocol import SEEDS

COHORTS = reference("ace.json")
MODELS = ("A", "C", "H", "S")


def grouped_splits(rows, seed):
    """Retain the official test set, split original training by chemical identity."""
    test = [i for i, row in enumerate(rows) if row["split"] == "test"]
    train_pool = [i for i, row in enumerate(rows) if row["split"] == "train"]
    groups = sorted({rows[i]["connectivity"] for i in train_pool})
    assert not {rows[i]["connectivity"] for i in test}.intersection(groups)
    assert len(groups) >= 5 and test
    order = np.random.default_rng(seed).permutation(groups)
    validation = set(order[: max(1, int(np.ceil(0.2 * len(groups))))])
    split = dict(
        train=[i for i in train_pool if rows[i]["connectivity"] not in validation],
        valid=[i for i in train_pool if rows[i]["connectivity"] in validation],
        test=test,
    )
    assert sorted(sum(split.values(), [])) == list(range(len(rows)))
    return split


def teacher_fps(mols):
    from rdkit.Chem import rdFingerprintGenerator as gen

    tt = gen.GetTopologicalTorsionGenerator(fpSize=2048, countSimulation=True)
    mg = gen.GetMorganGenerator(radius=2)
    return [tt.GetFingerprint(m) for m in mols], [mg.GetSparseFingerprint(m) for m in mols]


def structural_pairs(smiles):
    """All unordered qualifying pairs; recompute compound flags after filtering."""
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFingerprintGenerator as gen
    from rdkit.Chem.Scaffolds.MurckoScaffold import GetScaffoldForMol, MakeScaffoldGeneric

    mols = [Chem.MolFromSmiles(s) for s in smiles]
    assert all(m is not None for m in mols)
    tt, mg = teacher_fps(mols)
    atoms = np.asarray([m.GetNumHeavyAtoms() for m in mols])
    assert (atoms > 0).all()
    keys = [Chem.MolToInchiKey(m) for m in mols]
    from rapidfuzz import process
    from rapidfuzz.distance.Levenshtein import normalized_similarity

    fpgen = gen.GetMorganGenerator(radius=2, fpSize=1024)
    ecfp = [fpgen.GetFingerprint(m) for m in mols]
    generic, fallbacks = [], []
    for i, mol in enumerate(mols):
        try:
            graph = MakeScaffoldGeneric(mol)
        except Exception:
            graph = GetScaffoldForMol(mol)
            fallbacks.append(i)
        generic.append(fpgen.GetFingerprint(graph))
    output = []
    for i in range(len(mols) - 1):
        js = np.arange(i + 1, len(mols))
        ts = np.asarray(DataStructs.BulkKulczynskiSimilarity(tt[i], tt[i + 1 :]))
        ms = np.asarray(DataStructs.BulkTanimotoSimilarity(mg[i], mg[i + 1 :]))
        ratio = np.minimum(atoms[i], atoms[js]) / np.maximum(atoms[i], atoms[js])
        e = np.asarray(DataStructs.BulkTanimotoSimilarity(ecfp[i], ecfp[i + 1 :]))
        g = np.asarray(DataStructs.BulkTanimotoSimilarity(generic[i], generic[i + 1 :]))
        string_similarity = process.cdist(
            [smiles[i]], smiles[i + 1 :], scorer=normalized_similarity, dtype=np.float64, workers=1
        )[0]
        score = np.maximum.reduce([e, g, string_similarity])
        select = score >= 0.9
        for k in np.flatnonzero(select):
            j = int(js[k])
            if keys[i] == keys[j]:
                continue
            output.append((i, j, ts[k], ms[k], score[k], (atoms[i] + atoms[j]) / 2, ratio[k]))
    matrix = np.asarray(output, dtype=np.float64).reshape(-1, 7)
    return matrix, dict(generic_graph_fallbacks=fallbacks, molecules=len(mols))


def cliff_mask(pairs, y):
    """Official find_cliffs uses >10 fold, i.e. >1 log10 unit, not >=1."""
    return np.abs(y[pairs[:, 0].astype(int)] - y[pairs[:, 1].astype(int)]) > 1.0


def matched_indices(pairs, gap):
    """Match large/small property gaps within prespecified structure/size bins."""
    groups = {}
    for k, row in enumerate(pairs):
        key = (
            min(19, int(row[2] * 20)),
            min(19, int(row[3] * 20)),
            int(row[5] // 5),
            min(4, int(row[6] * 5)),
        )
        large, smooth = groups.setdefault(key, ([], []))
        if gap[k] > 1.0:
            large.append(k)
        elif gap[k] <= 0.3:
            smooth.append(k)
    rng = np.random.default_rng(20261021)
    high, low = [], []
    for key in sorted(groups):
        a, b = groups[key]
        n = min(len(a), len(b))
        if n:
            high.extend(rng.permutation(a)[:n].tolist())
            low.extend(rng.permutation(b)[:n].tolist())
    return np.asarray(high, dtype=int), np.asarray(low, dtype=int)


def rmse_groups(y, prediction, flags):
    result = {}
    for name, mask in [("all", np.ones(len(y), bool)), ("cliff", flags), ("noncliff", ~flags)]:
        result[name] = dict(
            n=int(mask.sum()),
            rmse=float(np.sqrt(np.mean((y[mask] - prediction[mask]) ** 2))) if mask.any() else None,
        )
    return result


def read_cohort(raw, name):
    path = raw / (name + ".csv")
    verify(path, COHORTS[name]["raw_sha256"])
    vocab = vocabulary()
    tokenizer = data.load_smirk_tokenizer()
    rows, rejected = [], []
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row_id, raw in enumerate(csv.DictReader(stream)):
            try:
                mol = Chem.MolFromSmiles(raw["smiles"])
                if mol is None or mol.GetNumHeavyAtoms() == 0:
                    raise ValueError("invalid_structure")
                canonical = Chem.MolToSmiles(mol, isomericSmiles=True)
                key = Chem.MolToInchiKey(mol)
                if not key or Chem.MolToInchiKey(Chem.MolFromSmiles(canonical)) != key:
                    raise ValueError("identity_roundtrip")
                ts = data.tokenize_smiles(canonical, "smirk", smirk=tokenizer)
                if not 0 < len(ts) <= 1024:
                    raise ValueError("token_length")
                if set(ts).difference(vocab.token_to_id):
                    raise ValueError("unknown_tokens")
                concentration = float(raw["exp_mean [nM]"])
                label = float(raw["y [pEC50/pKi]"])
                if not concentration > 0 or not np.isfinite(label):
                    raise ValueError("invalid_label")
                if not np.isclose(label, 9 - np.log10(concentration), atol=1e-6):
                    raise ValueError("label_units")
                if raw["split"] not in ("train", "test"):
                    raise ValueError("invalid_split")
                rows.append(
                    dict(
                        source_row=row_id,
                        smiles=canonical,
                        reference_smiles=raw["smiles"],
                        inchikey=key,
                        connectivity=key.split("-")[0],
                        y=label,
                        split=raw["split"],
                        source_cliff=int(raw["cliff_mol"]),
                        tokens=[vocab.token_to_id[t] for t in ts],
                    )
                )
            except ValueError as error:
                rejected.append(dict(source_row=row_id, reason=str(error)))

    return rows, rejected


def filter_cohort(name, rows, rejected, overlap):
    smiles, keys, prefixes = overlap
    overlapped = defaultdict(set)
    for row in rows:
        for kind, value, seen in [
            ("canonical", row["smiles"], smiles),
            ("inchikey", row["inchikey"], keys),
            ("connectivity", row["connectivity"], prefixes),
        ]:
            if value in seen:
                overlapped[(name, row["source_row"])].add(kind)
    duplicate = defaultdict(list)
    splitgroups = defaultdict(set)
    for row in rows:
        duplicate[row["smiles"]].append(row)
        splitgroups[row["connectivity"]].add(row["split"])
    keep = []
    for row in rows:
        group = duplicate[row["smiles"]]
        reasons = []
        if (name, row["source_row"]) in overlapped:
            reasons += ["pretrain_" + k for k in sorted(overlapped[(name, row["source_row"])])]
        if len(splitgroups[row["connectivity"]]) > 1:
            reasons.append("official_split_identity_conflict")
        if len({r["y"] for r in group}) > 1:
            reasons.append("duplicate_identity_conflicting_labels")
        elif row["source_row"] != group[0]["source_row"]:
            reasons.append("duplicate_identity")
        if reasons:
            rejected.append(dict(source_row=row["source_row"], reason=reasons))
        else:
            keep.append(row)

    if len(keep) + len(rejected) != COHORTS[name]["rows"]:
        raise ValueError(f"Unexpected row count for {name}")
    return keep


def verify_rows(name, rows):
    expected = COHORTS[name]
    if digest([r["source_row"] for r in rows]) != expected["indices_sha256"]:
        raise ValueError(f"Retained source indices differ for {name}")
    splits = {str(seed): grouped_splits(rows, seed) for seed in SEEDS}
    if {s: {k: digest(x) for k, x in p.items()} for s, p in splits.items()} != expected["splits"]:
        raise ValueError(f"Partition mismatch for {name}")
    return splits


def prepare_one(name, rows, excluded, overlap, folder):
    kept = filter_cohort(name, rows, excluded, overlap)
    splits = verify_rows(name, kept)
    pairs, meta = structural_pairs([r["reference_smiles"] for r in kept])
    folder.mkdir(parents=True, exist_ok=False)
    np.save(folder / "pairs.npy", pairs)
    verify(folder / "pairs.npy", COHORTS[name]["pairs_sha256"])
    with (folder / "evaluation.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("SMILES", "y"))
        writer.writerows((r["smiles"], r["y"]) for r in kept)
    atomic_json(folder / "cohort.json", dict(rows=kept, exclusions=excluded, splits=splits, **meta))
    atomic_json(
        folder / "verified.json",
        {key: sha256(folder / key) for key in ("evaluation.csv", "cohort.json", "pairs.npy")},
    )


def prepare(raw, corpus, output, names):
    cohorts = {n: read_cohort(raw, n) for n in names}
    matches = scan(corpus, {r["smiles"]: r["inchikey"] for rows, _ in cohorts.values() for r in rows})
    for name, (rows, excluded) in cohorts.items():
        prepare_one(name, rows, excluded, matches, output / name)
        print("Verified", name, flush=True)


def load(folder):
    files = json.loads((folder / "verified.json").read_bytes())
    for key in ("evaluation.csv", "cohort.json", "pairs.npy"):
        verify(folder / key, files[key])
    cohort = json.loads((folder / "cohort.json").read_bytes())
    name = folder.name
    rows = cohort["rows"]
    splits = verify_rows(name, rows)
    if files["pairs.npy"] != COHORTS[name]["pairs_sha256"] or splits != cohort["splits"]:
        raise ValueError(f"Invalid prepared cohort: {name}")
    pairs = np.load(folder / "pairs.npy", allow_pickle=False)
    y = np.asarray([r["y"] for r in rows])
    flags = np.zeros(len(rows), bool)
    flags[pairs[cliff_mask(pairs, y), :2].astype(int).ravel()] = True
    return rows, splits, pairs, y, flags


def pair_errors(pairs, y, test, predictions):
    test = np.asarray(test)
    within = pairs[np.isin(pairs[:, 0], test) & np.isin(pairs[:, 1], test)]
    i, j = within[:, :2].astype(int).T
    truth = y[i] - y[j]
    pred = np.full(len(y), np.nan)
    pred[test] = predictions
    residuals = (pred[i] - pred[j]) - truth
    large, small = matched_indices(within, abs(truth))
    result = {}
    for name, index in [
        ("all_similar", np.arange(len(i))),
        ("large_gap", np.flatnonzero(abs(truth) > 1)),
        ("small_gap", np.flatnonzero(abs(truth) <= 0.3)),
        ("matched_large", large),
        ("matched_small", small),
    ]:
        result[name] = dict(
            n=len(index), rmse=float(np.sqrt(np.mean(residuals[index] ** 2))) if len(index) else None
        )
    return result


def run(args):
    from .finetune import fit
    from .probes import fingerprint_matrix, run_probe

    model = get_encoder(args.arm, args.checkpoint) if args.mode == "ridge" and args.arm in MODELS else None
    for name in args.cohort:
        data_dir = args.data / name
        rows, splits, pairs, y, flags = load(data_dir)
        spec = dict(
            task_type="regression",
            metric="rmse",
            higher_is_better=False,
            selected_tasks={s: [0] for s in splits},
            splits=splits,
            input_sha256=sha256(data_dir / "evaluation.csv"),
        )
        if model is not None:
            features = embed(model, [r["tokens"] for r in rows], args.device)
        elif args.arm in FINGERPRINTS:
            features, _ = fingerprint_matrix([r["smiles"] for r in rows], args.arm)
        else:
            dataset = load_records(data_dir / "evaluation.csv", ["y"], "regression")
        for seed in args.seed:
            split = splits[str(seed)]
            output = args.output / name / f"{args.arm}-{args.mode}" / str(seed)
            test = np.asarray(split["test"])
            if args.mode == "ridge":
                run_probe(features, y[:, None], np.ones((len(y), 1), bool), spec, seed, output)
                path = output / "test_predictions.npz"
                index_key = "dataset_indices"
            else:
                fit(
                    dataset,
                    split,
                    None,
                    ["y"],
                    "regression",
                    "rmse",
                    args.arm,
                    "lora",
                    args.checkpoint,
                    seed,
                    args.device,
                    output,
                )
                path = output / f"seed_{seed}.predictions.npz"
                index_key = "indices"
            with np.load(path, allow_pickle=False) as raw:
                predictions = raw["predictions"][:, 0]
                target = raw["labels"][:, 0]
                if (
                    not np.array_equal(test, raw[index_key])
                    or not np.allclose(target, y[test], rtol=1e-6)
                    or not np.isfinite(predictions).all()
                ):
                    raise ValueError("Prediction alignment error")
            report = dict(
                cohort=name,
                arm=args.arm,
                mode=args.mode,
                seed=seed,
                checkpoint_sha256=sha256(args.checkpoint) if args.checkpoint else None,
                test_sha256=digest(split["test"]),
                groups=rmse_groups(target, predictions, flags[test]),
            )
            if model is not None:
                report["pair_errors"] = pair_errors(pairs, y, test, predictions)
            atomic_json(output / "boundary.json", report)
            print("Evaluated", name, args.arm, args.mode, seed, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    make = actions.add_parser("prepare")
    make.add_argument("--corpus", type=Path, required=True)
    make.add_argument("--raw", type=Path, required=True)
    train = actions.add_parser("fit")
    train.add_argument("arm", choices=MODELS + FINGERPRINTS)
    train.add_argument("--mode", choices=["ridge", "lora"], required=True)
    train.add_argument("--checkpoint", type=Path)
    train.add_argument("--output", type=Path, required=True)
    train.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    train.add_argument("--seed", type=int, nargs="+", choices=SEEDS, default=SEEDS)
    for p in [make, train]:
        p.add_argument("--data", type=Path, required=True)
        p.add_argument("--cohort", choices=COHORTS, nargs="+", default=list(COHORTS))
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.raw, args.corpus, args.data, args.cohort)
    else:
        if args.arm in FINGERPRINTS and (args.mode != "ridge" or args.checkpoint):
            train.error("Fingerprint baselines use ridge without a checkpoint")
        if args.arm in MODELS and not args.checkpoint:
            train.error("Pretrained encoders require a checkpoint")
        run(args)


if __name__ == "__main__":
    main()
