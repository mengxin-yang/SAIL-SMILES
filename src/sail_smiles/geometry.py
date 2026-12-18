"""Held-out geometry, enumerations, and same-pool cosine retrieval."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import rdFingerprintGenerator as G
from scipy.stats import spearmanr

from .data import load_smirk_tokenizer, tokenize_smiles
from .encode import embed, get_encoder, tokenize, vocabulary
from .files import atomic_json as write
from .files import reference, verify
from .indexed_corpus import sha256
from .prepare import load_legacy, prepare_small
from .protocol import ARMS

RANDOM_SEED, COUNT, VIEWS, CANDIDATES = 20261011, 1024, 8, 256
HIGH, LOW, MAX_PAIRS = 0.70, 0.20, 1024
METHODS = ("tt_kulczynski", "morgan_tanimoto")
FINGERPRINTS = ("TT", "FM", "Morgan", "AP")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def is_seen(smiles, key, seen_smiles, seen_keys, seen_connections):
    return smiles in seen_smiles or key in seen_keys or key.split("-")[0] in seen_connections


def select_pairs(fingerprints, heavy_atoms, method, maximum=MAX_PAIRS):
    """Pick disjoint positive pairs before looking at any model embeddings."""
    bulk = (
        DataStructs.BulkKulczynskiSimilarity
        if method == "tt_kulczynski"
        else DataStructs.BulkTanimotoSimilarity
    )
    other = "morgan_tanimoto" if method == "tt_kulczynski" else "tt_kulczynski"
    other_bulk = (
        DataStructs.BulkTanimotoSimilarity
        if other == "morgan_tanimoto"
        else DataStructs.BulkKulczynskiSimilarity
    )
    fps = fingerprints[method]
    rng = np.random.default_rng(RANDOM_SEED)
    atoms = np.asarray(heavy_atoms)
    used, positives, triples = set(), [], []
    for anchor in rng.permutation(len(fps)).tolist():
        if anchor in used:
            continue
        scores = np.asarray(bulk(fps[anchor], fps))
        size_ratio = np.minimum(atoms, atoms[anchor]) / np.maximum(atoms, atoms[anchor])
        eligible = [
            int(j)
            for j in np.flatnonzero((scores >= HIGH) & (size_ratio >= 0.75))
            if j != anchor and j not in used
        ]
        if not eligible:
            continue
        positive = int(rng.choice(eligible))
        positives.append((anchor, positive, float(scores[positive])))
        used.update((anchor, positive))
        if len(positives) == maximum:
            break
    positive_ids = set(used)
    for anchor, positive, score in positives:
        scores = np.asarray(bulk(fps[anchor], fps))
        other_scores = np.asarray(other_bulk(fingerprints[other][anchor], fingerprints[other]))
        # Match the control to the positive partner's molecular size.
        eligible = [
            int(j)
            for j in np.flatnonzero(
                (scores <= LOW)
                & (other_scores <= LOW)
                & (np.abs(atoms - atoms[positive]) <= max(3, 0.2 * atoms[positive]))
            )
            if j not in used
        ]
        if not eligible:
            continue
        control = int(rng.choice(eligible))
        used.add(control)
        triples.append(
            {
                "anchor": anchor,
                "positive": positive,
                "control": control,
                "positive_chemical": score,
                "control_chemical": float(scores[control]),
                "positive_other_chemical": float(other_scores[positive]),
                "control_other_chemical": float(other_scores[control]),
            }
        )
    return triples, {
        "positive_pairs_before_controls": len(positives),
        "no_size_matched_control": len(positives) - len(triples),
        "reserved_positive_molecules": len(positive_ids),
    }


def geometry_metrics(embeddings, triples):
    vectors = np.asarray(embeddings, dtype=np.float64)
    lengths = np.linalg.norm(vectors, axis=1, keepdims=True)
    require(np.isfinite(vectors).all() and np.all(lengths > 1e-12), "Nonfinite or zero embedding")
    vectors = vectors / lengths
    ids = np.asarray([[t["anchor"], t["positive"], t["control"]] for t in triples])
    positive = np.einsum("ij,ij->i", vectors[ids[:, 0]], vectors[ids[:, 1]])
    control = np.einsum("ij,ij->i", vectors[ids[:, 0]], vectors[ids[:, 2]])
    gap = positive - control
    return (
        {
            "high_cosine": float(positive.mean()),
            "low_cosine": float(control.mean()),
            "gap": float(gap.mean()),
            "positive_beats_control": float((gap > 0).mean()),
        },
        positive,
        control,
    )


def select_views(canonical, key, candidates, encode, count=VIEWS):
    strings, sequences, selected, token_ids = set(), set(), [], []
    for smiles in [canonical, *candidates]:
        if smiles in strings:
            continue
        mol = Chem.MolFromSmiles(smiles)
        require(
            mol is not None
            and Chem.MolToSmiles(mol, isomericSmiles=True) == canonical
            and Chem.MolToInchiKey(mol) == key,
            "Enumeration changed molecular identity",
        )
        ids = encode(smiles)
        if not ids or len(ids) > 1024 or tuple(ids) in sequences:
            continue
        selected.append(smiles)
        token_ids.append(ids)
        strings.add(smiles)
        sequences.add(tuple(ids))
        if len(selected) == count:
            return selected, token_ids
    return None


def invariance_metrics(embeddings, controls):
    vectors = np.asarray(embeddings, dtype=np.float64)
    require(vectors.ndim == 3 and vectors.shape[1] >= 3, "Expected molecule, view, dimension array")
    n, v, _ = vectors.shape
    controls = np.asarray(controls, dtype=int)
    require(
        controls.shape == (n,)
        and sorted(controls.tolist()) == list(range(n))
        and np.all(controls != np.arange(n)),
        "Controls must be a molecule derangement",
    )
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    require(np.isfinite(vectors).all() and (norms > 1e-12).all(), "Nonfinite or zero embedding")
    x = vectors / norms
    same = np.einsum("nvd,nwd->nvw", x, x)
    row, col = np.triu_indices(v, 1)
    scores = {
        "same_pair_cosines": same[:, row, col],
        "same_cosine": same[:, row, col].mean(axis=1),
        "canonical_random_cosine": same[:, 0, 1:].mean(axis=1),
        "random_random_cosine": same[:, 1:, 1:][:, *np.triu_indices(v - 1, 1)].mean(axis=1),
        "different_cosine": np.einsum("nvd,nwd->nvw", x, x[controls]).mean(axis=(1, 2)),
    }
    scores["same_minus_different"] = scores["same_cosine"] - scores["different_cosine"]
    gallery = x[:, 0]
    queries = x[:, 1:].reshape(-1, x.shape[-1])
    owners = np.repeat(np.arange(n), v - 1)
    ranks = np.empty(len(queries), dtype=np.int32)
    for start in range(0, len(queries), 256):
        block = queries[start : start + 256] @ gallery.T
        true = block[np.arange(len(block)), owners[start : start + 256]]
        # Pessimistic ties: collapsed embeddings must not receive a free correct match.
        ranks[start : start + len(block)] = (block >= true[:, None] - 1e-12).sum(axis=1)
    ranks = ranks.reshape(n, v - 1)
    scores["retrieval_ranks"] = ranks
    scores["retrieval_top1"] = (ranks == 1).mean(axis=1)
    scores["retrieval_top5"] = (ranks <= 5).mean(axis=1)
    scores["retrieval_mrr"] = (1.0 / ranks).mean(axis=1)
    summary = {key: float(value.mean()) for key, value in scores.items() if value.ndim == 1}
    return summary, scores


def get_fingerprints(mols):
    from rdkit.Chem import rdFingerprintGenerator as gen

    return {
        "TT": [
            gen.GetTopologicalTorsionGenerator(fpSize=2048, countSimulation=True).GetFingerprint(m)
            for m in mols
        ],
        "FM": [
            gen.GetMorganGenerator(
                radius=2, atomInvariantsGenerator=gen.GetMorganFeatureAtomInvGen()
            ).GetSparseFingerprint(m)
            for m in mols
        ],
        "Morgan": [gen.GetMorganGenerator(radius=2).GetSparseFingerprint(m) for m in mols],
        "AP": [gen.GetAtomPairGenerator().GetSparseCountFingerprint(m) for m in mols],
        "RDK": [gen.GetRDKitFPGenerator(fpSize=2048).GetFingerprint(m) for m in mols],
    }


def pair_scores(fps, pairs, name):
    from rdkit import DataStructs

    fun = {
        "TT": DataStructs.KulczynskiSimilarity,
        "FM": DataStructs.TanimotoSimilarity,
        "Morgan": DataStructs.TanimotoSimilarity,
        "RDK": DataStructs.TanimotoSimilarity,
    }
    if name != "AP":
        return np.asarray([fun[name](fps[i], fps[j]) for i, j in pairs])
    rows = [fp.GetNonzeroElements() for fp in fps]
    norm = [np.sqrt(sum(v * v for v in r.values())) for r in rows]
    return np.asarray(
        [
            sum(v * rows[j].get(k, 0) for k, v in rows[i].items()) / (norm[i] * norm[j])
            if norm[i] * norm[j]
            else 0.0
            for i, j in pairs
        ]
    )


def independent_triples(fps, atoms, maximum=256):
    from rdkit import DataStructs

    rng = np.random.default_rng(20261021)
    atoms = np.asarray(atoms)
    used, triples = set(), []
    for i in rng.permutation(len(fps)):
        i = int(i)
        if i in used:
            continue
        scores = np.asarray(DataStructs.BulkTanimotoSimilarity(fps[i], fps))
        ratio = np.minimum(atoms[i], atoms) / np.maximum(atoms[i], atoms)
        positive = [
            int(j) for j in np.flatnonzero((scores >= 0.7) & (ratio >= 0.75)) if j != i and j not in used
        ]
        if not positive:
            continue
        j = int(rng.choice(positive))
        control = [
            int(k)
            for k in np.flatnonzero((scores <= 0.2) & (np.abs(atoms - atoms[j]) <= max(3, 0.2 * atoms[j])))
            if k not in used and k not in (i, j)
        ]
        if not control:
            continue
        k = int(rng.choice(control))
        used.update((i, j, k))
        triples.append(
            dict(
                anchor=i,
                positive=j,
                control=k,
                positive_chemical=float(scores[j]),
                control_chemical=float(scores[k]),
            )
        )
        if len(triples) == maximum:
            break
    assert triples, "No independent structure pairs; do not invent or relax thresholds"
    return triples


def effective_rank(vectors):
    x = np.asarray(vectors, dtype=np.float64)
    x = x - x.mean(axis=0)
    values = np.linalg.eigvalsh(x.T @ x / max(len(x) - 1, 1)).clip(min=0)
    total = values.sum()
    if total <= 1e-20:
        return dict(effective_rank=0.0, variance=0.0, largest_variance_fraction=0.0)
    p = values[values > 0] / total
    return dict(
        effective_rank=float(np.exp(-(p * np.log(p)).sum())),
        variance=float(total),
        largest_variance_fraction=float(p.max()),
    )


def build_pool(data, legacy, bbbp):
    seen_smiles, seen_keys, seen_connections = legacy
    vocab, tokenizer = vocabulary(), load_smirk_tokenizer()
    files = reference("panels.json")["geometry_inputs"]
    pool, exclusions = {}, Counter()
    with rdBase.BlockLogs():
        for name in ("FreeSolv", "Lipophilicity", "BBBP", "ClinTox", "Tox21"):
            path = bbbp if name == "BBBP" else data / name / "evaluation.csv"
            verify(path, files[name])
            frame = pd.read_csv(path, usecols=["SMILES", "inchikey", "source_row"])
            for row in frame.itertuples(index=False):
                mol = Chem.MolFromSmiles(row.SMILES)
                require(mol is not None, "Invalid molecule in prepared cohort")
                smiles, key = Chem.MolToSmiles(mol), Chem.MolToInchiKey(mol)
                require(smiles == row.SMILES and key == row.inchikey, "Stored molecular identity mismatch")
                if is_seen(smiles, key, seen_smiles, seen_keys, seen_connections):
                    exclusions["pretraining_overlap"] += 1
                    continue
                if len(Chem.GetMolFrags(mol)) != 1 or mol.GetNumHeavyAtoms() < 8:
                    exclusions["disconnected_or_under_8_heavy_atoms"] += 1
                    continue
                tokens = tokenize_smiles(smiles, "smirk", smirk=tokenizer)
                require(
                    0 < len(tokens) <= 1024 and not (set(tokens) - vocab.token_to_id.keys()),
                    "Invalid token sequence",
                )
                connection = key.split("-")[0]
                if connection in pool:
                    exclusions["duplicate_connectivity"] += 1
                    pool[connection]["sources"].append({"dataset": name, "row": int(row.source_row)})
                    continue
                pool[connection] = {
                    "smiles": smiles,
                    "inchikey": key,
                    "heavy_atoms": mol.GetNumHeavyAtoms(),
                    "token_length": len(tokens),
                    "sources": [{"dataset": name, "row": int(row.source_row)}],
                }
    molecules = [pool[k] for k in sorted(pool)]
    require(
        not exclusions["pretraining_overlap"], "Pretraining leakage found in supposedly held-out inputs"
    )

    return molecules


def build_triples(molecules):
    generators = {
        "tt_kulczynski": G.GetTopologicalTorsionGenerator(fpSize=2048, countSimulation=True),
        "morgan_tanimoto": G.GetMorganGenerator(fpSize=2048, radius=2, countSimulation=False),
    }
    fingerprints = {name: [] for name in METHODS}
    for record in molecules:
        mol = Chem.MolFromSmiles(record["smiles"])
        for name, generator in generators.items():
            fp = generator.GetFingerprint(mol)
            require(fp.GetNumOnBits() > 0, "Empty fingerprint")
            fingerprints[name].append(fp)
    pairs, selection = {}, {}
    for method in METHODS:
        pairs[method], selection[method] = select_pairs(
            fingerprints, [r["heavy_atoms"] for r in molecules], method
        )
        require(
            len(pairs[method]) >= 100,
            f"Insufficient prespecified pairs for {method}; do not lower threshold after inference",
        )
        print(f"{method}: {len(pairs[method])} matched triples", flush=True)

    return pairs


def select_enumerations(pool, legacy):
    seen_smiles, seen_keys, connections = legacy
    vocab, tokenizer = vocabulary(), load_smirk_tokenizer()

    def encode(smiles):
        tokens = tokenize_smiles(smiles, "smirk", smirk=tokenizer)
        if set(tokens) - vocab.token_to_id.keys():
            return []
        return [vocab.token_to_id[token] for token in tokens]

    rng = np.random.default_rng(RANDOM_SEED)
    chosen, exclusions = [], Counter()
    with rdBase.BlockLogs():
        for index in rng.permutation(len(pool)).tolist():
            record = pool[index]
            canonical, key = record["smiles"], record["inchikey"]
            require(
                canonical not in seen_smiles
                and key not in seen_keys
                and key.split("-")[0] not in connections,
                "Pretraining overlap",
            )
            mol = Chem.MolFromSmiles(canonical)
            candidates = Chem.MolToRandomSmilesVect(
                mol, CANDIDATES, randomSeed=RANDOM_SEED + index, isomericSmiles=True
            )
            selected = select_views(canonical, key, candidates, encode)
            if selected is None:
                exclusions["fewer_than_8_unique_valid_token_sequences"] += 1
                continue
            smiles, token_ids = selected
            require(smiles[0] == canonical, "Canonical view excluded")
            chosen.append(
                {
                    "pool_index": index,
                    "inchikey": key,
                    "sources": record["sources"],
                    "smiles": smiles,
                    "token_ids": token_ids,
                }
            )
            if len(chosen) == COUNT:
                break
    require(len(chosen) == COUNT, "Too few eligible molecules; do not relax rules after inference")
    order = rng.permutation(COUNT)
    controls = np.empty(COUNT, dtype=int)
    controls[order] = np.roll(order, -1)

    return chosen, controls.tolist()


def chemical_panels(output, pool, pairs):
    mols = [Chem.MolFromSmiles(r["smiles"]) for r in pool]
    fps = get_fingerprints(mols)
    pairs["rdk_path_independent"] = independent_triples(fps["RDK"], [m.GetNumHeavyAtoms() for m in mols])
    rng = np.random.default_rng(20261021)
    pair_set = set()
    while len(pair_set) < 20000:
        i, j = sorted(rng.choice(len(mols), 2, replace=False).tolist())
        pair_set.add((i, j))
    random_pairs = np.asarray(sorted(pair_set))
    np.savez_compressed(
        output / "chemical_pairs.npz",
        pairs=random_pairs,
        **{key: pair_scores(val, random_pairs, key) for key, val in fps.items()},
    )

    return pairs


def describe(arm, output, panels, h, z, weight_hash):
    inv = panels["invariance"]
    geo = panels["geometry"]
    chem = np.load(output.parent / "chemical_pairs.npz")
    result = dict(arm=arm, weight_sha256=weight_hash, spaces={})
    for space, vectors in (("encoder", h), ("projection", z)):
        rows = vectors[geo["indices"]]
        norms = np.linalg.norm(rows, axis=1, keepdims=True)
        assert (norms > 1e-12).all()
        normalized = rows.astype(np.float64) / norms
        q = chem["pairs"]
        cosines = np.einsum("ij,ij->i", normalized[q[:, 0]], normalized[q[:, 1]])
        correlations = {}
        for key in (*FINGERPRINTS, "RDK"):
            r = float(spearmanr(cosines, chem[key]).statistic)
            correlations[key] = r if np.isfinite(r) else None
        inv_result, inv_scores = invariance_metrics(vectors[np.asarray(inv["indices"])], inv["controls"])
        np.savez_compressed(output / (space + "_invariance.npz"), **inv_scores)
        geometric = {}
        for name, triples in geo["triples"].items():
            report, positive, control = geometry_metrics(rows, triples)
            geometric[name] = dict(**report, pairs=len(triples))
            np.savez_compressed(output / (space + "_" + name + ".npz"), positive=positive, control=control)
        result["spaces"][space] = dict(
            invariance=inv_result,
            geometry=geometric,
            spectral=effective_rank(rows),
            random_pair_cosine=float(cosines.mean()),
            teacher_and_independent_spearman=correlations,
        )
    write(output / "results.json", result)


def check(key, value):
    digest = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    require(digest == reference("panels.json")[key], f"Archived {key} mismatch: {digest}")


def prepare(data, raw, legacy_path, output, corpus):
    from .overlap import scan

    output.mkdir(parents=True, exist_ok=False)
    legacy = load_legacy(legacy_path)
    # BBBP contributed to this unlabeled structural pool, not to the transfer benchmark.
    bbbp = raw / "BBBP" / "BBBP.csv"
    item = next(d for d in reference("exclusions.json")["datasets"] if d["name"] == "BBBP")
    verify(bbbp, item["files"][0]["sha256"])
    table, _ = prepare_small(bbbp, "BBBP", ["p_np"], "classification", legacy)
    table.to_csv(output / "BBBP.csv", index=False, lineterminator="\r\n")
    pool = build_pool(data, legacy, output / "BBBP.csv")
    check("molecules", pool)
    pairs = build_triples(pool)
    check("tt_morgan_triples", pairs)
    inv, controls = select_enumerations(pool, legacy)
    check("enumerations", inv)
    check("controls", controls)
    if corpus:
        matches = scan(corpus, {r["smiles"]: r["inchikey"] for r in pool})
        require(not any(matches), "Pretraining overlap")
    triples = chemical_panels(output, pool, pairs)
    sequences = tokenize([r["smiles"] for r in pool], canonical=False)
    ids = []
    for row in inv:
        rest = row["token_ids"][1:]
        ids.append([row["pool_index"], *range(len(sequences), len(sequences) + len(rest))])
        sequences.extend(rest)
    write(
        output / "panels.json",
        dict(
            geometry=dict(indices=list(range(len(pool))), triples=triples),
            invariance=dict(indices=ids, controls=controls),
            pool=pool,
            sequences=sequences,
            overlap_rechecked=bool(corpus),
            chemical_sha256=sha256(output / "chemical_pairs.npz"),
        ),
    )


def retrieve(rows, pool, output):
    require(len(set(r["inchikey"][:14] for r in pool)) == len(pool), "Duplicate connectivity")
    x = rows.astype(np.float64)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    mols = [Chem.MolFromSmiles(r["smiles"]) for r in pool]
    eligible = [
        i for i, m in enumerate(mols) if 12 <= m.GetNumHeavyAtoms() <= 32 and len(Chem.GetMolFrags(m)) == 1
    ]
    queries = np.random.default_rng(20261027).choice(eligible, min(1024, len(eligible)), replace=False)
    fps = G.GetRDKitFPGenerator(fpSize=2048).GetFingerprints(mols)
    for q, digest in reference("panels.json")["query_inchikey_sha256"].items():
        require(
            int(q) in queries and hashlib.sha256(pool[int(q)]["inchikey"].encode()).hexdigest() == digest,
            "Illustrative query has changed",
        )
    with (output / "retrieval.csv").open("w", newline="", encoding="utf8") as f:
        out = csv.writer(f)
        out.writerow(["query", "rank", "neighbor", "cosine", "rdk_tanimoto"])
        for start in range(0, len(queries), 64):
            ids = queries[start : start + 64]
            for query, values in zip(ids, x[ids] @ x.T, strict=True):
                values[query] = -np.inf
                best = np.lexsort((np.arange(len(pool)), -values))[:10]
                for rank, j in enumerate(best, 1):
                    out.writerow(
                        [query, rank, j, values[j], DataStructs.TanimotoSimilarity(fps[query], fps[j])]
                    )


def infer(folder, arm, checkpoint, device):
    from .encode import state_digest

    panels = json.loads((folder / "panels.json").read_bytes())
    check("molecules", panels["pool"])
    verify(folder / "chemical_pairs.npz", panels["chemical_sha256"])
    model = get_encoder(arm, checkpoint, projection=True)
    output = folder / arm
    output.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    h, z = embed(model, panels["sequences"], device, projection=True)
    np.save(output / "encoder.npy", h)
    np.save(output / "projection.npy", z)
    describe(arm, output, panels, h, z, sha256(checkpoint) if checkpoint else state_digest(model))
    retrieve(h[panels["geometry"]["indices"]], panels["pool"], output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    s = parser.add_subparsers(dest="stage", required=True)
    prep = s.add_parser("prepare")
    for name in ["raw", "data", "legacy", "output"]:
        prep.add_argument("--" + name, type=Path, required=True)
    prep.add_argument(
        "--corpus", type=Path, help="Repeat 5M overlap audit; otherwise verify panel digests only"
    )
    run = s.add_parser("infer")
    run.add_argument("arm", choices=(*ARMS, "R"))
    run.add_argument("--output", required=True, type=Path)
    run.add_argument("--checkpoint", type=Path)
    run.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    if args.stage == "prepare":
        prepare(args.data, args.raw, args.legacy, args.output, args.corpus)
    else:
        infer(args.output, args.arm, args.checkpoint, args.device)


if __name__ == "__main__":
    main()
