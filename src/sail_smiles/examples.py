"""Recreate the outcome-conditioned screens behind Fig. 7; these are not efficacy tests."""

import argparse
import csv
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFMCS

from .ace import COHORTS, MODELS, load
from .files import atomic_json
from .protocol import CUTOFFS, SEEDS

# Zero-based source rows, not positions in the filtered arrays (Table S14c).
PANELS = {
    "7a": ("CHEMBL238_Ki", 105, 106),
    "7b": ("CHEMBL287_Ki", 634, 607),
    "7c": ("CHEMBL237_Ki", 1457, 1447),
}


def candidates(name, data, runs):
    rows, splits, pairs, y, flags = load(data / name)
    test = np.asarray(splits["42"]["test"])
    predictions = {a: np.full((len(y), len(SEEDS)), np.nan) for a in MODELS}
    for arm in MODELS:
        for k, seed in enumerate(SEEDS):
            path = runs / name / f"{arm}-lora" / str(seed) / f"seed_{seed}.predictions.npz"
            with np.load(path, allow_pickle=False) as r:
                if (
                    not np.array_equal(r["indices"], test)
                    or not np.array_equal(test, splits[str(seed)]["test"])
                    or not np.allclose(y[test], r["labels"][:, 0], rtol=1e-6)
                    or not np.isfinite(r["predictions"]).all()
                ):
                    raise ValueError(f"Prediction mismatch: {arm}, {name}, {seed}")
                predictions[arm][test, k] = r["predictions"][:, 0]
    for row in pairs[np.isin(pairs[:, 0], test) & np.isin(pairs[:, 1], test)]:
        i, j = sorted(map(int, row[:2]), key=lambda idx: y[idx])
        gap = float(y[j] - y[i])
        item = dict(
            dataset=name,
            i=i,
            j=j,
            source_row_low=rows[i]["source_row"],
            source_row_high=rows[j]["source_row"],
            smiles_low=rows[i]["smiles"],
            smiles_high=rows[j]["smiles"],
            gap=gap,
            tt=row[2],
            ace_similarity=row[4],
            mean_heavy_atoms=row[5],
            size_ratio=row[6],
            both_noncliff=not (flags[i] or flags[j]),
        )
        for arm, v in predictions.items():
            delta = v[j] - v[i]
            item.update({f"{arm}_delta_{s}": float(d) for s, d in zip(SEEDS, delta, strict=True)})
            item[f"{arm}_delta_mean"] = float(delta.mean())
            item[f"{arm}_delta_sd"] = float(delta.std(ddof=1))
        yield item


def shortlist(rows):
    if not rows:
        return []
    target = float(np.median([r["gap"] for r in rows]))
    rank = sorted(rows, key=lambda r: (abs(r["gap"] - target), r["dataset"], r["i"], r["j"]))[:100]

    def key(r):
        mols = [Chem.MolFromSmiles(r["smiles_" + s]) for s in ("low", "high")]
        mcs = rdFMCS.FindMCS(
            mols,
            timeout=2,
            atomCompare=rdFMCS.AtomCompare.CompareElements,
            bondCompare=rdFMCS.BondCompare.CompareOrderExact,
            ringMatchesRingOnly=True,
            completeRingsOnly=True,
            matchValences=True,
        )
        unmatched = sum(m.GetNumHeavyAtoms() for m in mols) - 2 * mcs.numAtoms
        return mcs.canceled, unmatched, abs(r["gap"] - target), r["dataset"]

    return sorted(rank, key=key)[:30]


def screens(rows):
    groups = {k: [] for k in PANELS}
    base = 0
    for r in rows:
        if (
            r["tt"] < CUTOFFS["TT"]
            or r["ace_similarity"] < 0.9
            or r["size_ratio"] < 0.8
            or not 10 <= r["mean_heavy_atoms"] <= 40
        ):
            continue
        gap = r["gap"]
        smooth = r["both_noncliff"] and gap <= 0.3
        err = {a: np.abs([r[f"{a}_delta_{s}"] - gap for s in SEEDS]) for a in MODELS}
        mae = {a: x.mean() for a, x in err.items()}
        if r["dataset"].endswith("_Ki") and r["mean_heavy_atoms"] <= 36:
            base += 1
            if smooth:
                groups["7a"].append(r)
            if (
                1 < gap <= 3
                and (err["C"] < err["A"]).all()
                and mae["C"] < 0.6
                and mae["A"] - mae["C"] > 0.35
            ):
                groups["7b"].append(r)
        if (
            (smooth or gap > 1)
            and mae["C"] <= (0.2 if smooth else 0.5)
            and all((err["C"] < err[a]).all() and mae[a] - mae["C"] >= 0.1 for a in "AHS")
        ):
            groups["7c"].append(r)
    return base, groups


def identity(r):
    return r["dataset"], r["source_row_low"], r["source_row_high"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ["data", "runs", "output"]:
        p.add_argument("--" + flag, type=Path, required=True)
    args = p.parse_args()
    rows = [r for name in COHORTS for r in candidates(name, args.data, args.runs)]
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "all_pairs.csv").open("x", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    base, groups = screens(rows)
    result = {"test_pairs": len(rows), "base_7ab": base, "panels": {}}
    for panel, subset in groups.items():
        candidates_for_review = subset if panel == "7c" else shortlist(subset)
        ids = [identity(r) for r in candidates_for_review]
        # Always report the original illustrations, even when a rerun changes the screen.
        original = next(r for r in rows if identity(r) == PANELS[panel])
        result["panels"][panel] = dict(
            eligible=len(subset),
            review_list=ids,
            in_review_list=PANELS[panel] in ids,
            original_example=original,
        )
    atomic_json(args.output / "examples.json", result)


if __name__ == "__main__":
    main()
