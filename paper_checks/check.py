"""Recalculate selected figures from four *external* seed-level CSVs. Standard library only."""

import argparse
import csv
import hashlib
import itertools
import json
import math
from pathlib import Path
from statistics import mean, stdev

ROOT = Path(__file__).resolve().parent
CONFIG = ROOT.parent / "src" / "sail_smiles" / "resources"
DATASETS = json.loads((CONFIG / "transfer.json").read_bytes())["datasets"]
COHORTS = json.loads((CONFIG / "ace.json").read_bytes())
SEEDS = ("seed_42", "seed_43", "seed_44")
ARM_MODES = [*itertools.product("ABCDEFHS", ("LoRA", "Full")), ("G", "Scratch")]
PRIORS = "CDEF"
CURVE_MODES = [(a, m) for a, m in ARM_MODES if a in "CDEFG" or (a, m) == ("A", "Full")]
CURVE_MODES += [(a, "Morgan") for a in ("RF", "ET", "SVM", "LINEAR")]
ACE_MODES = list(itertools.product("ACHS", ("Ridge", "LoRA")))
SUBSETS = ("All", "Cliff", "Noncliff")
CURVES = ("FreeSolv", "ESOL", "Lipophilicity", "BACE", "Tox21")
FRACTIONS = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100)
METRICS = {"prc_auc": "PRC-AUC", "roc_auc": "ROC-AUC", "rmse": "RMSE", "standardized_mae": "Std. MAE"}
DIRECTION = {n: (1 if d["task"] == "classification" else -1) for n, d in DATASETS.items()}


def read_scores(folder, name, keys, expected):
    scores, rows = {}, {}
    with (folder / f"{name}.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if name == "curves":
                p = float(r["fraction"]) * 100
                if not math.isclose(p, round(p), abs_tol=1e-10):
                    raise ValueError("Expected fractions between 0.05 and 1")
                r["fraction"] = round(p)
            key = tuple(r[k] for k in keys.split())
            v = tuple(float(r[s]) for s in SEEDS)
            if (
                key in scores
                or not all(math.isfinite(x) and x >= 0 for x in v)
                or (r.get("metric", "").endswith("AUC") and max(v) > 1)
            ):
                raise ValueError(f"Invalid {name} record: {key}")
            if name in ("transfer", "curves"):
                d = r["dataset"]
                if r["metric"] != METRICS[DATASETS[d]["metric"]]:
                    raise ValueError(f"Metric mismatch: {key}")
                if name == "transfer" and r["better"] != ("Higher" if DIRECTION[d] > 0 else "Lower"):
                    raise ValueError(f"Metric direction mismatch: {key}")
                if name == "curves":
                    n = {
                        int(s["counts"]["train"] * r["fraction"] / 100)
                        for s in DATASETS[d]["splits"].values()
                    }
                    if {int(r["train_n"])} != n:
                        raise ValueError(f"Training count mismatch: {key}")
            scores[key] = v
            rows[key] = r
    missing = set(expected) ^ set(scores)
    if missing:
        raise ValueError(f"{name}: unexpected or missing keys: {sorted(missing)[:5]}")
    return scores, rows


def keys(prefixes, settings):
    return [(*prefix, *setting) for prefix in prefixes for setting in settings]


def summarize(folder):
    transfer, _ = read_scores(
        folder, "transfer", "dataset arm mode", keys(itertools.product(DATASETS), ARM_MODES)
    )
    curves, _ = read_scores(
        folder,
        "curves",
        "dataset fraction arm mode",
        keys(itertools.product(CURVES, FRACTIONS), CURVE_MODES),
    )
    ace, observations = read_scores(
        folder,
        "moleculeace",
        "cohort subset arm mode",
        keys(itertools.product(COHORTS, SUBSETS), ACE_MODES),
    )
    macro, totals = read_scores(
        folder, "macro", "subset arm mode", keys(itertools.product(SUBSETS), ACE_MODES)
    )

    for (d, p, a, m), v in curves.items():
        if p == 100 and m != "Morgan" and any(abs(x - y) > 1e-12 for x, y in zip(v, transfer[d, a, m])):
            raise ValueError(f"Inconsistent 100% run for {d}, {a}, {m}")
    for key, reported in macro.items():
        entries = {c: int(observations[c, *key]["test_n"]) for c in COHORTS}
        if (
            min(entries.values()) < 1
            or sum(entries.values()) != int(totals[key]["entries"])
            or int(totals[key]["cohorts"]) != len(COHORTS)
        ):
            raise ValueError(f"Cohort counts differ for {key}")
        for values, score in zip(zip(*(ace[c, *key] for c in COHORTS)), reported):
            if abs(mean(values) - score) > 1e-12:
                raise ValueError(f"Equal-cohort mean mismatch: {key}")
    for cohort in COHORTS:
        counts = {
            tuple(int(observations[cohort, s, a, m]["test_n"]) for s in SUBSETS) for a, m in ACE_MODES
        }
        if len(counts) != 1:
            raise ValueError(f"Non-paired groups: {cohort}")
        n, cliff, other = counts.pop()
        if cliff + other != n:
            raise ValueError(f"Incorrect subset sizes: {cohort}")

    def wins(a, b, m="LoRA", other=None):
        ref = other or ("Scratch" if b == "G" else m)
        return {
            d
            for d, sgn in DIRECTION.items()
            if sgn * (mean(transfer[d, a, m]) - mean(transfer[d, b, ref])) > 0
        }

    weaker, stronger = wins("A", "H"), wins("C", "B")
    stats = {
        "Fig 2 | C,D,E,F over A (LoRA)": [len(wins(a, "A")) for a in PRIORS],
        "Fig 3 | A>H, C>B, intersection, C>H, C>S": list(
            map(len, (weaker, stronger, weaker & stronger, wins("C", "H"), wins("C", "S")))
        ),
        "Fig 3 | C>S paired seed wins": sum(
            sign * (c - s) > 0
            for d, sign in DIRECTION.items()
            for c, s in zip(transfer[d, "C", "LoRA"], transfer[d, "S", "LoRA"])
        ),
        "Fig 6 | cliff RMSE (A, C; LoRA)": [round(mean(macro["Cliff", a, "LoRA"]), 4) for a in "AC"],
        "Fig 6 | C>A on cliff compounds": sum(
            mean(ace[c, "Cliff", "C", "LoRA"]) < mean(ace[c, "Cliff", "A", "LoRA"]) for c in COHORTS
        ),
        "Fig 8 | Full>LoRA; LoRA/Full>G; LoRA/Full>A": [
            sum(len(wins(a, a, "Full", "LoRA")) for a in PRIORS)
        ]
        + [sum(len(wins(a, b, m)) for a in PRIORS) for b in ("G", "A") for m in ("LoRA", "Full")],
    }
    for ref, mode in [("A", "Full"), ("G", "Scratch")]:
        results = [
            sum(
                DIRECTION[d] * (mean(curves[d, p, a, "Full"]) - mean(curves[d, p, ref, mode])) > 0
                for p in FRACTIONS
                for a in PRIORS
            )
            for d in CURVES
        ]
        stats[f"Fig 9 | Full>{ref}, by dataset, then total"] = results + [sum(results)]
    settings = itertools.product(CURVES, FRACTIONS, PRIORS)
    gaps = [
        (
            DIRECTION[d] * (mean(curves[d, p, a, "LoRA"]) - mean(curves[d, p, "G", "Scratch"])),
            DIRECTION[d] * (mean(curves[d, p, a, "Full"]) - mean(curves[d, p, a, "LoRA"])),
        )
        for d, p, a in settings
    ]
    stats["Fig S2 | LoRA>G"] = sum(x > 0 for x, _ in gaps)
    stats["Fig S3 | Full>LoRA"] = sum(y > 0 for _, y in gaps)
    return stats, dict(transfer=transfer, curves=curves, moleculeace=ace, macro=macro)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "--reference", action="store_true", help="Compare with the original numerical receipts"
    )
    parser.add_argument(
        "--output", type=Path, help="New directory for local means, sample SDs and summaries"
    )
    args = parser.parse_args()
    stats, data = summarize(args.folder)
    for name, value in stats.items():
        print(name, value)
    if args.reference:
        reference = json.loads((ROOT / "checksums.json").read_bytes())
        for name, table in data.items():
            normalized = [[list(k), [format(x, ".12g") for x in table[k]]] for k in sorted(table)]
            if digest(normalized) != reference[name]:
                raise ValueError(f"{name}: seed values differ from reference")
        if digest(stats) != reference["summary"]:
            raise ValueError("Summary digest differs from reference")
        print("Reference checks passed.")
    if args.output:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "statistics.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf8")
        for name, table in data.items():
            with (args.output / f"{name}_summary.csv").open("x", encoding="utf8", newline="") as f:
                w = csv.writer(f)
                fields = {
                    "transfer": ["dataset"],
                    "curves": ["dataset", "percent"],
                    "moleculeace": ["cohort", "subset"],
                    "macro": ["subset"],
                }[name]
                w.writerow([*fields, "arm", "mode", "mean", "sample_sd"])
                for key, v in sorted(table.items()):
                    w.writerow([*key, mean(v), stdev(v)])


if __name__ == "__main__":
    main()
