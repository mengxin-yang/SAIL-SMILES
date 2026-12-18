"""Assemble seed tables from the local CLI output tree. Never fill missing runs."""

import argparse
import csv
import json
from pathlib import Path
from statistics import mean

from check import (
    ACE_MODES,
    ARM_MODES,
    COHORTS,
    CONFIG,
    CURVE_MODES,
    CURVES,
    DATASETS,
    DIRECTION,
    FRACTIONS,
    METRICS,
    SEEDS,
    SUBSETS,
)

BUDGETS = json.loads((CONFIG / "budgets.json").read_bytes())


def read(path):
    return json.loads(path.read_bytes())


def save(output, name, records):
    with (output / f"{name}.csv").open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def triplet(runs, name, percent, arm, mode):
    spec = DATASETS[name]
    classical = mode == "Morgan"
    group = arm if classical else arm + "-" + ("full" if arm == "G" else mode.lower())
    values = {}
    for col in SEEDS:
        seed = col.removeprefix("seed_")
        folder = runs / name / str(percent) / group / seed
        result = read(folder / "result.json")
        stored_mode = "classical" if classical else mode.lower()
        if (result["model"], result["mode"], result["seed"], result["metric"]) != (
            arm,
            stored_mode,
            int(seed),
            spec["metric"],
        ):
            raise ValueError(f"Incorrect run in {folder}")
        expected = dict(spec["splits"][seed]["sha256"])
        if percent != 100:
            expected["train"] = BUDGETS[name][seed][str(percent)]
        config = read(folder / ("selection.json" if classical else "config.json"))
        if config["split_sha256"] != expected or result["test"][spec["metric"]] != result["score"]:
            raise ValueError(f"Misaligned split or score: {folder}")
        values[col] = result["score"]
    return values


def transfer(runs, output):
    rows = []
    for name, spec in DATASETS.items():
        for arm, mode in ARM_MODES:
            rows.append(
                dict(
                    dataset=name,
                    metric=METRICS[spec["metric"]],
                    better="Higher" if DIRECTION[name] > 0 else "Lower",
                    arm=arm,
                    mode=mode,
                    **triplet(runs, name, 100, arm, mode),
                )
            )
    save(output, "transfer", rows)


def curves(runs, output, controls=False):
    rows = []
    for name in CURVES:
        spec = DATASETS[name]
        for p in [10] if controls else FRACTIONS:
            for arm, mode in [(a, "Full") for a in "ACHS"] if controls else CURVE_MODES:
                n = spec["splits"]["42"]["counts"]["train"] * p // 100
                rows.append(
                    dict(
                        dataset=name,
                        fraction=p / 100,
                        train_n=n,
                        metric=METRICS[spec["metric"]],
                        arm=arm,
                        mode=mode,
                        **triplet(runs, name, p, arm, mode),
                    )
                )
    save(output, "controls" if controls else "curves", rows)


def activity(runs, output, fingerprints=False):
    rows, macro, paired = [], [], []
    modes = [(a, "Ridge") for a in ("TT", "FM", "Morgan", "AP")] if fingerprints else ACE_MODES
    for arm, mode in modes:
        for name in COHORTS:
            by_seed = {}
            for col in SEEDS:
                seed = col.removeprefix("seed_")
                path = runs / name / f"{arm}-{mode.lower()}" / seed / "boundary.json"
                item = read(path)
                if (item["arm"], item["mode"], item["cohort"], item["seed"]) != (
                    arm,
                    mode.lower(),
                    name,
                    int(seed),
                ) or item["test_sha256"] != COHORTS[name]["splits"][seed]["test"]:
                    raise ValueError(f"Misaligned activity cohort: {path}")
                by_seed[col] = item
            for subset in SUBSETS:
                groups = {c: v["groups"][subset.lower()] for c, v in by_seed.items()}
                sizes = {g["n"] for g in groups.values()}
                if len(sizes) != 1 or 0 in sizes:
                    raise ValueError(f"Inconsistent or empty {subset} subset in {name}")
                rows.append(
                    dict(
                        cohort=name,
                        subset=subset,
                        test_n=sizes.pop(),
                        arm=arm,
                        mode=mode,
                        **{c: v["rmse"] for c, v in groups.items()},
                    )
                )
            if mode == "Ridge" and not fingerprints:
                for group in by_seed["seed_42"]["pair_errors"]:
                    values = {k: x["pair_errors"][group] for k, x in by_seed.items()}
                    counts = {v["n"] for v in values.values()}
                    if len(counts) != 1:
                        raise ValueError("Pair set changed across seeds")
                    if (n := counts.pop()) > 0:
                        paired.append(
                            dict(
                                cohort=name,
                                subset=group,
                                pairs=n,
                                arm=arm,
                                **{k: v["rmse"] for k, v in values.items()},
                            )
                        )
        for subset in SUBSETS:
            selection = [r for r in rows if (r["arm"], r["mode"], r["subset"]) == (arm, mode, subset)]
            macro.append(
                dict(
                    subset=subset,
                    arm=arm,
                    mode=mode,
                    cohorts=len(selection),
                    entries=sum(v["test_n"] for v in selection),
                    **{k: mean(r[k] for r in selection) for k in SEEDS},
                )
            )
    if fingerprints:
        save(output, "fingerprint_cohorts", rows)
        save(output, "fingerprint_macro", macro)
        return
    save(output, "moleculeace", rows)
    save(output, "macro", macro)
    save(output, "pairwise", paired)
    aggregate = []
    for arm, subset in sorted({(r["arm"], r["subset"]) for r in paired}):
        group = [r for r in paired if r["arm"] == arm and r["subset"] == subset]
        aggregate.append(
            dict(
                arm=arm,
                subset=subset,
                pairs=sum(r["pairs"] for r in group),
                cohorts=len(group),
                rmse=mean(mean(v[k] for k in SEEDS) for v in group),
            )
        )
    save(output, "pairwise_macro", aggregate)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["transfer", "curves", "controls", "ace", "ace-fingerprints"])
    p.add_argument("runs", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "transfer":
        transfer(args.runs, args.output)
    elif args.stage in ("ace", "ace-fingerprints"):
        activity(args.runs, args.output, args.stage == "ace-fingerprints")
    else:
        curves(args.runs, args.output, args.stage == "controls")
