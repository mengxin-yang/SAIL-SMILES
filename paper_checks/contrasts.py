"""Generate paired, unrounded comparison inputs for Figs. 2, 3, 8, 9, S2, S3."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean

from check import CURVES, DIRECTION, FRACTIONS, PRIORS, SEEDS, summarize
from collect import save

MATCHED = ("BA", "HA", "CB", "CH", "CA", "CS", "SH", "SA", "DC", "EC", "FC")


def paired(values, reference, d):
    return [DIRECTION[d] * (x - y) for x, y in zip(values, reference, strict=True)]


def counts(values):
    outcomes = Counter((x > 0) - (x < 0) for x in values)
    return dict(better=outcomes[1], tied=outcomes[0], worse=outcomes[-1])


def contrasts(transfer, curves, output):
    matched = []
    contrasts = []
    wins = []
    for mode in ("LoRA", "Full"):
        for a, b in MATCHED:
            all_seeds = []
            by_dataset = []
            for d in DIRECTION:
                delta = paired(transfer[d, a, mode], transfer[d, b, mode], d)
                matched.append(
                    dict(
                        dataset=d,
                        mode=mode,
                        model=a,
                        reference=b,
                        **dict(zip(SEEDS, delta)),
                        mean_gain=mean(delta),
                    )
                )
                by_dataset.append(mean(delta))
                all_seeds.extend(delta)
            for unit, values in (("dataset", by_dataset), ("seed_pair", all_seeds)):
                contrasts.append(dict(model=a, reference=b, mode=mode, unit=unit, **counts(values)))
    save(output, "matched_gains", matched)
    save(output, "matched_counts", contrasts)
    gains = []
    for d in DIRECTION:
        row = dict(dataset=d)
        for mode, b, ref_mode in (
            ("LoRA", "A", "LoRA"),
            ("Full", "A", "Full"),
            ("LoRA", "G", "Scratch"),
            ("Full", "G", "Scratch"),
            ("Full", "self", "LoRA"),
        ):
            n = 0
            for a in PRIORS:
                ref = a if b == "self" else b
                delta = paired(transfer[d, a, mode], transfer[d, ref, ref_mode], d)
                gains.append(
                    dict(
                        dataset=d,
                        model=a,
                        mode=mode,
                        reference=ref,
                        reference_mode=ref_mode,
                        **dict(zip(SEEDS, delta)),
                        mean_gain=mean(delta),
                    )
                )
                n += mean(delta) > 0
            row[f"{mode}_vs_{b}_{ref_mode}"] = n
        wins.append(row)
    save(output, "adaptation_gains", gains)
    save(output, "adaptation_counts", wins)

    learning = []
    fractions = []
    totals = []
    for d in CURVES:
        summary = Counter()
        for p in FRACTIONS:
            baselines = [mean(curves[d, p, a, "Morgan"]) for a in ("LINEAR", "RF", "ET", "SVM")]
            fractions.append(
                dict(dataset=d, percent=p, morgan_min=min(baselines), morgan_max=max(baselines))
            )
            for a in PRIORS:
                full, low = (curves[d, p, a, m] for m in ("Full", "LoRA"))
                g = curves[d, p, "G", "Scratch"]
                for key, x, y in (
                    ("full_vs_a", full, curves[d, p, "A", "Full"]),
                    ("full_vs_g", full, g),
                    ("lora_vs_g", low, g),
                    ("full_vs_lora", full, low),
                ):
                    delta = paired(x, y, d)
                    learning.append(
                        dict(
                            dataset=d,
                            percent=p,
                            model=a,
                            contrast=key,
                            **dict(zip(SEEDS, delta)),
                            mean_gain=mean(delta),
                        )
                    )
                    summary[key] += mean(delta) > 0
        totals.append(dict(dataset=d, **summary))
    save(output, "curve_gains", learning)
    save(output, "curve_counts", totals)
    save(output, "morgan_range", fractions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    _, values = summarize(args.folder)
    args.output.mkdir(parents=True, exist_ok=False)
    contrasts(values["transfer"], values["curves"], args.output)
