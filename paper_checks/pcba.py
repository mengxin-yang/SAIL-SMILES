"""Table S7b: score the same saved probabilities twice. No refitting or re-selection."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np
from check import ARM_MODES, DATASETS, SEEDS, digest
from collect import triplet
from sklearn.metrics import auc, average_precision_score, precision_recall_curve


def score(labels, mask, prediction):
    if labels.shape != mask.shape or labels.shape != prediction.shape or mask.dtype != np.bool_:
        raise ValueError("Inconsistent saved arrays")
    if not (np.isfinite(prediction).all() and prediction.min() >= 0 and prediction.max() <= 1):
        raise ValueError("Use saved probabilities, not logits")
    tasks = []
    for i in range(labels.shape[1]):
        observed = mask[:, i]
        y, p = labels[observed, i], prediction[observed, i]
        if set(np.unique(y)) != {0.0, 1.0}:
            raise ValueError(f"Missing class in assay {i}")
        precision, recall, _ = precision_recall_curve(y, p)
        tasks.append(
            (float(auc(recall, precision)), float(average_precision_score(y, p)), int(p.max() == p.min()))
        )
    prc, ap, constant = zip(*tasks)
    return mean(prc), mean(ap), sum(constant)


def audit(runs):
    result = []
    specs = DATASETS["PCBA"]["splits"]
    for arm, mode in ARM_MODES:
        primary = triplet(runs, "PCBA", 100, arm, mode)
        group = arm + "-" + ("full" if arm == "G" else mode.lower())
        rows = []
        for col in SEEDS:
            s = col.removeprefix("seed_")
            path = runs / "PCBA" / "100" / group / s / f"seed_{s}.predictions.npz"
            with np.load(path, allow_pickle=False) as data:
                if digest(data["indices"].tolist()) != specs[s]["sha256"]["test"] or data[
                    "labels"
                ].shape != (specs[s]["counts"]["test"], 128):
                    raise ValueError(f"Incorrect PCBA partition: {path}")
                metrics = score(data["labels"], data["masks"], data["predictions"])
            if abs(primary[col] - metrics[0]) > 1e-12:
                raise ValueError(f"Recalculation mismatch: {path}")
            rows.append(metrics)
        prc, ap, constant = zip(*rows)
        result.append([arm, mode, mean(prc), mean(ap), sum(constant)])
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = audit(args.runs)
    with args.output.open("x", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["arm", "mode", "trapezoidal_prc", "average_precision", "constant_assay_seeds"])
        writer.writerows(rows)
