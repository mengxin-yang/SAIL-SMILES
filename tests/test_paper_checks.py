"""Exercise error paths using artificial, temporary input only."""

import csv

import pytest

from paper_checks import check


def test_external_scores_are_paired_and_checked(tmp_path):
    header = ["dataset", "metric", "better", "arm", "mode", *check.SEEDS]
    row = ["BACE", "ROC-AUC", "Higher", "G", "Scratch", 0, 0.5, 1]
    key = ("BACE", "G", "Scratch")

    def read(rows):
        with (tmp_path / "transfer.csv").open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(header)
            writer.writerows(rows)
        return check.read_scores(tmp_path, "transfer", "dataset arm mode", [key])[0]

    assert read([row])[key] == (0, 0.5, 1)
    for rows in ([], [row, row], [[*row[:-1], "NaN"]], [[*row[:-1], 2]]):
        with pytest.raises(ValueError):
            read(rows)
    with pytest.raises(ValueError, match="Metric mismatch"):
        read([[row[0], "PRC-AUC", *row[2:]]])
    with pytest.raises(ValueError, match="direction"):
        read([[*row[:2], "Lower", *row[3:]]])


def test_invalid_budget_is_not_a_full_run(tmp_path):
    with (tmp_path / "curves.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "fraction", "train_n", "metric", "arm", "mode", *check.SEEDS])
        n = check.DATASETS["FreeSolv"]["splits"]["42"]["counts"]["train"]
        writer.writerow(["FreeSolv", 0.1, n, "RMSE", "C", "Full", 1, 1, 1])
    with pytest.raises(ValueError, match="Training count"):
        check.read_scores(tmp_path, "curves", "dataset fraction arm mode", [])
