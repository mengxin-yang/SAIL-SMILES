"""Nested label-budget subsets and fixed-task metrics, independent of model scores."""

import numpy as np

PERCENTAGES = (5, 10, 15, 20, 30, 40, 50, 60, 80, 100)


def validate_split(split, full, size, percentage):
    assert set(split) == {"train", "valid", "test"}
    assert split["valid"] == full["valid"] and split["test"] == full["test"]
    assert len(split["train"]) == max(1, len(full["train"]) * percentage // 100)
    assert len(set(split["train"])) == len(split["train"])
    assert set(split["train"]) <= set(full["train"])
    assert not set(split["train"]) & (set(split["valid"]) | set(split["test"]))
    assert sorted(i for part in full.values() for i in part) == list(range(size))
    if percentage == 100:
        assert split == full


def nested_subsets(labels, masks, full, seed, classification):
    from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit

    train = np.asarray(full["train"], dtype=np.int64)
    rng = np.random.default_rng(2026102402 + seed)
    permutation = rng.permutation(train)
    current = train.copy()
    result, audit = {}, {}
    for percentage in reversed(PERCENTAGES):
        count = max(1, len(train) * percentage // 100)
        repairs = 0
        if percentage == 100:
            selected = train
        elif not classification:
            selected = permutation[:count]
        else:
            y, m = labels[current], masks[current]
            # Separate known positive/negative and missing states; never use held-out labels.
            indicators = np.concatenate([m & (y == 1), m & (y == 0), ~m], axis=1)
            splitter = MultilabelStratifiedShuffleSplit(
                n_splits=1,
                train_size=count,
                test_size=len(current) - count,
                random_state=2026102402 + seed * 100 + percentage,
            )
            chosen, _ = next(splitter.split(np.zeros((len(current), 1)), indicators))
            chosen = np.asarray(chosen)
            # Iterative multilabel stratification can deviate slightly from its size target.
            repairs = abs(len(chosen) - count)
            if len(chosen) > count:
                chosen = rng.choice(chosen, count, replace=False)
            elif len(chosen) < count:
                other = np.setdiff1d(np.arange(len(current)), chosen)
                chosen = np.concatenate([chosen, rng.choice(other, count - len(chosen), replace=False)])
            selected = current[chosen]
        membership = set(map(int, selected))
        ordered = [int(i) for i in train if int(i) in membership]
        split = dict(train=ordered, valid=list(full["valid"]), test=list(full["test"]))
        validate_split(split, full, len(labels), percentage)
        result[str(percentage)] = split
        y, m = labels[ordered], masks[ordered]
        audit[str(percentage)] = dict(
            train=len(ordered),
            valid=len(full["valid"]),
            test=len(full["test"]),
            actual_percentage=100 * len(ordered) / len(train),
            size_repair_rows=repairs,
            observed_labels=m.sum(0).tolist(),
            positives=((y == 1) & m).sum(0).tolist() if classification else None,
            negatives=((y == 0) & m).sum(0).tolist() if classification else None,
        )
        current = np.asarray(ordered)
    for small, large in zip(PERCENTAGES, PERCENTAGES[1:]):
        assert set(result[str(small)]["train"]) <= set(result[str(large)]["train"])
    return result, audit
