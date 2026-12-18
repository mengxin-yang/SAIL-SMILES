"""Morgan predictors for the five nested learning curves."""

import argparse
from pathlib import Path

import numpy as np
from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.svm import SVC, SVR
from threadpoolctl import threadpool_limits

from .budgets import PERCENTAGES
from .files import atomic_json, reference
from .labeled import compute_regression_label_stats, label_arrays_for_indices
from .prepare import CURVES, DATASETS, digest, prepared
from .protocol import SEEDS


def make_model(family, classification, params, seed, threads=8):
    if family == "LINEAR":
        if classification:
            return LogisticRegression(
                C=params["C"],
                penalty="l2",
                solver="lbfgs",
                fit_intercept=True,
                class_weight=None,
                tol=1e-6,
                max_iter=10000,
                random_state=seed,
            )
        return Ridge(alpha=params["alpha"], fit_intercept=True, solver="cholesky")
    if family == "SVM":
        common = dict(
            C=params["C"],
            kernel="rbf",
            gamma="scale",
            tol=1e-3,
            cache_size=512,
            shrinking=True,
            max_iter=-1,
        )
        if classification:
            return SVC(**common, probability=False, class_weight=None, random_state=seed)
        return SVR(**common, epsilon=0.1)
    if family == "RF":
        cls = RandomForestClassifier if classification else RandomForestRegressor
        return cls(
            n_estimators=500,
            max_features=params["max_features"],
            min_samples_leaf=params["min_samples_leaf"],
            max_depth=None,
            bootstrap=True,
            random_state=seed,
            n_jobs=threads,
        )
    if family != "ET":
        raise ValueError(family)
    cls = ExtraTreesClassifier if classification else ExtraTreesRegressor
    return cls(
        n_estimators=500,
        max_features=params["max_features"],
        min_samples_leaf=params["min_samples_leaf"],
        max_depth=None,
        bootstrap=False,
        random_state=seed,
        n_jobs=threads,
    )


def fit_models(x, y, masks, family, classification, params, seed, threads=8):
    models = []
    for task in range(y.shape[1]):
        valid = masks[:, task]
        values = y[valid, task]
        if classification and len(np.unique(values)) < 2:
            models.append(float(values[0]) if len(values) else 0.5)
        else:
            assert len(values), "No regression training labels"
            model = make_model(family, classification, params, seed, threads)
            model.fit(x[valid], values)
            models.append(model)
    return models


def predict(models, x, classification):
    output = np.empty((len(x), len(models)), dtype=np.float64)
    for task, model in enumerate(models):
        if isinstance(model, float):
            output[:, task] = model
        elif classification and isinstance(model, SVC):
            output[:, task] = model.decision_function(x)
        elif classification:
            index = np.flatnonzero(model.classes_ == 1)
            assert len(index) == 1
            output[:, task] = model.predict_proba(x)[:, index[0]]
        else:
            output[:, task] = model.predict(x)
    assert np.isfinite(output).all()
    return output


def metrics(y, masks, prediction, classification, tasks):
    assert y.shape == masks.shape == prediction.shape
    assert np.isfinite(prediction).all()
    if not classification:
        error = (prediction - y)[masks]
        return dict(rmse=float(np.sqrt(np.mean(error**2))), mae=float(np.mean(np.abs(error))))
    assert tasks
    scores = {}
    for task in tasks:
        known = masks[:, task]
        assert np.unique(y[known, task]).size == 2
        scores[f"roc_auc_task_{task}"] = float(roc_auc_score(y[known, task], prediction[known, task]))
    return dict(roc_auc=float(np.mean(list(scores.values()))), **scores)


def select(
    x_train,
    y_train,
    mask_train,
    x_valid,
    y_valid,
    mask_valid,
    family,
    classification,
    candidates,
    seed,
    mean,
    std,
    tasks,
    threads=8,
):
    # No test features or labels are passed into model selection.
    scaled = y_train if classification else (y_train - mean) / std
    history, best = [], None
    for params in candidates:
        models = fit_models(x_train, scaled, mask_train, family, classification, params, seed, threads)
        prediction = predict(models, x_valid, classification)
        if not classification:
            prediction = prediction * std + mean
        scores = metrics(y_valid, mask_valid, prediction, classification, tasks)
        score = scores["roc_auc" if classification else "rmse"]
        history.append(dict(params=params, validation=scores))
        if best is None or (score > best[0] if classification else score < best[0]):
            best = (score, models, params)
    return best, history


def fingerprints(dataset):
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=2, fpSize=2048, includeChirality=True, countSimulation=False
    )
    fingerprints = np.stack(
        [generator.GetFingerprintAsNumPy(Chem.MolFromSmiles(r["smiles"])) for r in dataset.records]
    )

    return fingerprints


def run(data, output, name, seed, percentage, family):
    spec = DATASETS[name]
    dataset, split, tasks = prepared(data, name, seed, percentage)
    folder = output / name / str(percentage) / family / str(seed)
    folder.mkdir(parents=True, exist_ok=False)
    classification = spec["task"] == "classification"
    x = fingerprints(dataset)
    if family != "RF":
        x = x.astype(np.float64)
    y, masks = label_arrays_for_indices(dataset, list(range(len(dataset))))
    train, valid, test = (split[part] for part in ("train", "valid", "test"))
    mean, std = np.zeros(y.shape[1]), np.ones(y.shape[1])
    if not classification:
        mean, std = (
            a.astype(np.float64) for a in compute_regression_label_stats(dataset, train, y.shape[1])
        )
    grid = reference("classical.json")["ET" if family == "RF" else family][spec["task"]]
    with threadpool_limits(limits=1):
        best, history = select(
            x[train],
            y[train],
            masks[train],
            x[valid],
            y[valid],
            masks[valid],
            family,
            classification,
            grid,
            seed,
            mean,
            std,
            tasks,
        )
        atomic_json(
            folder / "selection.json",
            dict(grid=history, selected=best[2], split_sha256={k: digest(v) for k, v in split.items()}),
        )
        prediction = predict(best[1], x[test], classification)
    if not classification:
        prediction = prediction * std + mean
    scores = metrics(y[test], masks[test], prediction, classification, tasks)
    np.savez_compressed(
        folder / "predictions.npz", predictions=prediction, indices=test, labels=y[test], masks=masks[test]
    )
    atomic_json(
        folder / "result.json",
        dict(
            seed=seed,
            model=family,
            metric=spec["metric"],
            mode="classical",
            score=scores[spec["metric"]],
            test=scores,
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("family", choices=("RF", "ET", "LINEAR", "SVM"))
    p.add_argument("dataset", choices=CURVES)
    p.add_argument("--seed", type=int, choices=SEEDS, required=True)
    p.add_argument("--percent", type=int, choices=PERCENTAGES, required=True)
    p.add_argument("--data", required=True, type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.data, args.output, args.dataset, args.seed, args.percent, args.family)


if __name__ == "__main__":
    main()
